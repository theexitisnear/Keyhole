//! Multi-slot lockstep TG (`B = N`, `d = 0` first, extensible to `B > N`) for `qwen4`:
//! 2-segment CoW KV cache aligned on blocks of 4 (`BLK = 4`), per-slot recurrent state
//! (`dn_state`, `conv_state`, `raw_ring`, `ple_hist`), and 100% bit-exact parity with solo `N = 1`.
//!
//! Zero cost when unused: `MultiSlot` is only constructed when `multislot_init` is called
//! (or `KEYHOLE_AGENTS` is set).

use super::*;

/// Per-slot state held on the host side so `multislot_step` can advance positions cleanly.
#[derive(Clone, Copy, Debug)]
pub struct SlotState {
    /// Length of the shared read-only prefix at fork time (floored to `prefix_blk * 4` for sharing).
    pub prefix_len: usize,
    /// `prefix_len / 4` (blocks `[0 .. prefix_blk)` are shared read-only).
    pub prefix_blk: usize,
    /// First block of this slot's private KV region (aligned on block of 4 tokens).
    pub base_blk: usize,
    /// Logical position of the NEXT token to run in this slot.
    pub pos: usize,
    /// Maximum private token capacity for this slot.
    pub cap: usize,
    /// n-gram layer's two previous tokens (for `rows_ask`).
    pub before: [Option<u32>; 2],
}

impl SlotState {
    pub fn phys_pos(&self, logical: usize) -> usize {
        let b = logical / 4;
        let pb = if b >= self.prefix_blk { self.base_blk + (b - self.prefix_blk) } else { b };
        pb * 4 + (logical & 3)
    }
}

/// What `open.rs` records about the single-slot kernels/buffers needed to build `MultiSlot`
/// job lists without touching the `N = 1` fast path.
pub(super) struct MsSpec {
    pub(super) ple_x: usize,
    pub(super) ple_hist: usize,
    pub(super) conv: usize,
    pub(super) delta: [usize; 2],
    pub(super) idx_prep: usize,
    pub(super) idx_pool: usize,
    pub(super) idx_scores: Vec<usize>,
    pub(super) idx_select: usize,
    pub(super) prep: usize,
    pub(super) attend_scores: [usize; 2],
    pub(super) attend_class: [usize; 2],
    pub(super) score_row: usize,
    pub(super) blocks: usize,
    pub(super) heads: usize,
    pub(super) kv: usize,
    pub(super) values: usize,
    pub(super) channels: usize,
    pub(super) row: usize,
    pub(super) dk: usize,
    pub(super) keys: usize,
    pub(super) eps: f64,
    pub(super) dd: usize,
    pub(super) raw_ring: usize,
    pub(super) kv16: bool,
    pub(super) delta_groups: usize,
    pub(super) attend_scores_src: String,
    pub(super) attend_class_src: String,
}

/// Per-layer replacement job lists for multi-slot TG (`B = N`).
pub(super) struct MsLayer {
    pub(super) mixer: Vec<(Job, bool)>, // (job, slot_y_dispatch)
    pub(super) rest: Vec<(Job, bool)>,  // (job, slot_y_dispatch)
}

pub(super) struct MultiSlot {
    pub(super) n_slots: usize,
    pub(super) slots: Vec<SlotState>,
    pub(super) meta_buf: Buffer,
    pub(super) segs_buf: Buffer,
    pub(super) spans_buf: Buffer,
    pub(super) dn_states: Vec<Buffer>,   // [30 linear layers]: each [n_slots][values][dk][dk]
    pub(super) conv_states: Vec<Buffer>, // [30 linear layers]: each [n_slots][3][channels]
    pub(super) raws: Vec<Buffer>,        // [10 attn layers]: each [n_slots][raw_ring][128]
    pub(super) hist: Buffer,             // [n_slots][9][4*d]
    pub(super) layers: Vec<MsLayer>,
    /// Mapping from `layer[l]`'s original `state` / `raws` index to `dn_states` / `conv_states` / `raws`.
    #[allow(dead_code)]
    pub(super) lin_of_layer: Vec<Option<usize>>,
    #[allow(dead_code)]
    pub(super) attn_of_layer: Vec<Option<usize>>,
    pub(super) prof: [f64; 4],
    pub(super) prof_n: usize,
    /// Pre-encoded command buffer for lockstep `count` (reused via a maker thread during `cpu_part`).
    pub(super) ahead: Option<(usize, wgpu::CommandEncoder)>,
}

/// Borrowed GPU resources needed by the maker thread to pre-encode the next `multislot_step`.
struct MsEnc<'a> {
    gpu: &'a Gpu,
    pipes: &'a [ComputePipeline],
    ms_layers: &'a [MsLayer],
    layer: &'a [Layer],
    output_all: &'a [Job],
    events: &'a [[vk::Event; 2]],
    start_host: &'a Buffer,
    cpu_in: &'a Buffer,
    ple_in: &'a Buffer,
    hm: &'a Buffer,
    picked: &'a Buffer,
    x_host: &'a Buffer,
    cpu_host: &'a Buffer,
    logits_all: &'a Buffer,
    logits_into: &'a Buffer,
    logits_ram_event: Option<vk::Event>,
    bar: bool,
    hist: (usize, usize),
    layers: usize,
    d: usize,
    used: usize,
    vocab: usize,
}

// Safety: all referenced GPU handles are immutable/Sync during encoding, matching `encode::Enc`.
unsafe impl Send for MsEnc<'_> {}

impl MsEnc<'_> {
    fn encode(&self, count: usize) -> wgpu::CommandEncoder {
        let rows = (count * self.d * 4) as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(self.start_host, 0, self.cpu_in, 0, rows);
        if self.hist.0 == 0 {
            enc.copy_buffer_to_buffer(self.start_host, rows, self.ple_in, 0, rows);
        }
        let dispatch_ms = |pass: &mut wgpu::ComputePass, jobs: &[(Job, bool)]| {
            for (j, _slot_y) in jobs {
                let (kernel, bind, [x, y, z]) = chosen(j, count);
                if x == 0 || y == 0 || z == 0 {
                    continue;
                }
                pass.set_pipeline(&self.pipes[kernel]);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(x, y, z);
            }
        };
        for l in 0..self.layers {
            let ml = &self.ms_layers[l];
            let hand = self.layer[l].hand.as_ref();
            match hand {
                Some(hand) => {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    dispatch_ms(&mut pass, &ml.mixer);
                    dispatch_ms(&mut pass, &ml.rest[..ml.rest.len() - 1]);
                    dispatch(&mut pass, self.pipes, std::slice::from_ref(hand), count);
                }
                None => {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    dispatch_ms(&mut pass, &ml.mixer);
                    dispatch_ms(&mut pass, &ml.rest);
                    drop(pass);
                    enc.copy_buffer_to_buffer(self.hm, 0, self.x_host, 0, rows);
                    enc.copy_buffer_to_buffer(self.picked, 0, self.x_host, rows, (count * 12 * self.used) as u64);
                }
            }
            match hand {
                Some(_) => self.gpu.signal_cpu_written(&mut enc, self.events[l][0]),
                None => self.gpu.signal_cpu(&mut enc, self.events[l][0]),
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                dispatch(&mut pass, self.pipes, &self.layer[l].vram, count);
            }
            if self.bar {
                self.gpu.wait_for_cpu_kernels(&mut enc, self.events[l][1]);
            } else {
                self.gpu.wait_for_cpu(&mut enc, self.events[l][1]);
                enc.copy_buffer_to_buffer(self.cpu_host, 0, self.cpu_in, 0, rows);
            }
            if l + 1 == self.hist.0 {
                enc.copy_buffer_to_buffer(self.start_host, rows, self.ple_in, 0, rows);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            dispatch(&mut pass, self.pipes, self.output_all, count);
        }
        enc.copy_buffer_to_buffer(self.logits_all, 0, self.logits_into, 0, (count * self.vocab * 4) as u64);
        if let Some(event) = self.logits_ram_event {
            self.gpu.signal_cpu(&mut enc, event);
        }
        enc
    }
}

impl MultiSlot {
    /// Bytes of VRAM allocated for `n_slots` slots' recurrent state (`dn_state`, `conv_state`, `raw_ring`, `hist`).
    pub(super) fn state_bytes(&self) -> u64 {
        self.dn_states.iter().map(Buffer::size).sum::<u64>()
            + self.conv_states.iter().map(Buffer::size).sum::<u64>()
            + self.raws.iter().map(Buffer::size).sum::<u64>()
            + self.hist.size()
    }
}

/// Builds `MultiSlot` right inside `open.rs` while `bound` is still alive.
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    gpu: &Gpu,
    pipes: &mut Vec<ComputePipeline>,
    kinds: &mut Vec<&'static str>,
    labels: &mut Vec<String>,
    layer: &[Layer],
    bound: &std::collections::HashMap<BindGroup, Vec<Buffer>>,
    spec: &MsSpec,
    n_slots: usize,
) -> io::Result<MultiSlot> {
    assert!((1..=k::MAX_SLOTS).contains(&n_slots), "KEYHOLE_AGENTS must be in 1..={}", k::MAX_SLOTS);
    let mut make = |kind: &'static str, (source, constants): (String, Vec<(&str, f64)>)| -> usize {
        let i = pipes.len();
        pipes.push(gpu.kernel(&source, &constants));
        kinds.push(kind);
        labels.push(format!("ms_{kind}"));
        i
    };
    let f = |n: usize| n as f64;
    let kv_form = |s: String| if spec.kv16 { k::kv16(s) } else { s };

    let ms_ple_x = make("ple", (k::ple_x_ms(), vec![("D", f(spec.dd / 4)), ("EPS", spec.eps)]));
    let ms_ple_hist = make("ple", (k::ple_hist_ms(), vec![("D", f(spec.dd / 4))]));
    let ms_conv = make("convolution", (k::conv_ms(), vec![("CHANNELS", f(spec.channels)), ("ROW", f(spec.row))]));
    let ms_delta = make(
        "delta rule",
        (
            k::delta_ms(spec.delta_groups),
            vec![
                ("KEYS", f(spec.keys)),
                ("VALUES", f(spec.values)),
                ("EPS", spec.eps),
                ("SCALE", (1.0 / (spec.dk as f64).sqrt()) as f32 as f64),
                ("ROW", f(spec.row)),
            ],
        ),
    );
    let ms_idx_prep = make("indexer", (k::idx_prep_ms(), vec![("EPS", spec.eps), ("RAW_RING", f(spec.raw_ring))]));
    let ms_idx_pool = make("indexer", (k::idx_pool_ms(), vec![("EPS", spec.eps), ("RAW_RING", f(spec.raw_ring))]));
    let ms_idx_scores = make("indexer", (k::idx_scores_ms(), vec![("BUDGET", f(spec.blocks)), ("ROW", f(spec.score_row))]));
    let ms_idx_select = make("indexer", (k::idx_select_ms(spec.score_row), vec![("BUDGET", f(spec.blocks)), ("ROW", f(spec.score_row))]));
    let ms_prep = make("attention", (kv_form(k::prep_ms()), vec![("HEADS", f(spec.heads)), ("KV", f(spec.kv)), ("EPS", spec.eps)]));
    let ms_att_scores = make(
        "attention",
        (k::attend_scores_ms(spec.attend_scores_src.clone()), vec![("HEADS", f(spec.heads)), ("KV", f(spec.kv)), ("BUDGET", f(spec.blocks))]),
    );
    let ms_att_class = make(
        "attention",
        (k::attend_class_ms(spec.attend_class_src.clone()), vec![("HEADS", f(spec.heads)), ("KV", f(spec.kv)), ("BUDGET", f(spec.blocks))]),
    );

    let meta_buf = gpu.buffer((k::MAX_SLOTS * 16) as u64, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let segs_buf = gpu.buffer((k::MAX_SLOTS * 16) as u64, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let spans_buf = gpu.buffer((k::MAX_SLOTS * 16) as u64, BufferUsages::UNIFORM | BufferUsages::COPY_DST);

    let floats = |count: usize| gpu.storage(count as u64 * 4);
    let hist = floats(n_slots * 9 * spec.dd);
    let mut dn_states = vec![];
    let mut conv_states = vec![];
    let mut raws = vec![];
    let mut lin_of_layer = vec![None; layer.len()];
    let mut attn_of_layer = vec![None; layer.len()];
    let mut ms_layers = Vec::with_capacity(layer.len());

    let mk_job = |kernel: usize, bufs: &[&Buffer], grid: [u32; 3], per: Per| Job {
        kernel,
        bind: gpu.bind(&pipes[kernel], bufs),
        grid,
        per,
        bytes: 0,
        batch: None,
        alt: None,
    };

    for (l, lj) in layer.iter().enumerate() {
        let mut mixer = Vec::with_capacity(lj.mixer.len());
        for j in &lj.mixer {
            if j.kernel == spec.ple_x {
                let b = bound.get(&j.bind).expect("ple_x bound");
                let bufs = [&b[0], &b[1], &b[2], &b[3], &hist, &b[5], &b[6], &b[7], &meta_buf];
                mixer.push((mk_job(ms_ple_x, &bufs, j.grid, Per::Y), false));
            } else if j.kernel == spec.ple_hist {
                let b = bound.get(&j.bind).expect("ple_hist bound");
                let bufs = [&hist, &b[2], &spans_buf];
                mixer.push((mk_job(ms_ple_hist, &bufs, j.grid, Per::Y), true));
            } else {
                mixer.push((j.clone(), false));
            }
        }

        let mut rest = Vec::with_capacity(lj.rest.len());
        let mut attn_raw: Option<Buffer> = None;
        let mut lin_dn: Option<Buffer> = None;
        for j in &lj.rest {
            if j.kernel == spec.conv {
                let b = bound.get(&j.bind).expect("conv bound");
                let win = floats(n_slots * 3 * spec.channels);
                let li = conv_states.len();
                conv_states.push(win);
                lin_of_layer[l] = Some(li);
                let bufs = [&b[1], &b[2], &conv_states[li], &b[4], &spans_buf];
                rest.push((mk_job(ms_conv, &bufs, [spec.channels.div_ceil(64) as u32, 1, 1], Per::Y), true));
            } else if j.kernel == spec.delta[0] || j.kernel == spec.delta[1] {
                // `make()` deduplicates `delta` and `delta_pieces` when both use `delta_relay`:
                // skip the `Per::Between` duplicate (never runs for `count <= SHORT`) so each
                // linear layer allocates exactly one `dn_state` buffer.
                if lin_dn.is_some() {
                    continue;
                }
                let b = bound.get(&j.bind).expect("delta bound");
                let dn = floats(n_slots * spec.values * spec.dk * spec.dk);
                let li = dn_states.len();
                dn_states.push(dn.clone());
                lin_dn = Some(dn);
                // b = [params, u, p, a_neg, dt, norm, s, o]
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &dn_states[li], &b[7], &spans_buf];
                rest.push((mk_job(ms_delta, &bufs, [spec.values as u32, 1, 1], Per::Y), true));
            } else if j.kernel == spec.idx_prep {
                let b = bound.get(&j.bind).expect("idx_prep bound");
                let raw = floats(n_slots * spec.raw_ring * 128);
                let ai = raws.len();
                raws.push(raw.clone());
                attn_of_layer[l] = Some(ai);
                attn_raw = Some(raw);
                let bufs = [&b[1], &b[2], &b[3], &b[4], &raws[ai], &meta_buf];
                rest.push((mk_job(ms_idx_prep, &bufs, [5, 1, 1], Per::Y), false));
            } else if j.kernel == spec.idx_pool {
                let b = bound.get(&j.bind).expect("idx_pool bound");
                let raw = attn_raw.as_ref().expect("idx_prep before idx_pool");
                let bufs = [raw, &b[2], &b[3], &b[4], &meta_buf];
                rest.push((mk_job(ms_idx_pool, &bufs, [1, 1, 1], Per::X), false));
            } else if spec.idx_scores.contains(&j.kernel) {
                let b = bound.get(&j.bind).expect("idx_scores bound");
                let bufs = [&b[1], &b[2], &b[3], &meta_buf, &segs_buf];
                rest.push((mk_job(ms_idx_scores, &bufs, [(spec.score_row / k::LONG_WG) as u32, 1, 1], Per::Y), false));
            } else if j.kernel == spec.idx_select {
                let b = bound.get(&j.bind).expect("idx_select bound");
                let bufs = [&b[1], &b[2], &meta_buf, &segs_buf];
                rest.push((mk_job(ms_idx_select, &bufs, [1, 1, 1], Per::X), false));
            } else if j.kernel == spec.prep {
                let b = bound.get(&j.bind).expect("prep bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7], &meta_buf];
                rest.push((mk_job(ms_prep, &bufs, [(spec.heads + 2 * spec.kv) as u32, 1, 1], Per::Y), false));
            } else if j.kernel == spec.attend_scores[0] || j.kernel == spec.attend_scores[1] {
                let b = bound.get(&j.bind).expect("attend_scores bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &meta_buf, &segs_buf];
                rest.push((mk_job(ms_att_scores, &bufs, j.grid, j.per), false));
            } else if j.kernel == spec.attend_class[0] || j.kernel == spec.attend_class[1] {
                let b = bound.get(&j.bind).expect("attend_class bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &meta_buf, &segs_buf];
                rest.push((mk_job(ms_att_class, &bufs, j.grid, j.per), false));
            } else {
                rest.push((j.clone(), false));
            }
        }
        ms_layers.push(MsLayer { mixer, rest });
    }

    let ms = MultiSlot {
        n_slots,
        slots: vec![
            SlotState { prefix_len: 0, prefix_blk: 0, base_blk: 0, pos: 0, cap: 0, before: [None; 2] };
            n_slots
        ],
        meta_buf,
        segs_buf,
        spans_buf,
        dn_states,
        conv_states,
        raws,
        hist,
        layers: ms_layers,
        lin_of_layer,
        attn_of_layer,
        prof: [0.0; 4],
        prof_n: 0,
        ahead: None,
    };
    println!(
        "  multi-slot enabled (KEYHOLE_AGENTS={n_slots}): {:.1} MB VRAM for {n_slots} slots' recurrent state ({} linear, {} attn)",
        ms.state_bytes() as f64 / 1e6,
        ms.dn_states.len(),
        ms.raws.len(),
    );
    Ok(ms)
}

impl Qwen4 {
    /// Whether `MultiSlot` was initialized (`KEYHOLE_AGENTS=N`).
    pub fn multislot_slots(&self) -> usize {
        self.multislot.as_ref().map_or(0, |ms| ms.n_slots)
    }

    /// Reads slot `slot`'s state summary.
    pub fn multislot_state(&self, slot: usize) -> Option<SlotState> {
        self.multislot.as_ref().and_then(|ms| ms.slots.get(slot).copied())
    }

    /// Resets slot `slot` to empty (private KV segment starting at `base_pos`, aligned on 4,
    /// capacity `cap` tokens). If `prefix_len > 0`, copies the current live single-slot recurrent
    /// state (`self.carried(prefix_len)`) into `slot` and copies the `prefix_len & 3` residual KV
    /// tokens from `[prefix_len & !3 .. prefix_len)` into `[base_pos .. base_pos + r)`.
    ///
    /// Note: when forking from the live context at `prefix_len`, `self.pos` must equal `prefix_len`.
    pub fn multislot_fork_from_live(&mut self, slot: usize, base_pos: usize, cap: usize) -> io::Result<()> {
        assert_eq!(base_pos % 4, 0, "slot base_pos ({base_pos}) must be a multiple of 4");
        assert!(base_pos + cap <= self.ctx, "slot [{base_pos}..{}) exceeds ctx {}", base_pos + cap, self.ctx);
        let prefix_len = self.pos;
        let prefix_blk = prefix_len / 4;
        let base_blk = base_pos / 4;
        let r = prefix_len & 3;
        // Make sure KV buffers have room up to base_pos + cap before touching them!
        self.make_room(base_pos + cap)?;
        let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
        assert!(slot < ms.n_slots, "slot {slot} >= {}", ms.n_slots);

        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        // 1. Copy n-gram history (self.state[0]) -> ms.hist[slot]
        let hist_one = self.state[0].size(); // 1 copy of 9 * 4 * d * 4
        assert_eq!(hist_one * ms.n_slots as u64, ms.hist.size());
        enc.copy_buffer_to_buffer(&self.state[0], 0, &ms.hist, slot as u64 * hist_one, hist_one);

        // 2. Copy linear-attention window & S (self.state[1 + 2*li], self.state[2 + 2*li])
        let (copies, ring) = (self.copies as u64, self.ring as u64);
        for li in 0..ms.dn_states.len() {
            let win_buf = &self.state[1 + 2 * li];
            let s_buf = &self.state[2 + 2 * li];
            let win_one = win_buf.size() / copies;
            let s_one = s_buf.size() / copies;
            let off_win = (ring % copies) * win_one;
            let off_s = (ring % copies) * s_one;
            enc.copy_buffer_to_buffer(win_buf, off_win, &ms.conv_states[li], slot as u64 * win_one, win_one);
            enc.copy_buffer_to_buffer(s_buf, off_s, &ms.dn_states[li], slot as u64 * s_one, s_one);
        }

        // 3. Copy indexer raw ring's 4 keys of the block `prefix_len` is in -> ms.raws[ai]
        let block_off = ((prefix_len / 4 * 4) % self.raw_ring) as u64 * RAW_KEY;
        let raw_one = self.raw_ring as u64 * RAW_KEY;
        for ai in 0..ms.raws.len() {
            enc.clear_buffer(&ms.raws[ai], slot as u64 * raw_one, Some(raw_one));
            enc.copy_buffer_to_buffer(&self.raws[ai], block_off, &ms.raws[ai], slot as u64 * raw_one + block_off, 4 * RAW_KEY);
        }

        // 4. Copy the r = prefix_len & 3 residual KV tokens from [prefix_blk*4 .. prefix_len) into [base_pos .. base_pos + r)
        // via a tiny staging buffer (`wgpu` forbids copying a buffer to itself).
        if r > 0 {
            let src = (prefix_blk * 4) as u64 * self.key_bytes as u64;
            let dst = base_pos as u64 * self.key_bytes as u64;
            let bytes = r as u64 * self.key_bytes as u64;
            let tmp = self.gpu.storage(bytes);
            for buf in &self.filed {
                enc.copy_buffer_to_buffer(buf, src, &tmp, 0, bytes);
                enc.copy_buffer_to_buffer(&tmp, 0, buf, dst, bytes);
            }
        }
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();

        let before = self.before;
        let ms = self.multislot.as_mut().unwrap();
        ms.slots[slot] = SlotState { prefix_len, prefix_blk, base_blk, pos: prefix_len, cap, before };
        Ok(())
    }

    /// Clears slot `slot` for an independent sequence starting at position 0 in `[base_pos .. base_pos + cap)`.
    pub fn multislot_reset_slot(&mut self, slot: usize, base_pos: usize, cap: usize) -> io::Result<()> {
        assert_eq!(base_pos % 4, 0, "slot base_pos ({base_pos}) must be a multiple of 4");
        assert!(base_pos + cap <= self.ctx, "slot [{base_pos}..{}) exceeds ctx {}", base_pos + cap, self.ctx);
        self.make_room(base_pos + cap)?;
        let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
        assert!(slot < ms.n_slots, "slot {slot} >= {}", ms.n_slots);

        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let hist_one = ms.hist.size() / ms.n_slots as u64;
        enc.clear_buffer(&ms.hist, slot as u64 * hist_one, Some(hist_one));
        for buf in &ms.conv_states {
            let one = buf.size() / ms.n_slots as u64;
            enc.clear_buffer(buf, slot as u64 * one, Some(one));
        }
        for buf in &ms.dn_states {
            let one = buf.size() / ms.n_slots as u64;
            enc.clear_buffer(buf, slot as u64 * one, Some(one));
        }
        for buf in &ms.raws {
            let one = buf.size() / ms.n_slots as u64;
            enc.clear_buffer(buf, slot as u64 * one, Some(one));
        }
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();

        let ms = self.multislot.as_mut().unwrap();
        ms.slots[slot] = SlotState { prefix_len: 0, prefix_blk: 0, base_blk: base_pos / 4, pos: 0, cap, before: [None; 2] };
        Ok(())
    }

    /// Runs one lockstep TG pass of `slots.len()` active slots (1 token per slot, `B = N`).
    /// Returns `[N * vocab]` logits (row `i` corresponds to `slots[i]`).
    /// Each slot advances its logical `pos` by 1 and updates its `before` tokens.
    pub fn multislot_step(&mut self, slots: &[usize], tokens: &[u32]) -> io::Result<Vec<f32>> {
        let count = tokens.len();
        assert_eq!(slots.len(), count, "slots and tokens must match");
        assert!(count >= 1 && count <= self.short.min(k::MAX_SLOTS), "multislot_step count {count} out of range");

        // Build per-token meta, per-slot segs & spans, and verify bounds.
        let mut meta_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut segs_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut spans_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut max_phys = 0usize;
        let mut befores = Vec::with_capacity(count);
        {
            let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
            for (i, &s) in slots.iter().enumerate() {
                let st = ms.slots[s];
                let lp = st.pos;
                assert!(lp >= st.prefix_len && (lp - st.prefix_len) < st.cap, "slot {s} overflow at logical pos {lp}");
                let pp = st.phys_pos(lp);
                max_phys = max_phys.max(pp + 1);
                meta_arr[i] = [s as u32, lp as u32, pp as u32, 0];
                segs_arr[s] = [st.prefix_blk as u32, st.base_blk as u32, 0, 0];
                spans_arr[i] = [i as u32, 1, s as u32, 0];
                befores.push(st.before);
            }
        }

        // Ensure KV buffers have room for the highest physical position.
        self.make_room(max_phys)?;
        self.moves_made()?;
        self.arrive();
        self.exact_mask();

        let (d, layers, used, vocab) = (self.d, self.layers, self.used, self.vocab);
        self.routed.clear();
        self.routed.resize(count * layers * used, NONE);

        // Fetch all N embeddings in one shot and issue all 2*N n-gram reads in one parallel batch
        // (overlapped behind layer 0 inside `cpu_part` when `hist.0 == 1`).
        let t_all = Instant::now();
        let embeddings = self.rows_multislot_ask(tokens, &befores)?;
        let early = if self.hist.0 == 0 { Some(self.rows_take()?) } else { None };
        let t_rows = t_all.elapsed().as_secs_f64();

        // Reset events before submitting.
        for &e in self.events.iter().flatten() {
            self.gpu.reset(e);
        }
        if let Some((_, _, event)) = &self.logits_ram {
            self.gpu.reset(*event);
        }

        // Upload embeddings (and early n-grams if layer 0 is PLE) and uniforms.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes(&embeddings).as_ptr(), self.start_out, count * d * 4);
            if let Some(ng) = &early {
                std::ptr::copy_nonoverlapping(bytes(ng).as_ptr(), self.start_out.add(count * d * 4), count * d * 4);
            }
        }
        crate::gpu::wrote_host();

        self.gpu.queue.write_buffer(&self.params, 0, &k::run(0, count, 0, 0));
        let pre_enc = {
            let ms = self.multislot.as_mut().unwrap();
            self.gpu.queue.write_buffer(&ms.meta_buf, 0, &k::tok_meta_bytes(&meta_arr));
            self.gpu.queue.write_buffer(&ms.segs_buf, 0, &k::tok_meta_bytes(&segs_arr));
            self.gpu.queue.write_buffer(&ms.spans_buf, 0, &k::tok_meta_bytes(&spans_arr));
            ms.ahead.take().and_then(|(c, e)| (c == count).then_some(e))
        };

        // Take pre-encoded command buffer if available, otherwise encode once now.
        let enc = {
            let ms = self.multislot.as_ref().unwrap();
            let ms_enc = MsEnc {
                gpu: &self.gpu,
                pipes: &self.pipes,
                ms_layers: &ms.layers,
                layer: &self.layer,
                output_all: &self.output_all,
                events: &self.events,
                start_host: &self.start_host,
                cpu_in: &self.cpu_in,
                ple_in: &self.ple_in,
                hm: &self.hm,
                picked: &self.picked,
                x_host: &self.x_host,
                cpu_host: &self.cpu_host,
                logits_all: &self.logits_all,
                logits_into: self.logits_ram.as_ref().map_or(&self.logits_staging, |(b, _, _)| b),
                logits_ram_event: self.logits_ram.as_ref().map(|(_, _, e)| *e),
                bar: self.cpu_bar.is_some(),
                hist: self.hist,
                layers,
                d,
                used,
                vocab,
            };
            pre_enc.unwrap_or_else(|| ms_enc.encode(count))
        };
        self.gpu.submit([enc.finish()]);
        let t_enc = t_all.elapsed().as_secs_f64() - t_rows;

        // Overlap pre-encoding the NEXT lockstep pass (same `count`) with CPU expert execution!
        let saved_still = self.still;
        self.still = true;
        let mut since = Instant::now();
        let (res, next_enc) = {
            let ms = self.multislot.as_ref().unwrap();
            let ms_enc = MsEnc {
                gpu: &self.gpu,
                pipes: &self.pipes,
                ms_layers: &ms.layers,
                layer: &self.layer,
                output_all: &self.output_all,
                events: &self.events,
                start_host: &self.start_host,
                cpu_in: &self.cpu_in,
                ple_in: &self.ple_in,
                hm: &self.hm,
                picked: &self.picked,
                x_host: &self.x_host,
                cpu_host: &self.cpu_host,
                logits_all: &self.logits_all,
                logits_into: self.logits_ram.as_ref().map_or(&self.logits_staging, |(b, _, _)| b),
                logits_ram_event: self.logits_ram.as_ref().map(|(_, _, e)| *e),
                bar: self.cpu_bar.is_some(),
                hist: self.hist,
                layers,
                d,
                used,
                vocab,
            };
            let mut cpu = cpu_view!(self);
            std::thread::scope(|scope| {
                let maker = scope.spawn(move || ms_enc.encode(count));
                let res = (0..layers).try_for_each(|l| cpu.layer(l, count, &mut since));
                let next_enc = maker.join().expect("multislot maker thread");
                (res, next_enc)
            })
        };
        self.still = saved_still;
        self.multislot.as_mut().unwrap().ahead = Some((count, next_enc));
        res?;
        let t_cpu = t_all.elapsed().as_secs_f64() - t_rows - t_enc;

        // Read back `[count * vocab]` logits.
        let mut out = vec![0.0f32; count * vocab];
        match &self.logits_ram {
            Some((_, at, event)) => {
                self.gpu.wait_for_gpu(*event);
                unsafe {
                    std::ptr::copy_nonoverlapping(*at, out.as_mut_ptr() as *mut u8, count * vocab * 4);
                }
            }
            None => {
                self.gpu.read(&[&self.logits_staging], |_, raw| {
                    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                        *dst = f32::from_le_bytes(chunk.try_into().unwrap());
                    }
                });
            }
        }
        let t_read = t_all.elapsed().as_secs_f64() - t_rows - t_enc - t_cpu;
        if std::env::var_os("KEYHOLE_MS_PROFILE").is_some() {
            let ms = self.multislot.as_mut().unwrap();
            ms.prof[0] += t_rows;
            ms.prof[1] += t_enc;
            ms.prof[2] += t_cpu;
            ms.prof[3] += t_read;
            ms.prof_n += 1;
        }

        // Advance each slot's logical position and n-gram history tokens (`before[0]` is most recent).
        let ms = self.multislot.as_mut().unwrap();
        for (i, &s) in slots.iter().enumerate() {
            let st = &mut ms.slots[s];
            st.pos += 1;
            st.before = [Some(tokens[i]), st.before[0]];
        }
        Ok(out)
    }
}
