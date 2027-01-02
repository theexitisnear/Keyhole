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
    /// Accepted draft count from the previous speculative `multislot_verify` pass (`0..=MAX_D`).
    pub prev_acc: usize,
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
    pub(super) attend_group: usize,
    pub(super) attend_group_src: String,
    pub(super) skip_pp: Vec<usize>,
    pub(super) made: usize,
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
    pub(super) logits_all: Buffer,
    pub(super) vocab: usize,
}

/// How a job in `MsLayer` determines its dispatch count:
/// - `Batch`: uses `chosen_by(S)` (enables `READ16` / `MMA` kernels for dense projections)
/// - `Token`: uses raw `S` (for multi-slot token-indexed `_pp` kernels so workgroup count is exact)
/// - `Slot`: uses `K` (number of active agents in the coalesced batch)
#[derive(Clone, Copy, PartialEq)]
pub(super) enum MsDispatch {
    Batch,
    Token,
    Slot,
}

/// Per-layer replacement job lists for multi-slot TG (`B = N`) and coalesced PP (`S = sum(L_a)`).
pub(super) struct MsLayer {
    pub(super) mixer: Vec<(Job, bool)>,            // TG: (job, slot_y_dispatch)
    pub(super) rest: Vec<(Job, bool)>,             // TG: (job, slot_y_dispatch)
    pub(super) pp_mixer: Vec<(Job, MsDispatch)>,   // PP
    pub(super) pp_rest: Vec<(Job, MsDispatch)>,    // PP
    /// Single-slot parallel PP replacements (`conv_long`, `conv_ring`, `delta_chunk_prep`, `walk`, `norm`)
    /// replacing sequential `ms_conv` / `ms_delta` when `k_slots == 1 && count >= 128`.
    pub(super) pp_fast_conv: Option<[Job; 2]>,
    pub(super) pp_fast_delta: Option<[Job; 3]>,
}

pub(super) struct MultiSlot {
    pub(super) n_slots: usize,
    pub(super) slots: Vec<SlotState>,
    pub(super) meta_buf: Buffer,
    pub(super) pp_meta_buf: Buffer,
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
    /// Cached Vulkan reel for `count` (replaces wgpu recording + overlaps shared expert beside picks/VRAM experts).
    pub(super) reel: Option<(usize, crate::reel::Reel, Option<wgpu::CommandBuffer>)>,
    /// Cached Vulkan reel for greedy `multislot_step_argmax`.
    pub(super) reel_argmax: Option<(usize, crate::reel::Reel, Option<wgpu::CommandBuffer>)>,
    /// Counts how many times a given `(count, argmax_only)` has run through wgpu so wgpu sees all buffers before reel playback.
    pub(super) reel_seen: Vec<(usize, bool)>,
    /// Per-layer replacement job lists for deferred-commit speculative verification (`KEYHOLE_MS_SPEC=1`).
    pub(super) def_layers: Vec<MsLayer>,
    /// Snapshot buffers for deferred-commit speculative verification (`KEYHOLE_MS_SPEC=1`, else empty).
    pub(super) ple_snap: Option<Buffer>,
    pub(super) conv_snap: Vec<Buffer>,
    pub(super) kvab: Vec<Buffer>,
    /// Cached Vulkan reel for deferred-commit `multislot_verify`, keyed by `(n_slots, total_b, argmax_only)`.
    pub(super) def_reel: Option<((usize, usize, bool), crate::reel::Reel, Option<wgpu::CommandBuffer>)>,
    pub(super) def_reel_seen: Vec<(usize, usize, bool)>,
    /// 2-pass exact GPU argmax matching `crate::sampling::most_likely`.
    pub(super) argmax_s1: Job,
    pub(super) argmax_s2: Job,
    pub(super) argmax_groups: u32,
    #[allow(dead_code)] // kept alive: GPU writes `argmax_at` into it
    pub(super) argmax_ram: Buffer,
    pub(super) argmax_at: *const u32,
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
    argmax: Option<(&'a Job, &'a Job, u32)>,
    argmax_check: bool,
    bar: bool,
    hist: (usize, usize),
    layers: usize,
    d: usize,
    used: usize,
    vocab: usize,
    n_active: usize,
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
            for (j, slot_y) in jobs {
                let (kernel, bind, [x, y, z]) = chosen(j, count);
                let y = if *slot_y { self.n_active as u32 } else { y };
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
            if let Some((s1, s2, groups)) = self.argmax {
                pass.set_pipeline(&self.pipes[s1.kernel]);
                pass.set_bind_group(0, &s1.bind, &[]);
                pass.dispatch_workgroups(groups, count as u32, 1);
                pass.set_pipeline(&self.pipes[s2.kernel]);
                pass.set_bind_group(0, &s2.bind, &[]);
                pass.dispatch_workgroups(count as u32, 1, 1);
            }
        }
        if self.argmax.is_none() || self.argmax_check {
            enc.copy_buffer_to_buffer(self.logits_all, 0, self.logits_into, 0, (count * self.vocab * 4) as u64);
        }
        if let Some(event) = self.logits_ram_event {
            self.gpu.signal_cpu(&mut enc, event);
        }
        enc
    }

    /// Builds the Vulkan reel `Act` sequence matching `encode(count)`, additionally overlapping
    /// the shared expert beside the router picks and VRAM experts (exact same layout as `reels.rs`).
    fn acts(&self, count: usize) -> Option<Vec<crate::reel::Act>> {
        use crate::reel::Act;
        let logits_set = self.logits_ram_event?;
        let rows = (count * self.d * 4) as u64;
        let copy = |from: &Buffer, at: u64, to: &Buffer, to_at: u64, bytes: u64| Act::Copy(from.clone(), at, to.clone(), to_at, bytes);
        let list_ms = |out: &mut Vec<Act>, jobs: &[(Job, bool)]| {
            for (j, slot_y) in jobs {
                let (kernel, bind, [x, y, z]) = chosen(j, count);
                let y = if *slot_y { self.n_active as u32 } else { y };
                let grid = [x, y, z];
                if !grid.contains(&0) {
                    out.push(Act::Run(self.pipes[kernel].clone(), bind.clone(), grid));
                }
            }
        };
        let list_jobs = |out: &mut Vec<Act>, jobs: &[Job]| {
            for j in jobs {
                let (kernel, bind, grid) = chosen(j, count);
                if !grid.contains(&0) {
                    out.push(Act::Run(self.pipes[kernel].clone(), bind.clone(), grid));
                }
            }
        };
        let beside = std::env::var_os("KEYHOLE_RAW_ORDER").is_none_or(|v| v != "0");
        let mut acts = Vec::with_capacity(self.layers * 40);
        acts.push(copy(self.start_host, 0, self.cpu_in, 0, rows));
        if self.hist.0 == 0 {
            acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
        }
        for l in 0..self.layers {
            let ml = &self.ms_layers[l];
            list_ms(&mut acts, &ml.mixer);
            match self.layer[l].hand.as_ref() {
                Some(hand) => {
                    list_ms(&mut acts, &ml.rest[..ml.rest.len() - 1]);
                    list_jobs(&mut acts, std::slice::from_ref(hand));
                }
                None => {
                    list_ms(&mut acts, &ml.rest);
                    acts.push(copy(self.hm, 0, self.x_host, 0, rows));
                    acts.push(copy(self.picked, 0, self.x_host, rows, (count * 12 * self.used) as u64));
                }
            }
            let vram = &self.layer[l].vram;
            if beside && vram.len() >= 3 {
                let (first, rest) = vram.split_at(1);
                let (shared, experts) = rest.split_at(rest.len() - 2);
                list_jobs(&mut acts, first);
                acts.push(Act::Signal(self.events[l][0], true));
                list_jobs(&mut acts, &experts[..1]);
                list_jobs(&mut acts, shared);
                list_jobs(&mut acts, &experts[1..]);
            } else {
                acts.push(Act::Signal(self.events[l][0], false));
                list_jobs(&mut acts, vram);
            }
            acts.push(Act::Wait(self.events[l][1]));
            if !self.bar {
                acts.push(copy(self.cpu_host, 0, self.cpu_in, 0, rows));
            }
            if l + 1 == self.hist.0 {
                acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
            }
        }
        list_jobs(&mut acts, self.output_all);
        if let Some((s1, s2, groups)) = self.argmax {
            acts.push(Act::Run(self.pipes[s1.kernel].clone(), s1.bind.clone(), [groups, count as u32, 1]));
            acts.push(Act::Run(self.pipes[s2.kernel].clone(), s2.bind.clone(), [count as u32, 1, 1]));
        }
        if self.argmax.is_none() || self.argmax_check {
            acts.push(copy(self.logits_all, 0, self.logits_into, 0, (count * self.vocab * 4) as u64));
        }
        acts.push(Act::Signal(logits_set, false));
        Some(acts)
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

    // Coalesced PP kernels (unbounded `storage array<TokMeta>`, reusing `attend_group` for G=8 KV sharing).
    let pp_ple_x = make("ple", (k::as_pp_meta(k::ple_x_ms()), vec![("D", f(spec.dd / 4)), ("EPS", spec.eps)]));
    let pp_idx_prep = make("indexer", (k::as_pp_meta(k::idx_prep_ms()), vec![("EPS", spec.eps), ("RAW_RING", f(spec.raw_ring))]));
    let pp_idx_pool = make("indexer", (k::as_pp_meta(k::idx_pool_ms()), vec![("EPS", spec.eps), ("RAW_RING", f(spec.raw_ring))]));
    let pp_idx_scores = make("indexer", (k::as_pp_meta(k::idx_scores_ms()), vec![("BUDGET", f(spec.blocks)), ("ROW", f(spec.score_row))]));
    let pp_idx_select = make("indexer", (k::as_pp_meta(k::idx_select_ms(spec.score_row)), vec![("BUDGET", f(spec.blocks)), ("ROW", f(spec.score_row))]));
    let pp_prep = make("attention", (k::as_pp_meta(kv_form(k::prep_ms())), vec![("HEADS", f(spec.heads)), ("KV", f(spec.kv)), ("EPS", spec.eps)]));
    let pp_att_group = make(
        "attention",
        (k::attend_group_ms(spec.attend_group_src.clone()), vec![("HEADS", f(spec.heads)), ("KV", f(spec.kv)), ("BUDGET", f(spec.blocks))]),
    );
    let pp_fast_kernels = (spec.dk == 128
        && spec.row % 4 == 0
        && spec.values * k::delta_chunk_room(spec.dk) <= (2 * spec.keys + spec.values) * spec.dk)
        .then(|| {
            let conv_c = vec![("CHANNELS", f(spec.channels)), ("ROW", f(spec.row)), ("COPIES", 1.0)];
            let dc = vec![
                ("KEYS", f(spec.keys)),
                ("VALUES", f(spec.values)),
                ("EPS", spec.eps),
                ("SCALE", (1.0 / (spec.dk as f64).sqrt()) as f32 as f64),
                ("ROW", f(spec.row)),
                ("COPIES", 1.0),
                ("SLOT_OF", 1.0),
            ];
            let cl = make("convolution", (k::conv_long_pp_ms(), conv_c.clone()));
            let cr = make("convolution", (k::conv_ring_pp_ms(), conv_c));
            let dp = make("delta rule", (k::delta_chunk_prep(), dc.clone()));
            let dw = make("delta rule", (k::delta_chunk_walk_pp_ms(), dc.clone()));
            let dn = make("delta rule", (k::delta_chunk_norm(), dc));
            (cl, cr, dp, dw, dn)
        });
    let argmax_groups = spec.vocab.div_ceil(k::ARGMAX_TILE) as u32;
    let ms_argmax_s1 = make("argmax", (k::argmax_s1_ms(), vec![("VOCAB", f(spec.vocab)), ("GROUPS", f(argmax_groups as usize))]));
    let ms_argmax_s2 = make("argmax", (k::argmax_s2_ms(), vec![("GROUPS", f(argmax_groups as usize))]));
    let spec_on = std::env::var_os("KEYHOLE_MS_SPEC").is_some_and(|v| v == "1");
    let def_kernels = spec_on.then(|| {
        let d_ple_x = make("ple", (k::ple_x_def_ms(), vec![("D", f(spec.dd / 4)), ("EPS", spec.eps)]));
        let d_ple_hist = make("ple", (k::ple_hist_def_ms(), vec![("D", f(spec.dd / 4))]));
        let d_conv = make("convolution", (k::conv_def_ms(), vec![("CHANNELS", f(spec.channels)), ("ROW", f(spec.row))]));
        let d_delta = make(
            "delta rule",
            (
                k::delta_def_ms(spec.delta_groups),
                vec![
                    ("KEYS", f(spec.keys)),
                    ("VALUES", f(spec.values)),
                    ("EPS", spec.eps),
                    ("SCALE", (1.0 / (spec.dk as f64).sqrt()) as f32 as f64),
                    ("ROW", f(spec.row)),
                ],
            ),
        );
        (d_ple_x, d_ple_hist, d_conv, d_delta)
    });

    let meta_buf = gpu.buffer((k::MAX_SLOTS * 16) as u64, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let pp_meta_buf = gpu.buffer((spec.made.max(k::MAX_SLOTS) * 16) as u64, BufferUsages::STORAGE | BufferUsages::COPY_DST);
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

    let def_slots = n_slots.min(k::MAX_DEF_SLOTS);
    let ple_snap = def_kernels.map(|_| floats(def_slots * k::MAX_SNAP * 9 * spec.dd));
    let mut conv_snap = vec![];
    let mut kvab = vec![];
    let mut def_layers = Vec::with_capacity(if def_kernels.is_some() { layer.len() } else { 0 });
    let kvab_stride = (spec.keys + spec.values) * spec.dk + 2 * spec.values;

    for (l, lj) in layer.iter().enumerate() {
        let mut mixer = Vec::with_capacity(lj.mixer.len());
        let mut pp_mixer = Vec::with_capacity(lj.mixer.len());
        let mut d_mixer = Vec::with_capacity(if def_kernels.is_some() { lj.mixer.len() } else { 0 });
        for j in &lj.mixer {
            if j.kernel == spec.ple_x {
                let b = bound.get(&j.bind).expect("ple_x bound");
                let bufs = [&b[0], &b[1], &b[2], &b[3], &hist, &b[5], &b[6], &b[7], &meta_buf];
                let pp_bufs = [&b[0], &b[1], &b[2], &b[3], &hist, &b[5], &b[6], &b[7], &pp_meta_buf];
                mixer.push((mk_job(ms_ple_x, &bufs, j.grid, Per::Y), false));
                pp_mixer.push((mk_job(pp_ple_x, &pp_bufs, j.grid, Per::Y), MsDispatch::Token));
                if let (Some((d_ple_x, _, _, _)), Some(ps)) = (def_kernels, &ple_snap) {
                    let d_bufs = [&b[0], &b[1], &b[2], &b[3], ps, &b[5], &b[6], &b[7], &meta_buf];
                    d_mixer.push((mk_job(d_ple_x, &d_bufs, j.grid, Per::Y), false));
                }
            } else if j.kernel == spec.ple_hist {
                let b = bound.get(&j.bind).expect("ple_hist bound");
                let bufs = [&hist, &b[2], &spans_buf];
                let hj = mk_job(ms_ple_hist, &bufs, j.grid, Per::Y);
                mixer.push((hj.clone(), true));
                pp_mixer.push((hj, MsDispatch::Slot));
                if let (Some((_, d_ple_hist, _, _)), Some(ps)) = (def_kernels, &ple_snap) {
                    let d_bufs = [ps, &b[2], &spans_buf];
                    d_mixer.push((mk_job(d_ple_hist, &d_bufs, j.grid, Per::Y), true));
                }
            } else {
                mixer.push((j.clone(), false));
                pp_mixer.push((j.clone(), MsDispatch::Batch));
                if def_kernels.is_some() {
                    d_mixer.push((j.clone(), false));
                }
            }
        }

        let mut rest = Vec::with_capacity(lj.rest.len());
        let mut pp_rest = Vec::with_capacity(lj.rest.len());
        let mut d_rest = Vec::with_capacity(if def_kernels.is_some() { lj.rest.len() } else { 0 });
        let mut attn_raw: Option<Buffer> = None;
        let mut lin_dn: Option<Buffer> = None;
        let mut lin_def_dn = false;
        let mut pp_fast_conv: Option<[Job; 2]> = None;
        let mut pp_fast_delta: Option<[Job; 3]> = None;
        for j in &lj.rest {
            if j.kernel == spec.conv {
                let b = bound.get(&j.bind).expect("conv bound");
                let win = floats(n_slots * 3 * spec.channels);
                let li = conv_states.len();
                conv_states.push(win);
                lin_of_layer[l] = Some(li);
                let bufs = [&b[1], &b[2], &conv_states[li], &b[4], &spans_buf];
                let cj = mk_job(ms_conv, &bufs, [spec.channels.div_ceil(64) as u32, 1, 1], Per::Y);
                rest.push((cj.clone(), true));
                pp_rest.push((cj, MsDispatch::Slot));
                if let Some((cl, cr, _, _, _)) = pp_fast_kernels {
                    let cl_bufs = [&b[0], &b[1], &b[2], &conv_states[li], &b[4], &spans_buf];
                    let cr_bufs = [&b[0], &b[1], &conv_states[li], &spans_buf];
                    pp_fast_conv = Some([
                        mk_job(cl, &cl_bufs, [spec.channels.div_ceil(64) as u32, 1, 1], Per::Y),
                        mk_job(cr, &cr_bufs, [spec.channels.div_ceil(64) as u32, 1, 1], Per::None),
                    ]);
                }
                if let Some((_, _, d_conv, _)) = def_kernels {
                    let cs = floats(def_slots * k::MAX_SNAP * 3 * spec.channels);
                    let d_bufs = [&b[1], &b[2], &cs, &b[4], &spans_buf];
                    d_rest.push((mk_job(d_conv, &d_bufs, [spec.channels.div_ceil(64) as u32, 1, 1], Per::Y), true));
                    conv_snap.push(cs);
                }
            } else if j.kernel == spec.delta[0] || j.kernel == spec.delta[1] {
                if lin_dn.is_some() {
                    continue;
                }
                let b = bound.get(&j.bind).expect("delta bound");
                let dn = floats(n_slots * spec.values * spec.dk * spec.dk);
                let li = dn_states.len();
                dn_states.push(dn.clone());
                lin_dn = Some(dn);
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &dn_states[li], &b[7], &spans_buf];
                let dj = mk_job(ms_delta, &bufs, [spec.values as u32, 1, 1], Per::Y);
                rest.push((dj.clone(), true));
                pp_rest.push((dj, MsDispatch::Slot));
                if let Some((_, _, dp, dw, dnorm)) = pp_fast_kernels {
                    let dp_bufs = [&b[0], &b[1], &b[2], &b[3], &b[4]];
                    let dw_bufs = [&b[0], &b[1], &b[2], &dn_states[li], &b[7], &spans_buf];
                    let dn_bufs = [&b[2], &b[5], &b[7]];
                    pp_fast_delta = Some([
                        mk_job(dp, &dp_bufs, [spec.values as u32, 1, 1], Per::Y),
                        mk_job(dw, &dw_bufs, [(spec.values * spec.dk / k::DELTA_BLOCK) as u32, 1, 1], Per::None),
                        mk_job(dnorm, &dn_bufs, [spec.values as u32, 1, 1], Per::Y),
                    ]);
                }
                if let Some((_, _, _, d_delta)) = def_kernels {
                    if !lin_def_dn {
                        let kb = floats(def_slots * k::MAX_D * kvab_stride);
                        let d_bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &dn_states[li], &b[7], &spans_buf, &kb];
                        d_rest.push((mk_job(d_delta, &d_bufs, [spec.values as u32, 1, 1], Per::Y), true));
                        kvab.push(kb);
                        lin_def_dn = true;
                    }
                }
            } else if j.kernel == spec.idx_prep {
                let b = bound.get(&j.bind).expect("idx_prep bound");
                let raw = floats(n_slots * spec.raw_ring * 128);
                let ai = raws.len();
                raws.push(raw.clone());
                attn_of_layer[l] = Some(ai);
                attn_raw = Some(raw);
                let bufs = [&b[1], &b[2], &b[3], &b[4], &raws[ai], &meta_buf];
                let pp_bufs = [&b[1], &b[2], &b[3], &b[4], &raws[ai], &pp_meta_buf];
                let jj = mk_job(ms_idx_prep, &bufs, [5, 1, 1], Per::Y);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
                pp_rest.push((mk_job(pp_idx_prep, &pp_bufs, [5, 1, 1], Per::Y), MsDispatch::Token));
            } else if j.kernel == spec.idx_pool {
                let b = bound.get(&j.bind).expect("idx_pool bound");
                let raw = attn_raw.as_ref().expect("idx_prep before idx_pool");
                let bufs = [raw, &b[2], &b[3], &b[4], &meta_buf];
                let pp_bufs = [raw, &b[2], &b[3], &b[4], &pp_meta_buf];
                let jj = mk_job(ms_idx_pool, &bufs, [1, 1, 1], Per::X);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
                pp_rest.push((mk_job(pp_idx_pool, &pp_bufs, [1, 1, 1], Per::X), MsDispatch::Token));
            } else if spec.idx_scores.contains(&j.kernel) {
                let b = bound.get(&j.bind).expect("idx_scores bound");
                let bufs = [&b[1], &b[2], &b[3], &meta_buf, &segs_buf];
                let pp_bufs = [&b[1], &b[2], &b[3], &pp_meta_buf, &segs_buf];
                let jj = mk_job(ms_idx_scores, &bufs, [(spec.score_row / k::LONG_WG) as u32, 1, 1], Per::Y);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
                pp_rest.push((mk_job(pp_idx_scores, &pp_bufs, [(spec.score_row / k::LONG_WG) as u32, 1, 1], Per::Y), MsDispatch::Token));
            } else if j.kernel == spec.idx_select {
                let b = bound.get(&j.bind).expect("idx_select bound");
                let bufs = [&b[1], &b[2], &meta_buf, &segs_buf];
                let pp_bufs = [&b[1], &b[2], &pp_meta_buf, &segs_buf];
                let jj = mk_job(ms_idx_select, &bufs, [1, 1, 1], Per::X);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
                pp_rest.push((mk_job(pp_idx_select, &pp_bufs, [1, 1, 1], Per::X), MsDispatch::Token));
            } else if j.kernel == spec.prep {
                let b = bound.get(&j.bind).expect("prep bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7], &meta_buf];
                let pp_bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7], &pp_meta_buf];
                let jj = mk_job(ms_prep, &bufs, [(spec.heads + 2 * spec.kv) as u32, 1, 1], Per::Y);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
                pp_rest.push((mk_job(pp_prep, &pp_bufs, [(spec.heads + 2 * spec.kv) as u32, 1, 1], Per::Y), MsDispatch::Token));
            } else if j.kernel == spec.attend_scores[0] || j.kernel == spec.attend_scores[1] {
                let b = bound.get(&j.bind).expect("attend_scores bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &meta_buf, &segs_buf];
                let jj = mk_job(ms_att_scores, &bufs, j.grid, j.per);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
            } else if j.kernel == spec.attend_class[0] || j.kernel == spec.attend_class[1] {
                let b = bound.get(&j.bind).expect("attend_class bound");
                let bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &meta_buf, &segs_buf];
                let jj = mk_job(ms_att_class, &bufs, j.grid, j.per);
                rest.push((jj.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((jj, false));
                }
            } else if j.kernel == spec.attend_group {
                let b = bound.get(&j.bind).expect("attend_group bound");
                let pp_bufs = [&b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &pp_meta_buf, &segs_buf];
                rest.push((j.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((j.clone(), false));
                }
                pp_rest.push((mk_job(pp_att_group, &pp_bufs, [spec.kv as u32, 1, 1], Per::Y), MsDispatch::Token));
            } else {
                rest.push((j.clone(), false));
                if def_kernels.is_some() {
                    d_rest.push((j.clone(), false));
                }
                if !spec.skip_pp.contains(&j.kernel) {
                    pp_rest.push((j.clone(), MsDispatch::Batch));
                }
            }
        }
        ms_layers.push(MsLayer { mixer, rest, pp_mixer, pp_rest, pp_fast_conv, pp_fast_delta });
        if def_kernels.is_some() {
            def_layers.push(MsLayer { mixer: d_mixer, rest: d_rest, pp_mixer: vec![], pp_rest: vec![], pp_fast_conv: None, pp_fast_delta: None });
        }
    }

    let argmax_partial = floats(k::MAX_SLOTS * argmax_groups as usize * 2);
    let (argmax_ram, argmax_at) = gpu.host_storage((k::MAX_SLOTS * 8) as u64, true);
    let argmax_s1 = mk_job(ms_argmax_s1, &[&spec.logits_all, &argmax_partial], [argmax_groups, 1, 1], Per::None);
    let argmax_s2 = mk_job(ms_argmax_s2, &[&argmax_partial, &argmax_ram], [1, 1, 1], Per::None);

    let ms = MultiSlot {
        n_slots,
        slots: vec![
            SlotState { prefix_len: 0, prefix_blk: 0, base_blk: 0, pos: 0, cap: 0, before: [None; 2], prev_acc: 0 };
            n_slots
        ],
        meta_buf,
        pp_meta_buf,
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
        reel: None,
        reel_argmax: None,
        reel_seen: vec![],
        def_layers,
        ple_snap,
        conv_snap,
        kvab,
        def_reel: None,
        def_reel_seen: vec![],
        argmax_s1,
        argmax_s2,
        argmax_groups,
        argmax_ram,
        argmax_at: argmax_at as *const u32,
    };
    if ms.ple_snap.is_some() {
        let def_bytes = ms.ple_snap.as_ref().map_or(0, Buffer::size)
            + ms.conv_snap.iter().map(Buffer::size).sum::<u64>()
            + ms.kvab.iter().map(Buffer::size).sum::<u64>();
        println!(
            "  deferred-commit DeltaNet enabled (KEYHOLE_MS_SPEC=1): {:.1} MB VRAM total for up to {def_slots} slots x d<={} (0 state matrix dup)",
            def_bytes as f64 / 1e6,
            k::MAX_D,
        );
    }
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
        // 1. Copy n-gram history (self.state[0]) -> ms.hist[slot] (and ple_snap[slot][0] if KEYHOLE_MS_SPEC=1)
        let hist_one = self.state[0].size(); // 1 copy of 9 * 4 * d * 4
        assert_eq!(hist_one * ms.n_slots as u64, ms.hist.size());
        enc.copy_buffer_to_buffer(&self.state[0], 0, &ms.hist, slot as u64 * hist_one, hist_one);
        if let Some(ps) = &ms.ple_snap {
            if slot < k::MAX_DEF_SLOTS {
                enc.copy_buffer_to_buffer(&self.state[0], 0, ps, (slot * k::MAX_SNAP) as u64 * hist_one, hist_one);
            }
        }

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
            if let Some(cs) = ms.conv_snap.get(li) {
                if slot < k::MAX_DEF_SLOTS {
                    enc.copy_buffer_to_buffer(win_buf, off_win, cs, (slot * k::MAX_SNAP) as u64 * win_one, win_one);
                }
            }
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
        ms.slots[slot] = SlotState { prefix_len, prefix_blk, base_blk, pos: prefix_len, cap, before, prev_acc: 0 };
        Ok(())
    }

    /// Live GPU-to-GPU fork of an active slot `parent_slot` into `child_slot` (ephemeral side-question
    /// while parent keeps running): copies `carried` (`dn_states`, `conv_states`, `raws`, `hist`)
    /// entirely inside VRAM (`< 0.5 ms` at 540 GB/s) plus the `r = parent.pos & 3` residual KV
    /// tokens into `[child_base_pos .. child_base_pos + r)`, without modifying `parent_slot`.
    pub fn multislot_fork_slot_live(&mut self, parent_slot: usize, child_slot: usize, child_base_pos: usize, child_cap: usize) -> io::Result<()> {
        assert_eq!(child_base_pos % 4, 0, "child_base_pos ({child_base_pos}) must be a multiple of 4");
        assert_ne!(parent_slot, child_slot, "cannot live-fork a slot onto itself");
        assert!(child_base_pos + child_cap <= self.ctx, "child [{child_base_pos}..{}) exceeds ctx {}", child_base_pos + child_cap, self.ctx);
        let pst = {
            let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
            assert!(parent_slot < ms.n_slots && child_slot < ms.n_slots);
            ms.slots[parent_slot]
        };
        if pst.prev_acc > 0 {
            return Err(io::Error::other("parent slot has uncommitted deferred DeltaNet state"));
        }
        let fork_pos = pst.pos;
        let fork_blk = fork_pos / 4;
        let r = fork_pos & 3;
        self.make_room(child_base_pos + child_cap)?;

        let ms = self.multislot.as_ref().unwrap();
        let n = ms.n_slots as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let copy_slice = |enc: &mut wgpu::CommandEncoder, buf: &Buffer, one: u64, src_i: usize, dst_i: usize| {
            let tmp = self.gpu.storage(one);
            enc.copy_buffer_to_buffer(buf, src_i as u64 * one, &tmp, 0, one);
            enc.copy_buffer_to_buffer(&tmp, 0, buf, dst_i as u64 * one, one);
        };
        copy_slice(&mut enc, &ms.hist, ms.hist.size() / n, parent_slot, child_slot);
        if let Some(ps) = &ms.ple_snap {
            let hist_one = ms.hist.size() / n;
            let src_hist = if parent_slot < k::MAX_DEF_SLOTS {
                (parent_slot * k::MAX_SNAP + pst.prev_acc) as u64 * hist_one
            } else {
                parent_slot as u64 * hist_one
            };
            let src_buf = if parent_slot < k::MAX_DEF_SLOTS { ps } else { &ms.hist };
            // Sync parent's latest deferred `ple_snap` into BOTH child's `ms.hist` (for `multislot_prefill`)
            // and child's `ple_snap[0]` (for `multislot_verify`).
            enc.copy_buffer_to_buffer(src_buf, src_hist, &ms.hist, child_slot as u64 * hist_one, hist_one);
            if child_slot < k::MAX_DEF_SLOTS {
                let tmp = self.gpu.storage(hist_one);
                enc.copy_buffer_to_buffer(src_buf, src_hist, &tmp, 0, hist_one);
                enc.copy_buffer_to_buffer(&tmp, 0, ps, (child_slot * k::MAX_SNAP) as u64 * hist_one, hist_one);
            }
        }
        for (li, buf) in ms.conv_states.iter().enumerate() {
            let win_one = buf.size() / n;
            copy_slice(&mut enc, buf, win_one, parent_slot, child_slot);
            if let Some(cs) = ms.conv_snap.get(li) {
                let src_win = if parent_slot < k::MAX_DEF_SLOTS {
                    (parent_slot * k::MAX_SNAP + pst.prev_acc) as u64 * win_one
                } else {
                    parent_slot as u64 * win_one
                };
                let src_buf = if parent_slot < k::MAX_DEF_SLOTS { cs } else { buf };
                enc.copy_buffer_to_buffer(src_buf, src_win, buf, child_slot as u64 * win_one, win_one);
                if child_slot < k::MAX_DEF_SLOTS {
                    let tmp = self.gpu.storage(win_one);
                    enc.copy_buffer_to_buffer(src_buf, src_win, &tmp, 0, win_one);
                    enc.copy_buffer_to_buffer(&tmp, 0, cs, (child_slot * k::MAX_SNAP) as u64 * win_one, win_one);
                }
            }
        }
        for buf in &ms.dn_states {
            copy_slice(&mut enc, buf, buf.size() / n, parent_slot, child_slot);
        }
        for buf in &ms.raws {
            copy_slice(&mut enc, buf, buf.size() / n, parent_slot, child_slot);
        }
        if r > 0 {
            let src = pst.phys_pos(fork_blk * 4) as u64 * self.key_bytes as u64;
            let dst = child_base_pos as u64 * self.key_bytes as u64;
            let bytes = r as u64 * self.key_bytes as u64;
            let tmp = self.gpu.storage(bytes);
            for buf in &self.filed {
                enc.copy_buffer_to_buffer(buf, src, &tmp, 0, bytes);
                enc.copy_buffer_to_buffer(&tmp, 0, buf, dst, bytes);
            }
        }
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();

        let ms = self.multislot.as_mut().unwrap();
        ms.slots[child_slot] = SlotState {
            prefix_len: fork_pos,
            prefix_blk: fork_blk,
            base_blk: child_base_pos / 4,
            pos: fork_pos,
            cap: child_cap,
            before: pst.before,
            prev_acc: 0,
        };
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
        if let Some(ps) = &ms.ple_snap {
            if slot < k::MAX_DEF_SLOTS {
                enc.clear_buffer(ps, (slot * k::MAX_SNAP) as u64 * hist_one, Some(k::MAX_SNAP as u64 * hist_one));
            }
        }
        for (li, buf) in ms.conv_states.iter().enumerate() {
            let one = buf.size() / ms.n_slots as u64;
            enc.clear_buffer(buf, slot as u64 * one, Some(one));
            if let Some(cs) = ms.conv_snap.get(li) {
                if slot < k::MAX_DEF_SLOTS {
                    enc.clear_buffer(cs, (slot * k::MAX_SNAP) as u64 * one, Some(k::MAX_SNAP as u64 * one));
                }
            }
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
        ms.slots[slot] = SlotState { prefix_len: 0, prefix_blk: 0, base_blk: base_pos / 4, pos: 0, cap, before: [None; 2], prev_acc: 0 };
        Ok(())
    }

    /// Runs one lockstep TG pass of `slots.len()` active slots (1 token per slot, `B = N`).
    /// Returns `[N * vocab]` logits (row `i` corresponds to `slots[i]`).
    /// Each slot advances its logical `pos` by 1 and updates its `before` tokens.
    pub fn multislot_step(&mut self, slots: &[usize], tokens: &[u32]) -> io::Result<Vec<f32>> {
        let (logits, _) = self.multislot_step_inner(slots, tokens, false)?;
        Ok(logits)
    }

    /// Greedy lockstep TG pass: runs 2-pass exact GPU argmax matching `sampling::most_likely`
    /// (`f32::total_cmp`, last index wins on ties) and reads only `8 * N` bytes instead of
    /// `4 * vocab * N` bytes (128 B instead of 15.9 MB at `N = 16`).
    pub fn multislot_step_argmax(&mut self, slots: &[usize], tokens: &[u32]) -> io::Result<Vec<u32>> {
        let (_, ids) = self.multislot_step_inner(slots, tokens, true)?;
        Ok(ids)
    }

    fn multislot_step_inner(&mut self, slots: &[usize], tokens: &[u32], argmax_only: bool) -> io::Result<(Vec<f32>, Vec<u32>)> {
        let argmax_check = argmax_only && std::env::var_os("KEYHOLE_MS_ARGMAX_CHECK").is_some_and(|v| v == "1");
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
        let key = (count, argmax_only);
        let (pre_enc, play_reel) = {
            let ms = self.multislot.as_mut().unwrap();
            self.gpu.queue.write_buffer(&ms.meta_buf, 0, &k::tok_meta_bytes(&meta_arr));
            self.gpu.queue.write_buffer(&ms.segs_buf, 0, &k::tok_meta_bytes(&segs_arr));
            self.gpu.queue.write_buffer(&ms.spans_buf, 0, &k::tok_meta_bytes(&spans_arr));
            let reel_slot = if argmax_only { &mut ms.reel_argmax } else { &mut ms.reel };
            let ready_cmd = reel_slot.as_mut().filter(|(c, _, _)| *c == count).and_then(|(_, r, cmd)| Some(cmd.take().unwrap_or_else(|| super::reels::commands(&self.gpu, r))));
            let pre_enc = if ready_cmd.is_some() { None } else { ms.ahead.take().and_then(|(c, e)| (c == count && !argmax_only).then_some(e)) };
            (pre_enc, ready_cmd)
        };

        let used_reel = play_reel.is_some();
        let make_reel = self.gpu.reels && !used_reel && !argmax_check && {
            let ms = self.multislot.as_ref().unwrap();
            ms.reel_seen.contains(&key)
        };
        if let Some(cmd) = play_reel {
            self.gpu.submit_reel(cmd);
        } else {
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
                    argmax: argmax_only.then_some((&ms.argmax_s1, &ms.argmax_s2, ms.argmax_groups)),
                    argmax_check,
                    bar: self.cpu_bar.is_some(),
                    hist: self.hist,
                    layers,
                    d,
                    used,
                    vocab,
                    n_active: count,
                };
                pre_enc.unwrap_or_else(|| ms_enc.encode(count))
            };
            self.gpu.submit([enc.finish()]);
            let ms = self.multislot.as_mut().unwrap();
            if !ms.reel_seen.contains(&key) {
                ms.reel_seen.push(key);
            }
        }
        let t_enc = t_all.elapsed().as_secs_f64() - t_rows;

        // Overlap pre-recording the NEXT lockstep pass (reel if available, else wgpu encoder) with CPU expert execution!
        let saved_still = self.still;
        self.still = true;
        let mut since = Instant::now();
        let (res, next_enc, next_reel_cmd, built_reel) = {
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
                argmax: argmax_only.then_some((&ms.argmax_s1, &ms.argmax_s2, ms.argmax_groups)),
                argmax_check,
                bar: self.cpu_bar.is_some(),
                hist: self.hist,
                layers,
                d,
                used,
                vocab,
                n_active: count,
            };
            let reel_slot = if argmax_only { &ms.reel_argmax } else { &ms.reel };
            let cur_reel = reel_slot.as_ref().filter(|(c, _, _)| *c == count).map(|(_, r, _)| r);
            let mut cpu = cpu_view!(self);
            std::thread::scope(|scope| {
                let maker = scope.spawn(move || {
                    if let Some(r) = cur_reel {
                        (None, Some(super::reels::commands(ms_enc.gpu, r)), None)
                    } else if make_reel {
                        let built = ms_enc.acts(count).and_then(|acts| ms_enc.gpu.reel(acts));
                        let cmd = built.as_ref().map(|r| super::reels::commands(ms_enc.gpu, r));
                        (None, cmd, built)
                    } else if !argmax_only {
                        (Some(ms_enc.encode(count)), None, None)
                    } else {
                        (None, None, None)
                    }
                });
                let res = (0..layers).try_for_each(|l| cpu.layer(l, count, &mut since));
                let (ne, nr, br) = maker.join().expect("multislot maker thread");
                (res, ne, nr, br)
            })
        };
        self.still = saved_still;
        let ms = self.multislot.as_mut().unwrap();
        let reel_slot = if argmax_only { &mut ms.reel_argmax } else { &mut ms.reel };
        if let Some(br) = built_reel {
            *reel_slot = Some((count, br, next_reel_cmd));
        } else if let Some(nr) = next_reel_cmd {
            if let Some((c, _, slot)) = reel_slot.as_mut() {
                if *c == count {
                    *slot = Some(nr);
                }
            }
        }
        if let Some(ne) = next_enc {
            ms.ahead = Some((count, ne));
        }
        res?;
        let t_cpu = t_all.elapsed().as_secs_f64() - t_rows - t_enc;

        // Read back either `8 * count` bytes (argmax) or `[count * vocab]` logits.
        let mut out = if !argmax_only || argmax_check { vec![0.0f32; count * vocab] } else { vec![] };
        let mut ids = if argmax_only { vec![0u32; count] } else { vec![] };
        match &self.logits_ram {
            Some((_, at, event)) => {
                self.gpu.wait_for_gpu(*event);
                if !argmax_only || argmax_check {
                    unsafe {
                        std::ptr::copy_nonoverlapping(*at, out.as_mut_ptr() as *mut u8, count * vocab * 4);
                    }
                }
            }
            None => {
                if !argmax_only || argmax_check {
                    self.gpu.read(&[&self.logits_staging], |_, raw| {
                        for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                            *dst = f32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    });
                } else {
                    self.gpu.wait();
                }
            }
        }
        if argmax_only {
            let ms = self.multislot.as_ref().unwrap();
            for i in 0..count {
                ids[i] = unsafe { std::ptr::read_volatile(ms.argmax_at.add(i * 2 + 1)) };
            }
            if argmax_check {
                for i in 0..count {
                    let cpu_id = most_likely(&out[i * vocab..(i + 1) * vocab]);
                    assert_eq!(ids[i], cpu_id, "GPU argmax mismatch at slot {i}: gpu={} cpu={cpu_id}", ids[i]);
                }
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
        Ok((out, ids))
    }

    /// Coalesced multi-agent prefill (Agent-Aligned Sub-Chunking): reads `prompts[a]` into slot `slots[a]`
    /// for all `K = slots.len()` agents in one super-batch per layer.
    ///
    /// Dense projections, shared experts, router, VRAM experts, and RAM/SSD experts (`layer_experts`)
    /// run ONCE across all `S = sum(prompts[a].len())` tokens (1x weights read, 1x RAM/SSD expert sweep),
    /// while DeltaNet / conv / PLE / sparse KV execute per-slot with zero cross-agent interference.
    /// Automatically chunks if `S > self.made`.
    pub fn multislot_prefill(&mut self, slots: &[usize], prompts: &[&[u32]]) -> io::Result<()> {
        assert_eq!(slots.len(), prompts.len());
        let total: usize = prompts.iter().map(|p| p.len()).sum();
        if total == 0 {
            return Ok(());
        }
        let max_batch = self.made.max(1);
        // Track remaining slice per agent and pack contiguous chunks up to `max_batch`.
        let mut cursor = vec![0usize; slots.len()];
        loop {
            let mut chunk_slots = vec![];
            let mut chunk_prompts: Vec<&[u32]> = vec![];
            let mut used_toks = 0usize;
            for i in 0..slots.len() {
                let rem = prompts[i].len() - cursor[i];
                if rem == 0 {
                    continue;
                }
                let room = max_batch - used_toks;
                if room == 0 {
                    break;
                }
                let take = rem.min(room);
                chunk_slots.push(slots[i]);
                chunk_prompts.push(&prompts[i][cursor[i]..cursor[i] + take]);
                cursor[i] += take;
                used_toks += take;
            }
            if chunk_slots.is_empty() {
                break;
            }
            self.multislot_prefill_chunk(&chunk_slots, &chunk_prompts)?;
        }
        Ok(())
    }

    fn multislot_prefill_chunk(&mut self, slots: &[usize], prompts: &[&[u32]]) -> io::Result<()> {
        let k_slots = slots.len();
        assert!(k_slots >= 1 && k_slots <= k::MAX_SLOTS);
        let count: usize = prompts.iter().map(|p| p.len()).sum();
        assert!(count >= 1 && count <= self.made, "coalesced PP chunk {count} exceeds made {}", self.made);

        // Build per-token metadata, per-slot segments, spans, embeddings, and n-grams.
        let mut meta_words = vec![0u8; count * 16];
        let mut segs_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut spans_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut all_tokens = Vec::with_capacity(count);
        let mut all_grams = Vec::with_capacity(2 * count);
        let mut max_phys = 0usize;
        let mut new_befores = Vec::with_capacity(k_slots);
        {
            let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
            let mut off = 0usize;
            for (ci, (&s, &toks)) in slots.iter().zip(prompts.iter()).enumerate() {
                let st = ms.slots[s];
                assert!(st.pos >= st.prefix_len && (st.pos - st.prefix_len) + toks.len() <= st.cap, "slot {s} PP overflow");
                segs_arr[s] = [st.prefix_blk as u32, st.base_blk as u32, 0, 0];
                spans_arr[ci] = [off as u32, toks.len() as u32, s as u32, 0];
                let (grams, nb) = self.grams_after(toks, st.before);
                all_grams.extend(grams);
                new_befores.push(nb);
                for (lt, &tok) in toks.iter().enumerate() {
                    let lp = st.pos + lt;
                    let pp = st.phys_pos(lp);
                    max_phys = max_phys.max(pp + 1);
                    let row = &mut meta_words[(off + lt) * 16..(off + lt + 1) * 16];
                    row[0..4].copy_from_slice(&(s as u32).to_le_bytes());
                    row[4..8].copy_from_slice(&(lp as u32).to_le_bytes());
                    row[8..12].copy_from_slice(&(pp as u32).to_le_bytes());
                    row[12..16].copy_from_slice(&(lt as u32).to_le_bytes());
                    all_tokens.push(tok);
                }
                off += toks.len();
            }
        }

        self.make_room(max_phys)?;
        self.moves_made()?;
        self.copied();
        self.exact_mask();

        // Sync `ple_snap`/`conv_snap` -> `ms.hist`/`ms.conv_states` before prefilling a slot that
        // previously ran `multislot_verify` (otherwise Turn 2+ cache hits would read stale state).
        {
            let ms = self.multislot.as_ref().unwrap();
            if ms.ple_snap.is_some() {
                let n = ms.n_slots as u64;
                let hist_one = ms.hist.size() / n;
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                let mut any = false;
                for &s in slots {
                    let st = ms.slots[s];
                    if st.pos > 0 && s < k::MAX_DEF_SLOTS {
                        any = true;
                        if let Some(ps) = &ms.ple_snap {
                            enc.copy_buffer_to_buffer(ps, (s * k::MAX_SNAP + st.prev_acc) as u64 * hist_one, &ms.hist, s as u64 * hist_one, hist_one);
                        }
                        for (li, buf) in ms.conv_states.iter().enumerate() {
                            if let Some(cs) = ms.conv_snap.get(li) {
                                let win_one = buf.size() / n;
                                enc.copy_buffer_to_buffer(cs, (s * k::MAX_SNAP + st.prev_acc) as u64 * win_one, buf, s as u64 * win_one, win_one);
                            }
                        }
                    }
                }
                if any {
                    self.gpu.submit([enc.finish()]);
                    self.gpu.wait();
                }
            }
        }

        let (d, layers, used) = (self.d, self.layers, self.used);
        self.routed.clear();
        self.routed.resize(count * layers * used, NONE);

        // Fetch all S embeddings & n-grams in one parallel batch.
        let (embeddings, ngram) = self.rows_multislot_pp(&all_tokens, &all_grams)?;

        // Upload multi-slot metadata once for the entire chunk.
        self.gpu.queue.write_buffer(&self.params, 0, &k::run(0, count, 0, 0));
        {
            let ms = self.multislot.as_ref().unwrap();
            self.gpu.queue.write_buffer(&ms.pp_meta_buf, 0, &meta_words);
            self.gpu.queue.write_buffer(&ms.segs_buf, 0, &k::tok_meta_bytes(&segs_arr));
            self.gpu.queue.write_buffer(&ms.spans_buf, 0, &k::tok_meta_bytes(&spans_arr));
        }

        let mut part = super::batch::Part::for_multislot(count, used, embeddings, ngram);
        let pp_chunked = k_slots == 1
            && count >= 128
            && std::env::var_os("KEYHOLE_MS_PP_CHUNKED").is_none_or(|v| v != "0");
        let pp_fast = std::env::var_os("KEYHOLE_MS_PP_FAST").is_none_or(|v| v != "0");
        let pp_prof = std::env::var_os("KEYHOLE_MS_PP_PROF").is_some_and(|v| v == "1");
        let saved_fast = self.fast;
        if pp_fast {
            self.fast = self.reads_fast(count);
        }
        let by = self.chosen_by(count);
        let mut p_t = [0.0f64; 4]; // [gpu_submit, picks, experts, settle]
        // Optional staging ring + balanced per-layer quota Q_l (KEYHOLE_PP_STAGE=1) for SSD-bound
        // multi-agent prefill: keeps the top-Q_l tail-window experts of each layer resident in RAM
        // while cold experts stream through a small ephemeral ring.
        let ssd_bound = self.layers * self.experts > self.in_vram + self.store.slots;
        let pp_stage_on = ssd_bound && count >= 256 && std::env::var_os("KEYHOLE_PP_STAGE").is_some_and(|v| v == "1");
        let ring_len = (self.grouped.slots.max(48) * 2).min(self.store.slots / 8);
        let quota_per_layer = self.store.slots.saturating_sub(ring_len) / self.layers.max(1);
        let staging = pp_stage_on && self.store.pp_stage_open(ring_len, quota_per_layer);
        // Build (offset, len) spans per agent for balanced Worth_tail(400) scoring.
        let mut agent_spans = Vec::with_capacity(k_slots);
        {
            let mut off = 0usize;
            for p in prompts {
                agent_spans.push((off, p.len()));
                off += p.len();
            }
        }
        let tail_per_agent = (1024 / k_slots.max(1)).max(1);

        let loop_res = (|| -> io::Result<()> {
            for l in 0..layers {
                if l == 0 {
                    self.gpu.queue.write_buffer(&self.cpu_in, 0, part.embedding_bytes());
                }
                if l == self.hist.0 && !part.ngram_bytes().is_empty() {
                    self.gpu.queue.write_buffer(&self.ple_in, 0, part.ngram_bytes());
                }
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                let dispatch_pp = |pass: &mut wgpu::ComputePass, pipes: &[ComputePipeline], jobs: &[(Job, MsDispatch)]| {
                    for (j, mode) in jobs {
                        let n = match mode {
                            MsDispatch::Batch => by,
                            MsDispatch::Token => count,
                            MsDispatch::Slot => k_slots,
                        };
                        let (kernel, bind, [x, y, z]) = chosen(j, n);
                        if x == 0 || y == 0 || z == 0 {
                            continue;
                        }
                        pass.set_pipeline(&pipes[kernel]);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(x, y, z);
                    }
                };
                {
                    let ms = self.multislot.as_ref().unwrap();
                    let ml = &ms.layers[l];
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    dispatch_pp(&mut pass, &self.pipes, &ml.pp_mixer);
                    if pp_chunked && ml.pp_fast_conv.is_some() && ml.pp_fast_delta.is_some() {
                        let [cl, cr] = ml.pp_fast_conv.as_ref().unwrap();
                        let [dp, dw, dnorm] = ml.pp_fast_delta.as_ref().unwrap();
                        let mut slot_stage = 0usize;
                        for (j, mode) in &ml.pp_rest {
                            if *mode == MsDispatch::Slot {
                                slot_stage += 1;
                                if slot_stage == 1 {
                                    // Replace `ms_conv` with parallel `conv_long` + `conv_ring`.
                                    pass.set_pipeline(&self.pipes[cl.kernel]);
                                    pass.set_bind_group(0, &cl.bind, &[]);
                                    pass.dispatch_workgroups(cl.grid[0], count.div_ceil(4) as u32, 1);
                                    pass.set_pipeline(&self.pipes[cr.kernel]);
                                    pass.set_bind_group(0, &cr.bind, &[]);
                                    pass.dispatch_workgroups(cr.grid[0], 1, 1);
                                } else if slot_stage == 2 {
                                    // Replace sequential `ms_delta` with chunked parallel `prep` + `walk` + `norm`.
                                    pass.set_pipeline(&self.pipes[dp.kernel]);
                                    pass.set_bind_group(0, &dp.bind, &[]);
                                    pass.dispatch_workgroups(dp.grid[0], count.div_ceil(k::DELTA_CHUNK) as u32, 1);
                                    pass.set_pipeline(&self.pipes[dw.kernel]);
                                    pass.set_bind_group(0, &dw.bind, &[]);
                                    pass.dispatch_workgroups(dw.grid[0], 1, 1);
                                    pass.set_pipeline(&self.pipes[dnorm.kernel]);
                                    pass.set_bind_group(0, &dnorm.bind, &[]);
                                    pass.dispatch_workgroups(dnorm.grid[0], count as u32, 1);
                                }
                                continue;
                            }
                            let n = match mode {
                                MsDispatch::Batch => by,
                                MsDispatch::Token => count,
                                MsDispatch::Slot => k_slots,
                            };
                            let (kernel, bind, [x, y, z]) = chosen(j, n);
                            if x == 0 || y == 0 || z == 0 {
                                continue;
                            }
                            pass.set_pipeline(&self.pipes[kernel]);
                            pass.set_bind_group(0, bind, &[]);
                            pass.dispatch_workgroups(x, y, z);
                        }
                    } else {
                        dispatch_pp(&mut pass, &self.pipes, &ml.pp_rest);
                    }
                }
                enc.copy_buffer_to_buffer(&self.picked, 0, &self.rows.picked_staging, 0, (count * 3 * used * 4) as u64);
                match self.long_x.as_ref().filter(|_| count >= self.long) {
                    Some(lx) => {
                        enc.copy_buffer_to_buffer(&self.hm, 0, &lx.host[0].0, 0, (count * d * 4) as u64);
                        self.gpu.copies_seen(&mut enc);
                    }
                    None => enc.copy_buffer_to_buffer(&self.hm, 0, &self.rows.x_staging, 0, (count * d * 4) as u64),
                }
                let t_p0 = Instant::now();
                self.gpu.submit([enc.finish()]);
                let t_p1 = Instant::now();
                let (ahead, uses) = self.layer_picks(&mut part, l)?;
                let t_p2 = Instant::now();
                if staging {
                    let mut scores = vec![0.0f32; self.experts];
                    for &(off, len) in &agent_spans {
                        let take = len.min(tail_per_agent);
                        let start = off + (len - take);
                        for t in start..off + len {
                            let age = (off + len - 1 - t) as f32;
                            let w = (-age / 400.0).exp2();
                            for &e in &part.picks[t * 3 * used..][..used] {
                                scores[e as usize] += w;
                            }
                        }
                    }
                    let mut ranked: Vec<usize> = (0..self.experts)
                        .filter(|&e| self.slot[l * self.experts + e] == NONE && uses[e] > 0)
                        .collect();
                    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| uses[b].cmp(&uses[a])).then_with(|| a.cmp(&b)));
                    let keep_ids: Vec<u32> = ranked.into_iter().take(quota_per_layer).map(|e| (l * self.experts + e) as u32).collect();
                    self.store.pp_stage_layer(l, &keep_ids);
                }
                let settling = self.layer_experts(&mut part, l, ahead, &uses, super::batch::Settle::Alone, None)?;
                let t_p3 = Instant::now();
                self.layer_settle(&mut part, settling)?;
                let t_p4 = Instant::now();
                if pp_prof {
                    p_t[0] += (t_p1 - t_p0).as_secs_f64();
                    p_t[1] += (t_p2 - t_p1).as_secs_f64();
                    p_t[2] += (t_p3 - t_p2).as_secs_f64();
                    p_t[3] += (t_p4 - t_p3).as_secs_f64();
                }
            }
            self.gpu.wait();
            Ok(())
        })();
        self.fast = saved_fast;
        if pp_prof {
            eprintln!(
                "  ms_pp_prof ({k_slots} slot(s), {count} tok, fast={}): submit {:.1} ms, picks {:.1} ms, experts {:.1} ms, settle {:.1} ms",
                pp_fast && self.reads_fast(count),
                p_t[0] * 1e3,
                p_t[1] * 1e3,
                p_t[2] * 1e3,
                p_t[3] * 1e3,
            );
        }
        if staging {
            self.store.pp_stage_close();
        }
        loop_res?;

        // Advance each slot's logical position and n-gram history tokens.
        // Also mirror `ms.hist`/`ms.conv_states` -> `ple_snap[slot, 0]`/`conv_snap[slot, 0]` so
        // `multislot_verify` starts from the exact post-prefill recurrent state.
        {
            let ms = self.multislot.as_ref().unwrap();
            if ms.ple_snap.is_some() {
                let n = ms.n_slots as u64;
                let hist_one = ms.hist.size() / n;
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                let mut any = false;
                for &s in slots {
                    if s < k::MAX_DEF_SLOTS {
                        any = true;
                        if let Some(ps) = &ms.ple_snap {
                            enc.copy_buffer_to_buffer(&ms.hist, s as u64 * hist_one, ps, (s * k::MAX_SNAP) as u64 * hist_one, hist_one);
                        }
                        for (li, buf) in ms.conv_states.iter().enumerate() {
                            if let Some(cs) = ms.conv_snap.get(li) {
                                let win_one = buf.size() / n;
                                enc.copy_buffer_to_buffer(buf, s as u64 * win_one, cs, (s * k::MAX_SNAP) as u64 * win_one, win_one);
                            }
                        }
                    }
                }
                if any {
                    self.gpu.submit([enc.finish()]);
                    self.gpu.wait();
                }
            }
        }
        let ms = self.multislot.as_mut().unwrap();
        for ((&s, &toks), nb) in slots.iter().zip(prompts.iter()).zip(new_befores) {
            let st = &mut ms.slots[s];
            st.pos += toks.len();
            st.before = nb;
            st.prev_acc = 0;
        }
        Ok(())
    }

    /// Commits `accepted` tokens (length `1..=count_t`, where `accepted[0]` is the guaranteed
    /// accepted token of `lt = 0`) for slot `slot` after a `multislot_verify` pass.
    /// Zero GPU rollback: `dn_state` already holds `S(0)`, and setting `prev_acc = accepted.len() - 1`
    /// causes the next `multislot_verify` pass to replay those accepted draft tuples in registers.
    pub fn multislot_commit(&mut self, slot: usize, accepted: &[u32]) {
        assert!((1..=k::MAX_SNAP).contains(&accepted.len()), "accepted len {} out of 1..={}", accepted.len(), k::MAX_SNAP);
        let ms = self.multislot.as_mut().unwrap();
        let st = &mut ms.slots[slot];
        for &tok in accepted {
            st.before = [Some(tok), st.before[0]];
        }
        st.pos += accepted.len();
        st.prev_acc = accepted.len() - 1;
    }

    /// Deferred-commit speculative verification pass for `slots.len()` active slots where slot `i`
    /// supplies `slices[i]` (`1..=1+MAX_D` tokens: `[guaranteed_tok, draft_1, ...]`).
    /// Returns `(logits, argmax_ids)` for all `B = sum(slices[i].len())` positions.
    /// Call `multislot_commit(slot, accepted)` for each slot afterwards.
    pub fn multislot_verify(&mut self, slots: &[usize], slices: &[&[u32]], argmax_only: bool) -> io::Result<(Vec<f32>, Vec<u32>)> {
        let n_active = slots.len();
        assert_eq!(n_active, slices.len());
        let count: usize = slices.iter().map(|s| s.len()).sum();
        assert!(n_active >= 1 && n_active <= k::MAX_DEF_SLOTS);
        assert!(count >= 1 && count <= self.short.min(k::MAX_SLOTS));

        let mut meta_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut segs_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut spans_arr = [[0u32; 4]; k::MAX_SLOTS];
        let mut all_tokens = Vec::with_capacity(count);
        let mut all_grams = Vec::with_capacity(2 * count);
        let mut max_phys = 0usize;
        {
            let ms = self.multislot.as_ref().ok_or_else(|| io::Error::other("KEYHOLE_AGENTS not set"))?;
            assert!(!ms.def_layers.is_empty(), "set KEYHOLE_MS_SPEC=1 for multislot_verify");
            let mut off = 0usize;
            for (ci, (&s, &toks)) in slots.iter().zip(slices.iter()).enumerate() {
                assert!(s < k::MAX_DEF_SLOTS && (1..=k::MAX_SNAP).contains(&toks.len()));
                let st = ms.slots[s];
                assert!(st.pos >= st.prefix_len && (st.pos - st.prefix_len) + toks.len() <= st.cap, "slot {s} overflow");
                assert!(st.prev_acc <= k::MAX_D);
                segs_arr[s] = [st.prefix_blk as u32, st.base_blk as u32, 0, 0];
                spans_arr[ci] = [off as u32, toks.len() as u32, s as u32, st.prev_acc as u32];
                let (grams, _) = self.grams_after(toks, st.before);
                all_grams.extend(grams);
                for (lt, &tok) in toks.iter().enumerate() {
                    let lp = st.pos + lt;
                    let pp = st.phys_pos(lp);
                    max_phys = max_phys.max(pp + 1);
                    meta_arr[off + lt] = [s as u32, lp as u32, pp as u32, (lt as u32) | ((st.prev_acc as u32) << 8)];
                    all_tokens.push(tok);
                }
                off += toks.len();
            }
        }

        self.make_room(max_phys)?;
        self.moves_made()?;
        self.arrive();
        self.exact_mask();

        let (d, layers, used, vocab) = (self.d, self.layers, self.used, self.vocab);
        self.routed.clear();
        self.routed.resize(count * layers * used, NONE);

        let t_all = Instant::now();
        let embeddings = self.rows_multislot_grams_ask(&all_tokens, &all_grams)?;
        let early = if self.hist.0 == 0 { Some(self.rows_take()?) } else { None };
        let t_rows = t_all.elapsed().as_secs_f64();

        for &e in self.events.iter().flatten() {
            self.gpu.reset(e);
        }
        if let Some((_, _, event)) = &self.logits_ram {
            self.gpu.reset(*event);
        }

        unsafe {
            std::ptr::copy_nonoverlapping(bytes(&embeddings).as_ptr(), self.start_out, count * d * 4);
            if let Some(ng) = &early {
                std::ptr::copy_nonoverlapping(bytes(ng).as_ptr(), self.start_out.add(count * d * 4), count * d * 4);
            }
        }
        crate::gpu::wrote_host();

        self.gpu.queue.write_buffer(&self.params, 0, &k::run(0, count, 0, 0));
        let key = (n_active, count, argmax_only);
        let play_reel = {
            let ms = self.multislot.as_mut().unwrap();
            self.gpu.queue.write_buffer(&ms.meta_buf, 0, &k::tok_meta_bytes(&meta_arr));
            self.gpu.queue.write_buffer(&ms.segs_buf, 0, &k::tok_meta_bytes(&segs_arr));
            self.gpu.queue.write_buffer(&ms.spans_buf, 0, &k::tok_meta_bytes(&spans_arr));
            ms.def_reel.as_mut().filter(|(k0, _, _)| *k0 == key).and_then(|(_, r, cmd)| Some(cmd.take().unwrap_or_else(|| super::reels::commands(&self.gpu, r))))
        };
        let used_reel = play_reel.is_some();
        let make_reel = self.gpu.reels && !used_reel && self.multislot.as_ref().unwrap().def_reel_seen.contains(&key);
        if let Some(cmd) = play_reel {
            self.gpu.submit_reel(cmd);
        } else {
            let enc = {
                let ms = self.multislot.as_ref().unwrap();
                let ms_enc = MsEnc {
                    gpu: &self.gpu,
                    pipes: &self.pipes,
                    ms_layers: &ms.def_layers,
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
                    argmax: argmax_only.then_some((&ms.argmax_s1, &ms.argmax_s2, ms.argmax_groups)),
                    argmax_check: false,
                    bar: self.cpu_bar.is_some(),
                    hist: self.hist,
                    layers,
                    d,
                    used,
                    vocab,
                    n_active,
                };
                ms_enc.encode(count)
            };
            self.gpu.submit([enc.finish()]);
            let ms = self.multislot.as_mut().unwrap();
            if !ms.def_reel_seen.contains(&key) {
                ms.def_reel_seen.push(key);
            }
        }
        let t_enc = t_all.elapsed().as_secs_f64() - t_rows;

        let saved_still = self.still;
        self.still = true;
        let mut since = Instant::now();
        let (res, next_reel_cmd, built_reel) = {
            let ms = self.multislot.as_ref().unwrap();
            let ms_enc = MsEnc {
                gpu: &self.gpu,
                pipes: &self.pipes,
                ms_layers: &ms.def_layers,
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
                argmax: argmax_only.then_some((&ms.argmax_s1, &ms.argmax_s2, ms.argmax_groups)),
                argmax_check: false,
                bar: self.cpu_bar.is_some(),
                hist: self.hist,
                layers,
                d,
                used,
                vocab,
                n_active,
            };
            let cur_reel = ms.def_reel.as_ref().filter(|(k0, _, _)| *k0 == key).map(|(_, r, _)| r);
            let mut cpu = cpu_view!(self);
            std::thread::scope(|scope| {
                let maker = scope.spawn(move || {
                    if let Some(r) = cur_reel {
                        (Some(super::reels::commands(ms_enc.gpu, r)), None)
                    } else if make_reel {
                        let built = ms_enc.acts(count).and_then(|acts| ms_enc.gpu.reel(acts));
                        let cmd = built.as_ref().map(|r| super::reels::commands(ms_enc.gpu, r));
                        (cmd, built)
                    } else {
                        (None, None)
                    }
                });
                let res = (0..layers).try_for_each(|l| cpu.layer(l, count, &mut since));
                let (nr, br) = maker.join().expect("def maker thread");
                (res, nr, br)
            })
        };
        self.still = saved_still;
        let ms = self.multislot.as_mut().unwrap();
        if let Some(br) = built_reel {
            ms.def_reel = Some((key, br, next_reel_cmd));
        } else if let Some(nr) = next_reel_cmd {
            if let Some((k0, _, slot)) = ms.def_reel.as_mut() {
                if *k0 == key {
                    *slot = Some(nr);
                }
            }
        }
        res?;
        let t_cpu = t_all.elapsed().as_secs_f64() - t_rows - t_enc;

        let mut out = if !argmax_only { vec![0.0f32; count * vocab] } else { vec![] };
        let mut ids = if argmax_only { vec![0u32; count] } else { vec![] };
        match &self.logits_ram {
            Some((_, at, event)) => {
                self.gpu.wait_for_gpu(*event);
                if !argmax_only {
                    unsafe { std::ptr::copy_nonoverlapping(*at, out.as_mut_ptr() as *mut u8, count * vocab * 4) };
                }
            }
            None => {
                if !argmax_only {
                    self.gpu.read(&[&self.logits_staging], |_, raw| {
                        for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                            *dst = f32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    });
                } else {
                    self.gpu.wait();
                }
            }
        }
        if argmax_only {
            let ms = self.multislot.as_ref().unwrap();
            for i in 0..count {
                ids[i] = unsafe { std::ptr::read_volatile(ms.argmax_at.add(i * 2 + 1)) };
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
        Ok((out, ids))
    }

    /// Saves row `row_idx` of `head.x` (after `multislot_verify` leaves slot 0's residuals at
    /// `0..k_0`) into `head.last`. Zero shader changes, zero extra VRAM.
    pub fn multislot_head_save_last(&self, row_idx: usize) {
        let Some(head) = self.head.as_ref() else { return };
        let row = (16 * self.d) as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&head.x, row_idx as u64 * row, &head.last, 0, row);
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();
    }

    /// Catches up the single-slot MTP `Head` on `slot 0` (`main` priority slot) after a
    /// `multislot_verify` pass and drafts `draft` speculative tokens for `slot 0` while `side`
    /// slots stay at `d = 0` (or use zero-cost `WorkspaceLookup`).
    ///
    /// Requires `self.head.is_some()` and that `slot 0` was placed at row offset `0` in the
    /// preceding `multislot_verify` call. Leaves `head.last` synchronized with the last accepted
    /// token's residual.
    pub fn multislot_draft_main(
        &mut self,
        main_pos_before: usize,
        accepted: &[u32],
        next_tok: u32,
        draft: usize,
    ) -> io::Result<Vec<u32>> {
        if self.head.is_none() || draft == 0 {
            return Ok(vec![]);
        }
        self.behind_last = None;
        self.guess = None;
        self.chain_now = None;
        let acc = accepted.len();
        assert!(acc >= 1);
        if acc > 1 {
            // Reads head.last (pos_before - 1) and head.x[0..acc-1], writes head.x[acc-1] -> head.last.
            self.head_run(main_pos_before + 1, &accepted[1..], 0, false, Some(acc - 1), 0);
        } else {
            self.multislot_head_save_last(0);
        }
        let mut drafts = Vec::with_capacity(draft);
        let mut cur = next_tok;
        let base_pos = main_pos_before + acc;
        for j in 0..draft {
            let shift = if j == 0 { 1 } else { 0 };
            self.head_run(base_pos + j, &[cur], shift, true, None, 0);
            let (tok, _) = self.head_top();
            drafts.push(tok);
            cur = tok;
        }
        Ok(drafts)
    }
}
