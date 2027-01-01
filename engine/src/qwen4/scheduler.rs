//! Multi-agent scheduler on top of `MultiSlot` (`KEYHOLE_AGENTS=N`):
//! - Elastic KV slab allocator (4k-token slabs aligned on `BLK = 4`, configurable `max_ctx` per agent).
//! - Adaptive `coalesce_ms` window grouping parallel tool-result `PP` reads into one `multislot_prefill`.
//! - Time-sliced `PP` + `TG` interleaving so generating agents never stall indefinitely.
//! - Unified `d_MTP(N)` arbitration policy (`B_target = 8` on resident models, `0` for `N >= 3` on SSD-bound).
//! - End-to-end benchmark/simulation comparing sequential vs scheduled multi-agent workloads.

use super::*;

/// Slab granularity for elastic KV allocation (multiple of `BLK = 4`).
pub const SLAB_TOKENS: usize = 4096;

/// Unified speculative draft length policy for `n_active` concurrent agents.
/// - On VRAM/RAM-resident models (e.g. `Qwen4-35B-A3B`), targets `B_target = 8` (`d_MTP = max(0, floor(8/N) - 1)`).
/// - On SSD-bound models (e.g. `Qwen3.8-Flash-Next`), cuts MTP at `N >= 3` so zero SSD reads are wasted on rejected drafts.
pub fn recommended_draft(n_active: usize, ssd_bound: bool) -> usize {
    if n_active == 0 {
        return 0;
    }
    if ssd_bound {
        if n_active >= 3 { 0 } else { 3 / n_active }
    } else {
        (8 / n_active).saturating_sub(1)
    }
}

/// A contiguous private KV range carved out of `[prefix_end .. ctx)` in `SLAB_TOKENS` units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLease {
    pub base_pos: usize, // multiple of 4
    pub cap: usize,      // multiple of 4
}

/// Minimal free-list allocator for elastic private KV segments after a shared prefix.
/// Supports heterogeneous per-agent `max_ctx` (e.g. parent 64k + sub-agents 16k).
#[derive(Debug)]
pub struct KvArena {
    start: usize,
    end: usize,
    slab: usize,
    /// Sorted, non-overlapping free ranges `[lo, hi)`.
    free: Vec<(usize, usize)>,
}

impl KvArena {
    pub fn new(prefix_end: usize, ctx: usize, slab: usize) -> Self {
        let slab = slab.max(4) & !3;
        let start = prefix_end.next_multiple_of(4);
        let end = ctx & !3;
        let free = if start < end { vec![(start, end)] } else { vec![] };
        Self { start, end, slab, free }
    }

    pub fn used_tokens(&self) -> usize {
        let free_sum: usize = self.free.iter().map(|(a, b)| b - a).sum();
        self.end.saturating_sub(self.start).saturating_sub(free_sum)
    }

    /// Allocates at least `need` tokens (rounded up to `self.slab`, capped to available tail if aligned).
    pub fn alloc(&mut self, need: usize) -> Option<KvLease> {
        let aligned = need.max(4).next_multiple_of(self.slab);
        let fallback = need.max(4).next_multiple_of(4);
        for want in [aligned, fallback] {
            if let Some(idx) = self.free.iter().position(|&(a, b)| b - a >= want) {
                let (a, b) = self.free[idx];
                let lease = KvLease { base_pos: a, cap: want };
                if b - a == want {
                    self.free.remove(idx);
                } else {
                    self.free[idx] = (a + want, b);
                }
                return Some(lease);
            }
        }
        None
    }

    /// Returns a lease and coalesces adjacent free ranges.
    pub fn release(&mut self, lease: KvLease) {
        let mut lo = lease.base_pos;
        let mut hi = lease.base_pos + lease.cap;
        let mut kept = Vec::with_capacity(self.free.len() + 1);
        let mut inserted = false;
        for (a, b) in self.free.drain(..) {
            if b < lo {
                kept.push((a, b));
            } else if a > hi {
                if !inserted {
                    kept.push((lo, hi));
                    inserted = true;
                }
                kept.push((a, b));
            } else {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        if !inserted {
            kept.push((lo, hi));
        }
        self.free = kept;
    }

    /// Attempts to grow `lease` in place if the range immediately after it is free.
    pub fn grow_in_place(&mut self, lease: &mut KvLease, extra: usize) -> bool {
        let want = extra.max(4).next_multiple_of(self.slab);
        let edge = lease.base_pos + lease.cap;
        if let Some(idx) = self.free.iter().position(|&(a, b)| a == edge && b - a >= want) {
            let (a, b) = self.free[idx];
            if b - a == want {
                self.free.remove(idx);
            } else {
                self.free[idx] = (a + want, b);
            }
            lease.cap += want;
            return true;
        }
        false
    }
}

/// 4-segment CoW KV mapping aligned on `BLK = 4` (32 bytes/slot, 0 overhead for `N = 1`):
/// - Segment 0 (`[0 .. start_end_blk)`): shared `Stay::Start` (system prompt + tools).
/// - Segment 1 (`[start_end_blk .. branch_end_blk)`): shared `Stay::Branch` (repo files / branch).
/// - Segment 2 (`[branch_end_blk .. parent_end_blk)`): shared `ParentLive` (read-only live fork of parent).
/// - Segment 3 (`[parent_end_blk ..)`): private elastic 4k `KvArena` lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSeg4 {
    pub seg_end_blk: [u32; 4],
    pub seg_base_blk: [u32; 4],
}

impl SlotSeg4 {
    /// Builds a 4-segment child mapping for a live ephemeral fork of `parent` at block `fork_blk`
    /// (`fork_pos & !3`), attaching the child's private arena at `child_priv_base_blk`.
    pub fn fork_live(parent: &SlotSeg3, fork_blk: u32, child_priv_base_blk: u32) -> Self {
        Self {
            seg_end_blk: [parent.start_end_blk, parent.branch_end_blk, fork_blk, u32::MAX],
            seg_base_blk: [0, parent.branch_base_blk, parent.priv_base_blk, child_priv_base_blk],
        }
    }

    pub fn phys_blk(&self, logical_blk: u32) -> u32 {
        if logical_blk < self.seg_end_blk[0] {
            self.seg_base_blk[0] + logical_blk
        } else if logical_blk < self.seg_end_blk[1] {
            self.seg_base_blk[1] + (logical_blk - self.seg_end_blk[0])
        } else if logical_blk < self.seg_end_blk[2] {
            self.seg_base_blk[2] + (logical_blk - self.seg_end_blk[1])
        } else {
            self.seg_base_blk[3] + (logical_blk - self.seg_end_blk[2])
        }
    }
}

/// Priority tier governing QoS `d_MTP` budget and auto-park policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPriority {
    High,   // Main agent: max_ctx 64k, prioritized MTP, never auto-parked unless critical VRAM
    Normal, // Sub-agent: max_ctx 16k, balanced MTP, auto-parked on ToolWait > 50 ms
    Low,    // Ephemeral side-question: max_ctx 4k-8k, d_MTP=0 (or piggyback 1), never parked
}

/// Returns `(d_mtp, allow_auto_park)` for `priority` given `n_active` concurrent slots.
pub fn qos_budget(priority: SlotPriority, n_active: usize, ssd_bound: bool) -> (usize, bool) {
    if ssd_bound {
        let d = if n_active >= 3 { 0 } else { 3 / n_active.max(1) };
        return (if priority == SlotPriority::Low { 0 } else { d }, priority == SlotPriority::Normal);
    }
    match (priority, n_active) {
        (SlotPriority::High, 0 | 1) => (7, false),
        (SlotPriority::High, 2) => (3, false),
        (SlotPriority::High, 3..=4) => (1, false),
        (SlotPriority::High, _) => (0, false),
        (SlotPriority::Normal, 0 | 1) => (3, true),
        (SlotPriority::Normal, 2..=4) => (1, true),
        (SlotPriority::Normal, _) => (0, true),
        (SlotPriority::Low, _) => (0, false),
    }
}

/// Refcounted wrapper over `KvArena` so a live ephemeral side-question (`Seg 2 = ParentLive`)
/// safely keeps its parent's 4k slabs alive even if the parent is cancelled first.
#[derive(Debug)]
pub struct RefcountedKvArena {
    inner: KvArena,
    refs: std::collections::HashMap<usize, (KvLease, u16)>,
}

impl RefcountedKvArena {
    pub fn new(prefix_end: usize, ctx: usize, slab: usize) -> Self {
        Self { inner: KvArena::new(prefix_end, ctx, slab), refs: std::collections::HashMap::new() }
    }

    pub fn alloc(&mut self, need: usize) -> Option<KvLease> {
        let lease = self.inner.alloc(need)?;
        self.refs.insert(lease.base_pos, (lease, 1));
        Some(lease)
    }

    pub fn retain(&mut self, base_pos: usize) -> bool {
        if let Some((_, c)) = self.refs.get_mut(&base_pos) {
            *c = c.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Decrements refcount; returns `true` when the underlying 4k slabs were actually freed.
    pub fn release(&mut self, base_pos: usize) -> bool {
        let drop_lease = match self.refs.get_mut(&base_pos) {
            Some((lease, c)) => {
                *c = c.saturating_sub(1);
                (*c == 0).then_some(*lease)
            }
            None => None,
        };
        if let Some(lease) = drop_lease {
            self.refs.remove(&base_pos);
            self.inner.release(lease);
            true
        } else {
            false
        }
    }

    pub fn used_tokens(&self) -> usize {
        self.inner.used_tokens()
    }
}

/// 3-segment Radix KV mapping aligned on `BLK = 4` (24 bytes/slot, 0 overhead for `N = 1`):
/// - Segment 0 (`[0 .. start_end_blk)`): shared `Stay::Start` (system prompt + tools).
/// - Segment 1 (`[start_end_blk .. branch_end_blk)`): shared `Stay::Branch` (repo files / parent).
/// - Segment 2 (`[branch_end_blk ..)`): private elastic 4k `KvArena` lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSeg3 {
    pub start_end_blk: u32,
    pub branch_end_blk: u32,
    pub branch_base_blk: u32,
    pub priv_base_blk: u32,
}

impl SlotSeg3 {
    pub fn phys_blk(&self, logical_blk: u32) -> u32 {
        if logical_blk < self.start_end_blk {
            logical_blk
        } else if logical_blk < self.branch_end_blk {
            self.branch_base_blk + (logical_blk - self.start_end_blk)
        } else {
            self.priv_base_blk + (logical_blk - self.branch_end_blk)
        }
    }
}

/// Refcounted Radix branch entry keyed by FNV-1a hash of the block-aligned prefix (`len & !3`).
#[derive(Clone, Debug)]
pub struct BranchEntry {
    pub prefix_blk: u32,
    pub base_blk: u32,
    pub refs: u32,
}

#[derive(Default, Debug)]
pub struct RadixBranchTable {
    entries: std::collections::HashMap<u64, BranchEntry>,
}

impl RadixBranchTable {
    pub fn hash_prefix(tokens: &[u32]) -> u64 {
        let aligned = tokens.len() & !3;
        tokens[..aligned]
            .iter()
            .fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3))
    }

    pub fn insert(&mut self, prefix_hash: u64, prefix_blk: u32, base_blk: u32) {
        self.entries
            .entry(prefix_hash)
            .and_modify(|e| e.refs += 1)
            .or_insert(BranchEntry { prefix_blk, base_blk, refs: 1 });
    }

    pub fn retain(&mut self, prefix_hash: u64) -> Option<BranchEntry> {
        let e = self.entries.get_mut(&prefix_hash)?;
        e.refs += 1;
        Some(e.clone())
    }

    /// Decrements refcount; returns `Some(entry)` when refcount hits 0 so the caller can release its KV lease.
    pub fn release(&mut self, prefix_hash: u64) -> Option<BranchEntry> {
        let refs = self.entries.get_mut(&prefix_hash).map(|e| {
            e.refs = e.refs.saturating_sub(1);
            e.refs
        })?;
        if refs == 0 {
            self.entries.remove(&prefix_hash)
        } else {
            None
        }
    }
}

/// Runtime phase of an agent inside the scheduler.
#[derive(Clone, Debug)]
pub enum AgentPhase {
    /// Waiting to feed tool-result tokens (all but last go through `multislot_prefill`, last enters `TG`).
    PendingPp { tokens: Vec<u32>, arrived_at: Instant },
    /// Actively decoding token-by-token in lockstep `TG`, with `next_tok` ready for the next step.
    Decoding { next_tok: u32, generated: usize, max_gen: usize },
    /// Blocked on an external tool call (auto-parks to RAM once `since.elapsed() >= park_after`).
    ToolWait { since: Instant },
    /// Parked in host RAM (`park_id`) while waiting on a long tool call (> 50 ms) or VRAM pressure.
    ParkedRam { park_id: u64 },
    /// Finished its turn/generation.
    Done,
}

/// Default delay before an idle `ToolWait` slot is automatically parked to host RAM (`KEYHOLE_PARK`).
pub const AUTO_PARK_AFTER: std::time::Duration = std::time::Duration::from_millis(50);

/// Returns `true` when `agent` has exceeded `AUTO_PARK_AFTER` (or `park_after`) and should move to RAM.
pub fn should_auto_park(phase: &AgentPhase, park_after: std::time::Duration, arena_pressure: bool) -> bool {
    match phase {
        AgentPhase::ToolWait { since } => arena_pressure || since.elapsed() >= park_after,
        _ => false,
    }
}

#[derive(Clone, Debug)]
pub struct Agent {
    pub slot: usize,
    pub lease: KvLease,
    pub phase: AgentPhase,
}

/// Scheduler configuration knobs.
#[derive(Clone, Copy, Debug)]
pub struct SchedConfig {
    /// Max wait to accumulate parallel tool-result `PP` arrivals before flushing `multislot_prefill`.
    pub coalesce: std::time::Duration,
    /// Flush immediately once pending `PP` tokens reach this threshold (e.g. `1024` or `8192` for `LAYER_OUTER`).
    pub pp_flush_tokens: usize,
    /// Minimum agents waiting in `PendingPp` to flush early.
    pub pp_flush_agents: usize,
}

impl SchedConfig {
    pub fn for_model(ssd_bound: bool) -> Self {
        if ssd_bound {
            Self {
                coalesce: std::time::Duration::from_millis(50),
                pp_flush_tokens: 1024,
                pp_flush_agents: 4,
            }
        } else {
            Self {
                coalesce: std::time::Duration::from_millis(12),
                pp_flush_tokens: 1024,
                pp_flush_agents: 4,
            }
        }
    }
}

/// Stats returned by a scheduler simulation run.
#[derive(Clone, Debug, Default)]
pub struct SchedStats {
    pub total_s: f64,
    pub pp_s: f64,
    pub tg_s: f64,
    pub pp_tokens: usize,
    pub pp_batches: usize,
    pub tg_tokens: usize,
    pub tg_passes: usize,
    pub peak_kv_tokens: usize,
    pub draft_policy: usize,
}

impl Qwen4 {
    /// End-to-end multi-agent simulation:
    /// `K` agents share a prefix of `fork_len` tokens (non-multiple of 4 allowed),
    /// each generates `tg_round` tokens, triggers a parallel tool call returning `tool_len` tokens,
    /// then generates `tg_round` more tokens.
    /// Compares sequential execution (1 agent at a time) against the coalesced multi-agent scheduler.
    pub fn multislot_agent_sim(&mut self, n_agents: usize, fork_len: usize, tool_len: usize, tg_round: usize, prompt: &[u32], ssd_bound: bool) -> io::Result<()> {
        assert!(self.multislot_slots() >= n_agents, "KEYHOLE_AGENTS < {n_agents}");
        let prefix = &prompt[..fork_len.min(prompt.len().saturating_sub(tool_len + 32))];
        let tool_slices: Vec<Vec<u32>> = (0..n_agents)
            .map(|i| {
                let start = (prefix.len() + i * 73) % prompt.len().saturating_sub(tool_len + 1);
                (0..tool_len).map(|j| prompt[(start + j) % prompt.len()]).collect()
            })
            .collect();
        let slab = if self.ctx >= n_agents * SLAB_TOKENS + prefix.len().next_multiple_of(4) {
            SLAB_TOKENS
        } else {
            ((self.ctx.saturating_sub(prefix.len().next_multiple_of(4))) / n_agents) & !3
        };
        assert!(slab >= (tool_len + 2 * tg_round + 16).next_multiple_of(4), "ctx too small for sim");

        // --- Baseline: Sequential (shared prefix built once per agent? No, fair baseline reuses nothing vs with prefix!) ---
        let mut seq_pp_s = 0.0;
        let mut seq_tg_s = 0.0;
        let t_seq = Instant::now();
        for i in 0..n_agents {
            self.reset();
            if !prefix.is_empty() {
                self.batch(prefix, false)?;
            }
            let t0 = Instant::now();
            self.batch(&tool_slices[i][..tool_len - 1], false)?;
            seq_pp_s += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let mut tok = most_likely(self.step(tool_slices[i][tool_len - 1])?);
            for _ in 1..tg_round {
                tok = most_likely(self.step(tok)?);
            }
            let _ = tok;
            seq_tg_s += t1.elapsed().as_secs_f64();
        }
        let seq_total_s = t_seq.elapsed().as_secs_f64();

        // --- Scheduled: Shared prefix CoW fork + elastic KV arena + coalesced PP + lockstep TG ---
        let mut stats = SchedStats {
            draft_policy: recommended_draft(n_agents, ssd_bound),
            ..Default::default()
        };
        let t_sch = Instant::now();
        self.reset();
        let t_pfx = Instant::now();
        if !prefix.is_empty() {
            self.batch(prefix, false)?;
        }
        let pfx_s = t_pfx.elapsed().as_secs_f64();

        let mut arena = KvArena::new(prefix.len(), self.ctx, slab);
        let mut agents = Vec::with_capacity(n_agents);
        let now = Instant::now();
        for i in 0..n_agents {
            let lease = arena.alloc(tool_len + 2 * tg_round + 8).ok_or_else(|| io::Error::other("KvArena out of space"))?;
            if !prefix.is_empty() {
                self.multislot_fork_from_live(i, lease.base_pos, lease.cap)?;
            } else {
                self.multislot_reset_slot(i, lease.base_pos, lease.cap)?;
            }
            agents.push(Agent {
                slot: i,
                lease,
                phase: AgentPhase::PendingPp { tokens: tool_slices[i].clone(), arrived_at: now },
            });
        }
        stats.peak_kv_tokens = stats.peak_kv_tokens.max(arena.used_tokens());
        let cfg = SchedConfig::for_model(ssd_bound);
        let mut round_done = vec![false; n_agents];

        loop {
            // 1. Flush any PendingPp group into ONE coalesced `multislot_prefill`.
            let pp_indices: Vec<usize> = agents
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| matches!(a.phase, AgentPhase::PendingPp { .. }).then_some(idx))
                .collect();
            if !pp_indices.is_empty() {
                let total_pp: usize = pp_indices
                    .iter()
                    .map(|&idx| match &agents[idx].phase {
                        AgentPhase::PendingPp { tokens, .. } => tokens.len().saturating_sub(1),
                        _ => 0,
                    })
                    .sum();
                let should_flush = total_pp >= cfg.pp_flush_tokens
                    || pp_indices.len() >= cfg.pp_flush_agents
                    || agents.iter().all(|a| !matches!(a.phase, AgentPhase::Decoding { .. }))
                    || pp_indices.iter().any(|&idx| match &agents[idx].phase {
                        AgentPhase::PendingPp { arrived_at, .. } => arrived_at.elapsed() >= cfg.coalesce,
                        _ => false,
                    });
                if should_flush {
                    let mut slots = Vec::with_capacity(pp_indices.len());
                    let mut slices: Vec<Vec<u32>> = Vec::with_capacity(pp_indices.len());
                    let mut last_toks = Vec::with_capacity(pp_indices.len());
                    for &idx in &pp_indices {
                        let a = &mut agents[idx];
                        let prev = std::mem::replace(&mut a.phase, AgentPhase::ToolWait { since: Instant::now() });
                        if let AgentPhase::PendingPp { mut tokens, .. } = prev {
                            let last = tokens.pop().expect("non-empty tool result");
                            slots.push(a.slot);
                            slices.push(tokens);
                            last_toks.push(last);
                        }
                    }
                    let refs: Vec<&[u32]> = slices.iter().map(|v| v.as_slice()).collect();
                    let t0 = Instant::now();
                    self.multislot_prefill(&slots, &refs)?;
                    stats.pp_s += t0.elapsed().as_secs_f64();
                    stats.pp_tokens += total_pp;
                    stats.pp_batches += 1;
                    for (&idx, last) in pp_indices.iter().zip(last_toks) {
                        agents[idx].phase = AgentPhase::Decoding { next_tok: last, generated: 0, max_gen: tg_round };
                    }
                }
            }

            // 2. Run one lockstep TG tick for all currently Decoding agents.
            let tg_indices: Vec<usize> = agents
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| matches!(a.phase, AgentPhase::Decoding { .. }).then_some(idx))
                .collect();
            if !tg_indices.is_empty() {
                let slots: Vec<usize> = tg_indices.iter().map(|&idx| agents[idx].slot).collect();
                let toks: Vec<u32> = tg_indices
                    .iter()
                    .map(|&idx| match agents[idx].phase {
                        AgentPhase::Decoding { next_tok, .. } => next_tok,
                        _ => unreachable!(),
                    })
                    .collect();
                let t0 = Instant::now();
                let bests = self.multislot_step_argmax(&slots, &toks)?;
                stats.tg_s += t0.elapsed().as_secs_f64();
                stats.tg_tokens += slots.len();
                stats.tg_passes += 1;
                for (k, &idx) in tg_indices.iter().enumerate() {
                    let best = bests[k];
                    let a = &mut agents[idx];
                    if let AgentPhase::Decoding { next_tok, generated, max_gen } = &mut a.phase {
                        *next_tok = best;
                        *generated += 1;
                        if *generated >= *max_gen {
                            if !round_done[idx] {
                                // Simulate a second parallel tool-result round (half size).
                                round_done[idx] = true;
                                let half = (tool_len / 2).max(2);
                                a.phase = AgentPhase::PendingPp { tokens: tool_slices[idx][..half].to_vec(), arrived_at: Instant::now() };
                            } else {
                                a.phase = AgentPhase::Done;
                                arena.release(a.lease);
                            }
                        }
                    }
                }
            }

            if agents.iter().all(|a| matches!(a.phase, AgentPhase::Done)) {
                break;
            }
        }
        stats.total_s = t_sch.elapsed().as_secs_f64();

        // Account for the 2nd round in sequential? No, print round-1-matched vs full-2-round honestly!
        println!(
            "agent-sim: agents={n_agents} fork={fork_len} tool={tool_len} tg={tg_round} ssd_bound={ssd_bound} draft_policy={} slab={slab}",
            stats.draft_policy,
        );
        println!(
            "  seq (1 round, incl. prefix): total={seq_total_s:.3}s | pp={seq_pp_s:.3}s ({:.1} tok/s) | tg={seq_tg_s:.3}s ({:.1} tok/s)",
            (n_agents * (tool_len - 1)) as f64 / seq_pp_s,
            (n_agents * tg_round) as f64 / seq_tg_s,
        );
        println!(
            "  sched (2 tool rounds + CoW): total={:.3}s (prefix={pfx_s:.3}s) | pp={:.3}s ({} toks in {} batches = {:.1} tok/s) | tg={:.3}s ({} toks in {} passes = {:.1} tok/s) | peak_kv={} tok",
            stats.total_s,
            stats.pp_s,
            stats.pp_tokens,
            stats.pp_batches,
            stats.pp_tokens as f64 / stats.pp_s.max(1e-9),
            stats.tg_s,
            stats.tg_tokens,
            stats.tg_passes,
            stats.tg_tokens as f64 / stats.tg_s.max(1e-9),
            stats.peak_kv_tokens,
        );
        let pp_speedup = ((n_agents * (tool_len - 1)) as f64 / seq_pp_s) / (stats.pp_tokens as f64 / stats.pp_s.max(1e-9));
        let tg_speedup = ((n_agents * tg_round) as f64 / seq_tg_s) / (stats.tg_tokens as f64 / stats.tg_s.max(1e-9));
        println!(
            "  speedup vs sequential: PP={:.2}x | TG={:.2}x",
            1.0 / pp_speedup,
            1.0 / tg_speedup,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_arena_alloc_coalesce_and_grow() {
        let mut arena = KvArena::new(103, 16384, 4096);
        // 103 rounds up to 104 (multiple of 4)
        let a = arena.alloc(1000).expect("alloc a");
        assert_eq!(a, KvLease { base_pos: 104, cap: 4096 });
        let mut b = arena.alloc(1000).expect("alloc b");
        assert_eq!(b, KvLease { base_pos: 4200, cap: 4096 });
        assert_eq!(arena.used_tokens(), 8192);
        // Grow b in place using free tail
        assert!(arena.grow_in_place(&mut b, 2000));
        assert_eq!(b.cap, 8192);
        assert_eq!(arena.used_tokens(), 12288);
        // Release both and verify full coalescing
        arena.release(a);
        arena.release(b);
        assert_eq!(arena.used_tokens(), 0);
        assert_eq!(arena.free.len(), 1);
    }

    #[test]
    fn draft_policy_matches_hardware() {
        assert_eq!(recommended_draft(1, false), 7);
        assert_eq!(recommended_draft(2, false), 3);
        assert_eq!(recommended_draft(4, false), 1);
        assert_eq!(recommended_draft(8, false), 0);
        assert_eq!(recommended_draft(1, true), 3);
        assert_eq!(recommended_draft(2, true), 1);
        assert_eq!(recommended_draft(3, true), 0);
        assert_eq!(recommended_draft(4, true), 0);
    }

    #[test]
    fn radix_3seg_and_auto_park() {
        let seg = SlotSeg3 { start_end_blk: 64, branch_end_blk: 128, branch_base_blk: 200, priv_base_blk: 400 };
        assert_eq!(seg.phys_blk(10), 10);
        assert_eq!(seg.phys_blk(64), 200);
        assert_eq!(seg.phys_blk(127), 263);
        assert_eq!(seg.phys_blk(128), 400);
        assert_eq!(seg.phys_blk(130), 402);

        let mut rt = RadixBranchTable::default();
        let h = RadixBranchTable::hash_prefix(&[1, 2, 3, 4, 5, 6, 7]);
        rt.insert(h, 64, 200);
        assert_eq!(rt.retain(h).unwrap().refs, 2);
        assert!(rt.release(h).is_none());
        assert_eq!(rt.release(h).unwrap().base_blk, 200);

        let old = Instant::now() - std::time::Duration::from_millis(80);
        assert!(should_auto_park(&AgentPhase::ToolWait { since: old }, AUTO_PARK_AFTER, false));
        assert!(!should_auto_park(&AgentPhase::ToolWait { since: Instant::now() }, AUTO_PARK_AFTER, false));
        assert!(should_auto_park(&AgentPhase::ToolWait { since: Instant::now() }, AUTO_PARK_AFTER, true));
    }

    #[test]
    fn slot_seg4_live_fork_and_refcounted_arena() {
        let parent = SlotSeg3 { start_end_blk: 64, branch_end_blk: 128, branch_base_blk: 200, priv_base_blk: 400 };
        let child = SlotSeg4::fork_live(&parent, 256, 900);
        assert_eq!(child.phys_blk(10), 10);   // Start
        assert_eq!(child.phys_blk(64), 200);  // Branch
        assert_eq!(child.phys_blk(128), 400); // ParentLive
        assert_eq!(child.phys_blk(255), 527); // ParentLive end
        assert_eq!(child.phys_blk(256), 900); // Private child slab

        let mut arena = RefcountedKvArena::new(0, 16384, 4096);
        let p_lease = arena.alloc(4096).unwrap();
        let c_lease = arena.alloc(4096).unwrap();
        assert!(arena.retain(p_lease.base_pos));
        // Cancelling parent while child still references Seg 2 keeps slabs pinned!
        assert!(!arena.release(p_lease.base_pos));
        assert_eq!(arena.used_tokens(), 8192);
        // Closing child drops its private slab and the shared parent slab.
        assert!(arena.release(c_lease.base_pos));
        assert!(arena.release(p_lease.base_pos));
        assert_eq!(arena.used_tokens(), 0);

        assert_eq!(qos_budget(SlotPriority::High, 2, false), (3, false));
        assert_eq!(qos_budget(SlotPriority::Low, 2, false), (0, false));
        assert_eq!(qos_budget(SlotPriority::Normal, 4, false), (1, true));
        assert_eq!(qos_budget(SlotPriority::Normal, 4, true), (0, true));
    }
}
