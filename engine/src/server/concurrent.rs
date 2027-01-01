//! Continuous multi-request coordinator for HTTP/SSE sub-agents (`KEYHOLE_AGENTS >= 2`):
//! - Zero-overhead solo fast path (`is_solo_fast_path`): when 1 client is active and nothing is
//!   queued, `Server::run` uses the unmodified single-request path.
//! - Non-blocking `mpsc` command intake (`EngineCmd::Submit` / `Cancel` / `ToolReturn`) so new
//!   requests join between ticks without stalling generating agents.
//! - Disconnect cancellation: `TrySendError::Disconnected` drops a dead slot between ticks and
//!   returns its 4k KV lease in O(1).
//! - Adaptive `coalesce` window (`12 ms` Qwen4-35B / `50 ms` Flash-Next) grouping parallel tool
//!   results into one coalesced `multislot_prefill`.
//! - Auto-`KEYHOLE_PARK` promotion: idle `ToolWait` slots older than `AUTO_PARK_AFTER` (50 ms) or
//!   under `KvArena` pressure transition cleanly to `ParkedRam` (and unpark on `ToolReturn`).

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::time::{Duration, Instant};

pub const DEFAULT_COALESCE_FAST: Duration = Duration::from_millis(12);
pub const DEFAULT_COALESCE_SSD: Duration = Duration::from_millis(50);
pub const AUTO_PARK_AFTER: Duration = Duration::from_millis(50);

/// Token / lifecycle event streamed to one client's HTTP/SSE worker thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseEvent {
    Token(u32),
    ToolCallEnd,
    Done,
    Cancelled,
}

/// Command sent from HTTP/SSE connection threads to the continuous engine loop.
pub enum EngineCmd {
    Submit {
        id: u64,
        tokens: Vec<u32>,
        max_tokens: usize,
        tx: SyncSender<SseEvent>,
    },
    ToolReturn {
        id: u64,
        delta_tokens: Vec<u32>,
        max_tokens: usize,
        tx: SyncSender<SseEvent>,
    },
    Cancel {
        id: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStatus {
    PendingPp,
    Decoding,
    ToolWait,
    ParkedRam,
}

pub struct ActiveReq {
    pub id: u64,
    pub slot: usize,
    pub status: SlotStatus,
    pub pending_tokens: Vec<u32>,
    pub arrived_at: Instant,
    pub tool_wait_since: Option<Instant>,
    pub generated: usize,
    pub max_tokens: usize,
    pub tx: SyncSender<SseEvent>,
}

/// Decision returned by `Coordinator::plan_tick`.
#[derive(Debug, PartialEq, Eq)]
pub enum TickAction {
    /// No active or queued requests; caller can block on `Door::next()`.
    Idle,
    /// Exactly one active request and nothing pending: stay on the unmodified solo fast path.
    SoloFastPath(u64),
    /// Flush these request IDs together in one coalesced `multislot_prefill`.
    FlushPp(Vec<u64>),
    /// Run one lockstep `TG` pass for these request IDs.
    StepTg(Vec<u64>),
}

/// Pure, deterministic multi-agent HTTP/SSE scheduler state machine.
pub struct Coordinator {
    pub max_slots: usize,
    pub coalesce: Duration,
    pub pp_flush_tokens: usize,
    pub park_after: Duration,
    rx: Receiver<EngineCmd>,
    tx: Sender<EngineCmd>,
    free_slots: Vec<usize>,
    reqs: HashMap<u64, ActiveReq>,
    pub parked_ids: Vec<u64>,
    pub cancelled_count: usize,
}

impl Coordinator {
    pub fn new(max_slots: usize, ssd_bound: bool) -> Self {
        let (tx, rx) = mpsc::channel();
        let free_slots = (0..max_slots).rev().collect();
        Self {
            max_slots,
            coalesce: if ssd_bound { DEFAULT_COALESCE_SSD } else { DEFAULT_COALESCE_FAST },
            pp_flush_tokens: 1024,
            park_after: AUTO_PARK_AFTER,
            rx,
            tx,
            free_slots,
            reqs: HashMap::new(),
            parked_ids: vec![],
            cancelled_count: 0,
        }
    }

    pub fn sender(&self) -> Sender<EngineCmd> {
        self.tx.clone()
    }

    /// True when the single-client fast path applies (0.0% overhead on solo `N = 1`).
    pub fn is_solo_fast_path(&self) -> bool {
        self.reqs.len() == 1
            && self.parked_ids.is_empty()
            && self
                .reqs
                .values()
                .next()
                .is_some_and(|r| r.status == SlotStatus::Decoding)
    }

    /// Drains all pending commands from HTTP/SSE threads without blocking.
    /// Returns request IDs removed by `Cancel`.
    pub fn drain_cmds(&mut self) -> Vec<u64> {
        let mut cancelled = vec![];
        loop {
            match self.rx.try_recv() {
                Ok(EngineCmd::Submit { id, tokens, max_tokens, tx }) => {
                    let Some(slot) = self.free_slots.pop() else {
                        let _ = tx.try_send(SseEvent::Cancelled);
                        continue;
                    };
                    self.reqs.insert(
                        id,
                        ActiveReq {
                            id,
                            slot,
                            status: SlotStatus::PendingPp,
                            pending_tokens: tokens,
                            arrived_at: Instant::now(),
                            tool_wait_since: None,
                            generated: 0,
                            max_tokens,
                            tx,
                        },
                    );
                }
                Ok(EngineCmd::ToolReturn { id, delta_tokens, max_tokens, tx }) => {
                    if let Some(pos) = self.parked_ids.iter().position(|&p| p == id) {
                        self.parked_ids.remove(pos);
                    }
                    if let Some(r) = self.reqs.get_mut(&id) {
                        r.status = SlotStatus::PendingPp;
                        r.pending_tokens = delta_tokens;
                        r.arrived_at = Instant::now();
                        r.tool_wait_since = None;
                        r.max_tokens = max_tokens;
                        r.tx = tx;
                    } else if let Some(slot) = self.free_slots.pop() {
                        self.reqs.insert(
                            id,
                            ActiveReq {
                                id,
                                slot,
                                status: SlotStatus::PendingPp,
                                pending_tokens: delta_tokens,
                                arrived_at: Instant::now(),
                                tool_wait_since: None,
                                generated: 0,
                                max_tokens,
                                tx,
                            },
                        );
                    }
                }
                Ok(EngineCmd::Cancel { id }) => {
                    if self.remove(id) {
                        cancelled.push(id);
                    }
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        cancelled
    }

    /// Removes a request (on completion, cancel, or disconnected SSE channel) and frees its slot.
    pub fn remove(&mut self, id: u64) -> bool {
        if let Some(pos) = self.parked_ids.iter().position(|&p| p == id) {
            self.parked_ids.remove(pos);
        }
        if let Some(r) = self.reqs.remove(&id) {
            self.free_slots.push(r.slot);
            self.cancelled_count += 1;
            true
        } else {
            false
        }
    }

    /// Marks a request as waiting on an external tool call (`ToolWait`).
    pub fn enter_tool_wait(&mut self, id: u64, now: Instant) {
        if let Some(r) = self.reqs.get_mut(&id) {
            r.status = SlotStatus::ToolWait;
            r.tool_wait_since = Some(now);
            let _ = r.tx.try_send(SseEvent::ToolCallEnd);
        }
    }

    /// Returns request IDs currently in `ToolWait` that exceeded `park_after` (or immediately under
    /// `arena_pressure`) and transitions them to `ParkedRam`, freeing their VRAM slot.
    pub fn collect_auto_parks(&mut self, now: Instant, arena_pressure: bool) -> Vec<(u64, usize)> {
        let due: Vec<(u64, usize)> = self
            .reqs
            .values()
            .filter(|r| {
                r.status == SlotStatus::ToolWait
                    && r.tool_wait_since
                        .is_some_and(|s| arena_pressure || now.duration_since(s) >= self.park_after)
            })
            .map(|r| (r.id, r.slot))
            .collect();
        for &(id, slot) in &due {
            if let Some(r) = self.reqs.get_mut(&id) {
                r.status = SlotStatus::ParkedRam;
                r.tool_wait_since = None;
                self.free_slots.push(slot);
                self.parked_ids.push(id);
            }
        }
        due
    }

    /// Emits a generated token to `id`; drops the slot cleanly if the client disconnected or finished.
    pub fn emit_token(&mut self, id: u64, tok: u32) -> bool {
        let drop_it = match self.reqs.get_mut(&id) {
            Some(r) => match r.tx.try_send(SseEvent::Token(tok)) {
                Ok(()) => {
                    r.generated += 1;
                    if r.generated >= r.max_tokens {
                        let _ = r.tx.try_send(SseEvent::Done);
                        true
                    } else {
                        false
                    }
                }
                Err(TrySendError::Disconnected(_)) => true,
                Err(TrySendError::Full(_)) => false,
            },
            None => false,
        };
        if drop_it {
            self.remove(id);
        }
        drop_it
    }

    /// Decides what the engine executes on the next tick.
    pub fn plan_tick(&self, now: Instant) -> TickAction {
        if self.reqs.is_empty() {
            return TickAction::Idle;
        }
        if self.is_solo_fast_path() {
            let id = *self.reqs.keys().next().unwrap();
            return TickAction::SoloFastPath(id);
        }
        let pp: Vec<&ActiveReq> = self
            .reqs
            .values()
            .filter(|r| r.status == SlotStatus::PendingPp)
            .collect();
        let tg: Vec<u64> = self
            .reqs
            .values()
            .filter(|r| r.status == SlotStatus::Decoding)
            .map(|r| r.id)
            .collect();
        if !pp.is_empty() {
            let total_pp: usize = pp.iter().map(|r| r.pending_tokens.len()).sum();
            let waiting_tools = self.reqs.values().any(|r| r.status == SlotStatus::ToolWait);
            let expired = pp
                .iter()
                .any(|r| now.duration_since(r.arrived_at) >= self.coalesce);
            if tg.is_empty() || total_pp >= self.pp_flush_tokens || expired || !waiting_tools && pp.len() >= 2 {
                let mut ids: Vec<u64> = pp.iter().map(|r| r.id).collect();
                ids.sort_unstable();
                return TickAction::FlushPp(ids);
            }
        }
        if !tg.is_empty() {
            let mut ids = tg;
            ids.sort_unstable();
            return TickAction::StepTg(ids);
        }
        TickAction::Idle
    }

    /// Marks `ids` as `Decoding` after a coalesced `multislot_prefill` completes.
    pub fn finish_pp(&mut self, ids: &[u64]) {
        for &id in ids {
            if let Some(r) = self.reqs.get_mut(&id) {
                r.status = SlotStatus::Decoding;
                r.pending_tokens.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_fast_path_and_disconnect_cancel() {
        let mut c = Coordinator::new(4, false);
        let tx = c.sender();
        let (s1, r1) = mpsc::sync_channel(8);
        tx.send(EngineCmd::Submit { id: 1, tokens: vec![1, 2, 3], max_tokens: 4, tx: s1 }).unwrap();
        c.drain_cmds();
        assert_eq!(c.plan_tick(Instant::now()), TickAction::FlushPp(vec![1]));
        c.finish_pp(&[1]);
        assert_eq!(c.plan_tick(Instant::now()), TickAction::SoloFastPath(1));
        assert!(c.is_solo_fast_path());

        // Second client joins -> exits solo fast path, coalesces PP, and dropping r1 cancels slot 1 only.
        let (s2, _r2) = mpsc::sync_channel(8);
        tx.send(EngineCmd::Submit { id: 2, tokens: vec![4, 5], max_tokens: 4, tx: s2 }).unwrap();
        c.drain_cmds();
        assert!(!c.is_solo_fast_path());
        drop(r1);
        assert!(c.emit_token(1, 99)); // removed cleanly on disconnect
        assert_eq!(c.reqs.len(), 1);
        assert!(c.reqs.contains_key(&2));
    }

    #[test]
    fn auto_park_after_50ms_and_tool_return() {
        let mut c = Coordinator::new(2, false);
        let tx = c.sender();
        let (s1, _r1) = mpsc::sync_channel(8);
        tx.send(EngineCmd::Submit { id: 10, tokens: vec![1, 2], max_tokens: 8, tx: s1 }).unwrap();
        c.drain_cmds();
        c.finish_pp(&[10]);
        let t0 = Instant::now();
        c.enter_tool_wait(10, t0);
        // Under 50 ms without pressure: stays in VRAM (zero PCIe copy!).
        assert!(c.collect_auto_parks(t0 + Duration::from_millis(20), false).is_empty());
        // Past 50 ms: auto-parks to RAM and frees its VRAM slot.
        let parked = c.collect_auto_parks(t0 + Duration::from_millis(55), false);
        assert_eq!(parked.len(), 1);
        assert_eq!(c.parked_ids, vec![10]);
        assert_eq!(c.free_slots.len(), 2);
        // Tool returns: unparks back into PendingPp.
        let (s2, _r2) = mpsc::sync_channel(8);
        tx.send(EngineCmd::ToolReturn { id: 10, delta_tokens: vec![7, 8], max_tokens: 8, tx: s2 }).unwrap();
        c.drain_cmds();
        assert!(c.parked_ids.is_empty());
        assert_eq!(c.plan_tick(Instant::now()), TickAction::FlushPp(vec![10]));
    }
}
