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

use crate::json::{object, Json};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_COALESCE_FAST: Duration = Duration::from_millis(12);
pub const DEFAULT_COALESCE_SSD: Duration = Duration::from_millis(50);
pub const AUTO_PARK_AFTER: Duration = Duration::from_millis(50);

/// Optional fork mode requested via `X-Keyhole-Fork: live | turn | clean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForkMode {
    Live,
    Turn,
    Clean,
}

/// Optional slot priority requested via `X-Keyhole-Priority: high | normal | low`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    High,
    Normal,
    Low,
}

/// Optional Keyhole multi-agent hints parsed from HTTP headers (`X-Keyhole-*`).
/// Ignored by standard OpenAI/Anthropic SDKs so existing clients stay 100% compatible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyholeHints {
    pub parent: Option<String>,
    pub fork: ForkMode,
    pub ephemeral: bool,
    pub aside: bool,
    pub max_ctx: Option<usize>,
    pub priority: Priority,
}

impl Default for KeyholeHints {
    fn default() -> Self {
        Self { parent: None, fork: ForkMode::Clean, ephemeral: false, aside: false, max_ctx: None, priority: Priority::Normal }
    }
}

impl KeyholeHints {
    pub fn from_headers(headers: &[(String, String)]) -> Self {
        let mut h = Self::default();
        for (k, v) in headers {
            let val = v.trim();
            match k.to_ascii_lowercase().as_str() {
                "x-keyhole-parent" if !val.is_empty() => h.parent = Some(val.to_string()),
                "x-keyhole-fork" => {
                    h.fork = match val.to_ascii_lowercase().as_str() {
                        "live" => ForkMode::Live,
                        "turn" => ForkMode::Turn,
                        _ => ForkMode::Clean,
                    };
                }
                "x-keyhole-ephemeral" => h.ephemeral = val == "1" || val.eq_ignore_ascii_case("true"),
                "x-keyhole-aside" => h.aside = val == "1" || val.eq_ignore_ascii_case("true"),
                "x-keyhole-max-ctx" => h.max_ctx = val.parse::<usize>().ok().filter(|&n| n >= 256),
                "x-keyhole-priority" => {
                    h.priority = match val.to_ascii_lowercase().as_str() {
                        "high" => Priority::High,
                        "low" => Priority::Low,
                        _ => Priority::Normal,
                    };
                }
                _ => {}
            }
        }
        h
    }
}

/// Public snapshot served by `GET /v1/slots` (zero overhead when `slots.len() <= 1`).
#[derive(Clone, Debug, Default)]
pub struct SlotInfo {
    pub id: u64,
    pub role: String,
    pub state: String,
    pub pos: usize,
    pub max_ctx: usize,
    pub tok_s: f64,
    pub parent_id: Option<u64>,
    pub cow_tokens: usize,
    pub lookup_hits: usize,
    pub eta_s: f64,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct SlotSnapshot {
    pub agg_tok_s: f64,
    pub solo_ref_tok_s: f64,
    pub vram_experts_pct: f64,
    pub vram_slots_mb: f64,
    pub ctx: usize,
    pub main_max_ctx: usize,
    pub sub_max_ctx: usize,
    pub n_slots: usize,
    pub sub_slots: usize,
    pub aside_slots: usize,
    pub slots: Vec<SlotInfo>,
}

impl SlotSnapshot {
    pub fn to_json(&self) -> String {
        let items: Vec<Json> = self
            .slots
            .iter()
            .map(|s| {
                object([
                    ("id", Json::Number(s.id.to_string())),
                    ("role", s.role.as_str().into()),
                    ("state", s.state.as_str().into()),
                    ("pos", (s.pos).into()),
                    ("max_ctx", (s.max_ctx).into()),
                    ("tok_s", Json::Number(format!("{:.2}", s.tok_s))),
                    ("parent_id", s.parent_id.map_or(Json::Null, |p| Json::Number(p.to_string()))),
                    ("cow_tokens", (s.cow_tokens).into()),
                    ("lookup_hits", (s.lookup_hits).into()),
                    ("eta_s", Json::Number(format!("{:.2}", s.eta_s))),
                    ("reason", s.reason.as_str().into()),
                ])
            })
            .collect();
        object([
            ("agg_tok_s", Json::Number(format!("{:.2}", self.agg_tok_s))),
            ("solo_ref_tok_s", Json::Number(format!("{:.2}", self.solo_ref_tok_s))),
            ("vram_experts_pct", Json::Number(format!("{:.1}", self.vram_experts_pct))),
            ("vram_slots_mb", Json::Number(format!("{:.1}", self.vram_slots_mb))),
            ("ctx", (self.ctx).into()),
            ("main_max_ctx", (self.main_max_ctx).into()),
            ("sub_max_ctx", (self.sub_max_ctx).into()),
            ("n_slots", (self.n_slots).into()),
            ("sub_slots", (self.sub_slots).into()),
            ("aside_slots", (self.aside_slots).into()),
            ("slots", Json::Array(items)),
        ])
        .to_string()
    }
}

/// Thread-safe handle shared between `door.rs` HTTP handlers and the engine loop.
#[derive(Clone, Default)]
pub struct SlotRegistry {
    snap: Arc<Mutex<SlotSnapshot>>,
    pending_actions: Arc<Mutex<Vec<(u64, &'static str)>>>,
}

impl SlotRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn json(&self) -> String {
        self.snap.lock().unwrap().to_json()
    }

    pub fn update(&self, snap: SlotSnapshot) {
        *self.snap.lock().unwrap() = snap;
    }

    pub fn request_action(&self, id: u64, action: &'static str) -> bool {
        let s = self.snap.lock().unwrap();
        let exists = s.slots.is_empty() || s.slots.iter().any(|x| x.id == id);
        drop(s);
        if exists {
            self.pending_actions.lock().unwrap().push((id, action));
        }
        exists
    }

    pub fn drain_actions(&self) -> Vec<(u64, &'static str)> {
        std::mem::take(&mut *self.pending_actions.lock().unwrap())
    }
}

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

/// Asymmetric KV context partition aligned on blocks of 4 (`BLK = 4`):
/// - `slot 0` (`main`): keeps the largest share (`ctx - sub_cap * (n_slots - 1)`), so the primary
///   conversation keeps a deep window (e.g. 24k at `N=2, ctx=32k`, 40k at `N=4, ctx=64k`).
/// - `slots 1..n_slots` (`sub` / `side`): compact independent windows capped at `8192` tokens.
pub fn slot_layout(ctx: usize, n_slots: usize) -> Vec<(usize, usize)> {
    slot_layout_with_cap(ctx, n_slots, 8192)
}

/// Asymmetric partition with an explicit upper bound on each sub-agent slot, keeping at least
/// one third of `ctx` reserved for `slot 0` (`main`).
pub fn slot_layout_with_cap(ctx: usize, n_slots: usize, sub_cap_max: usize) -> Vec<(usize, usize)> {
    if n_slots <= 1 {
        return vec![(0, ctx & !3)];
    }
    let max_for_subs = (ctx.saturating_mul(2) / 3) / (n_slots - 1);
    let sub_cap = (sub_cap_max.max(256).min(max_for_subs) & !3).min(ctx / (n_slots + 1) & !3).max(256);
    let sub_cap = if sub_cap_max > 8192 {
        sub_cap_max.min(max_for_subs) & !3
    } else {
        sub_cap
    };
    let main_cap = ctx.saturating_sub(sub_cap * (n_slots - 1)) & !3;
    let mut out = Vec::with_capacity(n_slots);
    let mut base = 0usize;
    out.push((base, main_cap));
    base += main_cap;
    for _ in 1..n_slots {
        out.push((base, sub_cap));
        base += sub_cap;
    }
    out
}

fn slot_layout_env(ctx: usize, n_slots: usize) -> Vec<(usize, usize)> {
    let cap = std::env::var("KEYHOLE_SUB_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(8192);
    slot_layout_with_cap(ctx, n_slots, cap)
}

struct LiveSlot {
    id: u64,
    slot: usize,
    api: super::Api,
    stream: bool,
    sock: std::net::TcpStream,
    req_id: String,
    served_n: usize,
    created: usize,
    hints: KeyholeHints,
    parent_id: Option<u64>,
    cow_tokens: usize,
    kept_tokens: usize,
    base_pos: usize,
    cap: usize,
    prompt: Vec<u32>,
    history: Vec<u32>,
    pending_pp: Vec<u32>,
    last_token: Option<u32>,
    main_draft: Option<u32>,
    main_pos_before: usize,
    generated: usize,
    max_tokens: usize,
    pad_run: usize,
    reader: Box<dyn super::format::Reader>,
    blocks: super::messages::Blocks,
    answer: super::generate::Answer,
    prefilled: bool,
    arrived_at: Instant,
    started_tg: Option<Instant>,
    tok_s_ema: f64,
    can_cache: bool,
}

fn write_sse_head(s: &mut std::net::TcpStream, slot_id: u64) -> std::io::Result<()> {
    use std::io::Write;
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Keyhole-Slot-Id: {slot_id}\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
}

fn write_sse_chunk(s: &mut std::net::TcpStream, payload: &str) -> std::io::Result<()> {
    use std::io::Write;
    s.write_all(super::http::chunked(payload).as_bytes())
}

fn write_sse_event(
    ls: &mut LiveSlot,
    model_name: &str,
    start: u32,
    ev: &super::conversation::Event,
) -> std::io::Result<()> {
    use super::conversation::Event;
    match ev {
        Event::Reasoning(t) => ls.answer.reasoning.push_str(t),
        Event::Content(t) => ls.answer.content.push_str(t),
        Event::Call(name) => ls.answer.calls.push(super::conversation::Call {
            name: name.clone(),
            arguments: String::new(),
        }),
        Event::Arguments(t) => {
            if let Some(last) = ls.answer.calls.last_mut() {
                last.arguments.push_str(t);
            }
        }
    }
    if !ls.stream {
        return Ok(());
    }
    match ls.api {
        super::Api::Chat => {
            let delta = match ev {
                Event::Reasoning(t) => object([("reasoning_content", t.as_str().into())]),
                Event::Content(t) => object([("content", t.as_str().into())]),
                Event::Call(name) => {
                    let idx = ls.answer.calls.len().saturating_sub(1);
                    let cid = super::call_id(ls.api, start, ls.served_n, idx);
                    object([(
                        "tool_calls",
                        Json::Array(vec![object([
                            ("index", idx.into()),
                            ("id", cid.into()),
                            ("type", "function".into()),
                            (
                                "function",
                                object([("name", name.as_str().into()), ("arguments", "".into())]),
                            ),
                        ])]),
                    )])
                }
                Event::Arguments(t) => {
                    let idx = ls.answer.calls.len().saturating_sub(1);
                    object([(
                        "tool_calls",
                        Json::Array(vec![object([
                            ("index", idx.into()),
                            ("function", object([("arguments", t.as_str().into())])),
                        ])]),
                    )])
                }
            };
            let chunk = object([
                ("id", ls.req_id.as_str().into()),
                ("object", "chat.completion.chunk".into()),
                ("created", ls.created.into()),
                ("model", model_name.into()),
                (
                    "choices",
                    Json::Array(vec![object([
                        ("index", 0usize.into()),
                        ("delta", delta),
                        ("finish_reason", Json::Null),
                    ])]),
                ),
            ]);
            write_sse_chunk(&mut ls.sock, &format!("data: {chunk}\n\n"))
        }
        super::Api::Messages => {
            let idx = ls.answer.calls.len().saturating_sub(1);
            let cid = super::call_id(ls.api, start, ls.served_n, idx);
            for payload in ls.blocks.push(ev, &cid) {
                let kind = match payload.get("type").and_then(|v| match v {
                    Json::String(s) => Some(s.as_str()),
                    _ => None,
                }) {
                    Some(k) => k,
                    None => "content_block_delta",
                };
                write_sse_chunk(&mut ls.sock, &format!("event: {kind}\ndata: {payload}\n\n"))?;
            }
            Ok(())
        }
    }
}

fn write_slot_finish(ls: &mut LiveSlot, model_name: &str, start: u32, reason: &str) {
    use std::io::Write;
    let tail = ls.reader.rest();
    for ev in &tail {
        let _ = write_sse_event(ls, model_name, start, ev);
    }
    let final_reason = if !ls.answer.calls.is_empty() && reason == "stop" {
        "tool_calls"
    } else {
        reason
    };
    if ls.stream {
        match ls.api {
            super::Api::Chat => {
                let chunk = object([
                    ("id", ls.req_id.as_str().into()),
                    ("object", "chat.completion.chunk".into()),
                    ("created", ls.created.into()),
                    ("model", model_name.into()),
                    (
                        "choices",
                        Json::Array(vec![object([
                            ("index", 0usize.into()),
                            ("delta", object([])),
                            ("finish_reason", final_reason.into()),
                        ])]),
                    ),
                ]);
                let _ = write_sse_chunk(&mut ls.sock, &format!("data: {chunk}\n\ndata: [DONE]\n\n"));
                let _ = ls.sock.write_all(b"0\r\n\r\n");
            }
            super::Api::Messages => {
                for ev in ls.blocks.close() {
                    let kind = match ev.get("type").and_then(|v| match v {
                        Json::String(s) => Some(s.as_str()),
                        _ => None,
                    }) {
                        Some(k) => k,
                        None => "content_block_stop",
                    };
                    let _ = write_sse_chunk(&mut ls.sock, &format!("event: {kind}\ndata: {ev}\n\n"));
                }
                let stop_reason = match final_reason {
                    "length" => "max_tokens",
                    "tool_calls" => "tool_use",
                    _ => "end_turn",
                };
                let delta_ev = object([
                    ("type", "message_delta".into()),
                    (
                        "delta",
                        object([
                            ("stop_reason", stop_reason.into()),
                            ("stop_sequence", Json::Null),
                        ]),
                    ),
                    (
                        "usage",
                        object([
                            ("input_tokens", ls.prompt.len().saturating_sub(ls.kept_tokens).into()),
                            ("output_tokens", ls.generated.into()),
                            ("cache_read_input_tokens", ls.kept_tokens.into()),
                        ]),
                    ),
                ]);
                let _ = write_sse_chunk(
                    &mut ls.sock,
                    &format!(
                        "event: message_delta\ndata: {delta_ev}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
                    ),
                );
                let _ = ls.sock.write_all(b"0\r\n\r\n");
            }
        }
    } else {
        let body = match ls.api {
            super::Api::Chat => {
                let mut msg_fields = vec![
                    ("role", Json::from("assistant")),
                    ("content", ls.answer.content.as_str().into()),
                ];
                if !ls.answer.reasoning.is_empty() {
                    msg_fields.push(("reasoning_content", ls.answer.reasoning.as_str().into()));
                }
                if !ls.answer.calls.is_empty() {
                    let calls: Vec<Json> = ls
                        .answer
                        .calls
                        .iter()
                        .enumerate()
                        .map(|(k, c)| {
                            object([
                                ("id", super::call_id(ls.api, start, ls.served_n, k).into()),
                                ("type", "function".into()),
                                (
                                    "function",
                                    object([
                                        ("name", c.name.as_str().into()),
                                        ("arguments", c.arguments.as_str().into()),
                                    ]),
                                ),
                            ])
                        })
                        .collect();
                    msg_fields.push(("tool_calls", Json::Array(calls)));
                }
                object([
                    ("id", ls.req_id.as_str().into()),
                    ("object", "chat.completion".into()),
                    ("created", ls.created.into()),
                    ("model", model_name.into()),
                    (
                        "choices",
                        Json::Array(vec![object([
                            ("index", 0usize.into()),
                            ("message", Json::Object(msg_fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())),
                            ("finish_reason", final_reason.into()),
                        ])]),
                    ),
                    (
                        "usage",
                        object([
                            ("prompt_tokens", ls.prompt.len().into()),
                            ("completion_tokens", ls.generated.into()),
                            ("total_tokens", (ls.prompt.len() + ls.generated).into()),
                            (
                                "prompt_tokens_details",
                                object([("cached_tokens", ls.kept_tokens.into())]),
                            ),
                        ]),
                    ),
                ])
            }
            super::Api::Messages => {
                let stop_reason = match final_reason {
                    "length" => "max_tokens",
                    "tool_calls" => "tool_use",
                    _ => "end_turn",
                };
                object([
                    ("id", ls.req_id.as_str().into()),
                    ("type", "message".into()),
                    ("role", "assistant".into()),
                    ("model", model_name.into()),
                    ("content", super::messages::content(&ls.answer, start, ls.served_n)),
                    ("stop_reason", stop_reason.into()),
                    (
                        "usage",
                        object([
                            ("input_tokens", ls.prompt.len().saturating_sub(ls.kept_tokens).into()),
                            ("output_tokens", ls.generated.into()),
                            ("cache_read_input_tokens", ls.kept_tokens.into()),
                        ]),
                    ),
                ])
            }
        };
        let extra = format!("X-Keyhole-Slot-Id: {}\r\n", ls.id);
        let _ = super::http::reply_with(&ls.sock, 200, &extra, &body.to_string(), false);
    }
}

impl super::Server {
    /// Continuous multi-slot HTTP/SSE loop enabled when `KEYHOLE_AGENTS >= 2` on a model that
    /// reports `supports_multislot() == true` (currently `qwen4`). Keeps `GET /v1/slots`,
    /// `POST /v1/slots/{id}/cancel`, `POST /v1/slots/{id}/park`, `X-Keyhole-*` hints, per-slot
    /// exact prefix caching, full `Format::reader` SSE (`thinking_delta` / `text_delta` /
    /// `tool_use`), and per-slot disconnect isolation live across concurrent clients.
    pub(super) fn run_concurrent(&mut self, door: super::door::Door) -> std::io::Result<()> {
        let n_slots = self.m.multislot_slots();
        let ctx = self.m.ctx();
        let layout = slot_layout_env(ctx, n_slots);
        let main_max_ctx = layout[0].1;
        let sub_max_ctx = layout.get(1).unwrap_or(&layout[0]).1;
        let can_draft = self.m.multislot_can_draft_main();
        let main_d: usize = if can_draft {
            std::env::var("KEYHOLE_MS_D")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map_or(1, |d| d.min(1))
        } else {
            0
        };
        let use_verify = can_draft && main_d > 0;
        let aside_slot: Option<usize> = if n_slots >= 3 && std::env::var("KEYHOLE_ASIDE_SLOT").ok().as_deref() != Some("0") {
            Some(n_slots - 1)
        } else {
            None
        };
        let sub_slots_count = n_slots.saturating_sub(1 + usize::from(aside_slot.is_some()));
        let pad_tok = self.m.vocab().saturating_sub(1) as u32;
        let mut free_slots: Vec<usize> = (0..n_slots).rev().collect();
        let mut slot_cache: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
        let mut active: Vec<LiveSlot> = Vec::with_capacity(n_slots);
        let mut waiting_aside: Vec<super::door::Asked> = Vec::new();
        let mut next_id: u64 = 1;
        let mut last_snap = Instant::now();
        let mut agg_ema = 0.0f64;
        let default_pp_chunk = if self.m.rounds() { 512 } else { 256 };
        let pp_chunk_tg: usize = std::env::var("KEYHOLE_MS_PP_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_pp_chunk);
        let pp_log = std::env::var_os("KEYHOLE_MS_PP_LOG").is_some_and(|v| v == "1");
        let stops = self.format.stops(&self.tok);
        let coalesce = DEFAULT_COALESCE_FAST;

        let push_snap = |slots_reg: &SlotRegistry, m: &dyn crate::model::Model, active: &[LiveSlot], agg_tok_s: f64| {
            let infos: Vec<SlotInfo> = active
                .iter()
                .map(|ls| {
                    let role = if ls.hints.ephemeral && ls.parent_id.is_some() {
                        "side"
                    } else if ls.hints.ephemeral || ls.slot != 0 {
                        "sub"
                    } else {
                        "main"
                    };
                    let state = if ls.prefilled { "writing" } else { "reading" };
                    let tok_s = if ls.tok_s_ema > 0.0 {
                        ls.tok_s_ema
                    } else {
                        ls.started_tg
                            .map_or(0.0, |t0| ls.generated as f64 / t0.elapsed().as_secs_f64().max(1e-3))
                    };
                    let raw_pos = m.multislot_slot_pos(ls.slot).unwrap_or(ls.prompt.len());
                    let pos = raw_pos.saturating_sub(ls.cow_tokens);
                    SlotInfo {
                        id: ls.id,
                        role: role.to_string(),
                        state: state.to_string(),
                        pos,
                        max_ctx: ls.cap,
                        tok_s,
                        parent_id: ls.parent_id,
                        cow_tokens: ls.cow_tokens,
                        lookup_hits: 0,
                        eta_s: 0.0,
                        reason: String::new(),
                    }
                })
                .collect();
            slots_reg.update(SlotSnapshot {
                agg_tok_s,
                solo_ref_tok_s: 0.0,
                vram_experts_pct: 0.0,
                vram_slots_mb: 0.0,
                ctx,
                main_max_ctx,
                sub_max_ctx,
                n_slots,
                sub_slots: sub_slots_count,
                aside_slots: usize::from(aside_slot.is_some()),
                slots: infos,
            });
        };

        let release_slot = |free_slots: &mut Vec<usize>, slot_cache: &mut [Vec<u32>], ls: LiveSlot, keep_cache: bool| {
            if keep_cache && ls.can_cache && !ls.hints.ephemeral && ls.parent_id.is_none() {
                slot_cache[ls.slot] = ls.history;
            } else {
                slot_cache[ls.slot].clear();
            }
            free_slots.push(ls.slot);
        };

        let sub_desc = if sub_slots_count > 0 {
            format!(", sub={}x{}", layout[1].1, sub_slots_count)
        } else {
            String::new()
        };
        let aside_desc = aside_slot.map_or(String::new(), |a| format!(", aside={} (slot {a})", layout[a].1));
        let mtp_desc = if use_verify { format!(", main MTP d={main_d}") } else { String::new() };
        eprintln!("  multi-agent concurrent loop: {n_slots} slots [main={}{sub_desc}{aside_desc}]{mtp_desc} (GET /v1/slots)", layout[0].1);
        // Publish initial snapshot immediately so `/v1/slots` exposes `ctx`/`main_max_ctx`/`sub_max_ctx` before request 1.
        push_snap(door.slots(), &*self.m, &active, 0.0);
        loop {
            // Drain external cancel/park actions requested via POST /v1/slots/{id}/cancel|park.
            for (id, _action) in door.slots().drain_actions() {
                if let Some(idx) = active.iter().position(|ls| ls.id == id) {
                    let mut ls = active.remove(idx);
                    write_slot_finish(&mut ls, &self.name, self.start, "stop");
                    release_slot(&mut free_slots, &mut slot_cache, ls, false);
                }
            }
            debug_assert_eq!(free_slots.len() + active.len(), n_slots, "concurrent slot leak detected");

            // Pull waiting HTTP requests without blocking when slots are active.
            // Prioritize any deferred aside request once slot 0 has committed its deferred DeltaNet state.
            let slot0_clean = !active.iter().any(|x| x.slot == 0) || self.m.multislot_slot_prev_acc(0) == 0;
            let incoming = if !waiting_aside.is_empty() && slot0_clean {
                Some(waiting_aside.remove(0))
            } else if active.is_empty() {
                door.set_busy(false);
                Some(door.next())
            } else {
                door.try_next()
            };
            if let Some(asked) = incoming {
                door.set_busy(true);
                match asked.to {
                    super::door::To::Count => {
                        let client = asked.client();
                        let _ = self.count_tokens(&client, &asked.body);
                        continue;
                    }
                    super::door::To::Forget => {
                        let (status, said) = self.forget(&asked.body);
                        let _ = super::http::reply(&asked.s, status, &said);
                        continue;
                    }
                    super::door::To::Saved => {
                        let (status, said) = self.saved(&asked.body);
                        let _ = super::http::reply(&asked.s, status, &said);
                        continue;
                    }
                    super::door::To::Chat | super::door::To::Messages => {
                        let api = if asked.to == super::door::To::Chat { super::Api::Chat } else { super::Api::Messages };
                        let client = asked.client();
                        let (b, _) = match self.looked(client.s, &asked.body) {
                            Ok(v) => v,
                            Err(Some((_, msg))) => {
                                let _ = client.refuse(&msg.into());
                                continue;
                            }
                            Err(None) => continue,
                        };
                        if free_slots.is_empty() {
                            let _ = client.refuse(&super::wire::Refusal::new(503, "all concurrent agent slots are busy"));
                            continue;
                        }
                        let is_aside = asked.hints.aside;
                        let is_sub = !is_aside && (asked.hints.ephemeral || asked.hints.parent.is_some() || asked.hints.priority == Priority::Low);
                        // Slot policy:
                        // - `slot 0` is reserved for main when `n_slots >= 2` (never starved by sub-agents or aside).
                        // - `aside_slot` (`n_slots - 1`, when `n_slots >= 3`) is reserved for `X-Keyhole-Aside: 1`
                        //   so side questions stay instantly available even when main + all sub-agents are busy.
                        let slot_allowed = |s: usize| -> bool {
                            if n_slots == 1 {
                                true
                            } else if is_aside {
                                s != 0
                            } else if is_sub {
                                s != 0 && Some(s) != aside_slot
                            } else {
                                Some(s) != aside_slot
                            }
                        };
                        let has_eligible = free_slots.iter().any(|&s| slot_allowed(s));
                        if !has_eligible {
                            let msg = if is_aside {
                                "side-question slot is busy"
                            } else if is_sub {
                                "all sub-agent slots are busy (slot 0 and aside slot are reserved)"
                            } else {
                                "all concurrent agent slots are busy"
                            };
                            let _ = client.refuse(&super::wire::Refusal::new(503, msg));
                            continue;
                        }
                        let render = if api == super::Api::Chat {
                            super::request::prompt
                        } else {
                            super::messages::prompt
                        };
                        // Choose the best free slot BEFORE `judged` so main keeps its larger asymmetric window
                        // and sub-agents stay strictly inside compact slots while leaving `aside_slot` open.
                        let pre_parsed = match self.read(&b, render) {
                            Ok(v) => v,
                            Err(why) => {
                                let _ = client.refuse(&why);
                                continue;
                            }
                        };
                        let prompt_len = pre_parsed.prompt.len();
                        let best_pos = free_slots
                            .iter()
                            .enumerate()
                            .filter(|(_, &s)| slot_allowed(s))
                            .max_by_key(|(_, &s)| {
                                let (_, sc) = layout[s];
                                let fits = prompt_len < sc;
                                let c = &slot_cache[s];
                                let prefix = if !is_sub && !is_aside
                                    && !c.is_empty()
                                    && c.len() < prompt_len
                                    && pre_parsed.prompt.starts_with(c)
                                    && self.m.multislot_slot_pos(s) == Some(c.len())
                                {
                                    c.len()
                                } else {
                                    0
                                };
                                let role_rank = if is_aside {
                                    if Some(s) == aside_slot { 3 } else { 1 }
                                } else if is_sub {
                                    if s != 0 { 2 } else { 0 }
                                } else {
                                    if s == 0 { 2 } else { 1 }
                                };
                                (fits as usize, role_rank, prefix, sc)
                            })
                            .map(|(idx, _)| idx)
                            .unwrap();
                        let chosen_slot = free_slots[best_pos];
                        let (base_pos, raw_cap) = layout[chosen_slot];
                        let cap = asked.hints.max_ctx.map_or(raw_cap, |m| m.min(raw_cap)) & !3;
                        let judge_cap = if asked.hints.fork == ForkMode::Live && asked.hints.parent.is_some() {
                            ctx
                        } else {
                            cap
                        };
                        let r = match super::request::judged(api, Ok(pre_parsed), &b, &self.tok, judge_cap) {
                            Ok(v) => v,
                            Err((_, why)) => {
                                let _ = client.refuse(&why);
                                continue;
                            }
                        };
                        // If a live-fork aside arrives while `slot 0` is mid-MTP with uncommitted deferred DeltaNet state,
                        // hold it for ~1 tick BEFORE removing a free slot from `free_slots` (suppressing main's draft
                        // for that single step) so the fork hits O(1) CoW cleanly with zero slot leak.
                        if asked.hints.aside
                            && asked.hints.fork == ForkMode::Live
                            && active.iter().any(|x| x.slot == 0)
                            && self.m.multislot_slot_prev_acc(0) > 0
                        {
                            waiting_aside.push(asked);
                            continue;
                        }
                        let slot = free_slots.swap_remove(best_pos);
                        let id = next_id;
                        next_id += 1;
                        self.served += 1;
                        let served_n = self.served;
                        let req_id = super::request_id(api, self.start, served_n);
                        let created = super::http::now();

                        // 1. Live CoW KV fork from an active parent OR idle cached slot 0 when prefix matches exactly.
                        let aside_delta_prompt: Option<Vec<(String, String)>> = b.get("keyhole_aside_delta").and_then(|v| match v {
                            Json::Array(arr) => {
                                let mut out = Vec::with_capacity(arr.len());
                                for item in arr {
                                    let role = item.get("role").and_then(Json::str).unwrap_or("user");
                                    let text = item.get("text").and_then(Json::str).unwrap_or("");
                                    if !text.is_empty() {
                                        out.push((role.to_string(), text.to_string()));
                                    }
                                }
                                (!out.is_empty()).then_some(out)
                            }
                            _ => None,
                        });
                        let encode_aside_delta = |tok: &crate::tokenizer::Tokenizer, parent_active: bool, turns: &[(String, String)], max_len: usize| -> Vec<u32> {
                            // Keep position-0 system prompt untouched for O(1) CoW KV sharing; append a native
                            // ChatML `system` turn (supported mid-conversation by Qwen4) so the model answers
                            // read-only without resuming the main chat's tool loop or flagging prompt injection,
                            // and close thinking cleanly so Qwen4 replies directly in `State::Content`.
                            const ASIDE_SYS: &str = "<|im_start|>system\nTu es un chat annexe en lecture seule, sans aucun outil disponible. Ne poursuis pas, ne vérifies pas et ne reprends pas les actions du fil principal. Réponds directement et brièvement à la question de l'utilisateur en te basant uniquement sur ce qui est déjà dans la conversation.<|im_end|>\n";
                            const ASIDE_HEAD_ACTIVE: &str = "\n</think>\n<|im_end|>\n";
                            const ASIDE_HEAD_IDLE: &str = "\n";
                            const ASIDE_OPEN: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
                            let mut body = Vec::new();
                            for (role, text) in turns {
                                let rname = if role == "assistant" { "assistant" } else { "user" };
                                body.extend(tok.encode(&format!("<|im_start|>{rname}\n")));
                                body.extend(tok.encode_text(text));
                                body.extend(tok.encode("<|im_end|>\n"));
                            }
                            let head = tok.encode(if parent_active { ASIDE_HEAD_ACTIVE } else { ASIDE_HEAD_IDLE });
                            let sys_turn = tok.encode(ASIDE_SYS);
                            let open = tok.encode(ASIDE_OPEN);
                            let fixed = head.len() + sys_turn.len() + open.len();
                            let mut toks = Vec::with_capacity(fixed + body.len());
                            toks.extend_from_slice(&head);
                            toks.extend_from_slice(&sys_turn);
                            if fixed + body.len() > max_len && max_len > fixed + 64 {
                                let room = max_len - fixed - 16;
                                let start = body.len().saturating_sub(room);
                                toks.extend_from_slice(&body[start..]);
                            } else {
                                toks.extend_from_slice(&body);
                            }
                            toks.extend_from_slice(&open);
                            toks
                        };
                        let mut parent_id = None;
                        let mut cow_tokens = 0usize;
                        let mut kept_tokens = 0usize;
                        let mut delta_start = 0usize;
                        let mut override_delta: Option<Vec<u32>> = None;
                        let mut parent_history_opt: Option<Vec<u32>> = None;
                        if asked.hints.fork == ForkMode::Live {
                            if let Some(pref) = asked.hints.parent.as_deref() {
                                let parent = if pref == "active" {
                                    active.iter().find(|x| x.slot == 0).or_else(|| active.first())
                                } else {
                                    pref.parse::<u64>().ok().and_then(|pid| active.iter().find(|x| x.id == pid))
                                };
                                if let Some(p) = parent {
                                    let p_pos = self.m.multislot_slot_pos(p.slot).unwrap_or(0);
                                    if p_pos == p.prompt.len()
                                        && p.prompt.len() <= r.prompt.len()
                                        && r.prompt.starts_with(&p.prompt)
                                        && r.prompt.len().saturating_sub(p_pos) < cap
                                        && self.m.multislot_fork_slot_live(p.slot, slot, base_pos, cap).is_ok()
                                    {
                                        parent_id = Some(p.id);
                                        cow_tokens = p_pos;
                                        kept_tokens = p_pos;
                                        delta_start = p_pos;
                                    } else if let Some(turns) = aside_delta_prompt.as_deref() {
                                        if p_pos > 0
                                            && self.m.multislot_slot_prev_acc(p.slot) == 0
                                            && self.m.multislot_fork_slot_live(p.slot, slot, base_pos, cap).is_ok()
                                        {
                                            let dt = encode_aside_delta(&self.tok, true, turns, cap.saturating_sub(16));
                                            parent_id = Some(p.id);
                                            cow_tokens = p_pos;
                                            kept_tokens = p_pos;
                                            parent_history_opt = Some(p.history.clone());
                                            override_delta = Some(dt);
                                        }
                                    }
                                } else if pref == "active" && slot != 0 && free_slots.contains(&0) {
                                    let c0 = &slot_cache[0];
                                    if !c0.is_empty() && self.m.multislot_slot_pos(0) == Some(c0.len()) {
                                        if c0.len() <= r.prompt.len()
                                            && r.prompt.starts_with(c0)
                                            && r.prompt.len().saturating_sub(c0.len()) < cap
                                            && self.m.multislot_fork_slot_live(0, slot, base_pos, cap).is_ok()
                                        {
                                            parent_id = Some(0);
                                            cow_tokens = c0.len();
                                            kept_tokens = c0.len();
                                            delta_start = c0.len();
                                        } else if let Some(turns) = aside_delta_prompt.as_deref() {
                                            if self.m.multislot_fork_slot_live(0, slot, base_pos, cap).is_ok() {
                                                let dt = encode_aside_delta(&self.tok, false, turns, cap.saturating_sub(16));
                                                parent_id = Some(0);
                                                cow_tokens = c0.len();
                                                kept_tokens = c0.len();
                                                parent_history_opt = Some(c0.clone());
                                                override_delta = Some(dt);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // 2. Otherwise reuse this slot's exact KV prefix cache if r.prompt strictly extends it!
                        if parent_id.is_none() {
                            if r.prompt.len() >= cap {
                                let (status, msg) = if asked.hints.aside && asked.hints.fork == ForkMode::Live {
                                    (409, "no live parent prefix cached for shared chat".to_string())
                                } else {
                                    (400, format!("prompt ({}) exceeds slot max_ctx ({cap})", r.prompt.len()))
                                };
                                let _ = client.refuse(&super::wire::Refusal::new(status, msg));
                                free_slots.push(slot);
                                continue;
                            }
                            let cached = &slot_cache[slot];
                            if !cached.is_empty()
                                && cached.len() < r.prompt.len()
                                && r.prompt.starts_with(cached)
                                && self.m.multislot_slot_pos(slot) == Some(cached.len())
                            {
                                kept_tokens = cached.len();
                                delta_start = cached.len();
                            } else if slot == 0 && active.iter().any(|x| x.cow_tokens > 0) {
                                // A live-forked child still reads slot 0's immutable KV prefix [0..cow_tokens).
                                let _ = client.refuse(&super::wire::Refusal::new(503, "main slot prefix is pinned by a live fork"));
                                free_slots.push(slot);
                                continue;
                            } else {
                                slot_cache[slot].clear();
                                if let Err(e) = self.m.multislot_reset_slot(slot, base_pos, cap) {
                                    eprintln!("multislot reset failed for slot {slot}: {e}");
                                    free_slots.push(slot);
                                    continue;
                                }
                            }
                        }
                        let mut sock = asked.s;
                        if r.stream {
                            // `door::beside` may already have opened a chunked SSE stream (with keep-alive pings)
                            // while this request waited >= PATIENCE (2s); never write a second HTTP header into it.
                            if !asked.streams && write_sse_head(&mut sock, id).is_err() {
                                free_slots.push(slot);
                                continue;
                            }
                            if api == super::Api::Messages {
                                let ms = object([
                                    ("type", "message_start".into()),
                                    (
                                        "message",
                                        object([
                                            ("id", req_id.as_str().into()),
                                            ("type", "message".into()),
                                            ("role", "assistant".into()),
                                            ("model", self.name.as_str().into()),
                                            ("content", Json::Array(vec![])),
                                            ("stop_reason", Json::Null),
                                            (
                                                "usage",
                                                object([
                                                    ("input_tokens", r.prompt.len().saturating_sub(kept_tokens).into()),
                                                    ("output_tokens", 0usize.into()),
                                                    ("cache_read_input_tokens", kept_tokens.into()),
                                                ]),
                                            ),
                                        ]),
                                    ),
                                ]);
                                if write_sse_chunk(&mut sock, &format!("event: message_start\ndata: {ms}\n\n")).is_err() {
                                    free_slots.push(slot);
                                    continue;
                                }
                            }
                        }
                        let is_aside_delta = override_delta.is_some();
                        let (prompt_full, pending_pp) = if let Some(dt) = override_delta {
                            let mut full = parent_history_opt.unwrap_or_default();
                            full.extend_from_slice(&dt);
                            (full, dt)
                        } else {
                            let pp = if delta_start < r.prompt.len() {
                                r.prompt[delta_start..].to_vec()
                            } else {
                                vec![]
                            };
                            (r.prompt, pp)
                        };
                        // Always bound max_tokens against the FULL logical prompt length (not pending_pp),
                        // otherwise KV cache reuse could let a slot step past `cap`.
                        let used_private = if parent_id.is_some() { pending_pp.len() } else { prompt_full.len() };
                        let max_tokens = r.limit.min(cap.saturating_sub(used_private).max(1));
                        let reader = if is_aside_delta {
                            self.format.reader(&self.tok, &[], &prompt_full)
                        } else {
                            self.format.reader(&self.tok, &r.tools, &prompt_full)
                        };
                        let history = prompt_full.clone();
                        active.push(LiveSlot {
                            id,
                            slot,
                            api,
                            stream: r.stream,
                            sock,
                            req_id,
                            served_n,
                            created,
                            hints: asked.hints,
                            parent_id,
                            cow_tokens,
                            kept_tokens,
                            base_pos,
                            cap,
                            prompt: prompt_full,
                            history,
                            pending_pp,
                            last_token: None,
                            main_draft: None,
                            main_pos_before: 0,
                            generated: 0,
                            max_tokens,
                            pad_run: 0,
                            reader,
                            blocks: super::messages::Blocks::default(),
                            answer: super::generate::Answer::default(),
                            prefilled: false,
                            arrived_at: Instant::now(),
                            started_tg: None,
                            tok_s_ema: 0.0,
                            can_cache: true,
                        });
                        continue;
                    }
                }
            }

            if active.is_empty() {
                push_snap(door.slots(), &*self.m, &active, 0.0);
                continue;
            }

            // Coalesced PP flush when no TG slots are running, or coalesce window elapsed.
            // When TG slots are active and `KEYHOLE_MS_PP_CHUNK > 0`, cap each slice per tick
            // so `main` keeps streaming tokens between PP slices instead of stalling for seconds.
            let has_tg = active.iter().any(|ls| ls.prefilled);
            let flush_pp = active.iter().any(|ls| {
                !ls.prefilled && (!has_tg || ls.arrived_at.elapsed() >= coalesce)
            });
            if flush_pp {
                let mut budget = if has_tg && pp_chunk_tg > 0 { pp_chunk_tg } else { usize::MAX };
                let mut pp_slots = Vec::new();
                let mut pp_slices: Vec<&[u32]> = Vec::new();
                let mut pp_cuts: Vec<(usize, usize)> = Vec::new();
                let mut pp_toks = 0usize;
                for (i, ls) in active.iter().enumerate() {
                    if !ls.prefilled {
                        let rem = ls.pending_pp.len().saturating_sub(1);
                        if rem == 0 {
                            pp_cuts.push((i, 0));
                            continue;
                        }
                        if budget == 0 {
                            continue;
                        }
                        let take = rem.min(budget);
                        pp_slots.push(ls.slot);
                        pp_slices.push(&ls.pending_pp[..take]);
                        pp_cuts.push((i, take));
                        pp_toks += take;
                        budget = budget.saturating_sub(take);
                    }
                }
                if !pp_slots.is_empty() {
                    let t_pp = Instant::now();
                    if let Err(e) = self.m.multislot_prefill(&pp_slots, &pp_slices) {
                        eprintln!("multislot prefill failed: {e}");
                        for &(i, _) in pp_cuts.iter().rev() {
                            let ls = active.remove(i);
                            release_slot(&mut free_slots, &mut slot_cache, ls, false);
                        }
                        continue;
                    }
                    if pp_log {
                        let ms = t_pp.elapsed().as_secs_f64() * 1e3;
                        eprintln!("  ms_pp: {} slot(s), {pp_toks} tok in {ms:.1} ms ({:.1} tok/s), has_tg={has_tg}", pp_slots.len(), pp_toks as f64 / (ms / 1e3).max(1e-6));
                    }
                }
                for (i, taken) in pp_cuts {
                    let ls = &mut active[i];
                    if taken > 0 {
                        ls.pending_pp.drain(..taken);
                    }
                    if ls.pending_pp.len() <= 1 {
                        ls.last_token = ls.pending_pp.last().copied().or_else(|| ls.prompt.last().copied());
                        ls.main_draft = None;
                        ls.main_pos_before = self.m.multislot_slot_pos(ls.slot).unwrap_or(ls.prompt.len().saturating_sub(1));
                        ls.pending_pp.clear();
                        ls.prefilled = true;
                        ls.started_tg = Some(Instant::now());
                    }
                }
            }

            // Lockstep TG step across all prefilled slots (sorted by physical slot so `slot 0` is always row 0).
            let mut tg_indices: Vec<usize> = active
                .iter()
                .enumerate()
                .filter_map(|(i, ls)| (ls.prefilled && ls.last_token.is_some()).then_some(i))
                .collect();
            if tg_indices.is_empty() {
                continue;
            }
            tg_indices.sort_by_key(|&i| active[i].slot);
            let tg_slots: Vec<usize> = tg_indices.iter().map(|&i| active[i].slot).collect();
            let main_first = use_verify && tg_slots[0] == 0;
            let main_draft_sent = if main_first && waiting_aside.is_empty() {
                let ls0 = &active[tg_indices[0]];
                if ls0.generated + 1 < ls0.max_tokens { ls0.main_draft } else { None }
            } else {
                None
            };
            let t_step = Instant::now();
            let (verify_ids, mut step_bufs) = if use_verify && tg_slots.len() <= 4 && tg_slots.iter().all(|&s| s < 4) {
                let mut bufs: Vec<Vec<u32>> = Vec::with_capacity(tg_indices.len());
                for (k, &i) in tg_indices.iter().enumerate() {
                    let tok = active[i].last_token.unwrap();
                    if k == 0 && main_first {
                        if let Some(d1) = main_draft_sent {
                            bufs.push(vec![tok, d1]);
                            continue;
                        }
                    }
                    bufs.push(vec![tok]);
                }
                let refs: Vec<&[u32]> = bufs.iter().map(|v| v.as_slice()).collect();
                match self.m.multislot_verify_argmax(&tg_slots, &refs) {
                    Ok(v) => (v, bufs),
                    Err(e) => {
                        eprintln!("multislot verify failed: {e}");
                        for &i in tg_indices.iter().rev() {
                            let ls = active.remove(i);
                            release_slot(&mut free_slots, &mut slot_cache, ls, false);
                        }
                        continue;
                    }
                }
            } else {
                let tg_toks: Vec<u32> = tg_indices.iter().map(|&i| active[i].last_token.unwrap()).collect();
                let bufs: Vec<Vec<u32>> = tg_toks.iter().map(|&t| vec![t]).collect();
                match self.m.multislot_step_argmax(&tg_slots, &tg_toks) {
                    Ok(v) => (v, bufs),
                    Err(e) => {
                        eprintln!("multislot step failed: {e}");
                        for &i in tg_indices.iter().rev() {
                            let ls = active.remove(i);
                            release_slot(&mut free_slots, &mut slot_cache, ls, false);
                        }
                        continue;
                    }
                }
            };
            let did_verify = use_verify && tg_slots.len() <= 4 && tg_slots.iter().all(|&s| s < 4);
            let mut emitted_total = 0usize;
            let mut emitted_vec: Vec<(usize, usize)> = Vec::with_capacity(tg_indices.len());
            let mut off = 0usize;
            let mut draft_next_main: Option<(usize, usize, Vec<u32>, u32)> = None;
            let mut done = Vec::new();
            let mut flush_slot0: Option<(usize, u32)> = None;

            for (pos_k, &i) in tg_indices.iter().enumerate() {
                let buf = std::mem::take(&mut step_bufs[pos_k]);
                let is_main = pos_k == 0 && main_first && did_verify;
                let draft_sent = if is_main && buf.len() > 1 { Some(buf[1]) } else { None };
                let (accepted, next_tok) = if let Some(d1) = draft_sent {
                    if verify_ids[off] == d1 {
                        (vec![buf[0], d1], verify_ids[off + 1])
                    } else {
                        (vec![buf[0]], verify_ids[off])
                    }
                } else {
                    (vec![buf[0]], verify_ids[off])
                };
                off += buf.len();

                if did_verify {
                    self.m.multislot_commit(active[i].slot, &accepted);
                }
                let ls = &mut active[i];
                let mut finish_reason: Option<Option<&'static str>> = None;
                let mut emitted_for_ls = 0usize;
                let mut pushed_draft = false;

                // Emit any accepted draft token first, then `next_tok`.
                let to_emit: Vec<(u32, bool)> = if accepted.len() > 1 {
                    vec![(accepted[1], true), (next_tok, false)]
                } else {
                    vec![(next_tok, false)]
                };
                for (tok, is_draft) in to_emit {
                    if tok == pad_tok {
                        ls.pad_run += 1;
                        if ls.pad_run >= 3 {
                            eprintln!(
                                "warning: slot #{} (phys={}, base={}, cap={}, pos={}, prompt={}, kept={}, count={}) hit repeated PAD token {tok}; stopping slot cleanly",
                                ls.id, ls.slot, ls.base_pos, ls.cap, ls.history.len(), ls.prompt.len(), ls.kept_tokens, verify_ids.len()
                            );
                            ls.can_cache = false;
                            finish_reason = Some(Some("stop"));
                            break;
                        }
                    } else {
                        ls.pad_run = 0;
                    }
                    let stop = stops.contains(&tok);
                    let events = ls.reader.push(tok, &crate::gguf::bytes(&self.vocab, &[tok]), stop);
                    let mut write_err = false;
                    for ev in &events {
                        if write_sse_event(ls, &self.name, self.start, ev).is_err() {
                            write_err = true;
                            break;
                        }
                    }
                    if write_err {
                        ls.can_cache = false;
                        finish_reason = Some(None);
                        break;
                    }
                    if stop {
                        if is_draft {
                            ls.can_cache = false;
                        } else if is_main && accepted.len() > 1 && ls.history.len() + 1 < ls.cap {
                            // `draft` was accepted & committed; replay deferred DeltaNet state with `tok` to keep slot_cache[0] hot.
                            flush_slot0 = Some((i, tok));
                        } else if is_main && accepted.len() > 1 {
                            ls.can_cache = false;
                        }
                        finish_reason = Some(Some("stop"));
                        break;
                    }
                    ls.generated += 1;
                    emitted_for_ls += 1;
                    if ls.generated >= ls.max_tokens {
                        if is_draft {
                            ls.can_cache = false;
                        } else if is_main && accepted.len() > 1 && ls.history.len() + 1 < ls.cap {
                            flush_slot0 = Some((i, tok));
                        } else if is_main && accepted.len() > 1 {
                            ls.can_cache = false;
                        }
                        finish_reason = Some(Some("length"));
                        break;
                    }
                    ls.history.push(tok);
                    ls.last_token = Some(tok);
                    if is_draft {
                        pushed_draft = true;
                    }
                }
                emitted_total += emitted_for_ls;
                if emitted_for_ls > 0 {
                    emitted_vec.push((i, emitted_for_ls));
                }
                if let Some(reason) = finish_reason {
                    if is_main && pushed_draft && self.m.multislot_slot_prev_acc(0) > 0 && flush_slot0.is_none() {
                        ls.can_cache = false;
                    }
                    done.push((i, reason));
                } else if is_main {
                    let pos_before = ls.main_pos_before;
                    ls.main_pos_before += accepted.len();
                    draft_next_main = Some((i, pos_before, accepted, next_tok));
                }
            }

            // Catch up single-slot MTP Head on slot 0 and draft 1 token for the next pass.
            if let Some((i0, pos_before, accepted0, next0)) = draft_next_main {
                let want = active[i0].generated + 1 < active[i0].max_tokens;
                if want {
                    match self.m.multislot_draft_main(pos_before, &accepted0, next0, 1) {
                        Ok(d) => active[i0].main_draft = d.first().copied(),
                        Err(e) => {
                            eprintln!("multislot_draft_main failed: {e}");
                            active[i0].main_draft = None;
                        }
                    }
                } else {
                    active[i0].main_draft = None;
                }
            }
            if let Some((i0, tok)) = flush_slot0 {
                if self.m.multislot_verify_argmax(&[0], &[&[tok]]).is_ok() {
                    self.m.multislot_commit(0, &[tok]);
                    active[i0].history.push(tok);
                } else {
                    active[i0].can_cache = false;
                }
            }
            let step_secs = t_step.elapsed().as_secs_f64().max(1e-4);
            if emitted_total > 0 {
                let agg_inst = emitted_total as f64 / step_secs;
                agg_ema = if agg_ema == 0.0 { agg_inst } else { agg_ema * 0.8 + agg_inst * 0.2 };
                for (i, n_em) in emitted_vec {
                    let ls = &mut active[i];
                    let inst = n_em as f64 / step_secs;
                    ls.tok_s_ema = if ls.tok_s_ema == 0.0 { inst } else { ls.tok_s_ema * 0.8 + inst * 0.2 };
                }
            }

            // Sort `done` descending by index before `active.remove(i)`.
            done.sort_by(|a, b| b.0.cmp(&a.0));
            for (i, finish) in done {
                let mut ls = active.remove(i);
                let ok = finish.is_some();
                if let Some(reason) = finish {
                    write_slot_finish(&mut ls, &self.name, self.start, reason);
                }
                release_slot(&mut free_slots, &mut slot_cache, ls, ok);
            }

            if last_snap.elapsed() >= Duration::from_millis(250) || active.is_empty() {
                push_snap(door.slots(), &*self.m, &active, agg_ema);
                last_snap = Instant::now();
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

    #[test]
    fn hints_parsing_and_slot_registry_json() {
        let headers = vec![
            ("X-Keyhole-Parent".to_string(), "active".to_string()),
            ("X-Keyhole-Fork".to_string(), "live".to_string()),
            ("X-Keyhole-Ephemeral".to_string(), "1".to_string()),
            ("X-Keyhole-Aside".to_string(), "1".to_string()),
            ("X-Keyhole-Max-Ctx".to_string(), "8192".to_string()),
            ("X-Keyhole-Priority".to_string(), "low".to_string()),
        ];
        let h = KeyholeHints::from_headers(&headers);
        assert_eq!(h.parent.as_deref(), Some("active"));
        assert_eq!(h.fork, ForkMode::Live);
        assert!(h.ephemeral);
        assert!(h.aside);
        assert_eq!(h.max_ctx, Some(8192));
        assert_eq!(h.priority, Priority::Low);

        let reg = SlotRegistry::new();
        reg.update(SlotSnapshot {
            agg_tok_s: 318.0,
            solo_ref_tok_s: 127.0,
            vram_experts_pct: 81.0,
            vram_slots_mb: 191.4,
            ctx: 65536,
            main_max_ctx: 40960,
            sub_max_ctx: 8192,
            n_slots: 4,
            sub_slots: 2,
            aside_slots: 1,
            slots: vec![SlotInfo { id: 7, role: "side".into(), state: "writing".into(), pos: 600, max_ctx: 8192, tok_s: 70.0, parent_id: Some(0), cow_tokens: 14200, lookup_hits: 18, eta_s: 0.0, reason: String::new() }],
        });
        let j = reg.json();
        assert!(j.contains("\"agg_tok_s\":318.00"));
        assert!(j.contains("\"cow_tokens\":14200"));
        assert!(j.contains("\"sub_max_ctx\":8192"));
        assert!(j.contains("\"sub_slots\":2"));
        assert!(j.contains("\"aside_slots\":1"));
        assert!(reg.request_action(7, "cancel"));
        assert!(!reg.request_action(999, "cancel"));
        assert_eq!(reg.drain_actions(), vec![(7, "cancel")]);
    }

    #[test]
    fn asymmetric_slot_layout_aligns_and_protects_main() {
        let l2 = slot_layout(32768, 2);
        assert_eq!(l2, vec![(0, 24576), (24576, 8192)]);

        let l4_32 = slot_layout(32768, 4);
        assert_eq!(l4_32.len(), 4);
        assert!(l4_32[0].1 > l4_32[1].1);
        assert!(l4_32.iter().all(|(b, c)| b % 4 == 0 && c % 4 == 0 && b + c <= 32768));

        let l4_64 = slot_layout(65536, 4);
        assert_eq!(l4_64, vec![(0, 40960), (40960, 8192), (49152, 8192), (57344, 8192)]);

        let l4_64_big = slot_layout_with_cap(65536, 4, 16384);
        assert!(l4_64_big[0].1 >= 65536 / 3);
        assert!(l4_64_big.iter().all(|(b, c)| b % 4 == 0 && c % 4 == 0 && b + c <= 65536));
    }

    #[test]
    fn concurrent_sse_chunked_framing_handles_door_keepalive() {
        use std::io::Read;
        use std::net::TcpListener;
        let decode_chunks = |mut body: &[u8]| -> String {
            let mut out = String::new();
            loop {
                let end = body.windows(2).position(|w| w == b"\r\n").expect("chunk size CRLF");
                let sz_str = std::str::from_utf8(&body[..end]).expect("hex size");
                let sz = usize::from_str_radix(sz_str, 16).expect("valid hex chunk size");
                body = &body[end + 2..];
                if sz == 0 {
                    assert_eq!(body, b"\r\n");
                    break;
                }
                assert!(body.len() >= sz + 2);
                out.push_str(std::str::from_utf8(&body[..sz]).unwrap());
                assert_eq!(&body[sz..sz + 2], b"\r\n");
                body = &body[sz + 2..];
            }
            out
        };
        struct DummyReader;
        impl super::super::format::Reader for DummyReader {
            fn push(&mut self, _: u32, _: &[u8], _: bool) -> Vec<super::super::conversation::Event> { vec![] }
            fn rest(&mut self) -> Vec<super::super::conversation::Event> { vec![] }
            fn thinking(&self) -> bool { false }
            fn answers(&self) -> bool { true }
            fn called(&self) -> bool { false }
            fn cut(&self) -> Option<String> { None }
            fn markup(&self) -> crate::qwen::Markup { crate::qwen::Markup::default() }
        }
        for already_streaming in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let mut client_sock = std::net::TcpStream::connect(addr).unwrap();
            let (mut server_sock, _) = listener.accept().unwrap();
            if already_streaming {
                // Simulate `door::beside` opening the chunked SSE stream and sending a ping after PATIENCE.
                let c = super::super::wire::Client::new(&server_sock, super::super::Api::Messages, false);
                c.stream().unwrap();
                c.alive("waiting").unwrap();
            } else {
                write_sse_head(&mut server_sock, 42).unwrap();
            }
            write_sse_chunk(&mut server_sock, "event: message_start\ndata: {\"type\":\"message_start\"}\n\n").unwrap();
            let mut ls = LiveSlot {
                id: 42,
                slot: 0,
                api: super::super::Api::Messages,
                stream: true,
                sock: server_sock,
                req_id: "msg_test".into(),
                served_n: 1,
                created: 0,
                hints: KeyholeHints::default(),
                parent_id: None,
                cow_tokens: 0,
                kept_tokens: 0,
                base_pos: 0,
                cap: 4096,
                prompt: vec![1, 2],
                history: vec![1, 2],
                pending_pp: vec![],
                last_token: None,
                main_draft: None,
                main_pos_before: 0,
                generated: 1,
                max_tokens: 16,
                pad_run: 0,
                reader: Box::new(DummyReader),
                blocks: super::super::messages::Blocks::default(),
                answer: super::super::generate::Answer::default(),
                prefilled: true,
                arrived_at: Instant::now(),
                started_tg: None,
                tok_s_ema: 0.0,
                can_cache: false,
            };
            write_sse_event(&mut ls, "test", 0, &super::super::conversation::Event::Content("hi".into())).unwrap();
            write_slot_finish(&mut ls, "test", 0, "stop");
            drop(ls);

            let mut raw = Vec::new();
            client_sock.read_to_end(&mut raw).unwrap();
            let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
            let head = std::str::from_utf8(&raw[..split]).unwrap();
            assert!(head.contains("Transfer-Encoding: chunked"));
            assert_eq!(head.matches("HTTP/1.1 200 OK").count(), 1);
            let body = decode_chunks(&raw[split + 4..]);
            assert!(!body.contains("HTTP/1.1 200 OK"));
            assert!(body.contains("message_start"));
            assert!(body.contains("message_stop"));
            if already_streaming {
                assert!(body.contains("event: ping"));
            }
        }
    }
}
