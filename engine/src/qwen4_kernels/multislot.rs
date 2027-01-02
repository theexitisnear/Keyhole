//! Multi-slot lockstep kernels for concurrent agents (`B = N`, extensible to `B > N`):
//! 2-segment KV translation aligned on blocks of 4 (`BLK = 4`), per-slot recurrent state
//! (`dn_state`, `conv_state`, `raw_ring`, `ple_hist`), and exact logical-order tie-breaking
//! in `idx_select`. Built by transforming the single-slot kernel sources so every floating-point
//! reduction and `fma` order matches solo `N = 1` to the bit.

use super::*;

pub const MAX_SLOTS: usize = 16;
pub const MAX_DEF_SLOTS: usize = 4;
pub const MAX_D: usize = 3;
pub const MAX_SNAP: usize = MAX_D + 1;

/// Per-token metadata uniform (`16` bytes each, `array<TokMeta, 16>`):
/// - `slot_id`: physical slot index in `0..MAX_SLOTS`
/// - `logical_pos`: token's logical position in its agent's sequence (for RoPE & causal mask)
/// - `phys_pos`: token's physical slot in the KV cache (`phys_blk_of(slot_id, logical_pos/4)*4 + logical_pos&3`)
/// - `local_at`: token index within its slot's contiguous batch span (0 for `B = N`, `d = 0`)
pub const MS_META: &str = r#"
struct TokMeta {
    slot_id: u32,
    logical_pos: u32,
    phys_pos: u32,
    local_at: u32,
}
"#;

/// Per-slot contiguous span in the batch (`16` bytes each, `array<SlotSpan, 16>`).
pub const MS_SPAN: &str = r#"
struct SlotSpan {
    start_t: u32,
    count_t: u32,
    slot_id: u32,
    pad: u32,
}
"#;

/// Per-slot 2-segment KV mapping aligned on blocks of 4 (`16` bytes each, `array<SlotSeg, 16>`):
/// blocks `[0 .. prefix_blk)` are shared read-only; blocks `>= prefix_blk` map to
/// `[base_blk + (b - prefix_blk))`. When `prefix_blk == 0 && base_blk == 0`, `phys_blk == b`.
pub const MS_SEG: &str = r#"
struct SlotSeg {
    prefix_blk: u32,
    base_blk: u32,
    pad0: u32,
    pad1: u32,
}
fn phys_blk_of(s: u32, b: u32) -> u32 {
    let seg = segs[s];
    return select(b, seg.base_blk + (b - seg.prefix_blk), b >= seg.prefix_blk);
}
fn phys_pos_of(s: u32, p: u32) -> u32 {
    return phys_blk_of(s, p / 4u) * 4u + (p & 3u);
}
"#;

pub fn tok_meta_bytes(items: &[[u32; 4]]) -> Vec<u8> {
    let mut out = vec![0u8; MAX_SLOTS * 16];
    for (i, item) in items.iter().take(MAX_SLOTS).enumerate() {
        for j in 0..4 {
            out[i * 16 + j * 4..][..4].copy_from_slice(&item[j].to_le_bytes());
        }
    }
    out
}

/// Multi-slot `ple_x`: reads `hist` of `tmeta[at].slot_id` and uses `tmeta[at].local_at`.
/// Bindings: `[x, kv, norms, conv, hist, gates, c, n, meta]`.
pub fn ple_x_ms() -> String {
    let base = ple_x();
    let s = swap(
        &base,
        "@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]\n",
        "@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]\n@group(0) @binding(8) var<uniform> tmeta: array<TokMeta, 16>;\n",
    );
    let s = swap(
        &s,
        "fn before(ch: u32, at: u32, back: u32) -> f32 {\n    if (at >= back) {\n        return c[(at - back) * 4u * D + ch];\n    }\n    return hist[(9u + at - back) * 4u * D + ch];\n}",
        "fn before(ch: u32, at: u32, back: u32) -> f32 {\n    let m = tmeta[at];\n    if (m.local_at >= back) {\n        return c[(at - back) * 4u * D + ch];\n    }\n    return hist[(m.slot_id * 9u + 9u + m.local_at - back) * 4u * D + ch];\n}",
    );
    [MS_META, &s].concat()
}

/// Multi-slot `ple_hist`: dispatch `(4 D / 64, N)`.
/// Bindings: `[hist, c, spans]` (`pp` unused and omitted).
pub fn ple_hist_ms() -> String {
    let base = ple_hist();
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(
        &s,
        "@group(0) @binding(2) var<storage, read> c: array<f32>;            // [position][4][D]\n",
        "@group(0) @binding(2) var<storage, read> c: array<f32>;            // [position][4][D]\n@group(0) @binding(3) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(
        &s,
        "@group(0) @binding(1) var<storage, read_write> hist: array<f32>;   // [9][4 D]",
        "@group(0) @binding(0) var<storage, read_write> hist: array<f32>;   // [slot][9][4 D]",
    );
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(
        &s,
        "    let ch = id.x;\n    let all = 4u * D;\n    if (ch >= all) {\n        return;\n    }\n    // Of the 9 + count values (hist, then the run's), the last 9.\n    var last: array<f32, 9>;\n    for (var k = 0u; k < 9u; k++) {\n        let at = pp.count + k;\n        if (at >= 9u) {\n            last[k] = c[(at - 9u) * all + ch]; // (an if: select would read both, one of them out of bounds)\n        } else {\n            last[k] = hist[at * all + ch];\n        }\n    }\n    for (var k = 0u; k < 9u; k++) {\n        hist[k * all + ch] = last[k];\n    }",
        "    let ch = id.x;\n    let all = 4u * D;\n    if (ch >= all) {\n        return;\n    }\n    let sp = spans[id.y];\n    let hb = sp.slot_id * 9u * all;\n    var last: array<f32, 9>;\n    for (var k = 0u; k < 9u; k++) {\n        let at = sp.count_t + k;\n        if (at >= 9u) {\n            last[k] = c[(sp.start_t + at - 9u) * all + ch];\n        } else {\n            last[k] = hist[hb + at * all + ch];\n        }\n    }\n    for (var k = 0u; k < 9u; k++) {\n        hist[hb + k * all + ch] = last[k];\n    }",
    );
    [MS_SPAN, &s].concat()
}

/// Multi-slot `conv`: dispatch `(CHANNELS / 64, N)`.
/// Bindings: `[p, weight, state, u, spans]`.
pub fn conv_ms() -> String {
    let base = conv();
    let s = swap(&base, RING, "");
    let s = swap(&s, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(
        &s,
        "@group(0) @binding(3) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n",
        "@group(0) @binding(3) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n@group(0) @binding(4) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(
        &s,
        "    let old = ring_from(0u) * 3u * CHANNELS + c;\n    var s0 = state[old];\n    var s1 = state[old + CHANNELS];\n    var s2 = state[old + 2u * CHANNELS];\n    for (var t = 0u; t < pp.count; t++) {\n        let now = p[t * ROW + c];\n        let v = fma(weight[4u * c + 3u], now, fma(weight[4u * c + 2u], s2, fma(weight[4u * c + 1u], s1, weight[4u * c] * s0)));\n        u[t * CHANNELS + c] = v / (1.0 + exp(-v));\n        s0 = s1;\n        s1 = s2;\n        s2 = now;\n        if (t + 1u >= ring_first()) {\n            let left = ring_to(t) * 3u * CHANNELS + c;\n            state[left] = s0;\n            state[left + CHANNELS] = s1;\n            state[left + 2u * CHANNELS] = s2;\n        }\n    }",
        "    let sp = spans[id.y];\n    let old = sp.slot_id * 3u * CHANNELS + c;\n    var s0 = state[old];\n    var s1 = state[old + CHANNELS];\n    var s2 = state[old + 2u * CHANNELS];\n    for (var lt = 0u; lt < sp.count_t; lt++) {\n        let t = sp.start_t + lt;\n        let now = p[t * ROW + c];\n        let v = fma(weight[4u * c + 3u], now, fma(weight[4u * c + 2u], s2, fma(weight[4u * c + 1u], s1, weight[4u * c] * s0)));\n        u[t * CHANNELS + c] = v / (1.0 + exp(-v));\n        s0 = s1;\n        s1 = s2;\n        s2 = now;\n    }\n    state[old] = s0;\n    state[old + CHANNELS] = s1;\n    state[old + 2u * CHANNELS] = s2;",
    );
    [MS_SPAN, &s].concat()
}

/// Multi-slot `delta_relay_each`: all `N` slots execute in parallel on `group.y = slot`.
/// Exact same `fma` relay chain as `DELTA_RELAY` / `DELTA`.
/// Bindings: `[u, p, a_neg, dt, gamma, state, out, spans]`.
pub fn delta_ms(groups: usize) -> String {
    let base = delta_relay_each(groups);
    let s = swap(&base, RING, "");
    let s = swap(&s, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(&s, "@group(0) @binding(6)", "@group(0) @binding(5)");
    let s = swap(&s, "@group(0) @binding(7)", "@group(0) @binding(6)");
    let s = swap(
        &s,
        "@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n",
        "@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n@group(0) @binding(7) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(
        &s,
        "    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;\n",
        "    let sp = spans[group.y];\n    let s0 = sp.slot_id * VALUES * DK * DK + j * DK * DK + t;\n",
    );
    let s = swap(
        &s,
        "    for (var at = 0u; at < pp.count; at++) {\n        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;",
        "    for (var lt = 0u; lt < sp.count_t; lt++) {\n        let at = sp.start_t + lt;\n        let s1 = s0;",
    );
    let s = swap(&s, "if (at + 1u >= ring_first()) {", "if (lt + 1u == sp.count_t) {");
    [MS_SPAN, &s].concat()
}

/// Multi-slot `idx_prep`: RoPE at `tmeta[at].logical_pos`, raw key into `raw[slot_id]`.
/// Bindings: `[iqk, qnorm, rope, iq, raw, meta]`.
pub fn idx_prep_ms() -> String {
    let base = idx_prep();
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(
        &s,
        "@group(0) @binding(4) var<storage, read_write> raw: array<f32>;      // [position in the context % RAW_RING][DIM]\n",
        "@group(0) @binding(4) var<storage, read_write> raw: array<f32>;      // [slot][RAW_RING][DIM]\n@group(0) @binding(5) var<uniform> tmeta: array<TokMeta, 16>;\n",
    );
    let s = swap(
        &s,
        "    let pos = pp.pos + at;\n    let v = iqk[(at * 5u + head) * DIM + t];\n    if (head == 4u) {\n        raw[(pos % RAW_RING) * DIM + t] = v;\n        return;\n    }",
        "    let m = tmeta[at];\n    let pos = m.logical_pos;\n    let v = iqk[(at * 5u + head) * DIM + t];\n    if (head == 4u) {\n        raw[(m.slot_id * RAW_RING + pos % RAW_RING) * DIM + t] = v;\n        return;\n    }",
    );
    [MS_META, &s].concat()
}

/// Multi-slot `idx_pool`: pools from `raw[slot_id]`, writes `pooled[phys_pos / 4]`.
/// Bindings: `[raw, knorm, rope, pooled, meta]`.
pub fn idx_pool_ms() -> String {
    let base = idx_pool();
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(
        &s,
        "@group(0) @binding(3) var<storage, read_write> pooled: array<f32>;   // [block][DIM]\n",
        "@group(0) @binding(3) var<storage, read_write> pooled: array<f32>;   // [block][DIM]\n@group(0) @binding(4) var<uniform> tmeta: array<TokMeta, 16>;\n",
    );
    let s = swap(
        &s,
        "    let p = pp.pos + group.x;\n    if (p % 4u != 3u) {\n        return;\n    }\n    let s = p - 3u; // the block's first position\n    let r = s % RAW_RING; // and where its raw keys start\n    let mean = (raw[r * DIM + t] + raw[(r + 1u) * DIM + t] + raw[(r + 2u) * DIM + t] + raw[(r + 3u) * DIM + t]) / 4.0;\n    pooled[p / 4u * DIM + t] = norm_turn(t, mean, knorm[t], s);",
        "    let m = tmeta[group.x];\n    let p = m.logical_pos;\n    if (p % 4u != 3u) {\n        return;\n    }\n    let s = p - 3u;\n    let r = m.slot_id * RAW_RING + s % RAW_RING;\n    let mean = (raw[r * DIM + t] + raw[(r + 1u) * DIM + t] + raw[(r + 2u) * DIM + t] + raw[(r + 3u) * DIM + t]) / 4.0;\n    pooled[(m.phys_pos / 4u) * DIM + t] = norm_turn(t, mean, knorm[t], s);",
    );
    [MS_META, &s].concat()
}

/// Multi-slot `idx_scores`: exact `idx_scores_long` order (reverse head chains `3..=0` with `dot4`),
/// reading `pooled[phys_blk_of(slot_id, b)]` and writing logical `scores[at * ROW + b]`.
/// Dispatch `(ROW / LONG_WG, count)`.
/// Bindings: `[iq, pooled, scores, meta, segs]`.
pub fn idx_scores_ms() -> String {
    let keys: String = (0..32).map(|k| format!("    let k{k} = pooled[kb + {k}u];\n")).collect();
    let chains: String = (0..4).rev().flat_map(|g| (0..32).map(move |k| (g, k))).map(|(g, k)| format!("        d{g} = dot4(iq[q + {}u], k{k}, d{g});\n", 32 * g + k)).collect();
    let body = r#"
override BUDGET: u32;
override ROW: u32;
const WG = 64u;

@group(0) @binding(0) var<storage, read> iq: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pooled: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> scores: array<u32>;
@group(0) @binding(3) var<uniform> tmeta: array<TokMeta, 16>;
@group(0) @binding(4) var<uniform> segs: array<SlotSeg, 16>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let m = tmeta[at];
    let blocks = (m.logical_pos + 1u) / 4u;
    let tile = group.x * WG;
    if (blocks <= BUDGET || tile >= blocks) {
        return;
    }
    let b = tile + lane;
    let pb = phys_blk_of(m.slot_id, min(b, blocks - 1u));
    let kb = pb * 32u;
KEYS
    let q = at * 128u;
    var d0 = 0.0;
    var d1 = 0.0;
    var d2 = 0.0;
    var d3 = 0.0;
CHAINS
    if (b < blocks) {
        let s = max(d0, 0.0) + max(d1, 0.0) + max(d2, 0.0) + max(d3, 0.0);
        scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu;
    }
}
"#;
    [MS_META, MS_SEG, DOT4, &body.replace("KEYS\n", &keys).replace("CHAINS\n", &chains)].concat()
}

/// Multi-slot `idx_select`: exact logical-order radix selection and tie-breaking, translating
/// `b -> phys_blk_of(slot_id, b)` only when writing `chosen[out]`.
/// Bindings: `[scores, chosen, meta, segs]`.
pub fn idx_select_ms(row: usize) -> String {
    let base = idx_select_rows(row);
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(
        &s,
        "@group(0) @binding(1) var<storage, read_write> chosen: array<u32>;   // [position][BUDGET]\n",
        "@group(0) @binding(1) var<storage, read_write> chosen: array<u32>;   // [position][BUDGET]\n@group(0) @binding(2) var<uniform> tmeta: array<TokMeta, 16>;\n@group(0) @binding(3) var<uniform> segs: array<SlotSeg, 16>;\n",
    );
    let s = swap(
        &s,
        "    let blocks = (pp.pos + at + 1u) / 4u;",
        "    let slot_id = tmeta[at].slot_id;\n    let blocks = (tmeta[at].logical_pos + 1u) / 4u;",
    );
    let s = swap(
        &s,
        "chosen[out] = w * 32u + firstTrailingBit(m);",
        "chosen[out] = phys_blk_of(slot_id, w * 32u + firstTrailingBit(m));",
    );
    let s = swap(
        &s,
        "chosen[out] = b + c;",
        "chosen[out] = phys_blk_of(slot_id, b + c);",
    );
    [MS_META, MS_SEG, &s].concat()
}

/// Multi-slot `prep`: RoPE at `tmeta[at].logical_pos`, writes K/V at `tmeta[at].phys_pos`.
/// Bindings: `[qkv, qnorm, knorm, rope, q, keys, values, meta]`.
pub fn prep_ms() -> String {
    let base = prep();
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(&s, "@group(0) @binding(6)", "@group(0) @binding(5)");
    let s = swap(&s, "@group(0) @binding(7)", "@group(0) @binding(6)");
    let s = swap(
        &s,
        "@group(0) @binding(6) var<storage, read_write> values: array<f32>;\n",
        "@group(0) @binding(6) var<storage, read_write> values: array<f32>;\n@group(0) @binding(7) var<uniform> tmeta: array<TokMeta, 16>;\n",
    );
    let s = swap(
        &s,
        "    let pos = pp.pos + at;\n    let row = at * (2u * HEADS + 2u * KV) * DIM;\n    if (head >= HEADS + KV) {\n        let r = head - HEADS - KV;\n        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];\n        return;\n    }",
        "    let m = tmeta[at];\n    let pos = m.logical_pos;\n    let ppos = m.phys_pos;\n    let row = at * (2u * HEADS + 2u * KV) * DIM;\n    if (head >= HEADS + KV) {\n        let r = head - HEADS - KV;\n        values[(ppos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];\n        return;\n    }",
    );
    let s = swap(
        &s,
        "        keys[(pos * KV + head - HEADS) * DIM + t] = o;",
        "        keys[(ppos * KV + head - HEADS) * DIM + t] = o;",
    );
    [MS_META, &s].concat()
}

/// Multi-slot `place`: dense reads go through `phys_pos_of(slot_id, i)`, sparse chosen blocks
/// are already physical, and the tail goes through `phys_pos_of(slot_id, 4*blocks + ...)`.
const PLACE_MS: &str = r#"
fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {
    let s = tmeta[at].slot_id;
    if (!sparse) {
        return phys_pos_of(s, i);
    }
    if (i < 4u * BUDGET) {
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }
    return phys_pos_of(s, 4u * blocks + i - 4u * BUDGET);
}
"#;

/// Replaces `fn place(...) { ... }` (whether from `attention.rs` or `shaped.rs`) with `PLACE_MS`.
fn replace_place(s: &str) -> String {
    let start = s.find("fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {").expect("fn place");
    let mut depth = 0i32;
    let mut end = start;
    for (off, ch) in s[start..].char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                end = start + off + 1;
                break;
            }
        }
    }
    assert!(end > start, "unclosed fn place");
    format!("{}{}{}", &s[..start], PLACE_MS.trim(), &s[end..])
}

/// Multi-slot `attend_scores` (wraps `attend_scores()` or `attend_scores_by()`).
/// Bindings: `[q, keys, chosen, scores, meta, segs]`.
pub fn attend_scores_ms(base: String) -> String {
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(
        &s,
        "@group(0) @binding(3) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]\n",
        "@group(0) @binding(3) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]\n@group(0) @binding(4) var<uniform> tmeta: array<TokMeta, 16>;\n@group(0) @binding(5) var<uniform> segs: array<SlotSeg, 16>;\n",
    );
    let s = replace_place(&s);
    let s = swap(&s, "    let p = pp.pos + at;", "    let p = tmeta[at].logical_pos;");
    [MS_META, MS_SEG, &s].concat()
}

/// Converts a token-indexed multi-slot kernel from `uniform array<TokMeta, 16>` (TG)
/// to unbounded `storage array<TokMeta>` (coalesced PP).
pub fn as_pp_meta(src: String) -> String {
    swap(&src, "var<uniform> tmeta: array<TokMeta, 16>;", "var<storage, read> tmeta: array<TokMeta>;")
}

/// Multi-slot `attend_group` for coalesced PP (uses `storage array<TokMeta>` and `uniform array<SlotSeg, 16>`).
/// Bindings: `[q, keys, values, qkv, att, chosen, tmeta, segs]`.
pub fn attend_group_ms(base: String) -> String {
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(&s, "@group(0) @binding(6)", "@group(0) @binding(5)");
    let s = swap(
        &s,
        "@group(0) @binding(5) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order\n",
        "@group(0) @binding(5) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order\n@group(0) @binding(6) var<storage, read> tmeta: array<TokMeta>;\n@group(0) @binding(7) var<uniform> segs: array<SlotSeg, 16>;\n",
    );
    let s = replace_place(&s);
    let s = swap(&s, "    let p = pp.pos + at;", "    let p = tmeta[at].logical_pos;");
    [MS_META, MS_SEG, &s].concat()
}

/// Multi-slot `attend_class` (wraps `attend_class()` / `attend_class_by()` / `attend_class_early()`).
/// Bindings: `[values, chosen, scores, parts, sums, meta, segs]`.
pub fn attend_class_ms(base: String) -> String {
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(
        &s,
        "@group(0) @binding(4) var<storage, read_write> sums: array<f32>;       // [position < SHORT][HEADS]: the exponentials' sum\n",
        "@group(0) @binding(4) var<storage, read_write> sums: array<f32>;       // [position < SHORT][HEADS]: the exponentials' sum\n@group(0) @binding(5) var<uniform> tmeta: array<TokMeta, 16>;\n@group(0) @binding(6) var<uniform> segs: array<SlotSeg, 16>;\n",
    );
    let s = replace_place(&s);
    let s = swap(&s, "    let p = pp.pos + at;", "    let p = tmeta[at].logical_pos;");
    [MS_META, MS_SEG, &s].concat()
}

/// Deferred-commit `ple_x`: reads `hist` snapshot at `(slot_id * MAX_SNAP + prev_acc)` where
/// `prev_acc` is packed into bits `8..16` of `tmeta[at].local_at`.
/// Bindings: `[x, kv, norms, conv, hist_snap, gates, c, n, meta]`.
pub fn ple_x_def_ms() -> String {
    let base = ple_x();
    let s = swap(
        &base,
        "@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]\n",
        "@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]\n@group(0) @binding(8) var<uniform> tmeta: array<TokMeta, 16>;\n",
    );
    let s = swap(
        &s,
        "fn before(ch: u32, at: u32, back: u32) -> f32 {\n    if (at >= back) {\n        return c[(at - back) * 4u * D + ch];\n    }\n    return hist[(9u + at - back) * 4u * D + ch];\n}",
        &format!(
            "fn before(ch: u32, at: u32, back: u32) -> f32 {{\n    let m = tmeta[at];\n    let la = m.local_at & 0xffu;\n    let snap = (m.local_at >> 8u) & 0xffu;\n    if (la >= back) {{\n        return c[(at - back) * 4u * D + ch];\n    }}\n    return hist[((m.slot_id * {MAX_SNAP}u + snap) * 9u + 9u + la - back) * 4u * D + ch];\n}}"
        ),
    );
    [MS_META, &s].concat()
}

/// Deferred-commit `ple_hist`: reads snapshot `sp.pad` (`prev_acc`) into registers before the
/// loop, then writes snapshots `0..sp.count_t` (strictly per-channel, race-free).
/// Bindings: `[hist_snap, c, spans]`.
pub fn ple_hist_def_ms() -> String {
    let base = ple_hist();
    let s = swap(&base, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(
        &s,
        "@group(0) @binding(2) var<storage, read> c: array<f32>;            // [position][4][D]\n",
        "@group(0) @binding(2) var<storage, read> c: array<f32>;            // [position][4][D]\n@group(0) @binding(3) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(
        &s,
        "@group(0) @binding(1) var<storage, read_write> hist: array<f32>;   // [9][4 D]",
        "@group(0) @binding(0) var<storage, read_write> hist: array<f32>;   // [slot][MAX_SNAP][9][4 D]",
    );
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(
        &s,
        "    let ch = id.x;\n    let all = 4u * D;\n    if (ch >= all) {\n        return;\n    }\n    // Of the 9 + count values (hist, then the run's), the last 9.\n    var last: array<f32, 9>;\n    for (var k = 0u; k < 9u; k++) {\n        let at = pp.count + k;\n        if (at >= 9u) {\n            last[k] = c[(at - 9u) * all + ch]; // (an if: select would read both, one of them out of bounds)\n        } else {\n            last[k] = hist[at * all + ch];\n        }\n    }\n    for (var k = 0u; k < 9u; k++) {\n        hist[k * all + ch] = last[k];\n    }",
        &format!(
            "    let ch = id.x;\n    let all = 4u * D;\n    if (ch >= all) {{\n        return;\n    }}\n    let sp = spans[id.y];\n    let src_b = (sp.slot_id * {MAX_SNAP}u + sp.pad) * 9u * all;\n    var last: array<f32, 9>;\n    for (var k = 0u; k < 9u; k++) {{\n        last[k] = hist[src_b + k * all + ch];\n    }}\n    for (var lt = 0u; lt < sp.count_t; lt++) {{\n        let v = c[(sp.start_t + lt) * all + ch];\n        for (var k = 0u; k < 8u; k++) {{\n            last[k] = last[k + 1u];\n        }}\n        last[8] = v;\n        let dst_b = (sp.slot_id * {MAX_SNAP}u + lt) * 9u * all;\n        for (var k = 0u; k < 9u; k++) {{\n            hist[dst_b + k * all + ch] = last[k];\n        }}\n    }}"
        ),
    );
    [MS_SPAN, &s].concat()
}

/// Deferred-commit `conv`: loads `(s0, s1, s2)` from snapshot `sp.pad` (`prev_acc`), runs
/// `sp.count_t` positions, and writes snapshots `0..sp.count_t` (race-free per channel).
/// Bindings: `[p, weight, conv_snap, u, spans]`.
pub fn conv_def_ms() -> String {
    let base = conv();
    let s = swap(&base, RING, "");
    let s = swap(&s, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(
        &s,
        "@group(0) @binding(3) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n",
        "@group(0) @binding(3) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n@group(0) @binding(4) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(
        &s,
        "    let old = ring_from(0u) * 3u * CHANNELS + c;\n    var s0 = state[old];\n    var s1 = state[old + CHANNELS];\n    var s2 = state[old + 2u * CHANNELS];\n    for (var t = 0u; t < pp.count; t++) {\n        let now = p[t * ROW + c];\n        let v = fma(weight[4u * c + 3u], now, fma(weight[4u * c + 2u], s2, fma(weight[4u * c + 1u], s1, weight[4u * c] * s0)));\n        u[t * CHANNELS + c] = v / (1.0 + exp(-v));\n        s0 = s1;\n        s1 = s2;\n        s2 = now;\n        if (t + 1u >= ring_first()) {\n            let left = ring_to(t) * 3u * CHANNELS + c;\n            state[left] = s0;\n            state[left + CHANNELS] = s1;\n            state[left + 2u * CHANNELS] = s2;\n        }\n    }",
        &format!(
            "    let sp = spans[id.y];\n    let old = (sp.slot_id * {MAX_SNAP}u + sp.pad) * 3u * CHANNELS + c;\n    var s0 = state[old];\n    var s1 = state[old + CHANNELS];\n    var s2 = state[old + 2u * CHANNELS];\n    for (var lt = 0u; lt < sp.count_t; lt++) {{\n        let t = sp.start_t + lt;\n        let now = p[t * ROW + c];\n        let v = fma(weight[4u * c + 3u], now, fma(weight[4u * c + 2u], s2, fma(weight[4u * c + 1u], s1, weight[4u * c] * s0)));\n        u[t * CHANNELS + c] = v / (1.0 + exp(-v));\n        s0 = s1;\n        s1 = s2;\n        s2 = now;\n        let dst = (sp.slot_id * {MAX_SNAP}u + lt) * 3u * CHANNELS + c;\n        state[dst] = s0;\n        state[dst + CHANNELS] = s1;\n        state[dst + 2u * CHANNELS] = s2;\n    }}"
        ),
    );
    [MS_SPAN, &s].concat()
}

/// Deferred-commit `delta_relay_each`: zero duplication of the 70 MB/slot `S` matrix.
/// `state[slot_id]` holds the last committed state `S_committed`. Each pass:
/// 1) replays `sp.pad` (`prev_acc`) accepted draft tuples `(k_norm, v, beta, decay)` from `kvab`
///    in registers (no `o` relay, no output write);
/// 2) runs `lt = 0`: commits `S(0)` back to `state[slot_id]`;
/// 3) runs `lt = 1..sp.count_t`: stays strictly in registers and saves `(k_norm, v, beta, decay)`
///    into `kvab[slot_id, lt - 1]`.
/// Bindings: `[u, p, a_neg, dt, gamma, state, out, spans, kvab]`.
pub fn delta_def_ms(groups: usize) -> String {
    assert!(groups >= 2 && 128 % groups == 0 && groups <= 8, "groups of a column: 2, 4 or 8");
    let rows = 128 / groups;
    let lines = |each: &dyn Fn(usize) -> String| (0..rows).map(each).collect::<String>();
    let base = delta_relay_each(groups);
    let s = swap(&base, RING, "");
    let s = swap(&s, "@group(0) @binding(0) var<uniform> pp: Pos;\n", "");
    let s = swap(&s, "@group(0) @binding(1)", "@group(0) @binding(0)");
    let s = swap(&s, "@group(0) @binding(2)", "@group(0) @binding(1)");
    let s = swap(&s, "@group(0) @binding(3)", "@group(0) @binding(2)");
    let s = swap(&s, "@group(0) @binding(4)", "@group(0) @binding(3)");
    let s = swap(&s, "@group(0) @binding(5)", "@group(0) @binding(4)");
    let s = swap(&s, "@group(0) @binding(6)", "@group(0) @binding(5)");
    let s = swap(&s, "@group(0) @binding(7)", "@group(0) @binding(6)");
    let s = swap(
        &s,
        "@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n",
        "@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô\n@group(0) @binding(7) var<uniform> spans: array<SlotSpan, 16>;\n@group(0) @binding(8) var<storage, read_write> kvab: array<f32>;\n",
    );
    let kv_catchup = lines(&|r| format!("                kv = fma(c{r} * decay, ks[b + {r}u], kv);\n"));
    let upd_catchup = lines(&|r| format!("        c{r} = fma(ks[b + {r}u] * (v - kv), beta, c{r} * decay);\n"));
    let catchup = format!(
        "    let sp = spans[group.y];\n    let s0 = sp.slot_id * VALUES * DK * DK + j * DK * DK + t;\n    let kvab_stride = (KEYS + VALUES) * DK + 2u * VALUES;\n    // Catch-up: apply prev_acc accepted speculative tuples strictly in registers.\n    for (var pt = 0u; pt < sp.pad; pt++) {{\n        let kb = (sp.slot_id * {MAX_D}u + pt) * kvab_stride;\n        if (li < DK) {{\n            ks[t] = kvab[kb + i * DK + t];\n        }}\n        let beta = kvab[kb + (KEYS + VALUES) * DK + j];\n        let decay = kvab[kb + (KEYS + VALUES) * DK + VALUES + j];\n        workgroupBarrier();\n        var kv = 0.0;\n        for (var s = 0u; s < GROUPS; s++) {{\n            if (g == s) {{\n                if (s > 0u) {{\n                    kv = relay[t];\n                }}\n{kv_catchup}                relay[t] = kv;\n            }}\n            workgroupBarrier();\n        }}\n        kv = relay[t];\n        let v = kvab[kb + KEYS * DK + j * DK + t];\n{upd_catchup}        workgroupBarrier();\n    }}\n"
    );
    let s = swap(
        &s,
        "    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;\n",
        &catchup,
    );
    // Note: in `catchup`, `var c0..` are loaded right AFTER `s0` in `DELTA_RELAY`!
    // Move LOAD before catch-up by replacing cleanly:
    let load_block = lines(&|r| format!("    var c{r} = state[s0 + (b + {r}u) * DK];\n"));
    let s = swap(&s, &format!("{catchup}{load_block}"), &format!("    let sp = spans[group.y];\n    let s0 = sp.slot_id * VALUES * DK * DK + j * DK * DK + t;\n{load_block}{}", &catchup[catchup.find("    let kvab_stride").unwrap()..]));
    let save_kvab = format!(
        "        let v = u[ub + (2u * KEYS + j) * DK + t];\n        if (lt > 0u && lt <= {MAX_D}u) {{\n            let kb = (sp.slot_id * {MAX_D}u + (lt - 1u)) * kvab_stride;\n            if (li < DK) {{\n                if (j < KEYS) {{\n                    kvab[kb + j * DK + t] = u[ub + (KEYS + j) * DK + t] * inverseSqrt(total(li, 0.0) + 1.0); // placeholder replaced below\n                }}\n            }}\n        }}\n"
    );
    let _ = save_kvab;
    let s = swap(
        &s,
        "        let v = u[ub + (2u * KEYS + j) * DK + t];",
        &format!(
            "        let v = u[ub + (2u * KEYS + j) * DK + t];\n        if (lt > 0u && lt <= {MAX_D}u) {{\n            let kb = (sp.slot_id * {MAX_D}u + (lt - 1u)) * kvab_stride;\n            if (li < DK) {{\n                kvab[kb + KEYS * DK + j * DK + t] = v;\n                if (j < KEYS) {{\n                    kvab[kb + j * DK + t] = ks[t];\n                }}\n            }}\n            if (li == 0u) {{\n                kvab[kb + (KEYS + VALUES) * DK + j] = beta;\n                kvab[kb + (KEYS + VALUES) * DK + VALUES + j] = decay;\n            }}\n        }}"
        ),
    );
    let s = swap(
        &s,
        "    for (var at = 0u; at < pp.count; at++) {\n        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;",
        "    for (var lt = 0u; lt < sp.count_t; lt++) {\n        let at = sp.start_t + lt;\n        let s1 = s0;",
    );
    // Commit ONLY at lt == 0!
    let s = swap(&s, "if (at + 1u >= ring_first()) {", "if (lt == 0u) {");
    // Fix the `if (j < KEYS)` key head copy: `ks[t]` is key head `i = j % KEYS`, NOT `j` — use `i` and guard `j < KEYS` since `0..KEYS` covers every `i`!
    let s = swap(&s, "kvab[kb + j * DK + t] = ks[t];", "kvab[kb + i * DK + t] = ks[t];");
    [MS_SPAN, &s].concat()
}

/// Pass-1 tile width for `argmax_s1_ms`: 256 threads × 4 elements each = 1024 vocab rows/workgroup.
pub const ARGMAX_TILE: usize = 1024;

/// 2-pass exact GPU argmax matching `crate::sampling::most_likely` (`f32::total_cmp` order,
/// last index wins on ties).
/// Pass 1: dispatch `(ceil(VOCAB / ARGMAX_TILE), count, 1)`.
/// Bindings: `[logits, partial]` where `partial` is `[count * GROUPS * 2]` u32 (`key, id`).
pub fn argmax_s1_ms() -> String {
    r#"
override VOCAB: u32;
override GROUPS: u32;

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<vec2<u32>>;

var<workgroup> sh_k: array<u32, 256>;
var<workgroup> sh_i: array<u32, 256>;
var<workgroup> sh_ok: array<u32, 256>;

fn key_total_cmp(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    return select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let slot = group.y;
    let base = group.x * 1024u;
    let row_off = slot * VOCAB;
    var ok = false;
    var bk = 0u;
    var bi = 0u;
    for (var s = 0u; s < 4u; s++) {
        let r = base + s * 256u + lane;
        if (r < VOCAB) {
            let k = key_total_cmp(logits[row_off + r]);
            if (!ok || k > bk || (k == bk && r > bi)) {
                ok = true;
                bk = k;
                bi = r;
            }
        }
    }
    sh_ok[lane] = select(0u, 1u, ok);
    sh_k[lane] = bk;
    sh_i[lane] = bi;
    for (var half = 128u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            let rok = sh_ok[lane + half] != 0u;
            let lok = sh_ok[lane] != 0u;
            let rk = sh_k[lane + half];
            let ri = sh_i[lane + half];
            let lk = sh_k[lane];
            let li = sh_i[lane];
            if (rok && (!lok || rk > lk || (rk == lk && ri > li))) {
                sh_ok[lane] = 1u;
                sh_k[lane] = rk;
                sh_i[lane] = ri;
            }
        }
    }
    if (lane == 0u) {
        partial[slot * GROUPS + group.x] = vec2<u32>(sh_k[0], sh_i[0]);
    }
}
"#.to_string()
}

/// Pass 2: dispatch `(count, 1, 1)`.
/// Bindings: `[partial, out]` where `out` is `[MAX_SLOTS * 2]` u32 (`raw_f32_bits_or_key, best_id`).
pub fn argmax_s2_ms() -> String {
    r#"
override GROUPS: u32;

@group(0) @binding(0) var<storage, read> partial: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;

var<workgroup> sh_k: array<u32, 256>;
var<workgroup> sh_i: array<u32, 256>;
var<workgroup> sh_ok: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let slot = group.x;
    let off = slot * GROUPS;
    var ok = false;
    var bk = 0u;
    var bi = 0u;
    for (var i = lane; i < GROUPS; i += 256u) {
        let p = partial[off + i];
        if (!ok || p.x > bk || (p.x == bk && p.y > bi)) {
            ok = true;
            bk = p.x;
            bi = p.y;
        }
    }
    sh_ok[lane] = select(0u, 1u, ok);
    sh_k[lane] = bk;
    sh_i[lane] = bi;
    for (var half = 128u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            let rok = sh_ok[lane + half] != 0u;
            let lok = sh_ok[lane] != 0u;
            let rk = sh_k[lane + half];
            let ri = sh_i[lane + half];
            let lk = sh_k[lane];
            let li = sh_i[lane];
            if (rok && (!lok || rk > lk || (rk == lk && ri > li))) {
                sh_ok[lane] = 1u;
                sh_k[lane] = rk;
                sh_i[lane] = ri;
            }
        }
    }
    if (lane == 0u) {
        out[slot] = vec2<u32>(sh_k[0], sh_i[0]);
    }
}
"#.to_string()
}

/// Multi-slot single-slot fast PP `conv_long`: exact `delta::conv_long()` reading `state[spans[0].slot_id]`.
/// Bindings: `[pp, p, weight, state, u, spans]`. Dispatch: `(CHANNELS / 64, count / 4 rounded up, 1)`.
pub fn conv_long_pp_ms() -> String {
    let base = conv_long();
    let s = swap(
        &base,
        "@group(0) @binding(4) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n",
        "@group(0) @binding(4) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]\n@group(0) @binding(5) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(&s, "ring_from(0u)", "spans[0].slot_id");
    [MS_SPAN, &s].concat()
}

/// Multi-slot single-slot fast PP `conv_ring`: exact `delta::conv_ring()` writing `state[spans[0].slot_id]`.
/// Bindings: `[pp, p, state, spans]`. Dispatch: `(CHANNELS / 64, 1, 1)`.
pub fn conv_ring_pp_ms() -> String {
    let base = conv_ring();
    let s = swap(
        &base,
        "@group(0) @binding(2) var<storage, read_write> state: array<f32>;   // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}\n",
        "@group(0) @binding(2) var<storage, read_write> state: array<f32>;   // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}\n@group(0) @binding(3) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(&s, "ring_from(0u)", "spans[0].slot_id");
    let s = swap(&s, "ring_to(t)", "spans[0].slot_id");
    [MS_SPAN, &s].concat()
}

/// Multi-slot single-slot fast PP `delta_chunk_walk`: exact `delta_chunk::delta_chunk_walk()`
/// reading/writing `state[spans[0].slot_id]` with `COPIES = 1, SLOT_OF = 1`.
/// Bindings: `[pp, u, p, state, out, spans]`. Dispatch: `(VALUES * 128 / DELTA_BLOCK, 1, 1)`.
pub fn delta_chunk_walk_pp_ms() -> String {
    let base = delta_chunk_walk();
    let s = swap(
        &base,
        "@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;    // [position][VALUES][Q4]: o, before its norm\n",
        "@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;    // [position][VALUES][Q4]: o, before its norm\n@group(0) @binding(5) var<uniform> spans: array<SlotSpan, 16>;\n",
    );
    let s = swap(&s, "ring_from(0u)", "spans[0].slot_id");
    let s = swap(&s, "ring_to(at)", "spans[0].slot_id");
    [MS_SPAN, &s].concat()
}
