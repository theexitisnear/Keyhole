// Conditional parallel-agent strip (hidden completely whenever slots.length <= 1 so solo mode
// stays 100% identical). Shows aggregate batched throughput, per-slot state/ctx/speed pills,
// hover park/cancel controls, and calm transparency notes (e.g. ETA during LAYER_OUTER or auto-park).
import { el } from "./dom.js";

const bar = el("div", { class: "agents-strip", role: "region", "aria-label": "Active agents", hidden: true });
const aggBadge = el("span", { class: "num agents-agg" });
const pillsBox = el("div", { class: "agents-pills" });
const vramBadge = el("span", { class: "num agents-vram" });
const noteLine = el("div", { class: "agents-note", hidden: true });
bar.append(aggBadge, pillsBox, vramBadge, noteLine);

export const agentsStrip = bar;

function fmtK(n) {
    if (!Number.isFinite(n) || n <= 0) return "0";
    return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

function slotLabel(s) {
    if (s.role === "main") return "Principal";
    if (s.role === "side") return "Annexe";
    return `Sub #${s.id}`;
}

function makePill(s, onAction) {
    const dot = el("span", { class: `agents-dot state-${s.state || "idle"}`, "aria-hidden": "true" });
    const speed = s.state === "writing" && s.tok_s > 0 ? ` · ${Math.round(s.tok_s)} t/s` : "";
    const stateWord = s.state === "parked" ? "RAM" : s.state === "tool" ? "Tool" : s.state === "reading" ? "Reading" : s.state === "writing" ? "Writing" : "";
    const text = el("span", { class: "agents-pill-text num" }, `${slotLabel(s)}${stateWord ? ` · ${stateWord}` : ""}${speed} · ${fmtK(s.pos)}/${fmtK(s.max_ctx)}`);
    const parkBtn = el("button", {
        type: "button",
        class: "agents-ctl",
        title: "Parker en RAM (libère la VRAM)",
        "aria-label": `Parker ${slotLabel(s)} en RAM`,
        hidden: s.role === "main" || s.state === "parked",
        onclick: (ev) => {
            ev.stopPropagation();
            onAction?.(s.id, "park");
        },
    }, "⏸");
    const stopBtn = el("button", {
        type: "button",
        class: "agents-ctl",
        title: "Arrêter ce slot",
        "aria-label": `Arrêter ${slotLabel(s)}`,
        onclick: (ev) => {
            ev.stopPropagation();
            onAction?.(s.id, "cancel");
        },
    }, "×");
    const pill = el("div", {
        class: `agents-pill role-${s.role || "sub"} state-${s.state || "idle"}`,
        tabIndex: 0,
        onclick: () => onAction?.(s.id, "focus"),
    }, dot, text, parkBtn, stopBtn);
    if (s.cow_tokens > 0) {
        pill.title = `${fmtK(s.cow_tokens)} tokens partagés CoW${s.lookup_hits ? ` · +${s.lookup_hits} WorkspaceLookup` : ""}`;
    }
    return pill;
}

/**
 * Updates the conditional multi-agent strip from a `GET /v1/slots` snapshot.
 * Passing `null` or `slots.length <= 1` hides the strip entirely (zero solo clutter).
 */
export function drawAgentsStrip(snapshot, onAction) {
    const slots = snapshot?.slots ?? [];
    if (slots.length <= 1) {
        bar.hidden = true;
        return;
    }
    bar.hidden = false;
    const agg = Number(snapshot.agg_tok_s || 0);
    const ref = Number(snapshot.solo_ref_tok_s || 0);
    const gain = ref > 0 ? agg / ref : 0;
    const cow = slots.reduce((acc, s) => acc + (s.cow_tokens || 0), 0);
    const hits = slots.reduce((acc, s) => acc + (s.lookup_hits || 0), 0);
    aggBadge.textContent = `${Math.round(agg)} tok/s${gain >= 1.1 ? ` · ${gain.toFixed(1)}× batch` : ""}`;
    aggBadge.title = `${fmtK(cow)} tokens partagés CoW · +${hits} tokens gratuits (WorkspaceLookup)`;

    pillsBox.replaceChildren(...slots.map((s) => makePill(s, onAction)));

    const expPct = Math.round(snapshot.vram_experts_pct || 0);
    const slotMb = Math.round(snapshot.vram_slots_mb || 0);
    vramBadge.hidden = expPct <= 0 && slotMb <= 0;
    vramBadge.textContent = expPct > 0 ? `VRAM: ${expPct}% Exp · ${slotMb} Mo slots` : `${slotMb} Mo slots`;

    const waiting = slots.find((s) => s.reason);
    if (waiting) {
        noteLine.hidden = false;
        const eta = waiting.eta_s > 0 ? ` (~${Math.ceil(waiting.eta_s)} s)` : "";
        noteLine.textContent = `${waiting.reason}${eta}`;
    } else {
        noteLine.hidden = true;
        noteLine.textContent = "";
    }
}
