// Ephemeral "Question annexe" drawer (Ctrl+K / Esc): lets the user ask a quick side question
// while the main agent keeps working, without polluting or invalidating the main KV cache.
// Zero clutter in solo mode: stays hidden until opened via shortcut or the subtle composer button.
import { el } from "./dom.js";

/**
 * Builds the optional X-Keyhole-* request headers for a side question.
 * Standard OpenAI/Anthropic SDKs remain 100% compatible.
 */
export function sideHeaders({ mode = "live", maxCtx = 8192 } = {}) {
    return {
        "X-Keyhole-Parent": "active",
        "X-Keyhole-Fork": mode === "clean" ? "clean" : "live",
        "X-Keyhole-Ephemeral": "1",
        "X-Keyhole-Max-Ctx": String(maxCtx),
        "X-Keyhole-Priority": "low",
    };
}

/**
 * Creates a self-contained side-question drawer controller.
 * Callbacks: `{ onAsk(text, headers), onInject(text), onSummarize(), onClose(slotId), getParentPos() }`.
 */
export function createAsideDrawer(callbacks = {}) {
    let mode = "live";
    let slotId = null;
    let lastReply = "";

    const ctxLive = el("button", { type: "button", class: "aside-mode active", onclick: () => setMode("live") }, "Avec contexte");
    const ctxClean = el("button", { type: "button", class: "aside-mode", onclick: () => setMode("clean") }, "Vierge");
    const forkBadge = el("span", { class: "aside-badge num" });
    const closeTop = el("button", { type: "button", class: "aside-close", "aria-label": "Fermer la question annexe", onclick: () => close() }, "×");
    const head = el("header", { class: "aside-head" }, el("span", { class: "aside-title" }, "Question annexe"), ctxLive, ctxClean, forkBadge, closeTop);

    const answer = el("div", { class: "aside-answer", role: "log", "aria-live": "polite" });
    const input = el("textarea", { class: "aside-input", rows: 2, placeholder: "Poser une question annexe sans interrompre l'agent principal…" });
    const sendBtn = el("button", { type: "button", class: "aside-send", onclick: () => submit() }, "Envoyer");

    const injectBtn = el("button", { type: "button", class: "aside-act", onclick: () => lastReply && callbacks.onInject?.(lastReply) }, "Injecter au fil principal");
    const sumBtn = el("button", { type: "button", class: "aside-act", onclick: () => callbacks.onSummarize?.(slotId) }, "Résumer (3 lignes)");
    const foot = el("footer", { class: "aside-foot", hidden: true }, injectBtn, sumBtn);

    const root = el("aside", { class: "aside-drawer", role: "complementary", "aria-label": "Question annexe", hidden: true }, head, answer, el("div", { class: "aside-compose" }, input, sendBtn), foot);

    function fmtK(n) {
        return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
    }

    function updateBadge() {
        const pos = callbacks.getParentPos?.() ?? 0;
        forkBadge.textContent = mode === "live" ? `fork @ ${fmtK(pos)} · 0 ms` : "contexte vierge";
    }

    function setMode(next) {
        mode = next;
        ctxLive.classList.toggle("active", mode === "live");
        ctxClean.classList.toggle("active", mode === "clean");
        updateBadge();
    }

    function open() {
        updateBadge();
        root.hidden = false;
        input.focus();
    }

    function close() {
        if (slotId !== null) {
            callbacks.onClose?.(slotId);
            slotId = null;
        }
        root.hidden = true;
    }

    function submit() {
        const text = input.value.trim();
        if (!text) return;
        lastReply = "";
        foot.hidden = true;
        answer.textContent = "";
        callbacks.onAsk?.(text, sideHeaders({ mode }));
        input.value = "";
    }

    input.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && !ev.shiftKey) {
            ev.preventDefault();
            submit();
        } else if (ev.key === "Escape") {
            ev.preventDefault();
            close();
        }
    });

    return {
        root,
        open,
        close,
        setSlotId(id) {
            slotId = id;
        },
        setReply(text, done = false) {
            lastReply = text;
            answer.textContent = text;
            foot.hidden = !done || !text;
        },
        bindShortcut(target = document) {
            target.addEventListener("keydown", (ev) => {
                if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
                    ev.preventDefault();
                    if (root.hidden) open();
                    else close();
                } else if (ev.key === "Escape" && !root.hidden) {
                    close();
                }
            });
        },
    };
}
