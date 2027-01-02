// Unified "Chat partagé" mini-drawer (Ctrl+K / Esc) + contextual selection popover:
// shares the main conversation's KV cache via O(1) CoW fork (`X-Keyhole-Aside: 1`, `X-Keyhole-Fork: live`),
// supports multi-turn follow-ups, and accepts an optional quoted excerpt (automatically pasted when
// highlighting text in the main chat, with an inline edit button to refine it before sending).
import { el, fill } from "./dom.js";

/**
 * Builds the optional X-Keyhole-* request headers for the shared mini-chat.
 * Standard OpenAI/Anthropic SDKs remain 100% compatible.
 */
export function sideHeaders({ maxCtx = 8192 } = {}) {
    return {
        "X-Keyhole-Parent": "active",
        "X-Keyhole-Fork": "live",
        "X-Keyhole-Aside": "1",
        "X-Keyhole-Ephemeral": "1",
        "X-Keyhole-Max-Ctx": String(maxCtx),
        "X-Keyhole-Priority": "low",
    };
}

/**
 * Creates the unified shared-context mini-chat controller + selection popover.
 * Callbacks: `{ onAsk(text, headers, history), onInject(text), onSummarize(slotId, history), onClose(slotId), getParentPos() }`.
 */
export function createAsideDrawer(callbacks = {}) {
    let slotId = null;
    let lastReply = "";
    let quote = "";
    let editingQuote = false;
    let thread = []; // [{ role: "user" | "assistant", text }]

    const title = el("span", { class: "aside-title" }, "Chat partagé");
    const forkBadge = el("span", { class: "aside-badge num" });
    const clearBtn = el("button", { type: "button", class: "aside-mode", hidden: true, onclick: () => { thread = []; lastReply = ""; renderThread(); clearBtn.hidden = true; foot.hidden = true; updateBadge(); } }, "Effacer");
    const closeTop = el("button", { type: "button", class: "aside-close", "aria-label": "Fermer le chat partagé", onclick: () => close() }, "×");
    const head = el("header", { class: "aside-head" }, title, forkBadge, clearBtn, closeTop);

    const quoteText = el("span", { class: "aside-quote-text" });
    const quoteEditBtn = el("button", { type: "button", class: "aside-quote-edit-btn", title: "Modifier l'extrait collé", "aria-label": "Modifier l'extrait", onclick: () => toggleEditQuote() }, "✎");
    const quoteRmBtn = el("button", { type: "button", class: "aside-quote-rm", "aria-label": "Retirer l'extrait", onclick: () => setQuote("") }, "×");
    const quoteRow = el("div", { class: "aside-quote-row" }, quoteText, quoteEditBtn, quoteRmBtn);
    const quoteEditor = el("textarea", { class: "aside-quote-editor", rows: 3, hidden: true, oninput: () => { quote = quoteEditor.value; renderQuotePreview(); } });
    const quoteBox = el("div", { class: "aside-quote", hidden: true }, quoteRow, quoteEditor);

    const answer = el("div", { class: "aside-answer", role: "log", "aria-live": "polite" });
    const input = el("textarea", { class: "aside-input", rows: 2, placeholder: "Poser une question sur le contexte partagé…" });
    const sendBtn = el("button", { type: "button", class: "aside-send", onclick: () => submit() }, "Envoyer");

    const injectBtn = el("button", { type: "button", class: "aside-act", onclick: () => lastReply && callbacks.onInject?.(lastReply) }, "Injecter au fil principal");
    const sumBtn = el("button", { type: "button", class: "aside-act", onclick: () => callbacks.onSummarize?.(slotId, thread) }, "Résumer (3 lignes)");
    const foot = el("footer", { class: "aside-foot", hidden: true }, sumBtn, injectBtn);

    const root = el("aside", { class: "aside-drawer is-split", role: "complementary", "aria-label": "Chat partagé", hidden: true }, head, quoteBox, answer, el("div", { class: "aside-compose" }, input, sendBtn), foot);

    // Floating contextual popover shown near the cursor when text is selected inside `.log`.
    const popShare = el("button", { type: "button", class: "sel-pop-btn", onmousedown: e => e.preventDefault(), onclick: () => openFromSelection() }, "↳ Chat partagé");
    const popover = el("div", { class: "sel-pop", role: "toolbar", "aria-label": "Actions sur la sélection", hidden: true }, popShare);
    let selectedText = "";

    function fmtK(n) {
        return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
    }

    function updateBadge(extra = "") {
        if (extra) { forkBadge.textContent = extra; return; }
        const pos = callbacks.getParentPos?.() ?? 0;
        forkBadge.textContent = pos > 0 ? `CoW @ ${fmtK(pos)}` : "partagé";
    }

    function renderQuotePreview() {
        const clean = quote.replace(/\s+/g, " ").trim();
        quoteText.textContent = clean ? `« ${clean.slice(0, 160)}${clean.length > 160 ? "…" : ""} »` : "";
    }

    function toggleEditQuote(force) {
        editingQuote = force !== undefined ? force : !editingQuote;
        quoteEditor.hidden = !editingQuote;
        quoteEditBtn.classList.toggle("active", editingQuote);
        if (editingQuote) {
            quoteEditor.value = quote;
            quoteEditor.focus();
        }
    }

    function setQuote(text) {
        quote = String(text ?? "").trim().slice(0, 2400);
        editingQuote = false;
        quoteEditor.hidden = true;
        quoteEditBtn.classList.remove("active");
        quoteBox.hidden = !quote;
        renderQuotePreview();
    }

    function renderThread() {
        if (!thread.length) {
            fill(answer);
            return;
        }
        fill(answer, thread.map(m => el("div", { class: `aside-msg aside-${m.role}` }, m.text)));
        answer.scrollTop = answer.scrollHeight;
    }

    function open(opts = {}) {
        updateBadge();
        if (opts.quote !== undefined) setQuote(opts.quote);
        root.hidden = false;
        popover.hidden = true;
        input.focus();
    }

    function openFromSelection() {
        const q = selectedText;
        popover.hidden = true;
        window.getSelection?.()?.removeAllRanges?.();
        open({ quote: q });
    }

    function close() {
        if (slotId !== null) {
            callbacks.onClose?.(slotId);
            slotId = null;
        }
        root.hidden = true;
    }

    function submit() {
        const raw = input.value.trim();
        const q = (editingQuote ? quoteEditor.value : quote).trim();
        if (!raw && !q) return;
        const userText = q && raw
            ? `À propos de cet extrait :\n> ${q.replace(/\n/g, "\n> ")}\n\n${raw}`
            : q
                ? `Explique cet extrait :\n> ${q.replace(/\n/g, "\n> ")}`
                : raw;
        const displayUser = raw || `« ${q.replace(/\s+/g, " ").slice(0, 120)}${q.length > 120 ? "…" : ""} »`;
        const prior = thread.slice();
        lastReply = "";
        foot.hidden = true;
        thread.push({ role: "user", text: displayUser });
        thread.push({ role: "assistant", text: "…" });
        renderThread();
        clearBtn.hidden = false;
        callbacks.onAsk?.(userText, sideHeaders(), prior);
        input.value = "";
        if (q) setQuote("");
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

    function bindSelection(container) {
        const hide = () => { popover.hidden = true; };
        container.addEventListener("mouseup", () => {
            requestAnimationFrame(() => {
                const sel = window.getSelection?.();
                const text = sel?.toString().trim() ?? "";
                if (!sel || sel.isCollapsed || !text || !sel.rangeCount) return hide();
                const anchor = sel.anchorNode;
                if (!anchor || !container.contains(anchor)) return hide();
                const nodeEl = n => (n?.nodeType === 1 ? n : n?.parentElement);
                const range = sel.getRangeAt(0);
                const startOk = nodeEl(range.startContainer)?.closest?.(".reply, .think-text");
                const endOk = nodeEl(range.endContainer)?.closest?.(".reply, .think-text");
                if (!startOk || !endOk || !container.contains(startOk) || !container.contains(endOk)) return hide();
                const rect = range.getBoundingClientRect();
                if (rect.width === 0 && rect.height === 0) return hide();
                selectedText = text;
                popover.hidden = false;
                const popW = popover.offsetWidth || 130;
                const left = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left + rect.width / 2 - popW / 2));
                const top = Math.max(8, rect.top > 46 ? rect.top - 36 : rect.bottom + 8);
                popover.style.left = `${Math.round(left)}px`;
                popover.style.top = `${Math.round(top)}px`;
            });
        });
        container.addEventListener("wheel", hide, { passive: true });
        document.addEventListener("mousedown", (ev) => {
            if (!popover.hidden && !popover.contains(ev.target)) hide();
        });
    }

    return {
        root,
        popover,
        open,
        close,
        bindSelection,
        setSlotId(id) {
            slotId = id;
        },
        setMeta(info) {
            if (info?.fallbackTail) updateBadge("contexte récent");
            else if (info?.cachedTokens > 0) updateBadge(`CoW · ${fmtK(info.cachedTokens)} tok`);
            else if (info?.forked) updateBadge("CoW live");
            else updateBadge();
        },
        setReply(text, done = false) {
            lastReply = text;
            if (thread.length) {
                const tail = thread.at(-1);
                if (tail.role === "assistant") tail.text = text;
                else thread.push({ role: "assistant", text });
                renderThread();
                clearBtn.hidden = false;
            } else {
                answer.textContent = text;
            }
            foot.hidden = !done || !text;
        },
        bindShortcut(target = document) {
            target.addEventListener("keydown", (ev) => {
                if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
                    ev.preventDefault();
                    if (root.hidden) open();
                    else close();
                } else if (ev.key === "Escape") {
                    popover.hidden = true;
                    if (!root.hidden) close();
                }
            });
        },
    };
}
