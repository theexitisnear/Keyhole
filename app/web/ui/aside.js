// Ephemeral "Question annexe" & multi-turn "Scindé" drawer (Ctrl+K / Esc) + contextual selection popover:
// highlight text in the conversation to pop up `↳ Annexe` (quick one-shot CoW fork) or `⑂ Scinder`
// (persistent multi-turn forked thread beside the chat) without interrupting the main agent.
import { el, fill } from "./dom.js";

/**
 * Builds the optional X-Keyhole-* request headers for a side question or split thread.
 * Standard OpenAI/Anthropic SDKs remain 100% compatible.
 */
export function sideHeaders({ mode = "live", maxCtx = 8192 } = {}) {
    const isClean = mode === "clean";
    return {
        ...(isClean ? {} : { "X-Keyhole-Parent": "active" }),
        "X-Keyhole-Fork": isClean ? "clean" : "live",
        "X-Keyhole-Ephemeral": mode === "split" ? "0" : "1",
        "X-Keyhole-Max-Ctx": String(maxCtx),
        "X-Keyhole-Priority": "low",
    };
}

/**
 * Creates a self-contained side-question & split-thread drawer controller plus selection popover.
 * Callbacks: `{ onAsk(text, headers, history), onInject(text), onSummarize(slotId, history), onClose(slotId), getParentPos() }`.
 */
export function createAsideDrawer(callbacks = {}) {
    let mode = "live"; // "live" | "split" | "clean"
    let slotId = null;
    let lastReply = "";
    let quote = "";
    let thread = []; // [{ role: "user" | "assistant", text }]

    const ctxLive = el("button", { type: "button", class: "aside-mode active", onclick: () => setMode("live") }, "Annexe");
    const ctxSplit = el("button", { type: "button", class: "aside-mode", onclick: () => setMode("split") }, "Scindé");
    const ctxClean = el("button", { type: "button", class: "aside-mode", onclick: () => setMode("clean") }, "Vierge");
    const forkBadge = el("span", { class: "aside-badge num" });
    const closeTop = el("button", { type: "button", class: "aside-close", "aria-label": "Fermer la question annexe", onclick: () => close() }, "×");
    const head = el("header", { class: "aside-head" }, ctxLive, ctxSplit, ctxClean, forkBadge, closeTop);

    const quoteText = el("span", { class: "aside-quote-text" });
    const quoteBox = el("div", { class: "aside-quote", hidden: true },
        quoteText,
        el("button", { type: "button", class: "aside-quote-rm", "aria-label": "Retirer l'extrait", onclick: () => setQuote("") }, "×"));

    const answer = el("div", { class: "aside-answer", role: "log", "aria-live": "polite" });
    const input = el("textarea", { class: "aside-input", rows: 2, placeholder: "Poser une question annexe sans interrompre l'agent principal…" });
    const sendBtn = el("button", { type: "button", class: "aside-send", onclick: () => submit() }, "Envoyer");

    const clearBtn = el("button", { type: "button", class: "aside-act", hidden: true, onclick: () => { thread = []; lastReply = ""; renderThread(); foot.hidden = true; } }, "Effacer");
    const injectBtn = el("button", { type: "button", class: "aside-act", onclick: () => lastReply && callbacks.onInject?.(lastReply) }, "Injecter au fil principal");
    const sumBtn = el("button", { type: "button", class: "aside-act", onclick: () => callbacks.onSummarize?.(slotId, thread) }, "Résumer (3 lignes)");
    const foot = el("footer", { class: "aside-foot", hidden: true }, clearBtn, sumBtn, injectBtn);

    const root = el("aside", { class: "aside-drawer", role: "complementary", "aria-label": "Question annexe", hidden: true }, head, quoteBox, answer, el("div", { class: "aside-compose" }, input, sendBtn), foot);

    // Floating contextual popover shown near the cursor when text is selected inside `.log`.
    const popAnnexe = el("button", { type: "button", class: "sel-pop-btn", onmousedown: e => e.preventDefault(), onclick: () => openFromSelection("live") }, "↳ Annexe");
    const popSplit = el("button", { type: "button", class: "sel-pop-btn", onmousedown: e => e.preventDefault(), onclick: () => openFromSelection("split") }, "⑂ Scinder");
    const popover = el("div", { class: "sel-pop", role: "toolbar", "aria-label": "Actions sur la sélection", hidden: true }, popAnnexe, popSplit);
    let selectedText = "";

    function fmtK(n) {
        return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
    }

    function updateBadge(extra = "") {
        if (extra) { forkBadge.textContent = extra; return; }
        const pos = callbacks.getParentPos?.() ?? 0;
        forkBadge.textContent = mode === "clean" ? "vierge" : `fork @ ${fmtK(pos)}`;
    }

    function setQuote(text) {
        quote = String(text ?? "").trim().slice(0, 1200);
        quoteBox.hidden = !quote;
        quoteText.textContent = quote ? `« ${quote.replace(/\s+/g, " ").slice(0, 180)}${quote.length > 180 ? "…" : ""} »` : "";
    }

    function setMode(next) {
        mode = next;
        ctxLive.classList.toggle("active", mode === "live");
        ctxSplit.classList.toggle("active", mode === "split");
        ctxClean.classList.toggle("active", mode === "clean");
        root.classList.toggle("is-split", mode === "split");
        clearBtn.hidden = mode !== "split" || !thread.length;
        input.placeholder = mode === "split"
            ? "Continuer ce fil scindé (contexte partagé CoW)…"
            : "Poser une question annexe sans interrompre l'agent principal…";
        updateBadge();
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
        if (opts.mode) setMode(opts.mode);
        else updateBadge();
        if (opts.quote !== undefined) setQuote(opts.quote);
        root.hidden = false;
        popover.hidden = true;
        input.focus();
    }

    function openFromSelection(targetMode) {
        const q = selectedText;
        popover.hidden = true;
        window.getSelection?.()?.removeAllRanges?.();
        open({ mode: targetMode, quote: q });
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
        if (!raw) return;
        const text = quote ? `À propos de cet extrait :\n> ${quote.replace(/\n/g, "\n> ")}\n\n${raw}` : raw;
        const prior = mode === "split" ? thread.slice() : [];
        lastReply = "";
        foot.hidden = true;
        if (mode === "split") {
            thread.push({ role: "user", text: raw });
            thread.push({ role: "assistant", text: "…" });
            renderThread();
            clearBtn.hidden = false;
        } else {
            thread = [];
            answer.textContent = "…";
        }
        callbacks.onAsk?.(text, sideHeaders({ mode }), prior);
        input.value = "";
        if (quote) setQuote("");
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
                const rect = sel.getRangeAt(0).getBoundingClientRect();
                if (rect.width === 0 && rect.height === 0) return hide();
                selectedText = text;
                popover.hidden = false;
                const popW = popover.offsetWidth || 160;
                const left = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left + rect.width / 2 - popW / 2));
                const top = Math.max(8, rect.top > 46 ? rect.top - 36 : rect.bottom + 8);
                popover.style.left = `${Math.round(left)}px`;
                popover.style.top = `${Math.round(top)}px`;
            });
        });
        // Hide on manual wheel scroll or outside click (not auto-follow scroll while streaming).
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
            if (info?.cachedTokens > 0) updateBadge(`CoW · ${fmtK(info.cachedTokens)} tok`);
            else if (info?.forked) updateBadge("fork live");
            else updateBadge();
        },
        setReply(text, done = false) {
            lastReply = text;
            if (mode === "split" && thread.length) {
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
