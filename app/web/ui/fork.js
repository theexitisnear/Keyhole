// Conversation fork modal: triggered from any turn's `⑂ Fork` button, auto-selects every turn
// up to and including that turn, and lets the user keep/drop individual agent replies before opening
// a new conversation with the selected history.
import { el, fill } from "./dom.js";
import { page, post, redraw } from "./page.js";

const excerpt = text => {
    const clean = String(text ?? "").replace(/\s+/g, " ").trim();
    return clean.length > 110 ? clean.slice(0, 107) + "…" : clean || "(vide)";
};

/** Groups conversation `items` into turns: `{ userIdx, userText, replies: [{ idxs, preview, kind }] }`. */
function groupTurns(items) {
    const turns = [];
    let cur = null;
    for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (it.t === "user") {
            cur = { userIdx: i, userText: excerpt(it.text || (it.pictures?.length ? "[image]" : "")), replies: [], endIdx: i };
            turns.push(cur);
        } else if (cur && (it.t === "text" || it.t === "tool")) {
            cur.endIdx = i;
            if (it.t === "text" && it.text?.trim()) {
                cur.replies.push({ idx: i, kind: "text", preview: excerpt(it.text) });
            } else if (it.t === "tool") {
                cur.replies.push({ idx: i, kind: "tool", preview: `${it.name}${it.input?.file_path ? ` ${it.input.file_path}` : it.input?.command ? ` ${excerpt(it.input.command).slice(0, 48)}` : ""}` });
            }
        }
    }
    return turns;
}

export function createForkDialog() {
    const listBox = el("div", { class: "fork-list" });
    const countEl = el("span", { class: "fork-count num" });
    const errEl = el("p", { class: "fork-err", hidden: true });
    const close = () => { overlay.hidden = true; };

    let currentTurns = [];
    let selectedUsers = new Set();
    let selectedReplies = new Set();

    const updateCount = () => {
        countEl.textContent = `${selectedUsers.size} tour${selectedUsers.size === 1 ? "" : "s"} · ${selectedReplies.size} réponse${selectedReplies.size === 1 ? "" : "s"}`;
        createBtn.disabled = selectedUsers.size === 0;
    };

    const renderList = () => {
        fill(listBox, currentTurns.map((t, ti) => {
            const uCheck = el("input", {
                type: "checkbox",
                checked: selectedUsers.has(t.userIdx),
                onchange: (e) => {
                    if (e.target.checked) {
                        selectedUsers.add(t.userIdx);
                        for (const r of t.replies) selectedReplies.add(r.idx);
                    } else {
                        selectedUsers.delete(t.userIdx);
                        for (const r of t.replies) selectedReplies.delete(r.idx);
                    }
                    renderList();
                },
            });
            const repliesEl = t.replies.filter(r => r.kind === "text").map(r => el("label", { class: "fork-reply" },
                el("input", {
                    type: "checkbox",
                    checked: selectedReplies.has(r.idx),
                    disabled: !selectedUsers.has(t.userIdx),
                    onchange: (e) => {
                        if (e.target.checked) selectedReplies.add(r.idx);
                        else selectedReplies.delete(r.idx);
                        updateCount();
                    },
                }),
                el("span", { class: "fork-reply-tag" }, "Agent"),
                el("span", { class: "fork-reply-text" }, r.preview)));
            return el("div", { class: "fork-turn" + (selectedUsers.has(t.userIdx) ? " on" : "") },
                el("label", { class: "fork-user" }, uCheck, el("span", { class: "fork-turn-num num" }, `#${ti + 1}`), el("span", { class: "fork-user-text" }, t.userText)),
                repliesEl.length ? el("div", { class: "fork-replies" }, repliesEl) : null);
        }));
        updateCount();
    };

    const createBtn = el("button", {
        type: "button",
        class: "btn primary small",
        onclick: async () => {
            errEl.hidden = true;
            createBtn.disabled = true;
            const keepItems = [...selectedUsers, ...selectedReplies].sort((a, b) => a - b);
            const answer = await post("/api/fork", { fromId: page.state.chat.id, keepItems }).catch(() => ({ status: 500, error: "host unreachable" }));
            createBtn.disabled = false;
            if (answer.status !== 200) {
                errEl.hidden = false;
                errEl.textContent = answer.error || `Erreur ${answer.status}`;
                return;
            }
            close();
            redraw.go("");
            redraw.focus?.();
        },
    }, "Créer le fork");

    const allBtn = el("button", { type: "button", class: "btn small", onclick: () => {
        for (const t of currentTurns) { selectedUsers.add(t.userIdx); for (const r of t.replies) selectedReplies.add(r.idx); }
        renderList();
    } }, "Tout");
    const noneBtn = el("button", { type: "button", class: "btn small", onclick: () => {
        selectedUsers.clear(); selectedReplies.clear(); renderList();
    } }, "Aucun");

    const panel = el("div", { class: "fork-panel", role: "dialog", "aria-modal": "true", "aria-label": "Forker la conversation" },
        el("header", { class: "fork-head" }, el("strong", {}, "⑂ Forker la conversation"), countEl, el("button", { type: "button", class: "aside-close", "aria-label": "Fermer", onclick: close }, "×")),
        el("p", { class: "fork-hint" }, "Les tours jusqu'au point choisi sont cochés. Décocher une réponse de l'agent la retire du nouveau chat."),
        listBox,
        errEl,
        el("footer", { class: "fork-foot" }, allBtn, noneBtn, el("span", { class: "fork-spacer" }), el("button", { type: "button", class: "btn small", onclick: close }, "Annuler"), createBtn));

    const overlay = el("div", { class: "fork-overlay", hidden: true, onclick: (e) => { if (e.target === overlay) close(); } }, panel);

    return {
        root: overlay,
        open(endItemIndex) {
            currentTurns = groupTurns(page.state.chat.items ?? []);
            selectedUsers = new Set();
            selectedReplies = new Set();
            for (const t of currentTurns) {
                if (t.userIdx <= endItemIndex) {
                    selectedUsers.add(t.userIdx);
                    for (const r of t.replies) {
                        if (r.idx <= endItemIndex) selectedReplies.add(r.idx);
                    }
                }
            }
            errEl.hidden = true;
            renderList();
            overlay.hidden = false;
        },
        close,
    };
}
