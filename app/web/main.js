// The page of Keyhole's app: what the host holds, shown, and the person's words and answers sent back. It is this
// repository's own code and loads nothing else. The parts are in ui/ (the frame, the conversation, the message box,
// the engine's panel) and screens/ (the engine, the models, the settings); this file starts them and hands them the
// host's events.
import { apply, call, listen } from "./state.js";
import { drawAgain } from "./ui/again.js";
import { composer, drawComposer, focusBox } from "./ui/composer.js";
import { el } from "./ui/dom.js";
import { forget, jobWords, running, seconds, subWords } from "./ui/items.js";
import { drawLine, soon } from "./ui/line.js";
import { change, chatHead, drawHead, drawLog, log, place, runningRows, strips, trim } from "./ui/log.js";
import { divider, heard, live, pane, unsaved } from "./pane/pane.js";
import { page, post, redraw } from "./ui/page.js";
import { underWay } from "./screens/benchmark-view.js";
import { drawRail, rail } from "./ui/rail.js";
import { drawScreens, screen } from "./ui/screens.js";
import { drawSide, side } from "./ui/side.js";
import { strip } from "./ui/strip.js";
import { agentsStrip, drawAgentsStrip } from "./ui/agents.js";
import { createAsideDrawer, sideHeaders } from "./ui/aside.js";
import { bgStrip, drawBg } from "./ui/bg.js";
import { createForkDialog } from "./ui/fork.js";
import { drawTop, top } from "./ui/top.js";
import { viewer } from "./ui/viewer.js";

// The token: the host gives it to the first page that asks after its start, and to no other. It is kept for this
// window's reloads, and it is in no address. A page that comes second has no key and says so.
try { page.token = sessionStorage.getItem("keyhole") ?? ""; } catch {}
if (!page.token) {
    const claimed = await call("", "", "/api/claim").catch(() => ({}));
    page.token = claimed.token ?? "";
    page.gone = page.token ? "" : claimed.status === 403 ? "This window's key was already taken. Close it and open Keyhole again." : "Keyhole's host does not answer. Close this window and open Keyhole again.";
    try { sessionStorage.setItem("keyhole", page.token); } catch {}
}

const aside = createAsideDrawer({
    getParentPos: () => page.state.status?.used ?? 0,
    onAsk: async (text, headers, history = []) => {
        aside.setReply("…");
        const answer = await post("/api/aside", { text, headers, history }).catch(() => ({ status: 500, error: "host unreachable" }));
        if (answer.status === 200) {
            aside.setSlotId(answer.slotId ?? null);
            aside.setMeta(answer);
            aside.setReply(answer.reply || "(empty reply)", true);
        } else {
            aside.setReply(`Erreur : ${answer.error || answer.status}`, false);
        }
    },
    onInject: (reply) => {
        redraw.write?.(`[Note annexe]\n${reply}\n\n`);
        aside.close();
    },
    onSummarize: async (slotId, history = []) => {
        aside.setReply("Résumé…");
        const headers = sideHeaders();
        const answer = await post("/api/aside", { text: "Résume ta réponse précédente en 3 lignes concises.", headers, history }).catch(() => ({ status: 500 }));
        if (answer.status === 200) { aside.setMeta(answer); aside.setReply(answer.reply || "", true); }
    },
    onClose: (slotId) => {
        if (slotId) post("/api/slots/action", { id: slotId, action: "cancel" }).catch(() => {});
    },
});
const forkDialog = createForkDialog();
aside.bindShortcut(document);
aside.bindSelection(log);
redraw.aside = () => aside.open();
redraw.fork = (idx) => forkDialog.open(idx);

const said = el("div", { class: "said", "aria-live": "polite" });
// The frame: the left bar, the middle, and the right bar; with the preview pane open (pane/pane.js), the divider and the
// pane between the middle and the right bar, which then folds to its strip.
document.body.append(top, el("div", { class: "frame" }, rail, el("main", { class: "main" }, chatHead, bgStrip, agentsStrip, strips, log, composer, screen), divider, pane, side, strip), aside.popover, aside.root, forkDialog.root, said, viewer);
redraw.rail = drawRail;
redraw.focus = focusBox;

// The host's events. A reply's text comes many times a second: what it touched is brought up to date once a frame,
// a block that only grew in place, the line of a turn's end put under its node, anything else by a new node for that
// item. The bars and the screens are drawn again for every event but those of the conversation's items.
const touched = new Map();
function flush() {
    change(() => { trim(); for (const [n, how] of touched) place(n, how); drawAgain(); });
    touched.clear();
    live(); // a file the model writes, shown in the pane as it comes
    drawTop(); // the engine's word follows the conversation's items too: a question, a note on making room
}
/** An item to draw again at the next frame; `how` it changed: "grew" (its text), "end" (the line of its turn's end came) or
 *  "whole" (anything else), gathered until then (log.js, `place`). */
const touch = (n, how) => {
    if (!touched.size) requestAnimationFrame(flush);
    touched.set(n, (touched.get(n) ?? new Set()).add(how));
};
function on(e) {
    // The hardware's loads and the engine's memory, twice a second while the engine runs (app.mjs): into the app's view,
    // for the panels alone.
    if (e.type === "hw") { apply(page.state, e); drawScreens(); drawSide(); return; }
    // The engine's last log lines (app.mjs): sent alone instead of the app's whole state.
    if (e.type === "tail") { apply(page.state, e); drawScreens(); return; }
    // How far a measurement's run is, ten times a second (app/bench.mjs): the Benchmark tab takes it with its next step.
    if (e.type === "bench") { apply(page.state, e); return; }
    const st = page.state, n = apply(st, e), asking = e.type === "patch" && e.patch.state === "asking";
    heard(e); // the preview pane: files changed, a call ended, another conversation
    if (e.type === "state") { drawHead(); drawBg(st.bg); drawRail(); drawLog(); drawComposer(); redraw.marks?.(); if (document.activeElement === document.body) focusBox(); }
    else if (n !== undefined) {
        if (e.type === "patch" && e.patch.state) e.patch.state === "running" ? running.set(st.chat.items[n].id, Date.now()) : running.delete(st.chat.items[n].id); // a call's start, kept while it runs
        if (e.type === "again") forget(n);
        const keys = e.type === "patch" ? Object.keys(e.patch).sort().join() : "";
        const how = e.type === "delta" ? "grew" : keys === "end" ? "end" : (keys === "result,sub" || keys === "result" || keys === "sub") && st.chat.items[n].name === "Agent" ? "sub" : "whole";
        touch(n, how);
        if (asking) said.textContent = "The model asks for your permission.";
        return soon();
    } else if (e.type === "busy") {
        drawRail(); drawComposer();
        if (!e.busy) {
            said.textContent = "The reply has ended.";
            // A thinking that a stop or a failure cut off has no time of its own: it said "Thinking…" while the turn ran.
            st.chat.items.forEach((item, i) => item.t === "think" && item.ms == null && touch(i, "whole"));
        }
    }
    else if (e.type === "status") { redraw.blank(); drawComposer(); }
    else if (e.type === "queue") { drawComposer(); return; }
    else if (e.type === "bg") { drawBg(st.bg); return; }
    else if (e.type === "busyChats" || e.type === "askingChats" || e.type === "multislot") { drawRail(); drawTop(); return; }
    else if (e.type === "chats") { drawRail(); drawHead(); }
    else if (e.type !== "turn" && e.type !== "last") { drawHead(); drawRail(); drawComposer(); } // allow, app
    if (e.type !== "turn" && !touched.size) drawAgain(); // items yet to be drawn: with them, at the next frame
    drawTop();
    drawScreens(); // before the right bar, which folds away over a screen: the first state chooses the screen the window opens on
    drawSide();
    soon();
}
drawTop(); drawHead(); drawRail(); drawLog(); drawComposer(); drawSide(); drawLine();
focusBox();

// Once a second: the seconds of a model that is loading and of each command that runs. Four times a second while a
// turn runs: its seconds in the status line, so that they step evenly. Of a measurement the top bar says the speed on
// every screen, and no event draws that. With none of these the bars and the screens are drawn by their events alone.
setInterval(() => {
    const st = page.state, rows = runningRows(), jobs = document.querySelectorAll(".tool.job-live");
    const loading = st.app && ["waiting", "starting", "loading"].includes(st.app.phase);
    if ((st.bg?.length ?? 0) > 0) drawBg(st.bg);
    if (!loading && !st.busy && !rows.length && !jobs.length && !underWay(st.app?.bench?.job)) return;
    drawTop();
    drawScreens();
    drawSide();
    for (const node of rows) node.querySelector(".went").textContent = seconds({ id: node.dataset.id });
    for (const node of jobs) {
        const it = st.chat.items.find(i => i.id === node.dataset.id);
        if (it?.job) node.querySelector(".went").textContent = jobWords(it.job);
        else if (it?.name === "Agent" && it?.sub) node.querySelector(".went").textContent = subWords(it.sub);
    }
}, 1000);
setInterval(() => page.state.busy && drawLine(), 250);
let slotsShown = 0;
setInterval(async () => {
    if (!page.token || (!page.state.busy && !(page.state.busyChats?.length) && aside.root.hidden && slotsShown <= 1)) return;
    const snap = await post("/api/slots").catch(() => null);
    if (!snap || snap.status !== 200) return;
    slotsShown = snap.slots?.length ?? 0;
    drawAgentsStrip(snap, (id, act) => {
        if (act === "park" || act === "cancel") post("/api/slots/action", { id, action: act }).catch(() => {});
    });
}, 500);
// Esc stops a reply; a question is answered by its buttons alone. An Esc that closes a picture shown whole, or that
// ends the typing of a character through the system's input method, is that alone.
document.addEventListener("keydown", e => { if (e.key === "Escape" && page.state.busy && !viewer.open && !e.isComposing && !e.defaultPrevented) post("/api/stop"); });

// Closing the window with an edit of a file not saved (pane/code.js) asks first. A browser's window (the Edge window) asks
// in its own words, at the page's beforeunload. Keyhole.exe's window asks the page itself when its close button is pressed
// (`keyholeClosing`, app/native/src/window.rs): the window is told to wait while the pane asks the person (save, drop, keep
// editing; host/shell.mjs, `{"closing": "asking"}`), and to close once the page lets it (`{"close": true}`).
addEventListener("beforeunload", e => { if (unsaved()) { e.preventDefault(); e.returnValue = ""; } });
window.keyholeClosing = async () => {
    if (unsaved()) post("/api/close", { asking: true });
    if (await redraw.mayLeave?.() ?? true) post("/api/close");
};

// An event the page fails to draw is said in its console, and the stream goes on: the next one may draw.
const taken = e => { try { on(e); } catch (error) { console.error(error); } };
if (page.token) listen("", page.token, taken).catch(() => {}).then(() => {
    page.gone = "The connection to Keyhole is gone: its host has ended. Close this window and open Keyhole again: its Start page then offers the log of what happened.";
    Object.assign(page.state, { busy: false });
    page.state.status.ready = false;
    drawHead(); drawComposer(); drawTop(); drawSide(); drawLine();
});
