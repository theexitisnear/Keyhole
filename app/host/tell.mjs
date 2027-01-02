// What the page is told. Every open stream of the page gets every event, as one line of JSON: the conversation's
// items as they come and change, the engine's status, the turn's line, the list of conversations, and a snapshot
// of it all when a page connects or the conversation changes as a whole.
import { WINDOWS } from "../common.mjs";
import { VERSION } from "../version.mjs";

/** How long after an event the blank line follows it that a page in Linux's window needs (`soon`), in ms. */
const AFTER = 15;
/** How often at most the page is told that a text has grown, in ms (`more`). The model writes some 200 tokens a second; a
 *  page told of each drew its window anew with every pass of the model, on the GPU that computes the next one. */
const GATHER = 50;

/** Sets the fields of `patch` on `item`; a field that is null or undefined is deleted. */
export const change = (item, patch) => {
    for (const [key, value] of Object.entries(patch)) if (value == null) delete item[key]; else item[key] = value;
};

/** The page's events for the host's state `h` (start.mjs). */
export function tell(h) {
    const write = line => { for (const res of h.pages) res.write(line); };
    const out = event => { write(JSON.stringify(event) + "\n"); soon(); };
    const isShown = rt => !rt || rt.chat.id === h.chat.id;
    const rtOf = rt => rt ?? h.activeRt();
    // The pieces of a text on their way to the page (`more`), kept per conversation runtime so switching chats never drops or leaks deltas.
    const release = (rt = h.activeRt(), silent = false) => {
        if (!rt?.held) return;
        const { timer, ...event } = rt.held;
        clearTimeout(timer);
        [rt.held, rt.sent] = [null, Date.now()];
        if (!silent && isShown(rt)) out(event);
    };
    const emit = event => { release(h.activeRt()); out(event); };
    // Linux's window (WebKitGTK 2.52) gives the page the first piece of what has come, and the rest only once more has
    // come: an event's end waited for the next event, and for good where none followed (an update stayed at "Unpacking").
    // So a blank line, which the page passes over (web/state.js), goes out a moment after the events there, and with each
    // look at the log (start.mjs, `tick`) for a page that was busy at that moment. WebView2 and Chromium hold nothing back.
    let after = null;
    const nudge = () => { if (!WINDOWS) write("\n"); };
    const soon = () => { if (!WINDOWS) after ??= setTimeout(() => { after = null; nudge(); }, AFTER); };
    const chatStates = () => {
        const busyList = h.busyChats(), askList = h.askingChats();
        const busyKey = JSON.stringify(busyList), askKey = JSON.stringify(askList);
        if (busyKey !== h.shownBusy) emit({ type: "busyChats", busyChats: JSON.parse((h.shownBusy = busyKey)) });
        if (askKey !== h.shownAsking) emit({ type: "askingChats", askingChats: JSON.parse((h.shownAsking = askKey)) });
    };
    const add = (item, rt) => {
        const r = rtOf(rt);
        r.chat.items.push(item);
        const n = r.chat.items.length - 1;
        if (isShown(r)) emit({ type: "item", n, item });
        return n;
    };
    const patch = (n, fields, rt) => {
        const r = rtOf(rt);
        if (n < 0 || !r.chat.items[n]) return;
        change(r.chat.items[n], fields);
        if (isShown(r)) emit({ type: "patch", n, patch: fields });
    };
    const more = (n, key, piece, rt) => {
        const r = rtOf(rt);
        r.chat.items[n][key] += piece;
        if (!isShown(r)) return;
        if (r.held && (r.held.n !== n || r.held.key !== key)) release(r);
        if (r.held) r.held.text += piece;
        else r.held = { type: "delta", n, key, text: piece, timer: setTimeout(() => release(r), Math.max(0, r.sent + GATHER - Date.now())) };
    };
    /** The items from the `n`th on taken away: a reply dropped, its message sent again (message.mjs). */
    const drop = (n, rt) => {
        const r = rtOf(rt);
        r.chat.items.length = n;
        if (isShown(r)) emit({ type: "again", n });
    };
    const note = (kind, words, rt) => add({ t: "note", kind, text: words }, rt);

    // What the page shows of the engine: the log's words, and until the engine answers, how far its start is.
    const view = () => {
        const v = h.status.view(), app = h.app, r = h.activeRt();
        const state = app?.word() || (v.ended ? "The engine has stopped" : h.ready ? (/^(|Starting)$/.test(v.state) ? "Ready" : v.state)
            : v.state === "Starting" ? "Starting" : v.started ? "Loading the model" : "Waiting for the engine");
        // `served`: where other programs reach the engine, its model's id and its whole context, and where another device's
        // do, with the key they need (web/screens/connect.js).
        const ready = h.ready && !v.ended && (!app || app.looking());
        return { ...v, state, ready, sees: h.env.sees, used: r.used || v.used, room: h.ctx, served: ready && h.served?.ctx ? { url: h.engine.origin, ...h.served, lan: app?.lan() ?? null } : null };
    };
    /** The status, if it has changed since the page was last told. */
    const status = () => {
        const now = JSON.stringify(view());
        if (now !== h.shown) emit({ type: "status", status: JSON.parse((h.shown = now)) });
    };
    // Which item is the message that can be sent again or edited (message.mjs), if there is one: with each turn's end.
    const last = (rt = h.activeRt()) => h.last?.(rt.chat) ?? null;
    const working = (on, rt) => {
        const r = rtOf(rt);
        r.busy = on;
        chatStates();
        if (isShown(r)) {
            if (!on) emit({ type: "last", last: last(r) });
            emit({ type: "busy", busy: r.busy });
        }
    };

    // The turn, as the status line over the message box tells it: per conversation runtime.
    const turnView = (rt) => {
        const r = rtOf(rt), { tally, flying } = r;
        if (!tally) return null;
        const live = h.status.live(), mine = !!flying && live.id === flying.id;
        return { since: tally.since, written: tally.written + (mine ? live.written : 0), wrote: tally.wrote, ...(r.effort && r.effort !== h.opts.effort && { effort: r.effort }), // another is chosen for the next message
            ...(mine && !flying.begun && live.reading && { reading: live.reading, ...(live.left != null && { left: Math.round(live.left) }) }), ...(tally.took !== undefined && { took: tally.took, how: tally.how }) };
    };
    const told = (rt) => {
        const r = rtOf(rt);
        if (!isShown(r)) return;
        const now = JSON.stringify(turnView(r));
        if (now !== r.toldTurn) emit({ type: "turn", turn: JSON.parse((r.toldTurn = now)) });
    };

    const listed = () => emit({ type: "chats", chats: h.chats });
    const bg = () => {
        const list = h.bgList?.() ?? [];
        const key = JSON.stringify(list);
        if (key !== h.shownBg) emit({ type: "bg", bg: JSON.parse((h.shownBg = key)) });
    };
    const snapshot = () => {
        const r = h.activeRt();
        release(r, true); // snapshot already carries full `items`
        r.toldTurn = "";
        const busyList = h.busyChats(), askList = h.askingChats(), bgList = h.bgList?.() ?? [];
        h.shownBusy = JSON.stringify(busyList);
        h.shownAsking = JSON.stringify(askList);
        h.shownBg = JSON.stringify(bgList);
        return { type: "state", chat: { id: r.chat.id, title: r.chat.title, folder: r.chat.folder, items: r.chat.items }, last: last(r), busy: r.busy,
            multislot: h.multislot?.() === true, busyChats: busyList, askingChats: askList, bg: bgList,
            queue: (h.queue?.get(r.chat.id) ?? []).map(({ id, text, at, pictures }) => ({ id, text, at, images: pictures?.length ?? 0 })),
            allow: h.allowed.all, folder: h.root, wide: h.allowed.wide, effort: h.opts.effort, status: view(), turn: turnView(r), chats: h.chats, files: h.files?.(r.chat) ?? null, preview: h.preview?.base ?? "", network: h.previewNetwork === true, version: VERSION, ...(h.app && { app: h.app.view() }) };
    };

    return { emit, nudge, soon, add, patch, more, drop, note, view, status, working, turnView, told, listed, snapshot, chatStates, bg };
}
