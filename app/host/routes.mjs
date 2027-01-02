// The host's calls, as the page makes them: each by its method and path. Every one but the claim needs the token
// (server.mjs); the app's own calls (app.mjs: start, stop, restart, a folder, the settings) are added to them.
import { fail } from "../common.mjs";
import { opencodeState, setUp, undo } from "../opencode.mjs";
import { fresh } from "./chats.mjs";
import { devScript } from "./dev-server.mjs";
import { messages } from "./message.mjs";
import { HEADERS } from "./server.mjs";
import { serversOf } from "./servers.mjs";
import { skills } from "./skills.mjs";
import { shellClose } from "./shell.mjs";

/** The calls of the host's state `h` (start.mjs), with its parts: the page's events, the conversations' files, the turns,
 *  the record of what the calls did to files, and the MCP servers. */
export function routes(h, { tell, chats, turns, changes, mcp }) {
    const idle = () => { if (h.activeRt().busy) throw fail(409, "a reply is being written: stop it first"); };
    const canSwitch = () => { if (!h.multislot?.()) idle(); };
    // A turn belongs to its chat runtime (`rt`); switching chats keeps running turns alive in `h.runs`.
    const begin = chat => { h.focusChat(chat); tell.emit(tell.snapshot()); };
    const api = {
        // The token is handed to the window's page once after each start, and to nobody after that: it is in no
        // address and no command line, where a command the person allows could read it from the list of processes.
        "POST /api/claim": () => {
            if (!h.unclaimed) throw fail(403, "this window's key was already taken");
            h.unclaimed = false;
            return { token: h.token };
        },
        "GET /api/events": (b, req, res) => {
            res.writeHead(200, { ...HEADERS, "content-type": "application/x-ndjson" });
            res.write(JSON.stringify(tell.snapshot()) + "\n");
            h.pages.add(res);
            tell.soon();
            clearTimeout(h.leaving);
            // The window is gone when its page's stream has been gone for some seconds (a reload comes back sooner).
            req.on("close", () => { h.pages.delete(res); if (!h.pages.size && h.opts.window) h.leaving = setTimeout(h.quit, 5000); });
        },
        ...messages(h, { tell, chats, turns, changes }), // the person's message sent, and the last one sent again: message.mjs
        "POST /api/stop": () => { h.activeRt().abort?.abort(); return {}; },
        // A file's text, its changes, a save of the person's, an undo (of a call's row, or of a change in the pane), and
        // the folder in Explorer: changes.mjs.
        ...changes.routes,
        "POST /api/quit": () => { setTimeout(h.quit, 50); return {}; }, // for a scripted client, which has no window to close
        // A reply's code block, to be previewed in the same sandbox as the folder's pages (preview.mjs): its address there.
        "POST /api/snippet": b => {
            const text = String(b.text ?? ""), kind = b.kind === "svg" ? "svg" : "html";
            if (!h.preview || Buffer.byteLength(text) > 1e6) throw fail(400, "a code block of at most 1 MB is previewed");
            return { address: h.preview.base + h.preview.snippet(text, kind) };
        },
        // The servers on this PC that began to listen since the app started (tools/listening.mjs), which the preview pane
        // may show a page from: a build tool's dev server, for one. `mine`: one of the working folder's (its command line
        // names the folder) or started from the pane; `started`: started from the pane (dev-server.mjs). With `path`, a
        // page of the folder: the dev script of its package, which the pane offers to start.
        "POST /api/servers": async b => {
            const script = typeof b.path === "string" && b.path ? devScript(h.root, b.path) : null;
            return { servers: await serversOf(h), script: script && { command: script.command, dir: script.dir, text: script.text, installed: script.installed, subject: script.subject } };
        },
        // The dev script of a page's package, started (dev-server.mjs) once the person has been shown it in a command's
        // question (`shown`, its subject) and said Start: its server's address once it has written it.
        "POST /api/servers/start": async b => ({ server: await h.dev.start(String(b.path ?? ""), b.shown) }),
        "POST /api/servers/stop": b => { h.dev.stop(b.port); return {}; },
        // The preview's network: off, a page loads and sends nothing beyond the preview's server (preview.mjs, CLOSED).
        "POST /api/preview-network": b => { h.previewNetwork = b.on === true; tell.emit({ type: "network", network: h.previewNetwork }); return {}; },
        // Keyhole.exe's window may close: the page has asked about an edit not saved (app/web/main.js, `keyholeClosing`).
        "POST /api/close": b => ({ closed: shellClose(b.asking === true) }),
        "POST /api/answer": b => {
            // "chat" and "always" allow an MCP server's tool, in this conversation or in every one (allow.mjs).
            const tool = h.chat.items.find(i => i.id === b.id)?.ask?.kind === "tool";
            if (!(["once", "session", "all", "deny"].includes(b.choice) || (tool && ["chat", "always"].includes(b.choice))) || !h.asks.has(b.id)) throw fail(400, "no such question");
            h.asks.get(b.id)(b.choice);
            return {};
        },
        // The answer to a question of the model's (the tool Ask): one of its options, or the person's own words.
        "POST /api/choose": b => {
            const item = h.chat.items.find(i => i.id === b.id), text = String(b.text ?? "").trim().slice(0, 2000);
            if (!h.asks.has(b.id) || item?.ask?.kind !== "choose" || !text) throw fail(400, "no such question");
            h.asks.get(b.id)(text);
            return {};
        },
        // The skills the message box offers after "/" (skills.mjs): each one's name and what it is for.
        "POST /api/skills": () => ({ skills: skills(h.root).map(({ name, description }) => ({ name, description })) }),
        "POST /api/allow": b => { turns.allow(b.all === true); return {}; },
        // OpenCode set up for the running engine at the person's word, or that taken out again (opencode.mjs): each call
        // answered with whether it is set up, for the card "Use it from other programs" (web/screens/connect.js). `there`: the
        // lines alone, for OpenCode on another device.
        "POST /api/opencode": b => {
            if (!h.ready || !h.served?.ctx) throw fail(409, "the engine is not running");
            const served = { url: h.engine.origin, ...h.served, sees: h.env.sees === true }, lan = h.app?.lan();
            if (b.there === true && lan) return { text: opencodeState({ ...served, ...lan }).text };
            try {
                if (b.do === "set") setUp(served);
                else if (b.do === "undo") undo();
            } catch (e) { throw fail(409, e.message); }
            return opencodeState(served);
        },
        "POST /api/new": () => { canSwitch(); begin(fresh(h.root)); return {}; },
        "POST /api/open": b => {
            canSwitch();
            const id = String(b.id), live = h.rtOf?.(id);
            if (live) { begin(live.chat); return {}; }
            const chat = chats.load(id);
            h.jobs?.settle(chat);
            begin(chat);
            return {};
        },
        // A background job's Stop, from its row or the always-visible background strip (jobs.mjs).
        "POST /api/jobs/stop": async b => {
            try { await h.jobs.stop(Math.trunc(Number(b.n)), { chat: String(b.chat || h.chat.id), by: "user" }); } catch (e) { throw fail(400, e.message); }
            return {};
        },
        // Fork the conversation from selected items (all turns up to clicked turn by default, individual agent replies toggleable).
        "POST /api/fork": b => {
            canSwitch();
            const fromId = String(b.fromId || h.chat.id);
            const src = h.rtOf?.(fromId)?.chat ?? (fromId === h.chat.id ? h.chat : chats.load(fromId));
            const keep = new Set((Array.isArray(b.keepItems) ? b.keepItems : []).map(x => Math.trunc(Number(x))).filter(i => i >= 0 && i < src.items.length));
            if (!keep.size) throw fail(400, "select at least one turn to fork");
            const keptItems = src.items.filter((_, i) => keep.has(i)).map(it => {
                const { end, ...rest } = it;
                return structuredClone(rest);
            });
            // Rebuild strictly alternating user/assistant messages from kept user prompts and kept assistant text replies.
            const rebuilt = [];
            const pushMsg = (role, content) => {
                if (!content.length) return;
                if (rebuilt.at(-1)?.role === role) rebuilt.at(-1).content.push(...content);
                else rebuilt.push({ role, content });
            };
            for (const it of keptItems) {
                if (it.t === "user") {
                    const blocks = [];
                    for (const pic of it.pictures ?? []) blocks.push({ type: "image", source: { type: "base64", ...pic } });
                    if (it.text?.trim()) blocks.push({ type: "text", text: it.text });
                    pushMsg("user", blocks);
                } else if (it.t === "text" && it.text?.trim()) {
                    if (rebuilt.length) pushMsg("assistant", [{ type: "text", text: it.text }]);
                }
            }
            if (!rebuilt.length) throw fail(400, "no message content in selected turns");
            const child = fresh(h.root);
            child.title = `${(src.title || "Chat").replace(/ \(fork\)$/, "")} (fork)`.slice(0, 64);
            child.items = keptItems;
            child.messages = rebuilt;
            chats.save(false, child);
            begin(child);
            return { id: child.id };
        },
        "POST /api/delete": b => {
            if (h.rtOf?.(b.id)?.busy) throw fail(409, "a reply is being written in this conversation: stop it first");
            if (b.id === h.chat.id) {
                h.focusChat(fresh(h.root));
            }
            h.runs?.delete(b.id);
            h.subagents?.stopChat(b.id, h.engine?.origin);
            h.queue?.delete(b.id);
            chats.remove(b.id);
            tell.emit(tell.snapshot());
            return {};
        },
        "POST /api/subagents/stop": async b => {
            try { return { ok: true, ...(await h.subagents.stop(String(b.id ?? ""), { chat: h.chat.id, engineOrigin: h.engine?.origin })) }; }
            catch (e) { throw fail(400, e.message); }
        },
        // Optional multi-agent observability & ephemeral "Question annexe" / "Scindé" proxies (quietly return empty when offline).
        "POST /api/slots": async () => {
            if (!h.ready || !h.engine?.origin) return { slots: [] };
            try {
                const r = await fetch(`${h.engine.origin}/v1/slots`);
                if (!r.ok) return { slots: [] };
                const snap = await r.json();
                h.slotsMeta = { ctx: snap.ctx || 0, main_max_ctx: snap.main_max_ctx || 0, sub_max_ctx: snap.sub_max_ctx || 0, n_slots: snap.n_slots || 0, sub_slots: snap.sub_slots || 0, aside_slots: snap.aside_slots || 0 };
                snap.subagentCap = h.subagentMaxCtx?.() ?? 8192;
                snap.maxSubagents = h.maxSubagents?.() ?? 2;
                return snap;
            } catch { return { slots: [] }; }
        },
        "POST /api/slots/action": async b => {
            const id = Math.trunc(Number(b.id)), action = b.action === "park" ? "park" : "cancel";
            if (!h.ready || !h.engine?.origin || !Number.isFinite(id) || id <= 0) return { ok: false };
            try {
                const r = await fetch(`${h.engine.origin}/v1/slots/${id}/${action}`, { method: "POST" });
                return r.ok ? await r.json() : { ok: false };
            } catch { return { ok: false }; }
        },
        "POST /api/aside": async b => {
            if (!h.ready || !h.engine?.origin) throw fail(409, "the engine is not running");
            const text = String(b.text ?? "").trim();
            if (!text) throw fail(400, "empty side question");
            const reqHeaders = { "content-type": "application/json", "X-Keyhole-Aside": "1", "X-Keyhole-Fork": "live", "X-Keyhole-Parent": "active" };
            for (const [k, v] of Object.entries(b.headers ?? {})) {
                if (k.toLowerCase().startsWith("x-keyhole-")) reqHeaders[k] = String(v);
            }
            const maxCap = h.subagentMaxCtx?.() ?? 8192;
            const askCtx = Number(reqHeaders["X-Keyhole-Max-Ctx"]) || maxCap;
            reqHeaders["X-Keyhole-Max-Ctx"] = String(Math.max(1024, Math.min(maxCap, askCtx) & ~3));
            const history = Array.isArray(b.history) ? b.history.slice(-12).filter(m => (m?.role === "user" || m?.role === "assistant") && typeof m.text === "string" && m.text.trim()) : [];
            const deltaTurns = [...history.map(m => ({ role: m.role, text: m.text })), { role: "user", text }];
            // Live CoW fork: send through /v1/messages with parent messages + `keyhole_aside_delta` so the engine
            // shares slot 0's KV cache bit-for-bit (even mid-generation or after a draft stop) without overflowing 8k.
            if (h.link && h.chat.messages?.length) {
                const extra = deltaTurns.map(m => ({ role: m.role, content: [{ type: "text", text: m.text }] }));
                const msgs = h.chat.messages.slice();
                for (const m of extra) {
                    if (msgs.at(-1)?.role === m.role) {
                        const prev = msgs.at(-1);
                        msgs[msgs.length - 1] = { role: prev.role, content: [...prev.content, ...m.content] };
                    } else msgs.push(m);
                }
                const base = h.link.base();
                const r = await fetch(`${h.engine.origin}/v1/messages`, {
                    method: "POST",
                    headers: reqHeaders,
                    body: JSON.stringify({ ...base, messages: msgs, keyhole_aside_delta: deltaTurns, max_tokens: 1024 }),
                });
                if (r.ok) {
                    const data = await r.json();
                    const replyText = (Array.isArray(data?.content) ? data.content : []).filter(c => c?.type === "text").map(c => c.text).join("\n").trim();
                    const thinkingText = (Array.isArray(data?.content) ? data.content : []).filter(c => c?.type === "thinking").map(c => c.thinking).join("\n").trim();
                    return {
                        slotId: Number(r.headers.get("x-keyhole-slot-id") ?? 0) || null,
                        reply: replyText || (thinkingText ? `(Réflexion uniquement)\n${thinkingText.slice(-1500)}` : ""),
                        cachedTokens: Number(data?.usage?.cache_read_input_tokens ?? 0) || 0,
                        forked: true,
                    };
                }
                if (r.status !== 409 && r.status !== 400) {
                    throw fail(r.status, await r.text().catch(() => "shared chat failed"));
                }
            }
            // Fallback when slot 0 holds no live KV prefix yet (e.g. fresh restart): send a compact tail window.
            const tail = (h.chat.items ?? [])
                .filter(it => (it.t === "user" || it.t === "text") && it.text?.trim())
                .slice(-10)
                .map(it => `${it.t === "user" ? "User" : "Assistant"}: ${it.text.trim().slice(0, 1400)}`)
                .join("\n\n")
                .slice(-10000);
            const fallbackMsgs = [
                { role: "system", content: "Tu réponds dans un chat annexe en lecture seule, sans aucun outil. Ne poursuis pas et n'exécute pas les actions du fil principal : réponds directement et brièvement à la question." + (tail ? `\n\nContexte récent de la conversation principale :\n${tail}` : "") },
                ...history.map(m => ({ role: m.role, content: m.text })),
                { role: "user", content: text },
            ];
            const fbHeaders = { "content-type": "application/json", "X-Keyhole-Aside": "1", "X-Keyhole-Fork": "clean", "X-Keyhole-Ephemeral": "1", "X-Keyhole-Priority": "low", "X-Keyhole-Max-Ctx": reqHeaders["X-Keyhole-Max-Ctx"] };
            const r = await fetch(`${h.engine.origin}/v1/chat/completions`, {
                method: "POST",
                headers: fbHeaders,
                body: JSON.stringify({ messages: fallbackMsgs, stream: false, max_tokens: 1024 }),
            });
            if (!r.ok) throw fail(r.status, await r.text().catch(() => "shared chat failed"));
            const data = await r.json();
            return {
                slotId: Number(r.headers.get("x-keyhole-slot-id") ?? 0) || null,
                reply: data?.choices?.[0]?.message?.content ?? "",
                cachedTokens: Number(data?.usage?.prompt_tokens_details?.cached_tokens ?? 0) || 0,
                forked: false,
                fallbackTail: !!tail,
            };
        },
    };
    return h.app ? { ...api, ...mcp?.routes, ...h.app.routes } : api;
}
