// Background sub-agent jobs: mirrors host/jobs.mjs so the main agent can launch multiple
// sub-agents without blocking, continue working, optionally wait with a timeout (`wait_s`),
// stop one, and read `reasoning` strictly on demand (`include_reasoning: true`) instead of
// bloating the main context window. Output-only notifications are queued on completion.
const MAX_REASONING_KEEP = 32_768;
const MAX_OUTPUT_KEEP = 16_000;
const CARD_TAIL = 4000;
const SHORT_TASK = 80;

const nameOf = task => {
    const text = String(task ?? "").trim();
    const quoted = /(?:agent|rôle|role|nom|named?)?\s*["«“]([^"»”\n]{2,24})["»”]/i.exec(text);
    if (quoted) return quoted[1].trim();
    const first = text.split("\n")[0];
    return first.length > 22 ? first.slice(0, 21) + "…" : first;
};
const short = text => {
    const line = String(text ?? "").trim().split("\n")[0];
    return line.length > SHORT_TASK ? line.slice(0, SHORT_TASK - 3) + "..." : line;
};
const secs = ms => Math.max(0, Math.round(ms / 1000));

/** Creates the per-host sub-agent job registry with an optional FIFO concurrency limit (`maxConcurrent`). */
export function subagents({ update, maxConcurrent = () => 3 }) {
    const all = new Map();
    const notes = new Map(); // chatId -> [{ id, line }]
    const pending = []; // FIFO [{ j, runner }] waiting for a free sub-agent slot
    let nextId = 1;
    const runningCount = () => {
        let k = 0;
        for (const j of all.values()) if (j.state === "running") k++;
        return k;
    };

    const cardOf = j => ({
        jobId: j.id,
        name: j.name || "",
        slotId: j.slotId,
        step: j.step,
        phase: j.state === "running" ? j.phase : j.state,
        chunks: j.chunks,
        tools: [...j.tools],
        content: j.output.slice(-CARD_TAIL),
        reasoning: j.reasoning.slice(-CARD_TAIL),
        thinkingChars: j.reasoning.length,
        truncated: j.truncated,
        maxCtx: j.maxCtx,
        state: j.state,
        since: j.since,
        ms: j.ms,
    });

    const format = (j, { includeReasoning = false } = {}) => {
        const elapsed = secs(j.state === "running" ? Date.now() - j.since : j.ms);
        const bits = [`sub-agent #${j.id}`, `slot #${j.slotId}`, j.state, `${elapsed}s`, `max_ctx=${j.maxCtx}`];
        if (j.tools.length) bits.push(`tools: ${j.tools.join(", ")}`);
        if (j.truncated) bits.push(`truncated at max_tokens=${j.maxTokens}`);
        if (j.reasoning.length) bits.push(`thinking: ${j.reasoning.length} chars`);
        const lines = [`[${bits.join(" · ")}]`];
        if (j.state === "queued") {
            lines.push(`Queued waiting for a free sub-agent slot (slot 0 is reserved for main). It will start automatically; call Agent with job_id="${j.id}" and wait_s=60 later if needed.`);
        } else if (j.state === "running") {
            lines.push(`Still running (step ${j.step}, ${j.phase}). Continue other work, or call Agent with job_id="${j.id}" and wait_s=60 to wait/check.`);
            if (j.output.trim()) lines.push(`Partial output:\n${j.output.slice(-2000)}`);
        } else if (j.state === "error") {
            lines.push(`Error: ${j.error}`);
            if (j.output.trim()) lines.push(j.output.trim());
        } else if (j.state === "stopped") {
            lines.push("Stopped before finishing.");
            if (j.output.trim()) lines.push(j.output.trim());
        } else if (j.output.trim()) {
            lines.push(j.output.trim());
        } else if (j.reasoning.length) {
            lines.push(`(No final text; ${j.reasoning.length} chars of reasoning kept. Call Agent with job_id="${j.id}" and include_reasoning=true only if you need it.)`);
        } else {
            lines.push("(empty reply)");
        }
        if (includeReasoning && j.reasoning.trim()) {
            lines.push("--- Reasoning (requested) ---");
            lines.push(j.reasoning.slice(-8000));
        }
        return lines.join("\n");
    };

    const queueNote = j => {
        if (j.notified || j.state === "running") return;
        j.notified = true;
        const list = notes.get(j.chat) ?? [];
        list.push({ id: j.id, line: format(j) });
        notes.set(j.chat, list);
    };

    const finish = (j, state, patch = {}) => {
        if (j.state !== "running" && j.state !== "queued") return;
        Object.assign(j, patch, { state, ms: Date.now() - j.since });
        update(j, cardOf(j), format(j));
        for (const r of j.waiters.splice(0)) r();
        // Wait one microtask so an active `wait()` caller can mark `notified = true` first.
        queueMicrotask(() => { if (!j.notified && j.state !== "stopping_silent") queueNote(j); });
        pump();
    };

    const launch = (j, runner) => {
        j.state = "running";
        j.phase = "starting";
        j.since = Date.now();
        const controls = {
            signal: j.abort.signal,
            progress({ slotId, step, phase, chunks, tools, content, reasoning, truncated }) {
                if (j.state !== "running") return;
                if (slotId != null) j.slotId = String(slotId);
                if (step != null) j.step = step;
                if (phase != null) j.phase = phase;
                if (chunks != null) j.chunks = chunks;
                if (Array.isArray(tools)) j.tools = [...tools];
                if (content !== undefined) j.output = String(content).slice(-MAX_OUTPUT_KEEP);
                if (reasoning !== undefined) j.reasoning = String(reasoning).slice(-MAX_REASONING_KEEP);
                if (truncated !== undefined) j.truncated = !!truncated;
                update(j, cardOf(j), `[sub-agent #${j.id} · slot #${j.slotId} · step ${j.step} · ${j.phase}]`);
            },
        };
        update(j, cardOf(j), `[sub-agent #${j.id} · starting]`);
        Promise.resolve()
            .then(() => runner(j, controls))
            .then(res => {
                if (j.state !== "running") return;
                if (j.abort.signal.aborted) return finish(j, "stopped");
                finish(j, "done", {
                    slotId: res?.slotId != null ? String(res.slotId) : j.slotId,
                    step: res?.step ?? j.step,
                    chunks: res?.chunks ?? j.chunks,
                    tools: Array.isArray(res?.tools) ? [...res.tools] : j.tools,
                    output: String(res?.content ?? j.output).slice(-MAX_OUTPUT_KEEP),
                    reasoning: String(res?.reasoning ?? j.reasoning).slice(-MAX_REASONING_KEEP),
                    truncated: !!res?.truncated,
                });
            })
            .catch(err => {
                if (j.state !== "running") return;
                if (j.abort.signal.aborted) finish(j, "stopped");
                else finish(j, "error", { error: String(err?.message ?? err) });
            });
    };

    const pump = () => {
        const cap = Math.max(1, Math.trunc(Number(maxConcurrent()) || 1));
        while (pending.length > 0 && runningCount() < cap) {
            const next = pending.shift();
            if (next.j.state === "queued" && !next.j.abort.signal.aborted) launch(next.j, next.runner);
        }
    };

    async function cancelSlot(origin, slotId) {
        if (!origin || !slotId || slotId === "?") return;
        try { await fetch(`${origin}/v1/slots/${slotId}/cancel`, { method: "POST" }); } catch {}
    }

    return {
        /** Starts a new async sub-agent job (or queues it FIFO when all sub-agent slots are busy). */
        create({ chat, call, task, maxCtx, maxTokens, engineOrigin }, runner) {
            const id = String(nextId++);
            const abort = new AbortController();
            let doneResolve;
            const done = new Promise(resolve => (doneResolve = resolve));
            const j = {
                id, chat, call, name: nameOf(task), task: short(task), slotId: "?", state: "queued",
                since: Date.now(), ms: 0, step: 1, phase: "queued", chunks: 0,
                tools: [], output: "", reasoning: "", truncated: false, error: "",
                maxCtx, maxTokens, engineOrigin, abort, waiters: [doneResolve], done, notified: false,
            };
            all.set(id, j);
            pending.push({ j, runner });
            update(j, cardOf(j), `[sub-agent #${j.id} · queued]`);
            pump();
            return j;
        },

        get(id, chat) {
            const j = all.get(String(id));
            return j && (!chat || j.chat === chat) ? j : null;
        },

        cardOf,
        format,

        /** Waits up to `waitMs` for job `id` to finish; returns formatted text (output-only unless requested). */
        async check(id, { chat, waitMs = 0, includeReasoning = false } = {}) {
            const j = this.get(id, chat);
            if (!j) throw new Error(`no sub-agent job "${id}" in this conversation`);
            if ((j.state === "running" || j.state === "queued") && waitMs > 0) {
                await Promise.race([j.done, new Promise(resolve => setTimeout(resolve, waitMs))]);
            }
            if (j.state !== "running" && j.state !== "queued") j.notified = true;
            return { text: format(j, { includeReasoning }), sub: cardOf(j), job: j };
        },

        async stop(id, { chat, engineOrigin } = {}) {
            const j = this.get(id, chat);
            if (!j) throw new Error(`no sub-agent job "${id}" in this conversation`);
            if (j.state !== "running" && j.state !== "queued") return { text: format(j), sub: cardOf(j), job: j };
            const qi = pending.findIndex(x => x.j === j);
            if (qi >= 0) pending.splice(qi, 1);
            j.notified = true;
            j.abort.abort();
            await cancelSlot(engineOrigin || j.engineOrigin, j.slotId);
            finish(j, "stopped");
            return { text: format(j), sub: cardOf(j), job: j };
        },

        /** Pending completion notifications for `chat` (output-only, cleared once delivered). */
        told(chat) {
            const list = notes.get(chat) ?? [];
            notes.delete(chat);
            return list.map(x => x.line).join("\n\n");
        },

        runningFor(chat) {
            return [...all.values()].filter(j => j.chat === chat && (j.state === "running" || j.state === "queued"));
        },

        /** Waits until all running/queued sub-agents of `chat` finish (or `signal` aborts). */
        async waitAll(chat, signal) {
            while (!signal?.aborted) {
                const active = this.runningFor(chat);
                if (!active.length) return;
                const aborted = new Promise(resolve => signal?.addEventListener("abort", resolve, { once: true }));
                await Promise.race([Promise.all(active.map(j => j.done)), aborted]);
            }
        },

        async stopChat(chat, engineOrigin) {
            for (let i = pending.length - 1; i >= 0; i--) {
                if (pending[i].j.chat === chat) pending.splice(i, 1);
            }
            for (const j of [...all.values()]) {
                if (j.chat !== chat) continue;
                if (j.state === "running" || j.state === "queued") {
                    j.notified = true;
                    j.abort.abort();
                    cancelSlot(engineOrigin || j.engineOrigin, j.slotId);
                    finish(j, "stopped");
                }
                all.delete(j.id);
            }
            notes.delete(chat);
        },

        stopAll(engineOrigin) {
            pending.length = 0;
            for (const j of [...all.values()]) {
                if (j.state === "running" || j.state === "queued") {
                    j.notified = true;
                    j.abort.abort();
                    cancelSlot(engineOrigin || j.engineOrigin, j.slotId);
                }
            }
            all.clear();
            notes.clear();
        },
    };
}
