// Tool `Agent`: launches an async ephemeral sub-agent on the concurrent engine (`KEYHOLE_AGENTS >= 2`),
// or inspects / waits on / stops an existing sub-agent via `job_id`.
//   - Defaults to non-blocking launch (`wait_s: 0`) so the main agent can launch several sub-agents
//     and keep working, then check them later or pass `wait_s` (e.g. 60) when blocking is desired.
//   - Returns output only by default; `include_reasoning: true` fetches `<think>` strictly on demand.
//   - Clamps `max_ctx` to the PC-aware granular ceiling configured in Settings (`env.subagentMaxCtx`).
//   - Runs Read, Write, Edit, Glob, Grep with real Ask-first confirmations when `env.runSubTool` is provided.
const SUB_TOOLS = [
    { type: "function", function: { name: "Read", description: "Read a file from the working folder.", parameters: { type: "object", properties: { file_path: { type: "string" }, offset: { type: "integer" }, limit: { type: "integer" } }, required: ["file_path"] } } },
    { type: "function", function: { name: "Write", description: "Create, replace or append a file in the working folder.", parameters: { type: "object", properties: { file_path: { type: "string" }, mode: { type: "string", enum: ["create", "append", "replace"] }, content: { type: "string" } }, required: ["file_path", "content"] } } },
    { type: "function", function: { name: "Edit", description: "Replace old_string with new_string in a file.", parameters: { type: "object", properties: { file_path: { type: "string" }, old_string: { type: "string" }, new_string: { type: "string" } }, required: ["file_path", "old_string", "new_string"] } } },
    { type: "function", function: { name: "Glob", description: "List files matching a glob pattern.", parameters: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" } }, required: ["pattern"] } } },
    { type: "function", function: { name: "Grep", description: "Search files with a regular expression.", parameters: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" }, glob: { type: "string" } }, required: ["pattern"] } } },
];

const MAX_STEPS = 6;
const MAX_WAIT_S = 300;
const SYSTEM = "You are a concise sub-agent working on one delegated task. Use Read, Write, Edit, Glob, or Grep directly when asked. For large files, write valid JSON strings and split long writes with mode=create followed by mode=append. Keep your final reply short and factual.";

async function readSseTurn(resp, onChunk) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "", content = "", reasoning = "", finish = "", chunks = 0;
    const calls = new Map();
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
            let obj;
            try { obj = JSON.parse(line.slice(6)); } catch { continue; }
            const choice = obj.choices?.[0];
            if (!choice) continue;
            if (choice.finish_reason) finish = choice.finish_reason;
            const d = choice.delta ?? {};
            if (d.reasoning_content) { reasoning += d.reasoning_content; chunks++; }
            if (d.content) { content += d.content; chunks++; }
            if (Array.isArray(d.tool_calls)) {
                for (const tc of d.tool_calls) {
                    const idx = tc.index ?? 0;
                    const cur = calls.get(idx) ?? { id: tc.id || `sub_call_${idx}`, name: "", arguments: "" };
                    if (tc.id) cur.id = tc.id;
                    if (tc.function?.name) cur.name += tc.function.name;
                    if (tc.function?.arguments) cur.arguments += tc.function.arguments;
                    calls.set(idx, cur);
                    chunks++;
                }
            }
            onChunk?.({ content, reasoning, calls: calls.size, chunks });
        }
    }
    return { content, reasoning, calls: [...calls.values()], finish, chunks };
}

async function runLoop({ origin, headers, messages, maxTokens, useTools, runSubTool, signal, onProgress }) {
    let slotId = "?", finalContent = "", finalReasoning = "", finalFinish = "", totalChunks = 0, stepDone = 1, badJsonCount = 0;
    const actions = [];
    let lastEmit = 0;
    const emit = (force, st) => {
        const now = Date.now();
        if (!force && now - lastEmit < 150) return;
        lastEmit = now;
        onProgress?.(st);
    };

    for (let step = 1; step <= (useTools ? MAX_STEPS : 1); step++) {
        stepDone = step;
        const body = { messages, stream: true, max_tokens: maxTokens, ...(useTools && { tools: SUB_TOOLS }) };
        const resp = await fetch(`${origin}/v1/chat/completions`, {
            method: "POST",
            headers,
            body: JSON.stringify(body),
            signal,
        });
        if (!resp.ok) {
            const msg = await resp.text().catch(() => `HTTP ${resp.status}`);
            throw new Error(`sub-agent failed (${resp.status}): ${msg}`);
        }
        slotId = resp.headers.get("x-keyhole-slot-id") ?? slotId;
        const turn = await readSseTurn(resp, (st) => {
            const phase = st.calls > 0 ? `${st.calls} tool call(s)` : st.content ? "writing" : "thinking";
            emit(false, { slotId, step, phase, chunks: totalChunks + st.chunks, tools: actions, content: st.content, reasoning: st.reasoning, truncated: false });
        });
        totalChunks += turn.chunks;
        finalContent = turn.content;
        finalReasoning = turn.reasoning;
        finalFinish = turn.finish;

        if (!useTools || !turn.calls.length) break;
        messages.push({
            role: "assistant",
            content: turn.content || "",
            tool_calls: turn.calls.map(c => ({ id: c.id, type: "function", function: { name: c.name, arguments: c.arguments } })),
        });
        for (const c of turn.calls) {
            let args = {};
            try { args = JSON.parse(c.arguments || "{}"); } catch {
                badJsonCount++;
                actions.push(`${c.name} (bad JSON)`);
                if (badJsonCount >= 3) {
                    return {
                        slotId,
                        step: stepDone,
                        chunks: totalChunks,
                        tools: actions,
                        content: (finalContent.trim() || "Stopped after 3 invalid JSON tool calls. Split large file writes into smaller mode=create / mode=append parts."),
                        reasoning: finalReasoning,
                        truncated: false,
                    };
                }
                messages.push({ role: "tool", tool_call_id: c.id, content: "Error: invalid JSON arguments (retry with smaller chunks using mode=create then mode=append and properly escaped JSON)" });
                continue;
            }
            emit(true, { slotId, step, phase: `running ${c.name}`, chunks: totalChunks, tools: actions, content: finalContent, reasoning: finalReasoning });
            try {
                const res = await runSubTool(c.name, args, signal);
                actions.push(`${c.name}${args.file_path ? ` ${args.file_path}` : ""}`);
                messages.push({ role: "tool", tool_call_id: c.id, content: String(res).slice(0, 8000) });
            } catch (e) {
                actions.push(`${c.name} (failed)`);
                messages.push({ role: "tool", tool_call_id: c.id, content: `Error: ${e.message}` });
            }
        }
    }

    return {
        slotId,
        step: stepDone,
        chunks: totalChunks,
        tools: actions,
        content: finalContent.trim(),
        reasoning: finalReasoning,
        truncated: finalFinish === "length",
    };
}

export async function subagent(input, env) {
    const jobId = input?.job_id != null && String(input.job_id).trim() !== "" ? String(input.job_id).trim() : "";
    const waitS = Math.max(0, Math.min(MAX_WAIT_S, Number(input?.wait_s) || 0));
    const includeReasoning = input?.include_reasoning === true;

    // Inspect, wait on, or stop an existing background sub-agent job.
    if (jobId) {
        if (!env?.subagents) throw new Error("no sub-agent manager available");
        if (input?.stop === true) {
            const stopped = await env.subagents.stop(jobId, { chat: env.chat, engineOrigin: env.engineOrigin });
            return { text: stopped.text, sub: stopped.sub };
        }
        const checked = await env.subagents.check(jobId, { chat: env.chat, waitMs: waitS * 1000, includeReasoning });
        return { text: checked.text, sub: checked.sub };
    }

    const task = String(input?.task ?? "").trim();
    if (!task) throw new Error("Agent needs task (to start) or job_id (to check/wait/stop)");
    const origin = env?.engineOrigin;
    if (!origin) throw new Error("no concurrent engine configured for Agent");

    const pcCap = Math.max(1024, (Math.trunc(Number(env?.subagentMaxCtx?.()) || 8192)) & ~3);
    const reqCtx = Math.trunc(Number(input?.max_ctx) || pcCap);
    const maxCtx = Math.max(1024, Math.min(pcCap, reqCtx)) & ~3;
    const maxTokens = Math.max(256, Math.min(8192, Math.trunc(Number(input?.max_tokens) || 4096)));
    const fork = input?.fork === "live" ? "live" : "clean";
    const useTools = typeof env.runSubTool === "function";
    const headers = {
        "content-type": "application/json",
        "X-Keyhole-Ephemeral": "1",
        "X-Keyhole-Max-Ctx": String(maxCtx),
        "X-Keyhole-Priority": "normal",
    };
    const messages = [{ role: "system", content: SYSTEM }];
    if (fork === "live") {
        headers["X-Keyhole-Parent"] = "active";
        headers["X-Keyhole-Fork"] = "live";
        const ctxMsgs = env.liveContext?.();
        if (Array.isArray(ctxMsgs) && ctxMsgs.length) {
            for (const m of ctxMsgs) messages.push(m);
        }
    }
    messages.push({ role: "user", content: task });

    // Background job mode when the host provides `env.subagents`.
    if (env.subagents) {
        const job = env.subagents.create(
            { chat: env.chat ?? "", call: env.call ?? "", task, maxCtx, maxTokens, engineOrigin: origin },
            (_j, controls) => runLoop({
                origin,
                headers,
                messages,
                maxTokens,
                useTools,
                runSubTool: env.runSubTool,
                signal: controls.signal,
                onProgress: controls.progress,
            }),
        );
        if (waitS > 0) {
            const res = await env.subagents.check(job.id, { chat: env.chat ?? "", waitMs: waitS * 1000, includeReasoning });
            return { text: res.text, sub: res.sub };
        }
        return {
            text: `[sub-agent #${job.id} started · max_ctx=${maxCtx}${fork === "live" ? " · live fork" : ""}]\nRunning asynchronously — files are NOT written yet. Continue other work, or call Agent with job_id="${job.id}" and wait_s=60 to wait/check.`,
            sub: env.subagents.cardOf(job),
        };
    }

    // Fallback synchronous path for direct unit tests without host sub-agent registry.
    const res = await runLoop({
        origin,
        headers,
        messages,
        maxTokens,
        useTools,
        runSubTool: env.runSubTool,
        signal: env.signal,
        onProgress: st => env.onProgress?.(`[slot #${st.slotId} · step ${st.step} · ${st.phase}]`, { ...st, content: st.content?.slice(-4000), reasoning: st.reasoning?.slice(-4000) }),
    });
    const head = `[sub-agent slot #${res.slotId}${res.tools.length ? ` · tools: ${res.tools.join(", ")}` : ""}${res.truncated ? ` · truncated at max_tokens=${maxTokens}` : ""}]`;
    const body = res.content || (res.reasoning.trim() ? `(ran out of tokens while thinking; ${res.reasoning.length} chars)` : "(empty reply)");
    return { text: `${head}\n${body}`, sub: { slotId: res.slotId, step: res.step, phase: "done", chunks: res.chunks, tools: res.tools, content: body.slice(-4000), reasoning: res.reasoning.slice(-4000), thinkingChars: res.reasoning.length, truncated: res.truncated, maxCtx, state: "done" } };
}
