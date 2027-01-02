// Tool `Agent`: launches an ephemeral streaming sub-agent on the concurrent engine (`KEYHOLE_AGENTS >= 2`),
// passing optional X-Keyhole-* hints (max_ctx, fork: clean|live, ephemeral: 1). Supports a bounded
// tool-calling loop over Read, Write, Edit, Glob, and Grep (respecting host permissions), streams
// live progress via `env.onProgress`, and cancels immediately when `env.signal` aborts.
const SUB_TOOLS = [
    { type: "function", function: { name: "Read", description: "Read a file from the working folder.", parameters: { type: "object", properties: { file_path: { type: "string" }, offset: { type: "integer" }, limit: { type: "integer" } }, required: ["file_path"] } } },
    { type: "function", function: { name: "Write", description: "Create, replace or append a file in the working folder.", parameters: { type: "object", properties: { file_path: { type: "string" }, mode: { type: "string", enum: ["create", "append", "replace"] }, content: { type: "string" } }, required: ["file_path", "content"] } } },
    { type: "function", function: { name: "Edit", description: "Replace old_string with new_string in a file.", parameters: { type: "object", properties: { file_path: { type: "string" }, old_string: { type: "string" }, new_string: { type: "string" } }, required: ["file_path", "old_string", "new_string"] } } },
    { type: "function", function: { name: "Glob", description: "List files matching a glob pattern.", parameters: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" } }, required: ["pattern"] } } },
    { type: "function", function: { name: "Grep", description: "Search files with a regular expression.", parameters: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" }, glob: { type: "string" } }, required: ["pattern"] } } },
];

const MAX_STEPS = 6;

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

export async function subagent(input, env) {
    const task = String(input?.task ?? "").trim();
    if (!task) throw new Error("Agent needs a non-empty task");
    const origin = env?.engineOrigin;
    if (!origin) throw new Error("no concurrent engine configured for Agent");
    const maxCtx = Math.max(1024, Math.trunc(Number(input?.max_ctx) || 8192));
    const maxTokens = Math.max(256, Math.min(8192, Math.trunc(Number(input?.max_tokens) || 4096)));
    const fork = input?.fork === "live" ? "live" : "clean";
    const useTools = typeof env.runSubTool === "function";
    const headers = {
        "content-type": "application/json",
        "X-Keyhole-Ephemeral": "1",
        "X-Keyhole-Max-Ctx": String(maxCtx),
        "X-Keyhole-Priority": "normal",
    };
    if (fork === "live") {
        headers["X-Keyhole-Parent"] = "active";
        headers["X-Keyhole-Fork"] = "live";
    }
    const messages = [
        { role: "system", content: "You are a concise sub-agent working on one delegated task. Use Read, Write, Edit, Glob, or Grep directly when asked. For large files, write valid JSON strings and split long writes with mode=create followed by mode=append. Keep your final reply short and factual." },
        { role: "user", content: task },
    ];
    let slotId = "?", finalContent = "", finalReasoning = "", finalFinish = "", totalChunks = 0;
    const actions = [];
    let lastEmit = 0;
    const makeSub = (step, phase, content, reasoning) => ({
        slotId,
        step,
        phase,
        chunks: totalChunks,
        tools: [...actions],
        content: String(content ?? "").slice(-4000),
        reasoning: String(reasoning ?? "").slice(-4000),
        truncated: finalFinish === "length",
    });
    const emit = (force, note, sub) => {
        const now = Date.now();
        if (!force && now - lastEmit < 150) return;
        lastEmit = now;
        env.onProgress?.(note, sub);
    };

    for (let step = 1; step <= (useTools ? MAX_STEPS : 1); step++) {
        const body = { messages, stream: true, max_tokens: maxTokens, ...(useTools && { tools: SUB_TOOLS }) };
        const resp = await fetch(`${origin}/v1/chat/completions`, {
            method: "POST",
            headers,
            body: JSON.stringify(body),
            signal: env.signal,
        });
        if (!resp.ok) {
            const msg = await resp.text().catch(() => `HTTP ${resp.status}`);
            throw new Error(`sub-agent failed (${resp.status}): ${msg}`);
        }
        slotId = resp.headers.get("x-keyhole-slot-id") ?? slotId;
        const turn = await readSseTurn(resp, (st) => {
            const phase = st.calls > 0 ? `${st.calls} tool call(s)` : st.content ? "writing" : "thinking";
            const tail = (st.content || st.reasoning).slice(-140).replace(/\s+/g, " ");
            const sub = {
                slotId,
                step,
                phase,
                chunks: totalChunks + st.chunks,
                tools: [...actions],
                content: st.content.slice(-4000),
                reasoning: st.reasoning.slice(-4000),
                truncated: false,
            };
            emit(false, `[slot #${slotId} · step ${step} · ${phase} · ${sub.chunks} chunks]${tail ? `\n${tail}` : ""}`, sub);
        });
        totalChunks += turn.chunks;
        finalContent = turn.content;
        finalReasoning = turn.reasoning;
        finalFinish = turn.finish;

        if (!useTools || !turn.calls.length) break;
        // Record assistant tool_calls turn.
        messages.push({
            role: "assistant",
            content: turn.content || "",
            tool_calls: turn.calls.map(c => ({ id: c.id, type: "function", function: { name: c.name, arguments: c.arguments } })),
        });
        for (const c of turn.calls) {
            let args = {};
            try { args = JSON.parse(c.arguments || "{}"); } catch {
                messages.push({ role: "tool", tool_call_id: c.id, content: "Error: invalid JSON arguments (retry with smaller chunks using mode=create then mode=append and properly escaped JSON)" });
                actions.push(`${c.name} (bad JSON)`);
                continue;
            }
            emit(true, `[slot #${slotId} · step ${step}] running ${c.name} ${args.file_path ?? args.pattern ?? ""}…`, makeSub(step, `running ${c.name}`, finalContent, finalReasoning));
            try {
                const res = await env.runSubTool(c.name, args);
                actions.push(`${c.name}${args.file_path ? ` ${args.file_path}` : ""}`);
                messages.push({ role: "tool", tool_call_id: c.id, content: String(res).slice(0, 8000) });
            } catch (e) {
                actions.push(`${c.name} (failed)`);
                messages.push({ role: "tool", tool_call_id: c.id, content: `Error: ${e.message}` });
            }
        }
    }

    const head = `[sub-agent slot #${slotId}${actions.length ? ` · tools: ${actions.join(", ")}` : ""}${finalFinish === "length" ? ` · truncated at max_tokens=${maxTokens}` : ""}]`;
    const body = finalContent.trim()
        ? finalContent.trim()
        : finalReasoning.trim()
            ? `(ran out of tokens while thinking; expand Thinking to inspect)`
            : "(empty reply)";
    const sub = makeSub(useTools ? actions.length + 1 : 1, "done", body, finalReasoning);
    return { text: `${head}\n${body}`, sub };
}
