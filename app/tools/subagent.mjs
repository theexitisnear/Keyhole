// Tool `Agent`: launches an ephemeral sub-agent on the concurrent engine (`KEYHOLE_AGENTS >= 2`),
// passing optional X-Keyhole-* hints (max_ctx, fork: clean|live, ephemeral: 1). Aborting the signal
// closes the HTTP connection, which frees that sub-agent's KV slot between ticks without touching
// the main agent or sibling sub-agents.
export async function subagent(input, env) {
    const task = String(input?.task ?? "").trim();
    if (!task) throw new Error("Agent needs a non-empty task");
    const origin = env?.engineOrigin;
    if (!origin) throw new Error("no concurrent engine configured for Agent");
    const maxCtx = Math.max(512, Math.trunc(Number(input?.max_ctx) || 8192));
    const maxTokens = Math.max(32, Math.min(4096, Math.trunc(Number(input?.max_tokens) || 1024)));
    const fork = input?.fork === "live" ? "live" : "clean";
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
    const resp = await fetch(`${origin}/v1/chat/completions`, {
        method: "POST",
        headers,
        body: JSON.stringify({
            messages: [{ role: "user", content: task }],
            stream: false,
            max_tokens: maxTokens,
        }),
        signal: env.signal,
    });
    if (!resp.ok) {
        const msg = await resp.text().catch(() => `HTTP ${resp.status}`);
        throw new Error(`sub-agent failed (${resp.status}): ${msg}`);
    }
    const data = await resp.json();
    const slotId = resp.headers.get("x-keyhole-slot-id") ?? "?";
    const text = data?.choices?.[0]?.message?.content ?? "";
    const cached = data?.usage?.prompt_tokens_details?.cached_tokens ?? 0;
    const head = `[sub-agent slot #${slotId}${cached > 0 ? ` · ${cached} CoW tokens` : ""}]`;
    return text ? `${head}\n${text}` : `${head}\n(empty reply)`;
}
