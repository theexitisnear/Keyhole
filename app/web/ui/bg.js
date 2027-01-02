// Always-visible slim strip for active background commands and dev servers (hidden whenever none run).
// Gives immediate 1-click Stop access from anywhere in the chat.
import { el, fill } from "./dom.js";
import { post } from "./page.js";

const bar = el("div", { class: "bg-strip", role: "region", "aria-label": "Background jobs and servers", hidden: true });
const label = el("span", { class: "bg-label" }, "Background");
const list = el("div", { class: "bg-pills" });
bar.append(label, list);

export const bgStrip = bar;

function elapsed(since) {
    if (!since) return "";
    const s = Math.max(0, Math.round((Date.now() - since) / 1000));
    return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
}

export function drawBg(items = []) {
    if (!items.length) {
        bar.hidden = true;
        fill(list);
        return;
    }
    bar.hidden = false;
    fill(list, items.map(item => {
        const stopBtn = el("button", {
            type: "button",
            class: "bg-stop",
            title: item.kind === "dev" ? `Arrêter le serveur sur le port ${item.port}` : `Arrêter le job #${item.n}`,
            onclick: async (e) => {
                e.currentTarget.disabled = true;
                if (item.kind === "dev") await post("/api/servers/stop", { port: item.port }).catch(() => {});
                else await post("/api/jobs/stop", { n: item.n, chat: item.chat }).catch(() => {});
            },
        }, "Stop");
        const time = item.since ? ` · ${elapsed(item.since)}` : "";
        return el("div", { class: `bg-pill kind-${item.kind}` },
            el("span", { class: "bg-dot", "aria-hidden": "true" }),
            el("span", { class: "bg-text num", title: item.label }, `${item.kind === "dev" ? "Server" : `Job #${item.n}`}: ${item.label}${time}`),
            stopBtn);
    }));
}
