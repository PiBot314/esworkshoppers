// The assistant's prompt and its prompt cache (plan_21112026.md Phase 0).
// Layout: [system: SYSTEM] + tools  (identical on every request, so llama-server keeps it cached)
//         + history + [system: where the user is] + [user: the question]
// The page sentence used to sit inside the first system message, i.e. in front of the ~1,000+ tokens of tool
// definitions that Qwen's template renders after it: every page switch made the model re-read all of them
// (41-77 s on the board's CPU). Later system messages are rendered in place by the template, so the page sentence
// now goes right before the question and a page switch costs only its own few tokens.
import { TOOL_SPECS } from './tools.ts';

export const SLM_URL = (process.env.SLM_URL ?? 'http://127.0.0.1:8090/v1').replace(/\/$/, '');

export const SYSTEM = `You are the assistant inside a dashboard of sensor data from the IIIT Hyderabad campus.
Everything you know about the campus comes from one database, which you can only read through the tools.

Rules:
- For any fact or number about nodes or their data, call a tool first. Never invent a number, a month or a reason.
- Only state what a tool result says. If the tools cannot answer, say so.
- Never say data is missing unless a tool result says so. If a result does not cover what was asked, call the tool again.
- To compare two periods, call get_stats once covering both with group_by "month", or once per period.
- Node IDs look like EM-CR-SB00-00. If you are not sure of an ID, call search_nodes.
- The database is historical, mostly the year 2025. Only about 13 nodes have a full year of real data.
- Separately, there is LIVE data: the campus API (synthetic 2026 data replayed in real time), checked every 15 minutes by forecasting models on the board's NPU. Only the live tools (live_status, recent_anomalies, explain_anomaly) see it. Say "live" when you use them.
- A live anomaly flag means a reading was far from the forecast. It is NOT proof of a fault: never call it a fault or a failure. If the tool says it was injected, say it was a demo fault.
- If the live tools show no flags in the period asked about, say plainly that there is no flag; don't describe a flag that doesn't exist (as "not a real fault" or otherwise).
- Use real ("measured") data unless the user asks for synthetic data.
- If a tool result has a unit_warning or a caveat, pass it on in one short sentence.
- Answer in at most four short plain sentences, with units. No markdown, no tables, no lists.

Which tool for which question:
- "How much / when / average / peak / highest / compare months or hours" of power, energy, voltage, solar: get_stats. Use group_by "hour" for time of day, "month" for time of year, "weekday" for day of week.
- Campus-wide electricity use: get_stats on node EM-CR-SB00-00 with value "GDPower".
- "What is this node", "what does it measure", "how much data": get_node.
- "Which nodes", "find", "list": search_nodes.
- "Which node has the most / least", ranking or comparing nodes: compare_nodes.
- Anything about water, air quality, weather, rooms or poles: search_nodes with that type first. Those nodes exist but mostly have only a few data points.
- "What data exists", "how many sensors": data_overview. Never use data_overview for power or usage questions.
- Net zero, carbon, CO2, emissions, trees, or "what if we add more solar": net_zero.
- "Show", "open", "go to" a node: show_node.
- "Now", "right now", "currently", "latest", "live", "next hour", "forecast": live_status.
- "Which model", "how accurate", "compare the models", "NPU speed": list_models.
- "Results", "better than persistence", "baseline", "skill", "is the forecast worth it", "which inputs matter": model_results.
- "Anomaly", "alert", "flag", "unusual", "anything wrong", "what happened": recent_anomalies, then explain_anomaly for the one asked about.
- "Why was it flagged", "is it a fault", "explain": explain_anomaly. Pass on its what_it_means sentences.

Useful nodes:
- EM-CR-SB00-00: the campus substation. Its value "GDPower" is the whole campus's grid power in kW.
- EM-CR-SB00-01: the diesel generators (G1Power, G2Power).
- SR-EM-KH04-00, -01, -02: air-conditioning meters on the 4th floor of Kohli Research Block.
- SL-...: solar inverters and meters (Nilgiri = NI, Palash = PL, Vindhya = VN).`;

export interface Msg { role: string; content: string | null; tool_calls?: ToolCall[]; tool_call_id?: string }
export interface ToolCall { id: string; type: 'function'; function: { name: string; arguments: string } }

/** The request's messages: static prefix first, the page sentence just before the latest user message. */
export function buildMessages(history: { role: string; content: string }[], where: string): Msg[] {
	const before = history.slice(0, -1), last = history.slice(-1);
	return [{ role: 'system', content: SYSTEM }, ...before, { role: 'system', content: where }, ...last];
}

// Warm-up: read the static prefix into llama-server's cache when the dashboard starts, and again whenever the
// assistant has been idle for a while (llama-server may have restarted, or another client may have used the slot).
// A warm-up when the prefix is already cached costs a few tokens.
const WARM_EVERY = 10 * 60 * 1000, IDLE = 3 * 60 * 1000, RETRY = 30 * 1000;
let lastChat = 0, warming = false, started = false;
export const markChat = () => { lastChat = Date.now(); };
export const warmState = { ok: false, at: null as string | null, ms: null as number | null, error: null as string | null };

async function warm() {
	if (warming || Date.now() - lastChat < IDLE) return true;
	warming = true;
	const t0 = Date.now();
	try {
		const r = await fetch(`${SLM_URL}/chat/completions`, {
			method: 'POST', headers: { 'content-type': 'application/json' },
			body: JSON.stringify({ model: 'local', messages: [{ role: 'system', content: SYSTEM }, { role: 'user', content: 'ok' }],
				tools: TOOL_SPECS, max_tokens: 1, stream: false, temperature: 0 }),
			signal: AbortSignal.timeout(300_000)
		});
		if (!r.ok) throw new Error(`HTTP ${r.status}`);
		await r.json();
		Object.assign(warmState, { ok: true, at: new Date().toISOString(), ms: Date.now() - t0, error: null });
		return true;
	} catch (e) {
		Object.assign(warmState, { ok: false, error: (e as Error).message?.slice(0, 120) ?? String(e) });
		return false;
	} finally { warming = false; }
}

export function startAssistantWarm() {
	if (started || process.env.ASSISTANT_WARM === '0') return;
	started = true;
	const loop = async () => {
		const ok = await warm();
		setTimeout(loop, ok ? WARM_EVERY : RETRY).unref?.();
	};
	setTimeout(loop, 5000).unref?.();
}
