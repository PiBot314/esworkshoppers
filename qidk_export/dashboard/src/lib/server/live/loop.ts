// The live loop (plan_reduced_shortterm.md §4.3). Every 15 minutes:
//   fetch new readings from the campus API -> build windows (features.ts) -> run the EXISTING models on the
//   board's NPU through nz_dashboard (POST /api/run) -> apply the EXISTING anomaly rule (detect.ts) -> event log.
// Time comes from the API's replay clock, never from this machine's clock (the QIDK's clock is wrong).
// Enabled with LIVE=1. Everything here is in memory, plus an append-only events.jsonl.
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { actuals, buildFrames, ESTIMATED_INPUTS, featureMatrix, istHour, NODES, STEP, windowAt, type Frames, type ModelMeta, type Reading } from './features.ts';
import { check, inject, type FaultKind } from './detect.ts';
import { startWeather, weatherStatus } from './weather.ts';
import { gridShadowStatus, lgbm24Limits, ingest as ingestGrid, isLgbm, LABELS as GRID_LGBM_LABELS, lgbmForecasts, lgbmInstalled, lgbmMeta, markHistory, needsHistory, shadowCycle } from './gridshadow.ts';

// Routes to the campus API, tried in order at the start of every cycle; the first that answers is used for the whole
// cycle. Default: direct (Wi-Fi: campus network or the laptop hotspot), then USB (`adb reverse tcp:19999` to a relay on
// the laptop, nz_live/laptop/usb_uplink.sh), which also works when the laptop doesn't forward Wi-Fi traffic.
const USB_ROUTE = 'http://127.0.0.1:19999';
const ROUTES = (process.env.LIVE_API ?? 'http://10.2.203.214:9999')
	.split(',').map((u) => u.trim().replace(/\/$/, '')).filter(Boolean);
if (process.env.LIVE_USB !== '0' && !ROUTES.includes(USB_ROUTE)) ROUTES.push(USB_ROUTE); // always the last fallback
const routeName = (u: string) => (/^http:\/\/(127\.0\.0\.1|localhost):19999$/.test(u) ? 'USB (via laptop)' : 'direct');
let API = ROUTES[0];
const PROBE_MS = 6000; // per route; a dead Wi-Fi route mostly fails fast (ENETUNREACH), a silent one times out
const NPU = (process.env.NPU_URL ?? 'http://127.0.0.1:8080').replace(/\/$/, '');
const DIR = process.env.LIVE_DIR ?? 'live';
const GRACE = 120; // s after a bin closes before it is processed (readings arrive every ~10 min)
const KEEP = 50 * 3600; // s of raw readings kept (24 h of history + the 24 h window before it)
const HIST = 48 * 3600; // s of actual-vs-forecast history kept (and loaded from history.jsonl)
const SHADOW_KEEP = 8 * 86400; // s of shadow-model and baseline scores kept (shadow.jsonl)
const WARM_LEAD = 20; // s before a check: start the resident NPU runners (nz_dashboard /api/warm, ~2 s per model)
const WARM_TTL = 45; // s without requests after which a runner exits
const IST = 19800;
const MODELS_DIR = process.env.MODELS_DIR ?? '/data/local/tmp/nz_live/models'; // registry.json + <id>/meta.json
const BUILTIN = ['all_sensors_1h', 'all_sensors_24h', 'single_node'];
const DATA_DIR = process.env.LIVE_DATA ?? '/data/local/tmp/nz_live/data'; // calendar, clear-sky, normals (as weather.ts)

export type Signal = 'grid' | 'pl00';
/** Default model per signal; the active one is state (switchable, persisted in LIVE_DIR/active_models.json). */
export const SIGNALS: Record<Signal, { model: string; domain: number; label: string; natural_flag_rate: string }> = {
	grid: { model: 'all_sensors_1h', domain: 1, label: 'campus grid draw (substation + KH95)', natural_flag_rate: 'about 2-3 % of readings (verified on 15 days of API data)' },
	pl00: { model: 'single_node', domain: 0, label: 'Palash solar plant SL-PL00-00', natural_flag_rate: 'about 0.3-0.9 % of readings (verified on 15 days of API data)' }
};

export interface LiveEvent {
	id: number; t: number; time: string; signal: Signal; label: string;
	actual_kW: number; forecast_kW: number; residual_kW: number; median_kW: number; limit_kW: number; excess_kW: number;
	flagged: boolean; injected: FaultKind | null; hour: number;
	model: string; variant: string; npu_ms: number | null;
	recent_kW: number[]; peers: Record<string, number | null>; estimated_inputs?: string[];
	/** found by catch-up after an outage or restart, not live: no banner */
	late?: boolean;
}
interface Forecast { end: number; out_W: number[][]; variant: string; npu_ms: number | null; wall_ms: number }
/** Shadow mode: another model (or a simple baseline) forecasting the same reading. Never flagged or alerted. */
export interface ShadowPoint {
	signal: Signal; t: number; model: string; actual_kW: number; forecast_kW: number;
	/** would this model's own limits have flagged it? null for the baselines (they have no limits) */
	flagged: boolean | null; backfill?: boolean;
}
/** One checked 15-min reading: actual vs the forecast made one bin earlier, and the normal range around it. */
export interface HistPoint {
	signal: Signal; t: number; actual_kW: number; forecast_kW: number; lo_kW: number; hi_kW: number;
	flagged: boolean; injected: FaultKind | null; variant: string; npu_ms: number | null; backfill?: boolean; model?: string;
}

const S = {
	started: false, running: false,
	raw: Object.fromEntries(NODES.map((n) => [n, [] as Reading[]])) as Record<string, Reading[]>,
	seen: Object.fromEntries(NODES.map((n) => [n, new Set<number>()])) as Record<string, Set<number>>,
	offset: 0, // API clock - monotonic clock, seconds
	route: null as string | null, // how the API was reached in the last cycle: 'direct' or 'USB (via laptop)'
	synced: false, // offset known (until the first /synthetic/status answer, "now" is unknown)
	metas: {} as Record<string, ModelMeta>,
	forecasts: new Map<string, Forecast>(),
	events: [] as LiveEvent[], nextId: 1,
	history: { grid: [] as HistPoint[], pl00: [] as HistPoint[] } as Record<Signal, HistPoint[]>,
	backfill: 'pending' as 'pending' | 'running' | 'done' | 'failed',
	active: { grid: 'all_sensors_1h', pl00: 'single_node' } as Record<Signal, string>,
	switches: [] as { t: number | null; signal: Signal; from: string; to: string }[],
	backfillAgain: false, // a switch arrived while a backfill was running
	shadowHist: [] as ShadowPoint[],
	pending: {} as Partial<Record<Signal, { kind: FaultKind; left: number }>>,
	lastBin: null as number | null, lastCycleAt: null as number | null, nextCycleAt: null as number | null,
	api: { ok: false, error: null as string | null },
	npu: { ok: false, variant: null as string | null, last_ms: null as number | null, error: null as string | null },
	latest: {} as Record<string, unknown>
};

const g = globalThis as unknown as { __nzLive?: typeof S };
const state = (g.__nzLive ??= S); // one loop per process, even across Vite hot reloads

export const enabled = () => process.env.LIVE === '1';
// monotonic, so a jump in the board's wall clock (e.g. 2023 -> network time) can't shift "now"
const mono = () => performance.now() / 1000;
const apiNow = () => mono() + state.offset;
const istTime = (t: number) => new Date((t + IST) * 1000).toISOString().slice(0, 16).replace('T', ' ') + ' IST';
const isoIst = (t: number) => new Date((t + IST) * 1000).toISOString().slice(0, 19) + '+05:30';
const kW = (w: number) => Math.round(w / 100) / 10;
const kW0 = (w: number) => kW(Math.max(0, w)); // for displaying forecasts (the anomaly check uses the raw output)
const log = (...a: unknown[]) => console.log(new Date().toISOString(), '[live]', ...a);

async function getJson(url: string, ms = 20000) {
	const r = await fetch(url, { signal: AbortSignal.timeout(ms) });
	if (!r.ok) throw new Error(`${url} -> HTTP ${r.status}`);
	return r.json();
}

/** Syncs the clock through the first route that answers, and keeps that route for the rest of the cycle. */
async function syncClock() {
	const errors: string[] = [];
	for (const u of ROUTES) {
		try {
			const s = (await getJson(`${u}/synthetic/status`, ROUTES.length > 1 ? PROBE_MS : 20000)) as { replay_now: string };
			if (u !== API || state.route == null) log(`API route: ${routeName(u)} (${u})`);
			API = u;
			state.route = routeName(u);
			state.offset = Date.parse(s.replay_now) / 1000 - mono();
			state.synced = true;
			return;
		} catch (e) {
			errors.push(`${routeName(u)}: ${e instanceof Error ? e.message : String(e)}`);
		}
	}
	state.route = null;
	throw new Error(`campus API not reachable (${errors.join('; ')})`);
}

const modelOf = (sig: Signal) => state.active[sig];
/** Active models that run as windows through nz_dashboard (the LightGBM grid models have their own path). */
const activeModels = () => [...new Set((Object.keys(SIGNALS) as Signal[]).map(modelOf))].filter((m) => !isLgbm(m));
const pointModel = (p: HistPoint) => p.model ?? SIGNALS[p.signal].model; // points from before switching existed

async function loadMeta(m: string): Promise<ModelMeta> {
	if (state.metas[m]) return state.metas[m];
	if (isLgbm(m)) return (state.metas[m] = lgbmMeta(m, MODELS_DIR, DATA_DIR, (await loadMeta('all_sensors_1h')).model_capacities_W));
	const meta = BUILTIN.includes(m)
		? ((await getJson(`${NPU}/data/${m}/meta.json`)) as ModelMeta)
		: (JSON.parse(readFileSync(join(MODELS_DIR, m, 'meta.json'), 'utf8')) as ModelMeta);
	return (state.metas[m] = meta);
}
async function loadMetas() {
	for (const m of activeModels()) await loadMeta(m);
	if (isLgbm(modelOf('grid'))) await loadMeta(modelOf('grid'));
}
const lgbmBins = (bins: number[], last: number) => lgbmForecasts(modelOf('grid'), bins, last, MODELS_DIR, DATA_DIR, runNpuPacked);

async function fetchNew(now: number) {
	for (const node of NODES) {
		const list = state.raw[node];
		const from = Math.max(now - KEEP, (list.at(-1)?.t ?? 0) - 1800);
		const q = new URLSearchParams({ from: isoIst(from), to: isoIst(now), node_id: node });
		const body = (await getJson(`${API}/verticals/all/temporal?${q}`)) as Record<string, { data: Record<string, unknown>[] }>;
		const rows = Object.values(body)[0]?.data ?? [];
		for (const row of rows) {
			const t = Date.parse(String(row.created_at)) / 1000;
			if (!Number.isFinite(t) || state.seen[node].has(t)) continue;
			state.seen[node].add(t);
			list.push({ t, row });
		}
		list.sort((a, b) => a.t - b.t);
		while (list.length && list[0].t < now - KEEP) state.seen[node].delete(list.shift()!.t);
	}
}

/** 8 days of SB00 readings for the grid LightGBM shadow (y_week), fetched once a day at a time; the loop's own
 *  fetches keep it current. Failures only delay the shadow model (its week-ago input stays NaN). */
async function fetchGridHistory(now: number) {
	const node = 'EM-CR-SB00-00', from = now - (8 * 86400 + 2 * 3600);
	for (let a = from; a < now; a += 86400) {
		const q = new URLSearchParams({ from: isoIst(a), to: isoIst(Math.min(now, a + 86400)), node_id: node });
		const body = (await getJson(`${API}/verticals/all/temporal?${q}`, 60000)) as Record<string, { data: Record<string, unknown>[] }>;
		const rows = (Object.values(body)[0]?.data ?? []).map((row) => ({ t: Date.parse(String(row.created_at)) / 1000, row })).filter((r) => Number.isFinite(r.t));
		ingestGrid(rows, now);
	}
	markHistory(from);
	log('grid LightGBM shadow: 8 days of SB00 history loaded');
}

/** One packed run of the experimental NPU trees (gridshadow.ts); separate from runNpu so it never touches state.npu. */
async function runNpuPacked(model: string, packed: Float32Array) {
	const r = await fetch(`${NPU}/api/run?model=${model}&variant=aimet_w8a16`, {
		method: 'POST', headers: { 'content-type': 'application/octet-stream' }, body: packed.buffer as ArrayBuffer, signal: AbortSignal.timeout(60000)
	});
	const j = (await r.json()) as { ok: boolean; out?: number[]; execute_us?: number; error?: string };
	if (!j.ok || !j.out) throw new Error(j.error ?? `HTTP ${r.status}`);
	return { out: j.out, npu_ms: j.execute_us != null && j.execute_us >= 0 ? j.execute_us / 1000 : null };
}

async function runNpu(model: string, win: Float32Array): Promise<Omit<Forecast, 'end' | 'out_W'> & { out: number[] }> {
	let lastErr = '';
	for (const variant of ['aimet_w8a16', 'fp32']) {
		try {
			const t0 = performance.now();
			const r = await fetch(`${NPU}/api/run?model=${model}&variant=${variant}`, {
				method: 'POST', headers: { 'content-type': 'application/octet-stream' },
				body: win.buffer as ArrayBuffer /* windowAt returns a copy that owns its buffer */, signal: AbortSignal.timeout(180000)
			});
			const j = (await r.json()) as { ok: boolean; out?: number[]; execute_us?: number; error?: string };
			if (!j.ok || !j.out) throw new Error(j.error ?? `HTTP ${r.status}`);
			const npu_ms = j.execute_us != null && j.execute_us >= 0 ? j.execute_us / 1000 : null;
			state.npu = { ok: true, variant, last_ms: npu_ms, error: variant === 'fp32' ? `NPU failed, used CPU: ${lastErr}` : null };
			return { out: j.out, variant, npu_ms, wall_ms: performance.now() - t0 };
		} catch (e) {
			lastErr = e instanceof Error ? e.message : String(e);
		}
	}
	state.npu = { ok: false, variant: null, last_ms: null, error: lastErr };
	throw new Error(`nz_dashboard not reachable at ${NPU}: ${lastErr}`);
}

async function forecastAt(model: string, X: Float64Array, F: number, gridT0: number, end: number): Promise<Forecast> {
	const key = `${model}@${end}`;
	const have = state.forecasts.get(key);
	if (have) return have;
	const meta = state.metas[model];
	const r = await runNpu(model, windowAt(X, F, (end - gridT0) / STEP, meta.lookback));
	const D = meta.domains.length;
	const out_W = Array.from({ length: r.out.length / D }, (_, s) => meta.model_capacities_W.map((c, d) => r.out[s * D + d] * c));
	const f = { end, out_W, variant: r.variant, npu_ms: r.npu_ms, wall_ms: r.wall_ms };
	state.forecasts.set(key, f);
	return f;
}

function record(ev: Omit<LiveEvent, 'id'>) {
	const e = { id: state.nextId++, ...ev };
	state.events.push(e);
	const cutoff = e.t - 7 * 86400;
	while (state.events.length && state.events[0].t < cutoff) state.events.shift();
	try { appendFileSync(join(DIR, 'events.jsonl'), JSON.stringify(e) + '\n'); } catch (err) { log('cannot write events.jsonl', err); }
	log(`event #${e.id} ${e.signal} ${e.time} actual ${e.actual_kW} kW vs forecast ${e.forecast_kW} kW (limit ±${e.limit_kW})${e.flagged ? ' FLAGGED' : ''}${e.injected ? ` injected ${e.injected}` : ''}`);
}

/** Add (or replace) one history point, keep HIST seconds, and append it to history.jsonl. */
function addPoint(p: HistPoint, persist = true) {
	const h = state.history[p.signal];
	const i = h.findIndex((q) => q.t === p.t);
	if (i >= 0) h[i] = p;
	else { h.push(p); if (h.length > 1 && h[h.length - 2].t > p.t) h.sort((a, b) => a.t - b.t); }
	const cutoff = (h.at(-1)?.t ?? p.t) - HIST;
	while (h.length && h[0].t < cutoff) h.shift();
	if (persist) try { appendFileSync(join(DIR, 'history.jsonl'), JSON.stringify(p) + '\n'); } catch (err) { log('cannot write history.jsonl', err); }
}

const BASELINES: Record<string, string> = { persistence: 'Persistence (next = current)', yesterday: 'Same time yesterday' };

/** Grid models run in shadow: every other model that can forecast Grid (comparison-only ones included). */
function shadowModels() {
	return listModels().filter((m) => m.signals.includes('grid') && m.family !== 'lightgbm' && !m.no_shadow && m.id !== modelOf('grid')).map((m) => m.id);
}

function addShadow(p: ShadowPoint, persist = true) {
	const i = state.shadowHist.findIndex((q) => q.t === p.t && q.model === p.model && q.signal === p.signal);
	if (i >= 0) state.shadowHist[i] = p;
	else state.shadowHist.push(p);
	if (state.shadowHist.length > 30000) {
		const cutoff = Math.max(...state.shadowHist.slice(-50).map((q) => q.t)) - SHADOW_KEEP;
		state.shadowHist = state.shadowHist.filter((q) => q.t >= cutoff);
	}
	if (persist) try { appendFileSync(join(DIR, 'shadow.jsonl'), JSON.stringify(p) + '\n'); } catch (err) { log('cannot write shadow.jsonl', err); }
}

/** The two baselines every model has to beat, for both signals: the last reading, and the reading 24 h earlier. */
function baselines(act: ReturnType<typeof actuals>, b: number, t: number, backfill: boolean) {
	for (const sig of Object.keys(SIGNALS) as Signal[]) {
		const a = act[sig][b];
		if (Number.isNaN(a)) continue;
		const extra = backfill ? { backfill: true } : {};
		const prev = act[sig][b - 1];
		if (b >= 1 && !Number.isNaN(prev)) addShadow({ signal: sig, t, model: 'persistence', actual_kW: kW(a), forecast_kW: kW(prev), flagged: null, ...extra });
		const y = act[sig][b - 96];
		if (b >= 96 && !Number.isNaN(y)) addShadow({ signal: sig, t, model: 'yesterday', actual_kW: kW(a), forecast_kW: kW(y), flagged: null, ...extra });
	}
}

/** Start the resident NPU runners for every model about to be used (active + shadow). Ignored if unsupported. */
async function warm(ttl = WARM_TTL) {
	const models = [...new Set([...activeModels(), ...shadowModels(), ...(modelOf('grid') === 'grid_1h_lgbm_npu' ? ['grid_1h_lgbm_npu'] : [])])];
	try {
		await fetch(`${NPU}/api/warm?models=${models.join(',')}&ttl=${ttl}`, { method: 'POST', signal: AbortSignal.timeout(90000) });
	} catch { /* older nz_dashboard or the replay test server: one-shot runs */ }
}

function point(signal: Signal, t: number, actual: number, forecast: number, c: ReturnType<typeof check>, injected: FaultKind | null, f: { variant: string; npu_ms: number | null }, backfill = false): HistPoint {
	return {
		signal, t, model: modelOf(signal), actual_kW: kW(actual), forecast_kW: kW(forecast), lo_kW: kW(forecast + c.median - c.limit), hi_kW: kW(forecast + c.median + c.limit),
		flagged: c.flagged, injected, variant: f.variant, npu_ms: f.npu_ms, ...(backfill ? { backfill: true } : {})
	};
}

/**
 * Catch-up after an outage or a restart: check every 15-min bin missed between the last checked bin and T (at most
 * 24 h), as the live cycle would have: active-model check, history point, event if flagged (marked late, no banner),
 * shadow models and baselines. Injected faults can't apply to missed bins.
 */
async function catchUp(T: number) {
	if (state.lastBin == null || T - state.lastBin <= STEP) return;
	// The runners warmed before this cycle may have exited while the missed data was fetched (fetchNew can take
	// longer than WARM_TTL after an outage); without them every window here is a ~1 s one-shot qnn-net-run.
	await warm(90);
	const first = Math.max(state.lastBin + STEP, T - 96 * STEP);
	const gap = Math.round((T - first) / STEP);
	const n = gap + 96 + 2, gridT0 = T - (n - 1) * STEP;
	const frames = buildFrames(state.raw, gridT0, n);
	const act = actuals(frames, n);
	let checked = 0, flagged = 0;
	for (const model of activeModels()) {
		const meta = await loadMeta(model);
		const X = featureMatrix(frames, meta, gridT0, n);
		const F = meta.features.length;
		const sigs = (Object.keys(SIGNALS) as Signal[]).filter((s) => modelOf(s) === model);
		for (let b = n - 1 - gap; b < n - 1; b++) {
			const t = gridT0 + b * STEP;
			const todo = sigs.filter((s) => !Number.isNaN(act[s][b]) && !(s === 'grid' && Number.isNaN(act.grid[b - 1])));
			if (!todo.length) continue;
			const r = await runNpu(model, windowAt(X, F, b - 1, meta.lookback));
			for (const s of todo) {
				const d = SIGNALS[s].domain, forecast = r.out[d] * meta.model_capacities_W[d], actual = act[s][b];
				const c = check(meta, d, istHour(t), actual, forecast);
				addPoint(point(s, t, actual, forecast, c, null, r));
				checked++;
				if (c.flagged) {
					flagged++;
					const recent: number[] = [];
					for (let i = b - 4; i < b; i++) recent.push(kW(act[s][i]));
					record({
						t, time: istTime(t), signal: s, label: SIGNALS[s].label,
						actual_kW: kW(actual), forecast_kW: kW(forecast), residual_kW: kW(c.residual), median_kW: kW(c.median), limit_kW: kW(c.limit),
						excess_kW: kW(c.excess), flagged: true, injected: null, hour: istHour(t), model, variant: r.variant, npu_ms: r.npu_ms,
						recent_kW: recent, peers: peers(frames, b, s), late: true, ...(s === 'grid' ? { estimated_inputs: ESTIMATED_INPUTS } : {})
					});
				}
			}
		}
	}
	if (isLgbm(modelOf('grid'))) {
		const model = modelOf('grid'), meta = await loadMeta(model), d = SIGNALS.grid.domain;
		const ts = Array.from({ length: gap }, (_, i) => T - (gap - i) * STEP);
		const fc = await lgbmBins(ts, T);
		for (const t of ts) {
			const b = Math.round((t - gridT0) / STEP), actual = act.grid[b], f = fc.get(t);
			if (!f || Number.isNaN(actual)) continue;
			const c = check(meta, d, istHour(t), actual, f.W);
			addPoint(point('grid', t, actual, f.W, c, null, f));
			checked++;
			if (c.flagged) {
				flagged++;
				record({
					t, time: istTime(t), signal: 'grid', label: SIGNALS.grid.label,
					actual_kW: kW(actual), forecast_kW: kW(f.W), residual_kW: kW(c.residual), median_kW: kW(c.median), limit_kW: kW(c.limit),
					excess_kW: kW(c.excess), flagged: true, injected: null, hour: istHour(t), model, variant: f.variant, npu_ms: f.npu_ms,
					recent_kW: [4, 3, 2, 1].map((k) => kW(act.grid[b - k])), peers: peers(frames, b, 'grid'), late: true
				});
			}
		}
	}
	const dg = SIGNALS.grid.domain;
	for (const m of shadowModels()) {
		const meta = await loadMeta(m);
		const X = featureMatrix(frames, meta, gridT0, n);
		for (let b = n - 1 - gap; b < n - 1; b++) {
			const t = gridT0 + b * STEP, a = act.grid[b];
			if (Number.isNaN(a)) continue;
			const r = await runNpu(m, windowAt(X, meta.features.length, b - 1, meta.lookback));
			const forecast = r.out[dg] * meta.model_capacities_W[dg];
			addShadow({ signal: 'grid', t, model: m, actual_kW: kW(a), forecast_kW: kW(forecast), flagged: check(meta, dg, istHour(t), a, forecast).flagged });
		}
	}
	for (let b = n - 1 - gap; b < n - 1; b++) baselines(act, b, gridT0 + b * STEP, false);
	log(`catch-up: ${gap} missed bins ${istTime(first)} .. ${istTime(T - STEP)}, ${checked} readings checked, ${flagged} flagged (late)`);
}

function saveLastBin(T: number) {
	try { writeFileSync(join(DIR, 'last_bin.json'), JSON.stringify({ t: T })); } catch { /* not fatal */ }
}

/**
 * Once after start-up: fill the last 24 h of history that history.jsonl doesn't already have, by running the same
 * models and the same check on past windows. Runs between cycles; nz_dashboard serialises NPU jobs anyway.
 * Backfilled points are natural readings (no injection) and are never turned into events.
 */
async function backfill() {
	if (state.backfill !== 'pending' || !state.synced || state.lastBin == null) return;
	state.backfill = 'running';
	try {
		await warm(90);
		const T = state.lastBin, H = 96, n = H + 96 + 2, gridT0 = T - (n - 1) * STEP;
		const frames = buildFrames(state.raw, gridT0, n);
		const act = actuals(frames, n);
		let done = 0;
		for (const model of activeModels()) {
			const meta = await loadMeta(model);
			const X = featureMatrix(frames, meta, gridT0, n);
			const F = meta.features.length;
			const sigs = (Object.keys(SIGNALS) as Signal[]).filter((s) => modelOf(s) === model);
			for (let b = n - 1 - H; b < n - 1; b++) {
				const t = gridT0 + b * STEP;
				const todo = sigs.filter((s) => !state.history[s].some((p) => p.t === t && pointModel(p) === model) && !Number.isNaN(act[s][b]));
				if (!todo.length) continue;
				const r = await runNpu(model, windowAt(X, F, b - 1, meta.lookback));
				for (const s of todo) {
					const d = SIGNALS[s].domain, forecast = r.out[d] * meta.model_capacities_W[d];
					addPoint(point(s, t, act[s][b], forecast, check(meta, d, istHour(t), act[s][b], forecast), null, r, true));
				}
				done++;
			}
		}
		if (isLgbm(modelOf('grid'))) {
			const model = modelOf('grid'), meta = await loadMeta(model), d = SIGNALS.grid.domain;
			const ts = Array.from({ length: H }, (_, i) => T - (H - i) * STEP)
				.filter((t) => !state.history.grid.some((p) => p.t === t && pointModel(p) === model));
			const fc = await lgbmBins(ts, T);
			for (const t of ts) {
				const a = act.grid[Math.round((t - gridT0) / STEP)], f = fc.get(t);
				if (!f || Number.isNaN(a)) continue;
				addPoint(point('grid', t, a, f.W, check(meta, d, istHour(t), a, f.W), null, f, true));
				done++;
			}
		}
		const dg = SIGNALS.grid.domain;
		for (const m of shadowModels()) {
			const meta = await loadMeta(m);
			const X = featureMatrix(frames, meta, gridT0, n);
			const F = meta.features.length;
			for (let b = n - 1 - H; b < n - 1; b++) {
				const t = gridT0 + b * STEP, a = act.grid[b];
				if (Number.isNaN(a) || state.shadowHist.some((q) => q.t === t && q.model === m && q.signal === 'grid')) continue;
				const r = await runNpu(m, windowAt(X, F, b - 1, meta.lookback));
				const forecast = r.out[dg] * meta.model_capacities_W[dg];
				addShadow({ signal: 'grid', t, model: m, actual_kW: kW(a), forecast_kW: kW(forecast), flagged: check(meta, dg, istHour(t), a, forecast).flagged, backfill: true });
				done++;
			}
		}
		for (let b = n - 1 - H; b < n - 1; b++) baselines(act, b, gridT0 + b * STEP, true);
		state.backfill = 'done';
		log(`backfill: ${done} past windows forecast`);
		if (state.backfillAgain) { state.backfillAgain = false; state.backfill = 'pending'; void backfill(); }
	} catch (e) {
		state.backfill = 'failed';
		log('backfill failed:', e instanceof Error ? e.message : String(e));
	}
}

function peers(frames: Frames, b: number, signal: Signal): Record<string, number | null> {
	const v = (node: string, col: string, i = b) => { const x = frames[node]?.[col]?.[i]; return x == null || Number.isNaN(x) ? null : kW(x); };
	if (signal === 'pl00') return {
		'SL-NI01-00 now kW': v('SL-NI01-00', 'active_power_W'), 'SL-NI01-00 15 min earlier kW': v('SL-NI01-00', 'active_power_W', b - 1),
		'SL-VN95-00 now kW': v('SL-VN95-00', 'active_power_W'), 'SL-VN95-00 15 min earlier kW': v('SL-VN95-00', 'active_power_W', b - 1)
	};
	return {
		'substation T1 kW': v('EM-CR-SB00-00', 't1_power_W'), 'substation T2 kW': v('EM-CR-SB00-00', 't2_power_W'),
		'KH95 kW': v('EM-CR-KH95-00', 'power_total_W'), 'grid 15 min earlier kW': v('EM-CR-SB00-00', 'gd_power_W', b - 1)
	};
}

/** The live Grid check when a LightGBM model is active: its forecast for bin T was made 1 h (or 24 h) earlier. */
async function lgbmCheck(T: number, frames: Frames, grid: Float64Array | number[], bT: number) {
	const model = modelOf('grid'), meta = await loadMeta(model), s = SIGNALS.grid;
	const fc = await lgbmBins([0, 1, 2, 3, 4].map((k) => T + k * STEP), T);
	const f = fc.get(T);
	let actual = grid[bT];
	state.latest.campus_solar = { note: 'Not available while a LightGBM model forecasts Grid (it forecasts Grid only).', next_hour_forecast_kW: [] };
	if (Number.isNaN(actual) || !f) { log(`bin ${istTime(T)}: no substation data or no reading at the forecast's origin, grid not checked`); return; }
	const p = state.pending.grid;
	let injected: FaultKind | null = null;
	if (p && p.left > 0) {
		actual = inject(p.kind, actual, meta.model_capacities_W[s.domain]);
		injected = p.kind;
		if (--p.left === 0) delete state.pending.grid;
	}
	const hour = istHour(T), c = check(meta, s.domain, hour, actual, f.W);
	addPoint(point('grid', T, actual, f.W, c, injected, f));
	state.latest.grid = {
		reading_time: istTime(T), actual_kW: kW(actual), forecast_for_this_reading_kW: kW0(f.W), limit_kW: kW(c.limit), flagged: c.flagged,
		next_hour_forecast_kW: [1, 2, 3, 4].filter((k) => fc.has(T + k * STEP)).map((k) => ({ time: istTime(T + k * STEP), kW: kW0(fc.get(T + k * STEP)!.W) }))
	};
	if (c.flagged || injected) record({
		t: T, time: istTime(T), signal: 'grid', label: s.label,
		actual_kW: kW(actual), forecast_kW: kW(f.W), residual_kW: kW(c.residual), median_kW: kW(c.median), limit_kW: kW(c.limit),
		excess_kW: kW(c.excess), flagged: c.flagged, injected, hour, model, variant: f.variant, npu_ms: f.npu_ms,
		recent_kW: [4, 3, 2, 1].map((k) => kW(grid[bT - k])), peers: peers(frames, bT, 'grid')
	});
}

async function cycle() {
	if (state.running) return;
	state.running = true;
	try {
		await syncClock();
		await loadMetas();
		const now = apiNow();
		await fetchNew(now);
		state.api = { ok: true, error: null };
		ingestGrid(state.raw['EM-CR-SB00-00'], now);
		if (needsHistory(now)) try { await fetchGridHistory(now); } catch (e) { log('grid LightGBM history fetch failed:', e instanceof Error ? e.message : String(e)); }
		const T = Math.floor(now / STEP) * STEP - STEP; // start of the last complete bin
		if (state.lastBin != null && T - state.lastBin > STEP) {
			try { await catchUp(T); } catch (e) { log('catch-up failed:', e instanceof Error ? e.message : String(e)); }
		}
		const n = 110, gridT0 = T - (n - 1) * STEP;
		const frames = buildFrames(state.raw, gridT0, n);
		const act = actuals(frames, n);
		const bT = n - 1;
		for (const model of activeModels()) {
			const meta = state.metas[model];
			const X = featureMatrix(frames, meta, gridT0, n);
			const F = meta.features.length;
			// forecast made one bin ago (for checking bin T) and the new one (for the next bin)
			const prev = await forecastAt(model, X, F, gridT0, T - STEP);
			const next = await forecastAt(model, X, F, gridT0, T);
			for (const sig of Object.keys(SIGNALS) as Signal[]) {
				const s = SIGNALS[sig];
				if (modelOf(sig) !== model || state.lastBin === T) continue;
				let actual = act[sig][bT];
				if (sig === 'grid' && (Number.isNaN(actual) || Number.isNaN(act.grid[bT - 1]))) { log(`bin ${istTime(T)}: no substation data, ${sig} not checked`); continue; }
				const p = state.pending[sig];
				let injected: FaultKind | null = null;
				if (p && p.left > 0) {
					actual = inject(p.kind, actual, meta.model_capacities_W[s.domain]);
					injected = p.kind;
					if (--p.left === 0) delete state.pending[sig];
				}
				const forecast = prev.out_W[0][s.domain];
				const hour = istHour(T);
				const c = check(meta, s.domain, hour, actual, forecast);
				addPoint(point(sig, T, actual, forecast, c, injected, prev));
				state.latest[sig] = {
					reading_time: istTime(T), actual_kW: kW(actual), forecast_for_this_reading_kW: kW0(forecast), limit_kW: kW(c.limit), flagged: c.flagged,
					next_hour_forecast_kW: next.out_W.slice(0, 4).map((o, i) => ({ time: istTime(T + (i + 1) * STEP), kW: kW0(o[s.domain]) }))
				};
				if (c.flagged || injected) {
					const recent: number[] = [];
					for (let i = bT - 4; i < bT; i++) recent.push(kW(act[sig][i]));
					record({
						t: T, time: istTime(T), signal: sig, label: s.label,
						actual_kW: kW(actual), forecast_kW: kW(forecast), residual_kW: kW(c.residual), median_kW: kW(c.median), limit_kW: kW(c.limit),
						excess_kW: kW(c.excess), flagged: c.flagged, injected, hour, model, variant: prev.variant, npu_ms: prev.npu_ms,
						recent_kW: recent, peers: peers(frames, bT, sig), ...(sig === 'grid' ? { estimated_inputs: ESTIMATED_INPUTS } : {})
					});
				}
			}
			if (model === modelOf('grid'))
				state.latest.campus_solar = {
					note: 'Forecast only. 3 of the 6 solar meters it covers are not served by the API, so it cannot be checked live.',
					next_hour_forecast_kW: next.out_W.slice(0, 4).map((o, i) => ({ time: istTime(T + (i + 1) * STEP), kW: kW0(o[0]) }))
				};
		}
		if (isLgbm(modelOf('grid')) && state.lastBin !== T) await lgbmCheck(T, frames, act.grid, bT);
		// shadow mode: the other Grid models and the two baselines forecast the same (natural, never injected) reading
		if (state.lastBin !== T) {
			const aG = act.grid[bT], dg = SIGNALS.grid.domain;
			if (!Number.isNaN(aG)) {
				for (const m of shadowModels()) {
					try {
						const meta = await loadMeta(m);
						const X = featureMatrix(frames, meta, gridT0, n);
						const f = await forecastAt(m, X, meta.features.length, gridT0, T - STEP);
						const forecast = f.out_W[0][dg];
						addShadow({ signal: 'grid', t: T, model: m, actual_kW: kW(aG), forecast_kW: kW(forecast), flagged: check(meta, dg, istHour(T), aG, forecast).flagged });
					} catch (e) { log(`shadow ${m} failed:`, e instanceof Error ? e.message : String(e)); }
				}
			}
			baselines(act, bT, T, false);
			// the new grid forecaster (LightGBM, board CPU) and its NPU experiment: shadow only (gridshadow.ts)
			try {
				for (const p of await shadowCycle(T, MODELS_DIR, DATA_DIR, runNpuPacked)) addShadow({ signal: 'grid', t: T, ...p });
			} catch (e) { log('grid LightGBM shadow failed:', e instanceof Error ? e.message : String(e)); }
		}
		state.lastBin = T;
		saveLastBin(T);
		for (const k of state.forecasts.keys()) if (Number(k.split('@')[1]) < T - 4 * STEP) state.forecasts.delete(k);
		state.lastCycleAt = now;
	} catch (e) {
		const msg = e instanceof Error ? e.message : String(e);
		if (!state.npu.error || !msg.includes('nz_dashboard')) state.api = { ok: false, error: msg };
		log('cycle failed:', msg);
	} finally {
		state.running = false;
	}
}

/** For the replay test (scripts/live_replay.ts): one cycle, driven by a fake API clock. */
export const runCycleForTest = cycle;

function schedule() {
	const now = apiNow();
	const next = (Math.floor(now / STEP) + 1) * STEP + GRACE;
	const delay = state.api.ok ? next - now : Math.min(60, next - now); // retry within a minute after a failure
	state.nextCycleAt = now + delay;
	// start the resident NPU runners shortly before the check; they exit WARM_TTL s after its last request
	if (delay > WARM_LEAD + 5) setTimeout(() => void warm(), (delay - WARM_LEAD) * 1000).unref?.();
	// unref: the timer must not keep the process alive, or a graceful shutdown (SIGTERM) leaves a process with no server
	setTimeout(async () => { await cycle(); schedule(); void backfill(); /* no-op unless pending (start-up or a model switch) */ }, Math.max(1, delay) * 1000).unref?.();
}

export function startLive() {
	if (!enabled() || state.started) return;
	state.started = true;
	mkdirSync(DIR, { recursive: true });
	startWeather(DIR); // own timer; recorded only, no model uses it yet (weather.ts)
	const f = join(DIR, 'events.jsonl');
	if (existsSync(f)) {
		for (const line of readFileSync(f, 'utf8').split('\n')) {
			try { const e = JSON.parse(line) as LiveEvent; state.events.push(e); state.nextId = Math.max(state.nextId, e.id + 1); } catch { /* skip */ }
		}
		state.events = state.events.slice(-2000);
	}
	try {
		const saved = JSON.parse(readFileSync(join(DIR, 'active_models.json'), 'utf8')) as Partial<Record<Signal, string>>;
		for (const sig of Object.keys(SIGNALS) as Signal[]) if (saved[sig] && allowed(sig).includes(saved[sig]!)) state.active[sig] = saved[sig]!;
	} catch { /* none saved: defaults */ }
	try { state.lastBin = (JSON.parse(readFileSync(join(DIR, 'last_bin.json'), 'utf8')) as { t: number }).t; } catch { /* first start */ }
	const hf = join(DIR, 'history.jsonl');
	if (existsSync(hf)) {
		for (const line of readFileSync(hf, 'utf8').split('\n')) {
			try { const p = JSON.parse(line) as HistPoint; if (state.history[p.signal]) addPoint(p, false); } catch { /* skip */ }
		}
	}
	const sf = join(DIR, 'shadow.jsonl');
	if (existsSync(sf)) {
		const pts: ShadowPoint[] = [];
		for (const line of readFileSync(sf, 'utf8').split('\n')) { try { pts.push(JSON.parse(line) as ShadowPoint); } catch { /* skip */ } }
		const newest = pts.reduce((m, q) => Math.max(m, q.t), 0);
		const seen = new Map<string, ShadowPoint>();
		for (const q of pts) if (q.t >= newest - SHADOW_KEEP) seen.set(`${q.signal}|${q.model}|${q.t}`, q);
		state.shadowHist = [...seen.values()];
	}
	log(`starting: API ${ROUTES.join(' then ')}, NPU ${NPU}, ${state.events.length} earlier events, ${state.history.grid.length + state.history.pl00.length} history points, ${state.shadowHist.length} shadow points`);
	warm(90).then(cycle).then(() => { schedule(); void backfill(); });
}

export function requestInject(signal: Signal, kind: FaultKind, steps: number) {
	state.pending[signal] = { kind, left: Math.max(1, Math.min(4, Math.round(steps))) };
	return { ok: true, signal, kind, steps: state.pending[signal]!.left, applies_from: state.lastBin != null ? istTime(state.lastBin + STEP) : 'next reading' };
}

export function liveStatus() {
	const known = state.synced;
	const now = apiNow();
	const age = Object.fromEntries(NODES.map((n) => { const t = state.raw[n].at(-1)?.t; return [n, t && known ? Math.round((now - t) / 60) : null]; }));
	const day = state.events.filter((e) => e.t > (known ? now : (state.events.at(-1)?.t ?? 0)) - 86400);
	return {
		enabled: enabled(), source: `${API} (synthetic 2026 data replayed in real time)`,
		api: { ...state.api, route: state.route }, npu: state.npu, now: known ? istTime(now) : null,
		last_reading_checked: state.lastBin != null ? istTime(state.lastBin) : null,
		next_check: state.nextCycleAt && known ? istTime(state.nextCycleAt) : null,
		minutes_since_last_reading: age,
		latest: state.latest,
		models: activeModelsInfo(),
		last_24h: { natural_flags: day.filter((e) => e.flagged && !e.injected).length, injected_faults: day.filter((e) => e.injected).length },
		pending_injection: state.pending,
		weather: weatherStatus(),
		grid_lgbm: gridShadowStatus()
	};
}

export const liveEvents = (sinceId = 0) => state.events.filter((e) => e.id > sinceId);
export const eventById = (id: number) => state.events.find((e) => e.id === id);

/** Events in the last `hours` of API time, newest first. */
export function recentEvents(hours: number, signal?: Signal) {
	// before the first clock sync, measure back from the newest event instead
	const from = (state.synced ? apiNow() : (state.events.at(-1)?.t ?? 0)) - hours * 3600;
	return state.events.filter((e) => e.t >= from && (!signal || e.signal === signal)).reverse();
}

/** Actual vs forecast for the last `hours` (of the newest point), per signal, oldest first. */
export function liveHistory(hours = 24) {
	const out = {} as Record<Signal, HistPoint[]>;
	for (const sig of Object.keys(SIGNALS) as Signal[]) {
		const h = state.history[sig], from = (h.at(-1)?.t ?? 0) - hours * 3600;
		out[sig] = h.filter((p) => p.t > from);
	}
	return {
		backfill: state.backfill, switches: state.switches,
		signals: Object.fromEntries((Object.keys(SIGNALS) as Signal[]).map((s) => [s, { ...SIGNALS[s], model: modelOf(s), points: out[s].filter((p) => pointModel(p) === modelOf(s)) }]))
	};
}

// ---------------------------------------------------------------- model switcher (plan_model_switcher.md §3.4)

export interface ModelInfo {
	id: string; label: string; family: string; horizon: number; signals: Signal[]; builtin: boolean;
	val_first_step_R2?: Record<string, number>; test_first_step_R2?: Record<string, number>; sqnr_db?: number; npu_ms?: number;
	/** shadow and comparison only: can't be chosen as the active model (e.g. it fails its own baseline badly) */
	comparison_only?: boolean; note?: string;
	/** not run in shadow (kept out of every check to save the board's CPU) */
	no_shadow?: boolean;
	/** where it runs, and its R² at the horizon on the 2025 test weeks (forecast_2025, Grid SB00) */
	runs_on?: string; test_horizon_R2?: Record<string, number>;
}
const BUILTIN_INFO: ModelInfo[] = [
	{ id: 'all_sensors_1h', label: 'Team LSTM, 1 h (deployed)', family: 'lstm', horizon: 4, signals: ['grid'], builtin: true },
	{ id: 'all_sensors_24h', label: 'Team LSTM, 24 h', family: 'lstm', horizon: 96, signals: ['grid'], builtin: true, no_shadow: true, note: 'limits fitted on 2025 data only: over-flags the live feed' },
	{ id: 'single_node', label: 'Team LSTM, Palash only (deployed)', family: 'lstm', horizon: 4, signals: ['pl00'], builtin: true }
];
const NEW_INFO: ModelInfo[] = [
	{ id: 'grid_1h_lgbm', label: 'LightGBM, 1 h', family: 'lightgbm', horizon: 4, signals: ['grid'], builtin: false, runs_on: 'CPU (0.0035 ms)', test_horizon_R2: { Grid: 0.931 }, note: 'checked with the forecast made 1 h earlier' },
	{ id: 'grid_1h_lgbm_npu', label: 'LightGBM, 1 h, trees on the NPU', family: 'lightgbm', horizon: 4, signals: ['grid'], builtin: false, runs_on: 'NPU FP16', npu_ms: 2.5, test_horizon_R2: { Grid: 0.93 }, note: 'experiment: same trees as dense NPU ops' },
	{ id: 'grid_24h_lgbm', label: 'LightGBM, 24 h', family: 'lightgbm', horizon: 96, signals: ['grid'], builtin: false, runs_on: 'CPU (0.005 ms)', test_horizon_R2: { Grid: 0.873 }, note: 'checked with the forecast made 24 h earlier; weak on the synthetic live feed (R² 0.26 over 4 days)' },
	{ id: 'solar_1h24h', label: 'Fused solar LSTM, 1 h + 24 h', family: 'lstm-guided', horizon: 96, signals: [], builtin: false, comparison_only: true, runs_on: 'NPU W8A16', sqnr_db: 46.4, npu_ms: 4.9, note: 'tested on the board, not live (no live inputs yet); R² 0.841 (1 h), 0.813 (24 h) per plant' }
];
/** Every model the live loop can use: the built-in ones plus MODELS_DIR/registry.json (re-read on each call). */
export function listModels(): ModelInfo[] {
	let reg: ModelInfo[] = [];
	try { reg = (JSON.parse(readFileSync(join(MODELS_DIR, 'registry.json'), 'utf8')) as ModelInfo[]).map((m) => ({ ...m, builtin: false })); } catch { /* none */ }
	const builtins = BUILTIN_INFO.map((b) => ({ ...b, ...(reg.find((m) => m.id === b.id) ?? {}), builtin: true }));
	const have = lgbmInstalled(MODELS_DIR, DATA_DIR);
	return [...builtins, ...reg.filter((m) => !BUILTIN.includes(m.id)), ...NEW_INFO.filter((m) => m.family !== 'lightgbm' || have.includes(m.id)).map((m) => (m.id === 'grid_24h_lgbm' && !lgbm24Limits() ? { ...m, comparison_only: true } : m))];
}
function allowed(sig: Signal) { return listModels().filter((m) => m.signals.includes(sig) && !m.comparison_only).map((m) => m.id); }
export function activeModelsInfo() {
	const all = listModels();
	return Object.fromEntries((Object.keys(SIGNALS) as Signal[]).map((s) => [s, all.find((m) => m.id === modelOf(s)) ?? { id: modelOf(s) }]));
}

/** Switch the model behind a signal. UI only (the assistant can't). Re-forecasts the last 24 h with the new model. */
export async function switchModel(signal: Signal, model: string) {
	if (!allowed(signal).includes(model)) return { ok: false, error: `${model} can't be used for ${signal}; allowed: ${allowed(signal).join(', ')}` };
	if (modelOf(signal) === model) return { ok: true, signal, model, changed: false };
	await loadMeta(model); // throws (and nothing changes) if its meta can't be read
	const from = modelOf(signal);
	state.active[signal] = model;
	state.switches.push({ t: state.synced ? Math.round(apiNow()) : null, signal, from, to: model });
	try { writeFileSync(join(DIR, 'active_models.json'), JSON.stringify(state.active)); } catch (err) { log('cannot write active_models.json', err); }
	delete state.latest[signal];
	if (signal === 'grid') delete state.latest.campus_solar;
	log(`model for ${signal}: ${from} -> ${model}`);
	if (state.backfill === 'running') state.backfillAgain = true;
	else { state.backfill = 'pending'; void backfill(); }
	return { ok: true, signal, model, from, changed: true };
}

// ---------------------------------------------------------------- live results (shadow mode + baselines)

/**
 * Live accuracy of every model that forecast each signal in the last `hours`: the active one(s), the shadow models,
 * and the baselines. Injected readings are left out. Skill = 1 - MSE(model) / MSE(persistence) on the same readings:
 * above 0 means better than "next reading = current reading".
 */
export function liveResults(hours = 24) {
	const all = listModels();
	const label = (id: string) => BASELINES[id] ?? GRID_LGBM_LABELS[id] ?? all.find((m) => m.id === id)?.label ?? id;
	const out = {} as Record<Signal, { label: string; hours: number; from: string | null; to: string | null; rows: unknown[] }>;
	for (const sig of Object.keys(SIGNALS) as Signal[]) {
		const newest = Math.max(state.history[sig].at(-1)?.t ?? 0, ...state.shadowHist.filter((q) => q.signal === sig).slice(-20).map((q) => q.t));
		const from = newest - hours * 3600;
		const series = new Map<string, Map<number, { a: number; f: number; flagged: boolean | null }>>();
		const put = (model: string, t: number, a: number, f: number, flagged: boolean | null) => {
			if (t <= from) return;
			if (!series.has(model)) series.set(model, new Map());
			series.get(model)!.set(t, { a, f, flagged });
		};
		for (const p of state.history[sig]) if (!p.injected) put(pointModel(p), p.t, p.actual_kW, p.forecast_kW, p.flagged);
		for (const q of state.shadowHist) if (q.signal === sig) put(q.model, q.t, q.actual_kW, q.forecast_kW, q.flagged);
		const pers = series.get('persistence');
		const rows = [...series].map(([model, m]) => {
			const v = [...m.values()];
			const n = v.length, mean = v.reduce((s2, x) => s2 + x.a, 0) / Math.max(1, n);
			let se = 0, ae = 0, ss = 0, seP = 0, spP = 0, cP = 0, fl = 0, fd = 0;
			for (const [t, x] of m) {
				se += (x.a - x.f) ** 2; ae += Math.abs(x.a - x.f); ss += (x.a - mean) ** 2;
				const p = pers?.get(t);
				if (p) { seP += (x.a - x.f) ** 2; spP += (x.a - p.f) ** 2; cP++; }
				if (x.flagged != null) { fd++; if (x.flagged) fl++; }
			}
			const r = (x: number, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
			return {
				model, label: label(model), kind: BASELINES[model] ? 'baseline' : model === modelOf(sig) ? 'active' : 'shadow', n,
				mae_kW: n ? r(ae / n, 1) : null, rmse_kW: n ? r(Math.sqrt(se / n), 1) : null, r2: n > 2 && ss > 0 ? r(1 - se / ss) : null,
				skill_vs_persistence: cP > 2 && spP > 0 ? r(1 - seP / spP) : null, flag_rate: fd ? r(fl / fd, 4) : null
			};
		}).sort((x, y) => (x.rmse_kW ?? 1e9) - (y.rmse_kW ?? 1e9));
		const iso = (t: number) => new Date((t + IST) * 1000).toISOString().slice(0, 16).replace('T', ' ') + ' IST';
		out[sig] = { label: SIGNALS[sig].label, hours, from: newest ? iso(from) : null, to: newest ? iso(newest) : null, rows };
	}
	return out;
}

/** Everything the Results tab and the model_results tool show: live scores, offline 2025 results, the limits. */
export function resultsBundle(hours = 24) {
	let offline: unknown = null;
	try { offline = JSON.parse(readFileSync(join(MODELS_DIR, 'offline_results.json'), 'utf8')); } catch { /* not built */ }
	const limits = Object.fromEntries((Object.keys(SIGNALS) as Signal[]).map((s) => {
		const meta = state.metas[modelOf(s)], d = SIGNALS[s].domain;
		return [s, meta ? { model: modelOf(s), limit_kW: meta.anomaly.limit_W.map((h) => Math.round(h[d] / 100) / 10), median_kW: meta.anomaly.median_W.map((h) => Math.round(h[d] / 100) / 10) } : null];
	}));
	return { live: liveResults(hours), offline, limits, models: listModels() };
}
