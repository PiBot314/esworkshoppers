// Shadow mode for the new grid forecaster (27 Nov; STATUS items 7, 16, 17, 23, 29): the grid LightGBM (real 2025 data +
// weather + calendar) on the board CPU, plus the same trees on the HTP as an experiment. Never flags live: it only
// adds shadow points (shadow.jsonl, /api/live/models comparison) and a `grid_lgbm` block in /api/live/status.
//   grid_1h_lgbm       the forecast for bin T made 1 h earlier (the item 31 detector), with its own limits (meta.json)
//   grid_24h_lgbm      the forecast for bin T made 24 h earlier (forecast only, no limits)
//   grid_1h_lgbm_npu   grid_1h_lgbm's trees as a dense graph on the HTP (forecast_2025/c3_trees_packed.py), FP16;
//                      flagged with the same limits. Needs the registry line `grid_1h_lgbm_npu 1 <dir>` in nz_dashboard
// Inputs: gridfeat.ts (parity-tested against training on the whole API history: scripts/gridfeat_parity.ts).
// Actual = SB00 alone (the models' target), not SB00 + KH95 as the deployed check (KH95 is ~0.1 kW).
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { ModelMeta, Reading } from './features.ts';
import { featureRow, gridBins, istKey, loadTables, STEP, type Tables } from './gridfeat.ts';
import { parseLgbm, predictLgbm, type LgbmModel } from './lgbm.ts';
import { weatherAt } from './weather.ts';

const HISTORY = 8 * 86400 + 2 * 3600; // s of SB00 readings kept (y_week = 7 days before the 1 h target, + margin)
const N = 700;                         // bins in the feature window (>= 672 + 4 + 1)
export const LABELS: Record<string, string> = {
	grid_1h_lgbm: 'Grid LightGBM 1 h (board CPU; made 1 h earlier)',
	grid_24h_lgbm: 'Grid LightGBM 24 h (board CPU; made 24 h earlier)',
	grid_1h_lgbm_npu: 'Grid LightGBM 1 h, trees on the NPU (experimental)'
};

interface Meta {
	models: Record<'1h' | '24h', { file: string; H: number }>;
	anomaly: { K: number; floor_W: number; median_W: number[]; limit_W: number[] };
	anomaly_24h?: { K: number; floor_W: number; median_W: number[]; limit_W: number[] };
}
interface NpuMeta { F: number; packed_len: number; features: string[]; lo: number[]; hi: number[] }

const G = {
	loaded: false, error: null as string | null, meta: null as Meta | null,
	m1: null as LgbmModel | null, m24: null as LgbmModel | null, tables: null as Tables | null, npu: null as NpuMeta | null,
	raw: [] as Reading[], seen: new Set<number>(), historyFrom: null as number | null,
	last: null as Record<string, unknown> | null, npuError: null as string | null
};

function load(modelsDir: string, dataDir: string) {
	if (G.loaded) return true;
	try {
		const dir = join(modelsDir, 'grid_lgbm');
		G.meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8')) as Meta;
		G.m1 = parseLgbm(readFileSync(join(dir, G.meta.models['1h'].file), 'utf8'));
		G.m24 = parseLgbm(readFileSync(join(dir, G.meta.models['24h'].file), 'utf8'));
		G.tables = loadTables(dataDir);
		try { G.npu = JSON.parse(readFileSync(join(modelsDir, 'grid_1h_lgbm_npu', 'meta.json'), 'utf8')) as NpuMeta; } catch { G.npu = null; }
		G.loaded = true; G.error = null;
	} catch (e) {
		G.error = `grid_lgbm not loaded: ${e instanceof Error ? e.message : String(e)}`;
	}
	return G.loaded;
}

/** Merge SB00 readings (the loop's fetch, or the start-up history fetch) into the 8-day store. */
export function ingest(rows: Reading[], now: number) {
	let added = false;
	for (const r of rows) if (!G.seen.has(r.t)) { G.seen.add(r.t); G.raw.push(r); added = true; }
	if (added) G.raw.sort((a, b) => a.t - b.t);
	while (G.raw.length && G.raw[0].t < now - HISTORY) G.seen.delete(G.raw.shift()!.t);
}
export const needsHistory = (now: number) => G.historyFrom == null || G.historyFrom > now - HISTORY + 3600;
export const markHistory = (from: number) => { G.historyFrom = G.historyFrom == null ? from : Math.min(G.historyFrom, from); };

/** The packed NPU input (c3_trees_packed.py): normalised features (NaN -> normalised 0), NaN mask, zero padding. */
function packNpu(x: Float64Array) {
	const m = G.npu!, p = new Float32Array(m.packed_len);
	for (let j = 0; j < m.F; j++) {
		const nan = Number.isNaN(x[j]);
		p[j] = ((nan ? 0 : x[j]) - m.lo[j]) / (m.hi[j] - m.lo[j]);
		p[m.F + j] = nan ? 1 : 0;
	}
	return p;
}

/** LightGBM models the switcher can put behind Grid (1 Dec). The 24 h one needs `anomaly_24h` in meta.json. */
export const LGBM_ACTIVE = ['grid_1h_lgbm', 'grid_1h_lgbm_npu', 'grid_24h_lgbm'];
export const lgbm24Limits = () => !!G.meta?.anomaly_24h;
export const isLgbm = (id: string) => LGBM_ACTIVE.includes(id);
/** Which of the LightGBM models are installed (files present). */
export function lgbmInstalled(modelsDir: string, dataDir: string): string[] {
	if (!load(modelsDir, dataDir)) return [];
	return ['grid_1h_lgbm', ...(G.npu ? ['grid_1h_lgbm_npu'] : []), 'grid_24h_lgbm'];
}
/** The 1 h LightGBM's limits in the shape detect.ts expects (domain 1 = grid). Throws if not installed. */
export function lgbmMeta(id: string, modelsDir: string, dataDir: string, capacities: number[]): ModelMeta {
	if (!load(modelsDir, dataDir) || (id === 'grid_1h_lgbm_npu' && !G.npu)) throw new Error(G.error ?? `${id} is not installed`);
	const a = id === 'grid_24h_lgbm' ? G.meta!.anomaly_24h : G.meta!.anomaly;
	if (!a) throw new Error(`${id} has no anomaly limits`);
	return { model: id, domains: ['Solar', 'Grid', 'Demand'], horizon: id === 'grid_24h_lgbm' ? 96 : 4, lookback: 0, features: [], model_capacities_W: capacities,
		anomaly: { K: a.K, floor_frac: 0, median_W: a.median_W.map((v) => [0, v, 0]), limit_W: a.limit_W.map((v) => [Infinity, v, Infinity]) } };
}
/**
 * The LightGBM's forecast (made 1 h earlier; 24 h for grid_24h_lgbm) for bins starting at `bins`; `last` = start of the newest complete
 * bin. A bin whose origin reading is missing is left out.
 */
export async function lgbmForecasts(id: string, bins: number[], last: number, modelsDir: string, dataDir: string,
	runNpu: (model: string, packed: Float32Array) => Promise<{ out: number[]; npu_ms: number | null }>) {
	const out = new Map<number, { W: number; variant: string; npu_ms: number | null }>();
	if (!load(modelsDir, dataDir)) return out;
	const H = id === 'grid_24h_lgbm' ? 96 : 4, mdl = H === 96 ? G.m24! : G.m1!;
	const n = 900, end0 = last + STEP - (n - 1) * STEP, y = gridBins(G.raw, end0, n);
	for (const t of bins) {
		const o = (t + STEP - end0) / STEP - H;
		if (o < 0 || o >= n || Number.isNaN(y[o])) continue;
		const x = featureRow(mdl.features, y, end0, o, H, G.tables!, (k) => weatherAt(k));
		if (id === 'grid_1h_lgbm_npu') {
			const r = await runNpu(id, packNpu(x));
			out.set(t, { W: r.out[0] * 1e6, variant: 'fp16_trees', npu_ms: r.npu_ms });
		} else out.set(t, { W: predictLgbm(mdl, x) * 1e6, variant: 'cpu_lgbm', npu_ms: null });
	}
	return out;
}

export interface ShadowOut { model: string; actual_kW: number; forecast_kW: number; flagged: boolean | null }

/**
 * One cycle. T = start of the last complete live bin (= the training bin ending at T + STEP). Returns the shadow
 * points for bin T and keeps the next-hour / next-day forecasts for the status block.
 */
export async function shadowCycle(T: number, modelsDir: string, dataDir: string,
	runNpu: (model: string, packed: Float32Array) => Promise<{ out: number[]; npu_ms: number | null }>): Promise<ShadowOut[]> {
	if (!load(modelsDir, dataDir)) return [];
	const meta = G.meta!, e = T + STEP, end0 = e - (N - 1) * STEP, o = N - 1;
	const y = gridBins(G.raw, end0, N);
	const actual = y[o];
	const row = (m: LgbmModel, origin: number, H: number) => featureRow(m.features, y, end0, origin, H, G.tables!, (k) => weatherAt(k));
	const out: ShadowOut[] = [];
	const hour = new Date((T + 19800) * 1000).getUTCHours();
	const flag = (fcW: number) => {
		const a = meta.anomaly;
		return Math.abs(actual * 1e6 - fcW - a.median_W[hour]) > a.limit_W[hour];
	};
	const kW = (w: number) => Math.round(w / 100) / 10;
	const x1 = row(G.m1!, o - 4, 4), f1 = predictLgbm(G.m1!, x1) * 1e6;
	const f24 = predictLgbm(G.m24!, row(G.m24!, o - 96, 96)) * 1e6;
	const ok = !Number.isNaN(actual);
	const usable = (o0: number) => !Number.isNaN(y[o0]); // the training rows need y_t (b2 'eval' / the forecasts' origin)
	if (ok && usable(o - 4)) out.push({ model: 'grid_1h_lgbm', actual_kW: kW(actual * 1e6), forecast_kW: kW(f1), flagged: flag(f1) });
	if (ok && usable(o - 96)) out.push({ model: 'grid_24h_lgbm', actual_kW: kW(actual * 1e6), forecast_kW: kW(f24), flagged: null });
	let npu: Record<string, unknown> | null = null;
	if (G.npu && ok && usable(o - 4)) {
		try {
			const r = await runNpu('grid_1h_lgbm_npu', packNpu(x1));
			const fn = r.out[0] * 1e6;
			out.push({ model: 'grid_1h_lgbm_npu', actual_kW: kW(actual * 1e6), forecast_kW: kW(fn), flagged: flag(fn) });
			npu = { forecast_kW: kW(fn), cpu_minus_npu_kW: kW(f1 - fn), npu_ms: r.npu_ms };
			G.npuError = null;
		} catch (err) { G.npuError = err instanceof Error ? err.message : String(err); }
	}
	// forward forecasts made now (origin = bin T)
	const next1 = usable(o) ? predictLgbm(G.m1!, row(G.m1!, o, 4)) * 1e6 : NaN;
	const next24 = usable(o) ? predictLgbm(G.m24!, row(G.m24!, o, 96)) * 1e6 : NaN;
	const wx = weatherAt(istKey(e + 4 * STEP));
	G.last = {
		bin: istKey(e), actual_kW: ok ? kW(actual * 1e6) : null,
		check_1h: { forecast_kW: kW(f1), flagged: ok ? flag(f1) : null, limit_kW: kW(meta.anomaly.limit_W[hour]) },
		forecast_for_24h_ago_kW: kW(f24),
		next: { [istKey(e + 4 * STEP)]: Number.isNaN(next1) ? null : kW(next1), [istKey(e + 96 * STEP)]: Number.isNaN(next24) ? null : kW(next24) },
		weather_available: wx != null, npu, npu_error: G.npuError,
		history_hours: G.raw.length ? Math.round((G.raw.at(-1)!.t - G.raw[0].t) / 3600) : 0
	};
	return out;
}

export function gridShadowStatus() {
	return {
		enabled: G.loaded, error: G.error, note: 'in shadow unless chosen in the model switcher; SB00 alone (the models\' target)',
		npu_experiment: G.npu ? 'grid_1h_lgbm_npu (FP16 trees on the HTP)' : 'not installed', last: G.last
	};
}
