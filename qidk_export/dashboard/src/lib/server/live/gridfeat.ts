// Input rows for the grid LightGBM models (27 Nov; STATUS item 16), built EXACTLY like their training table
// (datasets/training_2025/build_dataset.py + forecast_2025/b2_lgbm_feature_test.py frame_for), so the live forecast
// is the model that was scored. Parity: scripts/gridfeat_parity.ts vs forecast_2025/api_frame.py on the API history.
// Conventions (training's, NOT features.ts's):
//   * a bin is labelled by its END: value at t = mean over (t - 15 min, t] (features.ts labels by the start)
//   * grid = |SB00 gdpower| in MW; NaN runs of <= 4 bins filled forward (a run still open at the newest bin is filled
//     while it is <= 4 bins long: training's rule seen causally), longer runs stay NaN (LightGBM handles NaN)
//   * history features at the origin t; clock, calendar, clear-sky and weather at the target T = t + H
//   * clock at the bin midpoint (T - 7.5 min), IST
// Pure functions + small loaders; no network.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Reading } from './features.ts';

export const STEP = 900;
const IST = 19800;
export type WeatherRow = Record<string, number | null>;

/** 'YYYY-MM-DD HH:MM' IST of a unix time (the bin-end key used by weather.ts and the clear-sky table). */
export const istKey = (t: number) => new Date((t + IST) * 1000).toISOString().slice(0, 16).replace('T', ' ');

/** SB00 bins (MW) ending at end0, end0 + STEP, ... (n bins), training's (t-15, t] means, gaps <= 4 bins filled. */
export function gridBins(raw: Reading[], end0: number, n: number): Float64Array {
	const sum = new Float64Array(n), cnt = new Float64Array(n);
	for (const r of raw) {
		const v = Number(r.row.gdpower);
		if (r.row.gdpower == null || r.row.gdpower === '' || !Number.isFinite(v)) continue;
		const b = Math.ceil((r.t - end0) / STEP); // (end - STEP, end] -> the bin ending at end0 + b * STEP
		if (b < 0 || b >= n) continue;
		sum[b] += Math.abs(v); cnt[b]++;
	}
	const y = new Float64Array(n);
	for (let b = 0; b < n; b++) y[b] = cnt[b] ? sum[b] / cnt[b] / 1e6 : NaN;
	// fill_short(4): runs of NaN preceded by a value, at most 4 long (an open run at the end: while <= 4)
	let b = 0;
	while (b < n) {
		if (!Number.isNaN(y[b])) { b++; continue; }
		let e = b;
		while (e < n && Number.isNaN(y[e])) e++;
		if (b > 0 && e - b <= 4) for (let k = b; k < e; k++) y[k] = y[b - 1];
		b = e;
	}
	return y;
}

export interface Tables {
	calendar: Map<string, { in_session: number; holiday: number; exam: number; event: number }>;
	clearsky: Map<string, { ghi: number; zen: number }>;
}

export function loadTables(dataDir: string): Tables {
	const calendar = new Map<string, { in_session: number; holiday: number; exam: number; event: number }>();
	for (const l of readFileSync(join(dataDir, 'campus_calendar_2026.csv'), 'utf8').trim().split('\n').slice(1)) {
		const c = l.split(',');
		calendar.set(c[0], { in_session: +c[1], holiday: +c[2], exam: +c[3], event: +c[4] });
	}
	const clearsky = new Map<string, { ghi: number; zen: number }>();
	const [head, ...rows] = readFileSync(join(dataDir, 'clearsky_2026.csv'), 'utf8').trim().split('\n');
	const h = head.split(',');
	const iz = h.indexOf('zenith_deg'), ig = h.indexOf('ghi_clearsky');
	for (const l of rows) { const c = l.split(','); clearsky.set(c[0].slice(0, 16), { ghi: +c[ig], zen: +c[iz] }); }
	return { calendar, clearsky };
}

function clock(T: number) {
	const d = new Date((T - 450 + IST) * 1000); // bin midpoint, IST as UTC fields
	const hod = d.getUTCHours() + d.getUTCMinutes() / 60; // training: ist.hour + ist.minute / 60 (the midpoint's 30 s dropped)
	const dow = (d.getUTCDay() + 6) % 7; // Monday = 0 (pandas)
	const doy = Math.round((Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()) - Date.UTC(d.getUTCFullYear(), 0, 1)) / 86400000) + 1;
	const date = d.toISOString().slice(0, 10);
	const c = (v: number, p: number) => [Math.sin((2 * Math.PI * v) / p), Math.cos((2 * Math.PI * v) / p)];
	const [hs, hc] = c(hod, 24), [ds, dc] = c(dow, 7), [ys, yc] = c(doy, 365.25);
	return { hod_sin: hs, hod_cos: hc, dow_sin: ds, dow_cos: dc, doy_sin: ys, doy_cos: yc, is_weekend: dow >= 5 ? 1 : 0, date };
}

const nanmean = (a: Float64Array, from: number, to: number, minN: number) => {
	let s = 0, k = 0;
	for (let i = Math.max(0, from); i <= to; i++) if (!Number.isNaN(a[i])) { s += a[i]; k++; }
	return k >= minN ? s / k : NaN;
};

/**
 * The feature row (model order) for origin bin `o` (index into y, whose bin i ends at end0 + i * STEP) and horizon H
 * bins. Missing inputs are NaN, as in training. `weather(key)` gives the aligned weather row at a bin-end key.
 */
export function featureRow(names: string[], y: Float64Array, end0: number, o: number, H: number, tab: Tables,
	weather: (key: string) => WeatherRow | null): Float64Array {
	const T = end0 + (o + H) * STEP, key = istKey(T), ck = clock(T);
	const at = (i: number) => (i >= 0 && i < y.length ? y[i] : NaN);
	const cal = tab.calendar.get(ck.date), cs = tab.clearsky.get(key), w = weather(key);
	const v: Record<string, number> = {
		y_t: at(o), y_t1: at(o - 1), y_t2: at(o - 2), y_t4: at(o - 4),
		y_mean1h: nanmean(y, o - 3, o, 1), y_mean24h: nanmean(y, o - 95, o, 24),
		y_yday: at(o + H - 96), y_week: at(o + H - 672),
		hod_sin: ck.hod_sin, hod_cos: ck.hod_cos, dow_sin: ck.dow_sin, dow_cos: ck.dow_cos, doy_sin: ck.doy_sin, doy_cos: ck.doy_cos,
		is_weekend: ck.is_weekend,
		in_session: cal?.in_session ?? NaN, holiday: cal?.holiday ?? NaN, exam: cal?.exam ?? NaN, event: cal?.event ?? NaN,
		cs_T: cs?.ghi ?? NaN, zen_T: cs?.zen ?? NaN
	};
	const out = new Float64Array(names.length);
	names.forEach((n, j) => {
		if (n in v) out[j] = v[n];
		else { const x = w?.[n]; out[j] = x == null || !Number.isFinite(x) ? NaN : x; }
	});
	return out;
}
