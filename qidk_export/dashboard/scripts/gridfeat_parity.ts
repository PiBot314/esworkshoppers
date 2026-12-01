// Parity test for the live grid LightGBM path (27 Nov; STATUS items 16, 29): gridfeat.ts + lgbm.ts on the raw API
// readings vs the training code path (forecast_2025/d2_gridfeat_export.py) on the same readings, every origin of the
// API history. Weather rows come from the Python table (weather.ts alignment has its own test: live_weather_parity.py).
// Run from qidk_export/dashboard after `python3 forecast_2025/d2_gridfeat_export.py`:
//   node --experimental-strip-types scripts/gridfeat_parity.ts      (or: bun scripts/gridfeat_parity.ts)
import { readdirSync, readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { featureRow, gridBins, loadTables, type WeatherRow } from '../src/lib/server/live/gridfeat.ts';
import { parseLgbm, predictLgbm } from '../src/lib/server/live/lgbm.ts';
import type { Reading } from '../src/lib/server/live/features.ts';

const FINAL = resolve(fileURLToPath(new URL('.', import.meta.url)), '../../..');
const P = join(FINAL, 'datasets/api_2026/parity');
const info = JSON.parse(readFileSync(join(P, 'info.json'), 'utf8'));
const weather: Record<string, WeatherRow> = JSON.parse(readFileSync(join(P, 'weather.json'), 'utf8'));
const tab = loadTables(join(FINAL, 'nz_live/data')); // = the board's data folder (clear-sky rounded to 3 decimals)

const dir = join(FINAL, 'datasets/api_2026/nodes/EM-CR-SB00-00');
const raw: Reading[] = [];
for (const f of readdirSync(dir).sort())
	for (const row of JSON.parse(gunzipSync(readFileSync(join(dir, f))).toString())) raw.push({ t: Date.parse(row.created_at) / 1000, row });
const end0 = Date.parse(info.end0_ist.replace(' ', 'T') + ':00+05:30') / 1000;
const n: number = info.n;
const y = gridBins(raw, end0, n);

let fail = false;
for (const h of ['1h', '24h']) {
	const { H, features } = info[h];
	const F = features.length;
	const X = new Float64Array(readFileSync(join(P, `X_${h}.f64`)).buffer.slice(0));
	const pref = new Float64Array(readFileSync(join(P, `pred_${h}.f64`)).buffer.slice(0));
	const model = parseLgbm(readFileSync(join(FINAL, `forecast_2025/models/grid_${h}_lgbm.txt`), 'utf8'));
	if (model.features.join() !== features.join()) throw new Error(`${h}: feature order differs from the model file`);
	const maxd = new Float64Array(F), nanMismatch = new Int32Array(F);
	let pmax = 0, pbig = 0, pn = 0, pmaxSelf = 0;
	for (let o = 0; o < n - H; o++) { // the last H origins' targets lie past the data (Python: NaN clock there)
		const r = featureRow(features, y, end0, o, H, tab, (k) => weather[k] ?? null);
		const ref = X.subarray(o * F, (o + 1) * F);
		for (let j = 0; j < F; j++) {
			const a = r[j], b = ref[j];
			if (Number.isNaN(a) !== Number.isNaN(b)) nanMismatch[j]++;
			else if (!Number.isNaN(a)) maxd[j] = Math.max(maxd[j], Math.abs(a - b));
		}
		const pt = predictLgbm(model, r), ps = predictLgbm(model, ref);
		pmaxSelf = Math.max(pmaxSelf, Math.abs(ps - pref[o]));
		const d = Math.abs(pt - pref[o]);
		pmax = Math.max(pmax, d); pn++;
		if (d > 1e-6) pbig++;
	}
	console.log(`\n${h}: ${n} origins`);
	console.log(`  lgbm.ts on the Python rows vs lightgbm: max |diff| ${pmaxSelf.toExponential(2)} MW`);
	console.log(`  full live path (gridfeat.ts + lgbm.ts) vs Python: max |diff| ${(pmax * 1000).toFixed(4)} kW, rows > 1 mW ${pbig} of ${pn}`);
	features.forEach((f: string, j: number) => {
		if (maxd[j] > 1e-9 || nanMismatch[j]) console.log(`  ${f.padEnd(26)} max |diff| ${maxd[j].toExponential(2)}  NaN mismatches ${nanMismatch[j]}`);
	});
	if (pmaxSelf > 1e-9 || nanMismatch.some((x) => x > 0)) fail = true;
}
console.log(fail ? '\nFAIL' : '\nPASS (differences listed above, if any, are within the stated tolerances)');
process.exit(fail ? 1 : 0);
