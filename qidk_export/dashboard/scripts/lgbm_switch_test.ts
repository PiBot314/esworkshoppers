// 1 Dec: every switchable Grid model through the REAL loop on cached API days (fake clock, stand-in server):
//   LIVE_API=http://127.0.0.1:9998 NPU_URL=http://127.0.0.1:9998 LIVE_USB=0 LIVE_DIR=<tmp> MODELS_DIR=<final>/nz_live/models \
//   LIVE_DATA=<final>/nz_live/data bun scripts/lgbm_switch_test.ts
import { liveHistory, liveStatus, listModels, requestInject, resultsBundle, runCycleForTest, switchModel } from '../src/lib/server/live/loop.ts';
import { readFileSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
process.env.LIVE = '1'; mkdirSync(process.env.LIVE_DIR!, { recursive: true });
const { t0, n } = JSON.parse(readFileSync(join(resolve(import.meta.dir, '../../..'), 'verify_api_lstm/grid.json'), 'utf8'));
let T = t0 + (n - 1) * 900 - 60 * 900;
const step = async () => { T += 900; await fetch(`${process.env.LIVE_API}/_clock?t=${T + 900 + 120}`, { method: 'POST' }); await runCycleForTest(); };
const bad: string[] = []; const ok = (c: boolean, m: string) => { if (!c) bad.push(m); console.log(c ? 'ok  ' : 'FAIL', m); };
await step(); await step();
console.log(listModels().map((m) => `${m.id}${m.comparison_only ? '(listed)' : ''}`).join(' '));
ok((await switchModel('grid', 'solar_1h24h')).ok === false, 'fused solar refused');
for (const id of ['grid_1h_lgbm', 'grid_24h_lgbm', 'guided_h4', 'all_sensors_1h']) {
	const r = await switchModel('grid', id); ok(r.ok, `switch to ${id}`);
	await new Promise((z) => setTimeout(z, 6000)); // the backfill
	await step();
	const s = liveStatus(), L = s.latest.grid as { forecast_for_this_reading_kW: number; actual_kW: number; limit_kW: number; next_hour_forecast_kW: unknown[] } | undefined;
	ok(!!L && Number.isFinite(L.forecast_for_this_reading_kW), `${id} live check ${JSON.stringify(L && { a: L.actual_kW, f: L.forecast_for_this_reading_kW, lim: L.limit_kW, next: L.next_hour_forecast_kW.length })}`);
	const h = liveHistory(24).signals.grid; ok(h.model === id && h.points.length > 80, `${id} history ${h.points.length} points`);
	ok(resultsBundle(24).limits.grid != null, `${id} limits`);
	requestInject('grid', 'dropout', 1); await step();
	const p = liveHistory(24).signals.grid.points.at(-1)!; ok(p.injected === 'dropout' && p.flagged, `${id} injected dropout flagged (forecast ${p.forecast_kW}, range ${p.lo_kW}..${p.hi_kW})`);
	T += 3 * 900; await step(); ok((liveStatus().latest.grid as { actual_kW: number }).actual_kW > 0, `${id} cycle after a 3-bin gap (catch-up)`);
	ok(liveHistory(24).signals.grid.points.filter((q) => q.t > T - 5 * 900).length >= 4, `${id} catch-up filled the gap`);
}
const x = JSON.stringify(resultsBundle(24).live.grid.rows.map((r) => (r as { model: string; r2: number }).model)); console.log(x);
console.log(bad.length ? `FAILED ${bad.length}` : 'ALL OK'); process.exit(bad.length ? 1 : 0);
