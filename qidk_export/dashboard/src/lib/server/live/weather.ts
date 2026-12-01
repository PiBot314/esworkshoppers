// Live weather inputs for the 20 Nov forecasters (STATUS item 14; forecast_2025/LIVE_INPUTS.md). Fetches Open-Meteo
// on its own timer and aligns it EXACTLY as the training data were built (datasets/training_2025/build_dataset.py):
//   * time keys: IST, naive, 'YYYY-MM-DD HH:MM'; a value at t covers (t-15 min, t]
//   * minutely_15 values at Open-Meteo time t -> the bin ending at t                         (fc15_*)
//   * hourly values at hour H (mean over the hour ending at H) -> bins H-45, H-30, H-15, H   (fc_*, d1_*)
//   * anom_*_d1 = the day's mean of the d1 forecast - the 2015-2024 ERA5 normal for that day of year (capped at 365),
//     the day of a bin being that of t - 15 min
// Parity with the Python builder: forecast_2025/live_weather_parity.py (same JSON in, same table out).
// Nothing in the cycle depends on this yet: it fetches, keeps the latest table in memory, writes weather_latest.json
// and logs the near-term values to weather.jsonl (so the live inputs are recorded before any model uses them).
// Routes: direct (Wi-Fi: campus network or the laptop hotspot), then USB (27 Nov): the laptop's uplink
// (nz_live/laptop/usb_uplink.sh) relays board 127.0.0.1:19443/19444 to the two Open-Meteo hosts over adb reverse. TLS
// still runs end to end: the request connects to the relay port but sends the real hostname as SNI and Host header,
// and the certificate is checked against that hostname. Failures are only reported in /api/live/status.
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { Resolver } from 'node:dns/promises';
import { request } from 'node:https';
import { join } from 'node:path';

const LAT = 17.4456, LON = 78.3487; // as datasets/weather/fetch_weather.py
const UA = { 'User-Agent': 'campus-energy-forecasting-research/1.0' };
const M15 = ['shortwave_radiation', 'direct_radiation', 'diffuse_radiation', 'temperature_2m'];
const HOURLY = ['cloud_cover', 'cloud_cover_low', 'relative_humidity_2m', 'precipitation', 'wind_speed_10m'];
const PREV = ['shortwave_radiation', 'cloud_cover', 'temperature_2m', 'relative_humidity_2m', 'precipitation'];
const EVERY_OK = 30 * 60, EVERY_FAIL = 5 * 60; // s
const LOG_AHEAD = 26 * 3600; // s of bins after "now" logged per fetch (the 1 h models' inputs and a day of d1)

export type Row = Record<string, number | null>;
export interface OMResponse { minutely_15?: Record<string, (number | null)[]>; hourly?: Record<string, (number | null)[]> }

// USB relay ports on the board (usb_uplink.sh EXTRA); LIVE_WEATHER_USB=0 disables the fallback
const USB_PORT: Record<string, number> = { 'api.open-meteo.com': 19443, 'previous-runs-api.open-meteo.com': 19444 };

const W = {
	route: null as string | null,
	ok: false, error: null as string | null, fetchedAt: null as string | null, fetches: 0, failures: 0,
	table: new Map<string, Row>(), dir: 'live', dataDir: '/data/local/tmp/nz_live/data',
	normals: null as Map<number, { ghi: number; temp: number; cloud: number }> | null, started: false
};

const pad = (n: number) => String(n).padStart(2, '0');
/** 'YYYY-MM-DD HH:MM' (IST naive) <-> minutes since epoch, treating the string as UTC (only differences matter). */
const toMin = (s: string) => Date.parse(s.replace(' ', 'T') + ':00Z') / 60000;
const fromMin = (m: number) => new Date(m * 60000).toISOString().slice(0, 16).replace('T', ' ');
const key = (omTime: string) => omTime.replace('T', ' ').slice(0, 16); // Open-Meteo local time 'YYYY-MM-DDTHH:MM'
/** Day of year (1-366) of an IST date string 'YYYY-MM-DD'. */
function doy(date: string) {
	const d = Date.parse(date + 'T00:00:00Z'), y = Date.parse(date.slice(0, 4) + '-01-01T00:00:00Z');
	return Math.round((d - y) / 86400000) + 1;
}

export function loadNormals(csv: string) {
	const m = new Map<number, { ghi: number; temp: number; cloud: number }>();
	const [head, ...lines] = csv.trim().split('\n');
	const h = head.split(',');
	for (const l of lines) {
		const v = l.split(',').map(Number);
		m.set(v[0], { ghi: v[h.indexOf('clim_ghi_day')], temp: v[h.indexOf('clim_temp_day')], cloud: v[h.indexOf('clim_cloud_day')] });
	}
	return m;
}

/** The training-aligned table from one forecast + one previous-runs response. Pure: used by the parity test. */
export function align(fc: OMResponse, prev: OMResponse, normals: Map<number, { ghi: number; temp: number; cloud: number }> | null) {
	const t = new Map<string, Row>();
	const put = (k: string, col: string, v: number | null | undefined) => {
		const r = t.get(k) ?? {}; r[col] = v ?? null; t.set(k, r);
	};
	const m = fc.minutely_15;
	if (m?.time) for (let i = 0; i < m.time.length; i++) for (const v of M15) put(key(m.time[i] as unknown as string), `fc15_${v}`, m[v]?.[i]);
	// hourly at H -> H-45 .. H (build_dataset.hourly_to_15: bfill(limit=3) onto the 15-min index)
	const spread = (h: OMResponse['hourly'], vars: string[], name: (v: string) => string, src: (v: string) => string) => {
		if (!h?.time) return;
		for (let i = 0; i < h.time.length; i++) {
			const H = toMin(key(h.time[i] as unknown as string));
			for (const back of [45, 30, 15, 0]) for (const v of vars) put(fromMin(H - back), name(v), h[src(v)]?.[i]);
		}
	};
	spread(fc.hourly, HOURLY, (v) => `fc_${v}`, (v) => v);
	spread(prev.hourly, PREV, (v) => `d1_${v}`, (v) => `${v}_previous_day1`);
	// anomalies: per IST day (of t - 15 min), mean of the d1 values over that day's bins (NaN skipped) - normal
	if (normals) {
		const days = new Map<string, { n: Record<string, number>; s: Record<string, number> }>();
		const dayOf = (k: string) => fromMin(toMin(k) - 15).slice(0, 10);
		for (const [k, r] of t) {
			const d = days.get(dayOf(k)) ?? { n: {}, s: {} };
			for (const c of ['d1_shortwave_radiation', 'd1_temperature_2m', 'd1_cloud_cover']) {
				const v = r[c];
				if (v != null && Number.isFinite(v)) { d.s[c] = (d.s[c] ?? 0) + v; d.n[c] = (d.n[c] ?? 0) + 1; }
			}
			days.set(dayOf(k), d);
		}
		for (const [k, r] of t) {
			const day = dayOf(k), d = days.get(day)!, nm = normals.get(Math.min(doy(day), 365));
			const mean = (c: string) => (d.n[c] ? d.s[c] / d.n[c] : null);
			const a = (c: string, base: number | undefined) => { const x = mean(c); return x == null || base == null ? null : x - base; };
			r.anom_ghi_d1 = a('d1_shortwave_radiation', nm?.ghi);
			r.anom_temp_d1 = a('d1_temperature_2m', nm?.temp);
			r.anom_cloud_d1 = a('d1_cloud_cover', nm?.cloud);
		}
	}
	return t;
}

// The board's Bun is a musl build and Android has no /etc/resolv.conf, so getaddrinfo (fetch, dns.lookup) always fails
// there with EAI_AGAIN (27 Nov). The direct route then asks these servers itself (c-ares, no resolv.conf needed).
// NZ_DNS overrides; 10.42.0.1 is the laptop hotspot's (and NetworkManager hotspots') gateway.
const DNS = (process.env.NZ_DNS ?? '1.1.1.1,8.8.8.8,10.42.0.1').split(',').map((s) => s.trim()).filter(Boolean);
async function resolveHost(host: string) {
	const r = new Resolver({ timeout: 2000, tries: 1 });
	r.setServers(DNS);
	const ips = await r.resolve4(host);
	if (!ips.length) throw new Error(`${host}: no address from ${DNS.join(', ')}`);
	return ips[0];
}

/** GET over TCP to <ip>:<port> (the USB relay, or the host's own address), TLS with SNI + certificate check for the real host. */
function getVia(u: URL, ip: string, port: number, ms: number, how: string) {
	return new Promise<OMResponse>((resolve, reject) => {
		const req = request(
			{ host: ip, port, servername: u.hostname, path: u.pathname + u.search, headers: { ...UA, Host: u.hostname }, timeout: ms },
			(res) => {
				let body = '';
				res.setEncoding('utf8');
				res.on('data', (c) => (body += c));
				res.on('end', () => {
					if (res.statusCode !== 200) return reject(new Error(`${u.hostname}: HTTP ${res.statusCode}`));
					try { resolve(JSON.parse(body) as OMResponse); } catch (e) { reject(e); }
				});
			}
		);
		req.on('timeout', () => req.destroy(new Error(`${u.hostname}: timeout ${how}`)));
		req.on('error', reject);
		req.end();
	});
}

async function getJson(url: string, params: Record<string, string>, ms = 30000) {
	const u = new URL(url + '?' + new URLSearchParams(params));
	let direct: string;
	try {
		const r = await fetch(u, { headers: UA, signal: AbortSignal.timeout(ms) });
		if (!r.ok) throw new Error(`${u.host}: HTTP ${r.status}`);
		const j = (await r.json()) as OMResponse;
		W.route = 'direct';
		return j;
	} catch (e) {
		direct = (e as Error).message ?? String(e);
	}
	if (/EAI_AGAIN|ENOTFOUND|getaddrinfo|DNS|Unable to connect/i.test(direct)) {
		try {
			const j = await getVia(u, await resolveHost(u.hostname), 443, ms, 'direct (own DNS)');
			W.route = 'direct (own DNS)';
			return j;
		} catch (e) {
			direct += `; own DNS: ${(e as Error).message ?? String(e)}`;
		}
	}
	const port = USB_PORT[u.hostname];
	if (!port || process.env.LIVE_WEATHER_USB === '0') throw new Error(`direct: ${direct}`);
	try {
		const j = await getVia(u, '127.0.0.1', port, ms, 'via USB relay');
		W.route = 'USB (via laptop)';
		return j;
	} catch (e) {
		throw new Error(`direct: ${direct}; USB: ${(e as Error).message ?? String(e)}`);
	}
}

export async function fetchOpenMeteo() {
	const base = { latitude: String(LAT), longitude: String(LON), timezone: 'Asia/Kolkata', past_days: '1', forecast_days: '2' };
	const [fc, prev] = await Promise.all([
		getJson('https://api.open-meteo.com/v1/forecast', { ...base, minutely_15: M15.join(','), hourly: HOURLY.join(',') }),
		getJson('https://previous-runs-api.open-meteo.com/v1/forecast', { ...base, hourly: PREV.map((v) => `${v}_previous_day1`).join(',') })
	]);
	return { fc, prev };
}

/** IST key of the bin containing wall-clock time `unixS` (for logging only; the loop uses the API clock). */
const nowKey = (unixS: number) => { const m = Math.floor((unixS + 19800) / 900) * 15; return fromMin(m); };

async function refresh() {
	let next = EVERY_FAIL;
	try {
		const { fc, prev } = await fetchOpenMeteo();
		if (!W.normals) { try { W.normals = loadNormals(readFileSync(join(W.dataDir, 'clim_normals_doy.csv'), 'utf8')); } catch { /* anomalies stay null */ } }
		W.table = align(fc, prev, W.normals);
		W.ok = true; W.error = null; W.fetches++; W.fetchedAt = new Date().toISOString(); next = EVERY_OK;
		const now = nowKey(Date.now() / 1000), until = fromMin(toMin(now) + LOG_AHEAD / 60);
		const ahead = Object.fromEntries([...W.table].filter(([k]) => k >= now && k <= until));
		try {
			writeFileSync(join(W.dir, 'weather_latest.json'), JSON.stringify({ fetched_at: W.fetchedAt, bins: Object.fromEntries(W.table) }));
			appendFileSync(join(W.dir, 'weather.jsonl'), JSON.stringify({ fetched_at: W.fetchedAt, from: now, bins: ahead }) + '\n');
		} catch { /* disk issues must not stop the fetch */ }
	} catch (e) {
		W.ok = false; W.failures++; W.error = (e as Error).message?.slice(0, 200) ?? String(e);
	}
	setTimeout(() => void refresh(), next * 1000).unref?.();
}

export function startWeather(dir: string) {
	if (W.started || process.env.LIVE_WEATHER === '0') return;
	W.started = true; W.dir = dir; W.dataDir = process.env.LIVE_DATA ?? W.dataDir;
	void refresh();
}

/** The aligned inputs for the bin ending at `ist` ('YYYY-MM-DD HH:MM'), or null if not fetched. */
export const weatherAt = (ist: string): Row | null => W.table.get(ist) ?? null;

export function weatherStatus() {
	const keys = [...W.table.keys()].sort();
	return {
		enabled: W.started, ok: W.ok, route: W.route, error: W.error, fetched_at: W.fetchedAt, fetches: W.fetches, failures: W.failures,
		bins: keys.length, from: keys[0] ?? null, to: keys.at(-1) ?? null, anomalies: W.normals != null,
		note: 'Needs internet: Wi-Fi directly, or the laptop relay over USB (usb_uplink.sh)'
	};
}
