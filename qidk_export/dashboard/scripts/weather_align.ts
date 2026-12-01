// Parity helper (forecast_2025/live_weather_parity.py): run the live loop's weather alignment on saved Open-Meteo
// responses and print the table as JSON.   bun scripts/weather_align.ts fc.json prev.json normals.csv
import { readFileSync } from 'node:fs';
import { align, loadNormals } from '../src/lib/server/live/weather.ts';

const [fc, prev, normals] = process.argv.slice(2);
const t = align(JSON.parse(readFileSync(fc, 'utf8')), JSON.parse(readFileSync(prev, 'utf8')),
	loadNormals(readFileSync(normals, 'utf8')));
console.log(JSON.stringify(Object.fromEntries(t)));
