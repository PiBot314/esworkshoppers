# What the 20 Nov models need live, and what the live loop has today (updated 27 Nov)

Checked 20 Nov against the live loop (`qidk_export/dashboard/src/lib/server/live/`: `features.ts`, `loop.ts`) and
with live requests to Open-Meteo. Every model from 20 Nov needs weather forecasts, the clear-sky series, and for grid
the academic calendar. **27 Nov: everything the grid LightGBM needs exists and is parity-tested** (`gridfeat.ts`,
identical predictions to the training pipeline on all 31k API origins), and it runs on the board in shadow mode since
27 Nov 22:11 IST (STATUS item 7). Solar (fused LSTM, 3 plants: option A) still needs its feature builder and the packed NPU graph (item 38).

| Input | Used by | Training source (2025) | Live source | Status |
|---|---|---|---|---|
| Meter history (SB00 grid; per-plant solar) | all | `data_15min.parquet` from the meter dump | campus API, as the live loop already reads | ✅ grid (`gridfeat.ts`: bins labelled by their end as training, 8 days of SB00 kept for `y_week`). Solar: the API serves PL00, NI01, VN95 only → **decided 27 Nov: the 3 real plants only** (option A) |
| Clear-sky GHI, sun zenith | all | `datasets/weather/clearsky.py` (computed; now covers 2015–2026) | computed, no network | ✅ **on the board since 21 Nov**: `/data/local/tmp/nz_live/data/clearsky_2026.csv` (time IST end-labelled, `zenith_deg`, `ghi_clearsky`; 35,040 rows) |
| 15-min forecast: GHI, direct, diffuse, temperature (`fc15_*`) | 1 h models (+ "recent irradiance" input of all) | Open-Meteo historical forecast API, `minutely_15` | `api.open-meteo.com/v1/forecast`, `minutely_15=…`, `past_days=1` | ✅ tested 20 Nov: 288 steps (yesterday → tomorrow), no nulls, 3 s |
| Hourly forecast: cloud, low cloud, humidity, rain, wind (`fc_*`) | 1 h models | same, `hourly` | same request, `hourly=…` | ✅ tested: 72 h, no nulls |
| Forecast issued a day before (`d1_*`: GHI, cloud, temperature, humidity, rain) | 24 h models | Open-Meteo previous-runs API, `*_previous_day1` | `previous-runs-api.open-meteo.com/v1/forecast`, same variables, `forecast_days=2` | ✅ tested: values for every hour through tomorrow, 1.6 s |
| Anomalies vs normal (`anom_*_d1`) | 24 h LightGBM | d1 forecast − 2015–2024 ERA5 day-of-year normal | static normals table + the d1 values | ✅ ship the normals (366 rows) |
| Academic calendar: in session, holiday, exam, event | grid models | `datasets/training_2025/campus_calendar.py` (2025 almanacs) | `campus_calendar_2026.csv` | ✅ **27 Nov**: 2026 almanacs transcribed into `campus_calendar.py` with the 2025 rules; on the board in `nz_live/data/` |
| Time features (hour, weekday, day of year) | all | computed | computed | ✅ |

## What the live loop would need

1. ✅ **Done 21 Nov (recording only):** `qidk_export/dashboard/src/lib/server/live/weather.ts` fetches both endpoints
   every 30 min, aligns them as below, keeps the table in memory (`weatherAt(ist)` for the feature builder) and logs
   it to `live/weather.jsonl`; parity with the Python rules: `forecast_2025/live_weather_parity.py` (all 17 columns,
   291 bins, 0 difference). It needs internet: the hotspot, or since 27 Nov the laptop's USB relays (in the source,
   not yet deployed; SYSTEM_DESIGN.md §9.2). Original requirement: **a weather fetch every 15 min**
   (or hourly; the forecast only changes every 1–6 h): one `forecast` request
   (minutely_15 + hourly, `past_days=1`, `forecast_days=2`) and one `previous-runs` request, both ~2–3 s, cached.
   Align exactly as `datasets/training_2025/build_dataset.py` does (IST, value at *t* = mean over (*t* − 15 min, *t*]);
   a 15-min shift here is the kind of bug that silently costs R² (the old dataset was start-labelled, see E1).
   **Fallback when Open-Meteo is unreachable**: the board reaches the internet through the hotspot (HTTPS to both
   Open-Meteo endpoints returned 200 from the board on 20 Nov), but not over the USB fallback, and after a reboot
   HTTPS fails until NTP has set the clock (SYSTEM_DESIGN.md §9.2): retry, then fall back. (27 Nov: the USB relays
   now cover Open-Meteo too.) Without weather, use the
   `noweather` variants (on identical rows they lose ≤ 0.01 R² at 1 h and 0.01–0.06 at 24 h, `results/e1_compare.md`).
2. ✅ **The 2026 calendar** (`campus_calendar_2026.csv`, 27 Nov), from the Spring and Monsoon 2026 almanacs.
3. ✅ **The clear-sky table** for 2026 is on the board (21 Nov): `nz_live/data/clearsky_2026.csv`, cut from
   `datasets/weather/clearsky_15min.csv.gz` (`time`, `zenith_deg`, `ghi_clearsky`; not in git: rerun the cut —
   rows with year 2026, time as `%Y-%m-%d %H:%M` — and `adb push` it to `/data/local/tmp/nz_live/data/`). The table
   ends 31 Dec 2026: extend `clearsky.py` before the board runs into 2027.
4. ✅ grid (27 Nov, `gridfeat.ts` + `lgbm.ts`, test `scripts/gridfeat_parity.ts`); solar open. **The new input layout**: `past [1, 96, F]`, `future [1, H, C]`, `node [1, n]` instead of the old single
   `[1, 96, 58]` tensor; names and order are in each model's `models/<model>.json`; for LightGBM in
   `models/grid_<h>_lgbm.json` (each feature with its live source).
5. ✅ grid / open for solar. 27 Nov: the C++ change can be avoided by packing every input into the one window
   `nz_dashboard` takes (done for the NPU trees: `c3_trees_packed.py`); solar to follow (item 38). **Board server changes** (STATUS item 29): `nz_dashboard`'s `/api/run` takes a single `[1, 96, F]` window; the new
   LSTMs need three inputs per run (C++ changes and an NDK rebuild). Grid LightGBM needs no server change: the trees
   are best evaluated in TypeScript in the live loop (microseconds, float64 = exact); ONNX Runtime for Android also
   runs `models/grid_<h>_lgbm.onnx` on the board (3.5–5 µs, checked 21 Nov) if a native runtime is preferred.
6. ✅ grid (27 Nov, `d3_grid_lgbm_package.py`: detector = the 1 h forecast made 1 h earlier, K = 6.0; item 31). **Anomaly limits for the new models**, fitted the same way on API residuals (`datasets/api_2026/apply_api_limits.py`).
   Note: the live rule checks the **+15 min** forecast (first step); E1 scores the value at the horizon (last step).
   For a 1 h model used as the live detector, its first-step accuracy is what matters: scored for every model in
   `results/e1_first_step.md` (STATUS item 11).

The API data are synthetic: weather matched to the real 2026 sky will not explain synthetic load or solar. Expect the
weather inputs to help the live demo much less than they help on real 2025 data.
