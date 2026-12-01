# Status (start here)

*Last updated 1 Dec 2026 (frozen for submission: [final report](reports/FINAL_REPORT.md), [slides](reports/Final_Presentation.pptx)).* What is true **now**: what runs, which models exist and how good they are, what's
decided, and what's open. History and reasoning live elsewhere (links at the end). Update this file when one of
those changes.

## What runs now

| Part | State |
|---|---|
| Board (QIDK, `d42f06b`) | **Down 21 Nov ~18:05 → 27 Nov 17:12 IST** (whole board, no log entries; the llama.cpp GPU benchmark ran at 18:09–18:14, CPU at 91 °C; but the CPU zones only throttle at 95 °C and the live loop reaches 89 °C every check without harm, so heat alone is unlikely: cause open). Back on USB since 27 Nov, live loop caught up. Hotspot `QIDK_DevNet` on again (27 Nov); the board rejoined it by 18:21. **27 Nov ~21:30 the laptop left its hotspot for the Wi-Fi `LanIsDown`; the board now has that as a second saved network and is on it (10.42.0.28)**. Starts its services on boot (`nz_live.rc`). Clock set by NTP over the hotspot (it falls back to 2023 after a reboot until NTP gets through, so HTTPS waits for that) |
| Board → campus API | Three routes: Wi-Fi `QIDK_DevNet` (laptop hotspot; needs the laptop's `DOCKER-USER` iptables rules, which a reboot clears, because Docker's permanent fix is **not applied**), Wi-Fi `LanIsDown` (second saved network, 27 Nov; no laptop needed) and USB fallback (`adb reverse` + `nz-usb-uplink.service`). **27 Nov 22:11: direct over `LanIsDown`.** Earlier outages: 20 Nov 18:00 – 21 Nov 13:49 IST (adb permissions; 78 readings rechecked) and 21–27 Nov (board down, see above). Setup and fixes: [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) §9.2 |
| Board → internet | Over either Wi-Fi network, or over USB for Open-Meteo only (`usb_uplink.sh` relays board 127.0.0.1:19443/19444; TLS end to end). **Fixed 27 Nov:** the dashboard server (musl Bun, no `/etc/resolv.conf` on Android) could never resolve hostnames, so weather had never fetched directly; `weather.ts` now asks DNS servers itself (`weather.route: "direct (own DNS)"`). Both in the build deployed 27 Nov 22:11 |
| Live loop | Every 15 min: API → NPU forecast → anomaly flags. Grid: `all_sensors_1h` (AIMET W8A16 on the HTP, ~5 ms); PL00: `single_node`. Dashboard :5173, assistant :8090, NPU server :8080 |
| Anomaly limits | API-fitted limits **on the board since 21 Nov 16:30 IST** (all 6 registered models; 2025 limits kept in each `meta.json` as `anomaly_2025`; the board's previous files are backed up). Before the push the board flagged 6 normal grid readings in 24 h |

## Models

**Deployed / registered (old, 58 raw sensor inputs).** Scored on the 2025 test weeks for the first time on 20 Nov:
the live 1 h grid model is no better than persistence (R² 0.862 vs 0.866).

| Model | Where | Live? |
|---|---|---|
| `all_sensors_1h` (team LSTM, 1 h) | `model2/qidk_deployment/`; NPU build in `aimet_quantization/release/` | ✅ live grid model |
| `single_node` (PL00 only) | `model2/qidk_deployment/` (SL-PL00-00); NPU build in `aimet_quantization/` | ✅ live PL00 model |
| `baseline_h4`, `guided_h4`, `baseline_24h`, `guided_24h` | `common/` | registered, switchable |
| `cnn_lstm_24h` | `cnn_lstm_hybrid/` | registered, switchable |

**Candidates (20 Nov, real 2025 + weather + calendar, `forecast_2025/`).** R² at the horizon, identical rows,
blocked split / rolling-origin:

| Target | Best baseline | LightGBM | LSTM | Status |
|---|---|---|---|---|
| Solar 1 h | 0.772 / 0.744 | 0.846 / **0.802** | 0.841 / 0.783 | LSTM: fused solar graph **on the board 52.9 dB**, 4.9 ms per call for both horizons |
| Solar 24 h | 0.679 / 0.598 | 0.818 / 0.744 | 0.813 / 0.751 | same fused graph, **board 46.4 dB** |
| Grid 1 h | 0.866 / 0.845 | **0.931 / 0.888** | 0.914 / 0.784 | LightGBM: ONNX for the board CPU, **0.0035 ms** on the board. LSTM v2 **board 50.8 dB**, 4.0 ms |
| Grid 24 h | 0.654 / 0.626 | **0.873** / 0.713 | 0.774 / 0.705 | LightGBM: ONNX for the board CPU, **0.005 ms** on the board |

**Board check (21 Nov, [forecast_2025/README.md](forecast_2025/README.md) §B5/C2):** every NPU graph matches the
emulator on the board (69–73 dB board vs emulator), so emulator results carry over. Fusing solar 1 h + 24 h into one
call: 4.9 ms vs 7.8 ms for two calls. LightGBM trees also run on the NPU (FP16 matches LightGBM, R² 0.9302 vs
0.9303) but take 1.5 ms vs 0.0035 ms on the board CPU: **trees belong on the CPU**.

None can run live yet: they need weather, clear-sky and calendar inputs the live loop doesn't have
([forecast_2025/LIVE_INPUTS.md](forecast_2025/LIVE_INPUTS.md)). Model binaries are not in git; their checksums are in
[MODELS_SHA256.txt](MODELS_SHA256.txt) (`./make_model_manifest.sh` to refresh).

## Decided

* (27 Nov) **Deployment design (23):** grid = LightGBM on the board CPU (evaluated in TypeScript, `lgbm.ts`); the
  same trees on the NPU run alongside as an experiment (shadow only). Solar = the fused LSTM on the NPU.
* (27 Nov) **Solar plants (18): option A** — forecast and monitor only the 3 plants the API serves (PL00, NI01, VN95);
  the fused batch-6 graph's other 3 rows get filler and are dropped.
* (27 Nov) **Grid detector (31):** the 1 h LightGBM's forecast made 1 h earlier (`results/d1_detector_api.md`).

* Real 2025 data is the only training and test target. The mentors' API data (synthetic, 2026) only calibrates the
  live system. Private oneM2M material stays out of the project (kept in `../ONEM2M_PRIVATE.md`, outside this folder and git).
* Compare methods only on identical rows, with 95 % intervals; differences below ~0.02 R² are not findings.
* Fuse NPU models only within a family (solar 1 h + 24 h). Calibrate per family: solar 100 validation windows, grid
  500 train + validation windows.
* Pre-training on the simulated 2015–2024 plants: dropped (no gain).
* Git tracks code, docs and small results; data, builds, vendor runtimes and model binaries are ignored (checksums
  instead). No Git LFS until there is a remote.

## Waiting on a decision

| Item | Who |
|---|---|
| Report framing: LightGBM as the accuracy reference, the NPU model matched to it under a hardware constraint | user |
| `topic.png` (a screenshot of the proposal's "proposed contributions") and `latest.json` (campus network nodes with map coordinates and link stats) at the top level, from the team's problem-statement commit (20 Aug): list them in the README or move them (e.g. `reports/`); `extras/autoencoder/topic.png` is an identical copy | user |

## Open items

Numbers as used in the 20 Nov discussion. ★ = recommended next; ✅ = done (kept for the numbering).

| # | Item | Needs |
|---|---|---|
| **Board** | | |
| 1 ✅ | Board packages run and scored (21 Nov): solar fused 52.9 / 46.4 dB, grid 1 h 50.8 dB, all ≥ 44 dB; board vs emulator 69–73 dB | – |
| 2 ✅ | Refitted anomaly limits pushed (21 Nov 16:30 IST); live loop restarted cleanly on them | – |
| 3 ✅ | Per-row weights work on the device (the item 1 graphs are per-row builds) | – |
| 4a ✅ | Fused vs separate (21 Nov, `b7_board_latency.sh`): solar 1 h + 24 h in one call 4.9 ms vs 3.9 + 3.9 ms as two calls | – |
| 4b ✅ | Batching (21 Nov, `b8_batch_board.py`): all 6 plants in one fused solar call, 11.5 ms vs 29.5 ms as 6 calls, board 52.7 / 46.4 dB | – |
| 5 | Resident runner (C3) | 4a/4b |
| 6 | E3 live evaluation rerun | 2 (current models); 7 (new) |
| 7 | Shadow mode for the new models, then promote (B5). **Grid: running on the board since 27 Nov 22:11 IST** (`gridshadow.ts`): `grid_1h_lgbm` (detector, own limits), `grid_24h_lgbm`, `grid_1h_lgbm_npu` (NPU trees) as shadow points, with live weather. First cycle (22:15 bin): actual 488 kW, LightGBM 479.3 kW (limit 138 kW), NPU trees 479.2 kW in 2.7 ms. Replay over 16 API days (weather off): 1 h R² 0.713 vs 0.66 for the deployed LSTMs, 1.8 % flagged. **Reviewed early, 1 Dec** (4 days, 378 bins, synthetic feed, [scores](nz_live/runs/shadow_27nov_01dec/score.txt)): 1 h R² 0.681 made 1 h ahead vs 0.653 for the deployed LSTM 15 min ahead, 12 flags (9 likely meter dropouts, 3 echoes 1 h later); 24 h weak (0.255). **Not promoted.** Solar: item 38 | a week (grid), 38 (solar) |
| **Models** | | |
| 8 ✅ | LightGBM trees on the NPU (21 Nov, `c2_trees_npu.py`, `c2_trees_board.sh`): **works but no point.** All ops run on the HTP; FP16 matches LightGBM (grid 1 h R² 0.9302 vs 0.9303, RMSE 0.8 kW; board = emulator exactly), W8A16 loses 0.007 R² to 8-bit leaf values. But 1.5 ms on the NPU vs **0.0035 ms** for the same trees on the board CPU (ONNX Runtime). The "~2 ms on the CPU" here before was the team's 288-booster model, not ours. Details: [forecast_2025/README.md](forecast_2025/README.md) §C2 | – |
| 9 | Dense NPU network distilled from LightGBM. **Reopened 28 Nov as an experiment** (dropped 21 Nov on latency, which doesn't matter at one check per 15 min). NPU floor measured (`c4_npu_floor.sh`): ~0.7–0.8 ms per call (best 0.35–0.4 ms) whatever the size, 85–90 % RPC; HTP compute alone ≥ 9 µs, so no NPU network beats the CPU trees (3.5 µs) on speed. Accuracy (`f2_mlp_distill.py`, FP32, `results/f2_mlp_distill.md`): a **32×32 MLP (4.2k params) trained on LightGBM's outputs matches it on grid 1 h** (test R² 0.931 vs 0.930; API 0.750 vs 0.756); distilling beats training on the truth by ~0.01 at every size; grid 24 h trails (best 0.842 vs 0.870, level on the API). Next: NPU build (FP16 / W8A16) of the 32×32 1 h MLP and its accuracy on the board; candidate branch for item 35. Worklog: [WORKLOG_2026-11-28.md](archive/worklogs/WORKLOG_2026-11-28.md) | – |
| 10 | Small network correcting a cheap baseline | dropped with 9 |
| 11 ✅ | +15 min step scored for every model (21 Nov, `results/e1_first_step.md`): grid persistence R² 0.967 is beaten only by a +15 min LightGBM (0.972); the live grid model forecasts worse than persistence (0.910), every LSTM too. Solar: 1 h models +0.02 over clear-sky persistence | – |
| 31 ✅ | Detector choice (27 Nov, `d1_detector_api.py`, `results/d1_detector_api.md`): at an equal 2 % false-flag rate, the 1 h LightGBM's forecast **made 1 h earlier** catches 51 % of −40 % faults on every bin of a 1 h fault (64 % flagged at least once); the +15 min LightGBM and persistence catch the first bin (42 % / 18 %) then go blind (1 %). Combining adds nothing. Not yet compared in the same harness: `guided_h4` (M4 harness: 70 % single-bin at 2.2 %) | – |
| 12 | LightGBM over every step of the horizon | – |
| 13 | More seeds; 6 h LSTM; holiday / calendar-transition features | – |
| 39 | LSTM capacity sweep (28 Nov, `f1_lstm_capacity.py`, `results/f1_lstm_capacity.md`; B3 template, only the size changed, 4 seeds). **Grid: size doesn't help** — 1 h 0.908–0.918 from 14k to 887k params (LightGBM 0.931); 24 h no trend (0.749–0.788, seed SD 0.01–0.04). **Solar not run yet: only when the user says** (`--family solar --seeds 3`, several hours; kill it to stop, don't pause it) | user's go |
| **Live loop** | | |
| 14 ✅ | Weather fetch in the live loop (21 Nov, `weather.ts`): every 30 min, aligned as training (parity test 0 difference); feeds the grid shadow since 27 Nov. Routes: Wi-Fi (own DNS lookup, since 27 Nov: the server can't use Android's resolver) or the USB relays | – |
| 15 ✅ | 2026 clear-sky table and ERA5 day-of-year normals on the board (`/data/local/tmp/nz_live/data/`, 21 Nov) | – |
| 16 ✅ grid | Live inputs for the grid LightGBM (27 Nov, `gridfeat.ts`): training's bin convention (labelled by the end), 8 days of SB00 history, clock at the bin midpoint, 2026 calendar, clear-sky, weather. **Parity: identical predictions to the training pipeline on all 31k API origins, 1 h and 24 h** (`scripts/gridfeat_parity.ts`). Solar part: item 38 | – |
| 17 ✅ grid | Limits for the grid detector (27 Nov, `d3_grid_lgbm_package.py`): API residuals, K = 6.0 (2 % false flags cross-fitted), 78–421 kW by hour; on the board in `models/grid_lgbm/meta.json` | – |
| 18 ✅ | Solar plants: option A (27 Nov): the 3 API plants only | – |
| 29 | **Board server changes.** Grid: none needed — trees in TypeScript (`lgbm.ts`, float64, exact vs LightGBM). The NPU trees run through the **unchanged** `nz_dashboard` by packing both inputs into one 96-float input (`c3_trees_packed.py`, registry line `grid_1h_lgbm_npu 1 …`, on the board since 27 Nov: 2.5 ms on the HTP, 0.6 kW mean / 6 kW max from LightGBM). Solar: the same packing trick should avoid the multi-input C++ change (item 38) | 38 |
| **Assistant and board resources** ([plan_21112026.md](archive/plan_21112026.md)) | | |
| 32 ✅ | Phase 0 (21 Nov, deployed; previous build `build.bak-21nov-b`): static prompt prefix + page sentence before the question + cache warm-up. Cold start / page switch: first tool call 49–60 s → 6–12 s; prompt tokens read on the 12-question benchmark 17,117 → 8,274; total 816 → 655 s; tool choice unchanged 11/12 (`nz_live/runs/assistant_bench_p0_*.jsonl`). Remaining: tool results (up to 2,400 tokens) and writing at ~5 tokens/s | – |
| 33 | llama.cpp backends: CPU done (21 Nov); **GPU and NPU work** (27 Nov, small test: GPU 42 / 14 tok/s, NPU 138 / 19 tok/s prompt / generation). The 21 Nov "FAILED" was the board going down during the GPU run (see the board row above); rerun the full benchmark only attended, with temperatures watched | attended run |
| 34 | Phase 2: Genie check, limited to directly downloadable AI Hub bundles that support 8 Gen 3 (Qwen3-4B's need 8 Elite + QAIRT 2.51). No exports: there is no AI Hub account (decided 21 Nov) | – |
| 35 | Two resident NPU graphs (solar batch-6, grid) instead of 7 warm-and-exit runners. **Measured 27 Nov** ([nz_live/runs/cycle_profile_27nov/](nz_live/runs/cycle_profile_27nov/README.md)): the warm-up 20 s before each check is ~90 % of the loop's CPU (runners 9.7 CPU-s, board 14.6 CPU-s, 3.4 cores peak), ~1 GB of memory for ~1 min and a CPU hotspot of 87–89 °C for ~10 s, every 15 min; the check itself ~1.5 CPU-s. Re-measure after with `nz_live/scripts/cycle_profile.sh`. 28 Nov: the cost is the loading, so one resident process holding the graphs gets most of the saving; one graph for both families could use **separate branches** (own tensors and scales) instead of the block-diagonal merge that failed at 19–26 dB (untested) | 23, 29 |
| 36 | Explain flagged anomalies in the background when they're flagged | – |
| 37 ✅ | Dashboard build deployed (27 Nov 22:11 IST, Bun 1.4.4 now on the laptop in `~/.bun/bin`): grid shadow, USB weather relay, own-DNS weather fix, status types fixed (`svelte-check` 0 errors). Previous build kept as `dashboard/build.prev` | – |
| 38 | Solar on the NPU live (option A): pack `past` / `future` / `node` into one input and concatenate both horizons' outputs (as item 29's trees), rebuild the fused batch-6 graph, solar feature builder in TypeScript with a parity test, limits on API residuals | – |
| **NPU tooling** | | |
| 19 ✅ | Per-family calibration is the default in `c1_emulator.py` (solar 100 val, grid 500 train + val; mixed graphs must say), so also in `b5_board_package.sh`; model paths now resolve from any directory (21 Nov) | – |
| 20 ✅ | Simplifier: `--no_simplification` in every `forecast_2025` conversion (21 Nov). It never ran (the image's onnx-simplifier 0.4.36 is built for numpy 1, the image has numpy 2.2.6); with the flag the converted model is identical and the import errors are gone | – |
| 21 | AdaRound for margin on solar 24 h | optional: the board gives 46.4 dB, 2.4 dB over the gate |
| 25 ✅ | `14_dashboard_start.sh` (also used by `demo_setup.sh`) now leaves the live system's `nz_dashboard` alone when its supervisor runs: only forwards the port; `--stop` refuses (21 Nov, tested on the board) | – |
| **Laptop** | | |
| 26 | Apply Docker's permanent forwarding fix (`/etc/docker/daemon.json`, sudo; SYSTEM_DESIGN §9.2), so a reboot doesn't cut the hotspot route | user |
| 27 ✅ | adb permissions restored (by 21 Nov 13:49 IST) | – |
| 30 ✅ | Hotspot on again and the board back on it (27 Nov) | – |
| **Decisions** | | |
| 22 ✅ | 2026 academic calendar (27 Nov): transcribed from the Spring and Monsoon 2026 almanacs into `campus_calendar.py` with the 2025 rules (2025 output unchanged); `campus_calendar_2026.csv` on the board | – |
| 23 ✅ | Deployment design (27 Nov): see Decided | – |
| 41 | Model switcher (1 Dec): grid LightGBM 1 h, 24 h (limits fitted by `d4_grid_24h_limits.py`: 2 % false flags, 43 % of single −40 % readings) and the NPU trees selectable for Grid, `all_sensors_24h` added (2025 limits), fused solar listed only (no live inputs, item 38); Results and Live pages updated. Deployed LSTM stays the default. Tested on cached API days (`scripts/lgbm_switch_test.ts`); **On the board since 1 Dec 23:01 IST**: every selectable model switches and the NPU runs work, but no live cycle has been seen on this build yet: the board had just rebooted without Wi-Fi and the campus API was unreachable from the laptop too. Previous build: `dashboard/build.bak-01dec` | a live cycle once the API is back |
| 40 ✅ | Battery peak-shaving study (1 Dec, `g1_peak_shaving.py`, [results](forecast_2025/results/g1_peak_shaving.md)): hypothetical, offline | – |
| 24 | Report framing | 23, 13 |

**Critical path (27 Nov):** grid: 37 ✅ (deployed 22:11) → 7 (a week of shadow, to ~4 Dec) → promote. Solar: 38 → 7. Done since 21 Nov: 16, 17 (grid), 18, 22, 23, 31.
(1, 3, 4a, 8 done 21 Nov). Short track: 2 is done; 6 measures the effect of the new limits after a day of data.

**Main track: effort (estimated 20 Nov).** About 5–7 working days of hands-on work plus a week of shadow mode, so
2½–3 weeks of calendar time, mostly set by how fast the user-side items (adb, calendar PDFs, the design decision)
arrive:

| Step | Items | Effort |
|---|---|---|
| Board check | 1, 3 | ✅ 21 Nov (the device matched the emulator) |
| What runs where | 8 ✅ (9 dropped 21 Nov, reopened as an experiment 28 Nov), 11 (1–2 h), 12 optional (~2 h), then 23 | ~½ day |
| Live inputs | 14 ✅, 15 ✅ (21 Nov), 22 (2–3 h once the PDFs exist), 18 (~½ h) | ~½ day |
| Feature builder | 16, with a parity test against Python | 1–1½ days |
| Board server | 29 | 1–2 days for the LSTMs' multi-input runs: **the biggest uncertainty**; grid trees in TypeScript ~½ day |
| Limits, registration | 17 (2–3 h), registry / meta (~2 h) | ~½ day |
| Shadow mode | 7 | 7 days elapsed, then promote |

**Faster option: solar first.** Shadow-deploy only the fused solar LSTM (board 52.9 / 46.4 dB) first: no calendar
(22), half the feature builder, saving about 1–1½ days on the way to the first new model live. Grid follows as
LightGBM evaluated in TypeScript once 23 and 22 are settled.

**Alternative: grid first.** Grid LightGBM needs no NPU server change at all (trees in TypeScript, single feature
row), only weather (14), clear-sky (15) and the 2026 calendar (22). If the calendar arrives first, this is the
quicker first new model; it also replaces the live grid model, which is no better than persistence.

## Where things are

| What | Where |
|---|---|
| Overview of the folders | [README.md](README.md) |
| How the live system works | [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) |
| History of the project | [PROJECT_HISTORY.md](PROJECT_HISTORY.md) |
| 20 Nov results, written up | [WRITEUP_2026-11-20.md](reports/WRITEUP_2026-11-20.md); detail in [forecast_2025/README.md](forecast_2025/README.md) |
| 21 Nov work (board checks, trees on the NPU, +15 min scoring, weather recorder) | [WORKLOG_2026-11-21.md](archive/worklogs/WORKLOG_2026-11-21.md) |
| **The whole project in one document** (1 Dec) | [PROJECT_OVERVIEW.md](reports/PROJECT_OVERVIEW.md) |
| 1 Dec work (submission) | [WORKLOG_2026-12-01.md](archive/worklogs/WORKLOG_2026-12-01.md) |
| 28 Nov work (NPU per-call floor, MLPs distilled from LightGBM, LSTM capacity sweep) | [WORKLOG_2026-11-28.md](archive/worklogs/WORKLOG_2026-11-28.md) |
| Day-by-day logs | `archive/worklogs/` |
| Plans (finished; for the reasoning) | [plan_integrated.md](archive/plan_integrated.md), `archive/plan_19112026.md`, `archive/plan_20112026.md` |
| Emulator / board build intermediates | `archive/forecast_2025_emulator_work/` (not in git) |
| Private oneM2M notes | `../ONEM2M_PRIVATE.md` (outside this folder; never in git) |
