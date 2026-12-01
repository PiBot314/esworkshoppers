# Forecasters on real 2025 data

LightGBM and a guided LSTM forecasting solar (6 plants, per kWp) and grid draw (substation SB00) 1 h and 24 h ahead,
from real 2025 meters with weather forecasts, clear-sky irradiance and the academic calendar; plus fusing the models
for the NPU and checking them in the x86 emulator. Run on 20 Nov; board checks and LightGBM trees on the NPU on 21 Nov.

Data: [datasets/training_2025/](../datasets/training_2025/). Plans: [plan_19112026.md](../archive/plan_19112026.md)
§3–4, [plan_20112026.md](../archive/plan_20112026.md). Step by step:
[WORKLOG_2026-11-20.md](../archive/worklogs/WORKLOG_2026-11-20.md). Write-up:
[WRITEUP_2026-11-20.md](../reports/WRITEUP_2026-11-20.md).

| File | What |
|---|---|
| [b2_lgbm_feature_test.py](b2_lgbm_feature_test.py) | B2: LightGBM, feature groups added one at a time, 1 h / 6 h / 24 h, blocked + rolling-origin → `results/b2_results.{md,json}`, `results/b2_importance_*.json` (the guided gates' prior) |
| [b3_guided_lstm.py](b3_guided_lstm.py) | B3/B4: shared guided LSTM with future covariates in the head; variants no-weather / forecast / pre-trained / unguided → `results/b3_*.json`, `results/b3_results.md`, `models/<family>_<h>_<variant>.onnx` + `.json`. Grid v2: day/week-ago covariates; `--skip --tag _skip` adds a learnable day/week-ago skip connection |
| [b3_rescore_baselines.py](b3_rescore_baselines.py) | Recomputes B3's baselines on the identical test windows (after a fix, see below) |
| [b3_pretrain_check.py](b3_pretrain_check.py) | Lighter pre-training recipe for solar 24 h, chosen on validation → `results/b3_pretrain_check.json` |
| [c1_fuse.py](c1_fuse.py) | C1: K models → one ONNX graph (block-diagonal LSTM), FP32-identical |
| [c1_emulator.py](c1_emulator.py) | C1: graph → QNN W8A16 per-tensor vs per-row → x86 HTP emulator → SQNR vs FP32 (overall and per-window median) → `fused/*.emu.json`. Arguments `[N_TEST] [N_CAL] [CAL_SPLIT]`: use 100 `val` for solar, 500 `train+val` for grid |
| [e1_compare.py](e1_compare.py) | **E1**: all methods (baselines, LSTM variants, LightGBM, the 6 deployed models) on identical test rows; day-block bootstrap 95 % CIs and paired differences; by season / sky / load regime → `results/e1_compare.{md,json}`, `results/e1_rows_*.parquet` |
| [e2_rolling.py](e2_rolling.py) | **E2**: rolling-origin (test month Mar–Dec) LSTM vs LightGBM on identical rows → `results/e2_rolling.{md,json}` |
| [b5_board_package.sh](b5_board_package.sh), [b5_score_board.py](b5_score_board.py) | B5 prep: a graph that passed in the emulator → aarch64-android HTP library + test windows + `run_on_board.sh` in `fused/<stem>_board/`; then board SQNR vs FP32 and vs the emulator |
| [b6_grid_lgbm_export.py](b6_grid_lgbm_export.py) | Grid LightGBM (E1 config) → `models/grid_<h>_lgbm.txt` + `.json` (features with their live source, test R², single-row timing) |
| [b6_grid_lgbm_onnx.py](b6_grid_lgbm_onnx.py) | Grid LightGBM → ONNX tree ensemble `models/grid_<h>_lgbm.onnx` for ONNX Runtime on the board CPU, parity vs LightGBM on every test row (needs `onnxmltools`: a venv with `--system-site-packages`) |
| [b7_board_latency.sh](b7_board_latency.sh) | On-device latency of a pushed package: 300 inferences, burst, `qnn-profile-viewer` → `board_latency/<stem>.txt` |
| [b8_batch_board.py](b8_batch_board.py) | Batch-B build of a fused graph (emulator windows grouped B at a time, same per-row W8A16) → board run, SQNR vs FP32 → `fused/<stem>_b<B>_board/board.json` |
| [c2_trees_npu.py](c2_trees_npu.py) | **C2**: grid LightGBM trees as a tensor graph (feature-select Gemm with thresholds in the bias, `<=`, NaN mask, path-count MatMul, leaf sum) → exactness checks → x86 HTP emulator W8A16 / FP16 → leaf flips, error vs LightGBM, R² → `trees_npu/grid_<h>_<mode>.npu.json`. `--board H MODE V` scores a board run |
| [c2_trees_board.sh](c2_trees_board.sh) | C2 on the board: same conversion for aarch64-android, all test rows, run on the HTP, scored into the same json |
| [c3_trees_packed.py](c3_trees_packed.py) | **C3** (27 Nov): the C2 graph with one packed input `p[96]` (features, NaN mask, padding) and one output, so the unchanged `nz_dashboard` runs it (registry line `grid_1h_lgbm_npu 1 …`) → `trees_npu/grid_<h>_packed/` |
| [api_frame.py](api_frame.py) | The API history (2026) rebuilt exactly like the training table (bins, fill rule, weather, calendar, clear-sky) → cached `datasets/api_2026/api_train_format.parquet` |
| [d1_detector_api.py](d1_detector_api.py) | **D1** (item 31): which +15 min forecast the grid anomaly check should use, on API data, at equal false-flag rate, with sustained injected faults → `results/d1_detector_api.{md,json}`; trains `models/grid_15min_lgbm.txt` |
| [d2_gridfeat_export.py](d2_gridfeat_export.py) | Reference rows + predictions for the live grid feature builder's parity test (`qidk_export/dashboard/scripts/gridfeat_parity.ts`) → `datasets/api_2026/parity/` |
| [d3_grid_lgbm_package.py](d3_grid_lgbm_package.py) | Board package for the grid shadow: both LightGBM files + detector limits fitted on API residuals → `nz_live/models/grid_lgbm/` |
| [c4_npu_floor.sh](c4_npu_floor.sh) | **C4** (28 Nov): the HTP's per-call floor — dummy networks (96→1, 64×64, 256×256; FP16 / W8A16) built, pushed and timed with `b7_board_latency.sh` → `npu_floor/`, `board_latency/floor_*.txt` |
| [f1_lstm_capacity.py](f1_lstm_capacity.py) | **F1** (28 Nov): LSTM capacity sweep of the B3 template (hidden 16–256, 3 layers), only the size changed, identical blocked windows → `results/f1_lstm_capacity.{md,json}`. `--family grid\|solar\|all`; merges per task |
| [f2_mlp_distill.py](f2_mlp_distill.py) | **F2** (28 Nov, STATUS item 9): MLPs (16×16 – 256×256×256) on the live trees' packed `p[96]` input, trained on the truth / LightGBM's outputs / LightGBM on jittered inputs; 2025 test + API replay → `results/f2_mlp_distill.{md,json}` |
| [LIVE_INPUTS.md](LIVE_INPUTS.md) | What the new models need live vs what the live loop has (weather, calendar, clear-sky; Open-Meteo endpoints tested 20 Nov) |
| `models/v1_grid_noweek/`, `results/v1_grid_noweek/` | The first grid models and results (before the day/week-ago inputs), kept for comparison |
| `fused/` | Fused / single-model graphs (`.onnx`, `.json`), emulator results (`.emu.json`, `*_emu/out_*`) and board packages (`*_board/`). Build intermediates: `archive/forecast_2025_emulator_work/` |
| `trees_npu/`, `board_latency/` | C2 graphs, emulator and board runs (`*.npu.json` in git; the rest not); board latency outputs |
| `results_*.log` | Console logs of each run (not in git) |

## Model template (LSTM)

* Past window 96 × F per node. Solar (F = 8): output per kWp, missing flag, clear-sky, recent irradiance (15-min
  forecast as the board sees it), hour/day-of-year sin/cos. Grid (F = 15): adds temperature, day of week and the four
  calendar flags.
* 2-layer LSTM, hidden 64 (the NPU body). Head: [last hidden state | future covariates for the H target steps | node
  one-hot] → 128 → H. Future covariates: clear-sky, forecast GHI, cloud, temperature (grid: + humidity, time, calendar,
  and since v2 the load one day and one week before each target step); 1 h uses the 15-min historical forecast, 24 h
  the forecast issued a day before.
* Guided gate: one multiplier per input, initialised from B2's LightGBM gain shares (damped as in
  `common/train_fair_lstm.py`), L2-anchored, folded into `weight_ih_l0` / `fc1` at export.
* Solar: one model for all 6 plants (plants as the batch), trained on ok days; output × (clear-sky > 0).
* ONNX inputs `past [B,96,F]`, `future [B,H,C]`, `node [B,n]` (C = 4 solar, 14 grid); batch dimension dynamic.
  Params: solar 1 h 64k, 24 h 123k; grid 1 h 70k, 24 h 247k (v1 grid without the day/week-ago inputs: 222k).

## Results

**How everything is scored.** Every method on identical rows: the value at the horizon (+1 h or +24 h); solar per
kWp on daytime targets of ok days, grid in MW. Two test designs: **blocked** (8 test weeks spread over 2025, so the
model has seen every season) and **rolling-origin** (each month Mar–Dec predicted by a model trained only on data up
to 16 days before it). Brackets are 95 % intervals from resampling test days. With 44–55 test days per comparison,
differences below ~0.02 R² are not findings. Scripts: [e1_compare.py](e1_compare.py) (blocked, plus the deployed
models) → [results/e1_compare.md](results/e1_compare.md); [e2_rolling.py](e2_rolling.py) →
[results/e2_rolling.md](results/e2_rolling.md).

### Accuracy (R², blocked / rolling-origin)

| | Best baseline | LightGBM | LSTM | LSTM without weather |
|---|---|---|---|---|
| Solar 1 h | 0.772 / 0.744 (clear-sky-index persistence) | 0.846 [0.81, 0.88] / **0.802** [0.78, 0.82] | 0.841 [0.80, 0.88] / 0.783 [0.76, 0.80] | 0.847 / 0.770 |
| Solar 24 h | 0.679 / 0.598 | 0.818 [0.77, 0.86] / 0.744 [0.72, 0.77] | 0.813 [0.76, 0.86] / 0.751 [0.73, 0.77] | 0.804 / 0.702 |
| Grid 1 h | 0.866 / 0.845 (persistence) | **0.931** [0.91, 0.94] / **0.888** [0.88, 0.90] | 0.914 [0.89, 0.93] / 0.784 [0.75, 0.81] | 0.903 / 0.788 |
| Grid 24 h | 0.654 / 0.626 (same time last week) | **0.873** [0.83, 0.90] / 0.713 [0.67, 0.75] | 0.774 [0.68, 0.84] / 0.705 [0.68, 0.73] | 0.713 / 0.701 |

### Against the deployed models (blocked)

The six registered models, run on the same weeks from the dataset they were trained on. Solar is compared on the
campus total (what they forecast). *Clean* = only the 3 test weeks their weights never saw (8–15 Oct, 29 Oct–5 Nov,
24–31 Dec).

| | Best baseline | Best deployed | Best new | New − deployed |
|---|---|---|---|---|
| Grid 1 h | 0.866 | 0.862 (`all_sensors_1h`, live) | 0.931 (LightGBM) | +0.069 [+0.050, +0.098]; clean +0.071 |
| Grid 24 h | 0.654 | 0.660 (`guided_24h`) | 0.873 (LightGBM) | +0.213 [+0.140, +0.313]; clean +0.141 [+0.063, +0.273] |
| Campus solar 1 h (kW) | 0.722 | 0.748 (`all_sensors_1h`) | 0.786 (LSTM) | +0.038 [+0.007, +0.065] |
| Campus solar 24 h (kW) | 0.432 | 0.677 (`guided_24h`) | 0.724 (LSTM) | +0.047 [−0.003, +0.094] |

The live 1 h grid model is no better than persistence (−0.004 [−0.040, +0.024]). The deployed solar models lose to
clear-sky-index persistence in winter.

### At the first step, +15 min (21 Nov, STATUS item 11)

The live anomaly rule checks the **+15 min** forecast, so every model was also scored at its first output step
(`e1_compare.py --first-step` → [results/e1_first_step.md](results/e1_first_step.md); same origins as E1, LightGBM
trained for +15 min). R², all test weeks [95 % CI]:

| +15 min | Best baseline | LightGBM (+15 min) | LSTM 1 h forecast | LSTM 24 h forecast | Live / best deployed |
|---|---|---|---|---|---|
| Grid SB00 | persistence 0.967 | **0.972** [0.963, 0.977] | 0.949 | 0.818 | `all_sensors_1h` **0.910** |
| Solar per kWp | csi persistence 0.877 | **0.902** | 0.899 | 0.838 | – |
| Campus solar total | csi persistence 0.865 | – | **0.878** | 0.771 | `guided_h4` 0.858 |

* **Grid at +15 min is persistence.** Only the dedicated +15 min LightGBM beats it (+0.005 [+0.003, +0.007]); every
  LSTM is below it, and the live detector's forecast (`all_sensors_1h`, 0.910) is 0.057 below "next reading = this
  one". Models trained for 24 h are worse still at their first step.
* **Solar:** both 1 h models beat clear-sky-index persistence by ~0.02.
* **For the detector (item 17), R² is not the whole story:** a forecast that takes the latest reading as input
  (persistence, LightGBM's lags) follows a sustained fault after its first bin, so it flags a step fault once and
  then absorbs it. The fault-catch rate (M4's −40 % injections) has to be measured alongside the false-flag rate.

### What the comparisons answer (A − B in R², blocked unless marked)

| Question | Solar 1 h | Solar 24 h | Grid 1 h | Grid 24 h |
|---|---|---|---|---|
| Weather: LightGBM with − without | +0.004 [−0.007, +0.015] | **+0.055 [+0.016, +0.107]** | +0.003 [+0.001, +0.006] | **+0.029 [+0.012, +0.052]** |
| Weather: LSTM with − without | −0.006 [−0.017, +0.004] | +0.009 [−0.007, +0.024] | +0.011 [+0.004, +0.021] | +0.062 [+0.019, +0.119] |
| Weather, rolling-origin: LightGBM / LSTM | +0.009 / +0.013 | **+0.062 / +0.048** | +0.001 / −0.004 | +0.017 / +0.004 |
| LSTM − LightGBM | −0.005 [−0.012, +0.003] | −0.006 [−0.028, +0.013] | **−0.017 [−0.025, −0.011]** | **−0.099 [−0.183, −0.040]** |
| LSTM − LightGBM, rolling-origin | **−0.019 [−0.030, −0.009]** | +0.007 [−0.007, +0.020] | **−0.104 [−0.135, −0.077]** | −0.008 [−0.041, +0.027] |
| Guided − unguided gate | +0.010 [−0.002, +0.022] (pre-trained pair) | +0.001 [−0.015, +0.022] | **+0.019 [+0.007, +0.034]** | +0.005 [−0.029, +0.048] |
| Without − with pre-training on simulated years | +0.005 [−0.003, +0.013] | +0.015 [−0.005, +0.036] | – | – |

* **Weather helps a day ahead, not an hour ahead.** At 1 h there was no room: in B2, perfect (observed) weather
  improves solar 1 h by only 0.006 over no weather. At 24 h the solar gain is on clear days (LightGBM skill over the
  baseline on clear target days +0.52 with forecasts vs +0.22 without; cloudy +0.41 vs +0.22). It matters more on
  unseen months.
* **LightGBM is the most accurate:** significantly better than the LSTM in 4 of the 8 comparisons, tied in 4, never
  worse. The LSTM needs data: on grid 1 h with 1–3 months of history it scores 0.45–0.54 (LightGBM 0.75–0.83) and
  catches up only from July.
* **Unseen seasons cost 0.04–0.16 R²**, most at 24 h.
* **Guided gate:** helps grid 1 h only. **Pre-training** on the simulated 2015–2024 plants: no gain (dropped).

### Grid LSTM v2: day- and week-ago inputs (hypothesis rejected)

The grid LSTM's 96-step window can't see the same time last week, LightGBM's top grid feature (37 % of gain at
24 h). v2 feeds the load one day and one week before each target step to the head. Grid 1 h +0.006 [−0.000, +0.013]
(kept); **grid 24 h −0.024 [−0.094, +0.030]** (validation loss better, test not); a skip connection
(a·day-ago + b·week-ago + LSTM correction) didn't help either (−0.009). So the missing weekly lag is not why the LSTM
trails LightGBM; data size is (rolling-origin above). The v1 grid models are kept in `models/v1_grid_noweek/`.

### Blending LightGBM and LSTM

Averaging the two helps only where they are about equally good and their errors differ: grid 24 h rolling-origin
+0.034 [+0.017, +0.052] (50/50), solar 1 h rolling-origin +0.006 [+0.003, +0.008] (70 % LightGBM). Elsewhere it is
within noise or worse (grid 1 h rolling-origin 50/50 −0.022). Solar errors correlate 0.87–0.96 between the two models,
grid 0.67–0.82.

## NPU: fusion and quantization (x86 HTP emulator, W8A16, SQNR vs FP32)

Target: ≥ 44 dB per model. Numbers below are from the emulator; the graphs that were run on the board on 21 Nov match
it (next section). Results: `fused/<graph>.emu.json`.

| Graph | Calibration | Per-tensor | **Per-row** | Per-row, median window |
|---|---|---|---|---|
| Solar 1 h + 24 h fused | 100 val windows | 43.5 / 42.0 | **52.9 / 46.5** | – |
| Solar 1 h / 24 h alone | 100 val windows | 43.4 / 42.0 | 49.4 / 46.4 | – |
| Solar 1 h + 24 h fused | 500 train + val | 37.5 / 43.0 | 40.8 / 49.5 | – |
| Grid 1 h alone | 100 val windows | 33.8 | 34.7 | 52.8 |
| Grid 1 h alone | 500 train + val | 46.6 | **51.3** | 54.8 |
| Grid 24 h alone | 100 val windows | 37.1 | 37.6 | 48.5 |
| Grid 24 h alone | 500 train + val | 43.8 | **48.6** | 48.4 |
| All 4 fused (solar 1 h / 24 h / grid 1 h / 24 h) | 500 train + val | 36.9 / 42.7 / 19.3 / 26.1 | 40.7 / 49.3 / 19.0 / 26.0 | – |

(Solar's per-window median isn't meaningful: night windows are all 0.)

* **Per-row weight quantization is what passes** (`--use_per_row_quantization --enable_per_row_quantized_bias`);
  per-tensor fails solar 24 h.
* **Fuse within a family.** Solar 1 h + 24 h in one graph (one LSTM with block-diagonal weights, [c1_fuse.py](c1_fuse.py))
  costs nothing. Grid with solar fails (19–26 dB, error in every window): per-row scales cover the weights, but the
  shared activation tensors keep one scale each, and the families' activation ranges differ.
* **Calibrate per family.** Grid's low first scores came from 5 of 50 test windows (98 % of the error), holding a
  holiday or a long data gap; none of the 100 val calibration windows held a holiday, so those activations were
  clipped. 500 train + val windows fix grid without AdaRound, but make solar worse. Use 100 val for solar, 500
  train + val for grid.
* **Board packages** ([b5_board_package.sh](b5_board_package.sh); score with [b5_score_board.py](b5_score_board.py)):
  `fused/solar_1h24h_board/` (52.9 / 46.5 dB) and `fused/grid_1h_v2_cal500_board/` (51.3 dB): an aarch64-android HTP
  library, 50 test windows and `run_on_board.sh` each. `fused/solar_1h24h_cal500_board/` was built with the wrong
  calibration and is marked NOT_FOR_DEPLOYMENT.
* **QNN's ONNX simplifier fails on every graph** (`onnxsim` can't import with the container's numpy, `_ARRAY_API not
  found`); conversion continues unsimplified. It isn't related to the grid results.
### On the board (21 Nov)

Per-row W8A16, 50 test windows, `run_on_board.sh` + [b5_score_board.py](b5_score_board.py) → `fused/<stem>_board/board.json`;
latency: [b7_board_latency.sh](b7_board_latency.sh), 300 calls of one window, burst, while the live loop also uses the HTP.

| Graph | Board SQNR vs FP32 | Board vs emulator | Per call (NetRun) | NPU accelerator |
|---|---|---|---|---|
| Solar 1 h + 24 h fused | **52.9 / 46.4 dB** | 72.5 / 72.3 dB | **4.91 ms** | 3.49 ms |
| Solar 1 h alone | 49.3 dB | 69.5 dB | 3.94 ms | 2.68 ms |
| Solar 24 h alone | 46.5 dB | 73.4 dB | 3.88 ms | 2.64 ms |
| Grid 1 h v2 (500 train + val) | **50.8 dB** | 68.7 dB | 4.01 ms | 2.73 ms |
| **Solar 1 h + 24 h fused, batch 6** (all plants in one call; [b8_batch_board.py](b8_batch_board.py)) | **52.7 / 46.4 dB** | – | **11.46 ms** (1.9 ms per plant) | 9.95 ms |

* **The emulator is the board**, to 69–73 dB on every graph: emulator results can stand in for the device.
* **Fusing pays:** one fused solar call takes 4.9 ms against 7.8 ms for the two models called separately (−37 %).
* **Batching pays too:** the fused graph takes a dynamic batch (ONNX Runtime: batch 6 = six single calls exactly), and
  one batch-6 call for all six plants takes 11.5 ms against 6 × 4.9 = 29.5 ms (−61 %), same accuracy. All 12 solar
  forecasts (6 plants × 1 h, 24 h) in 11.5 ms vs ~47 ms as 12 separate calls: this is the NPU's case here.

## C2: LightGBM trees on the NPU (21 Nov)

**Question:** can the grid LightGBM (the most accurate grid model) run on the HTP itself? [c2_trees_npu.py](c2_trees_npu.py)
writes the trees as dense tensor ops (the "GEMM" strategy from Hummingbird, written out so the graph suits the QNN
quantizer): pick each node's feature with a one-hot Gemm whose bias holds the thresholds (32-bit bias, so thresholds
are not squeezed into 8-bit weights); `<= 0` per node; a NaN mask input sends missing values to each node's default
side; one batched MatMul against ±1 path matrices finds each tree's leaf; a block-diagonal Gemm and a sum give the
forecast. The host scales each feature to [0, 1] (train range), since one 16-bit input scale can't cover MW lags and
W/m² irradiance together.

**Exactness.** LightGBM marks "exactly 0 vs not" with ±1e-35 thresholds (256 / 620 splits in the 1 h / 24 h model),
which vanish under any scaling; they're moved to halfway between 0 and the nearest training value. After that the
graph equals LightGBM in float64 on every train and test row (max 1e-15 MW). In float32 (ONNX Runtime, either this
graph or LightGBM's own ONNX export) 7 % of rows change a leaf somewhere, max 6 kW, R² unchanged: some readings differ
only by float rounding and LightGBM put thresholds between them. Moving every threshold to the midpoint between
neighbouring training values ("mid") doesn't help: identical on 1 h, slightly worse on 24 h (FP16 RMSE 1.04 vs
0.85 kW, since "mid" already differs from LightGBM on 7 % of 24 h test rows in float64). So the flips are those
near-duplicates, not margin; keep LightGBM's own thresholds.

**Grid 1 h, all 3,747 test rows** (LightGBM R² 0.9303):

| Run on | Rows with a leaf changed | Error vs LightGBM, RMSE / max | R², NPU sum | R², NPU leaves summed on the host | Per call |
|---|---|---|---|---|---|
| Emulator, FP16 | 14 % (0.25 trees / row) | 0.8 / 17.6 kW | **0.9302** | 0.9302 | – |
| **Board, FP16** | identical to the emulator | 0.8 / 17.6 kW | **0.9302** | 0.9302 | **1.49 ms** (accel. 0.69) |
| Emulator, W8A16 per-tensor | 20 % | 9.7 / 29.7 kW | 0.9239 | 0.9303 | – |
| Board, W8A16 per-tensor | 9 % | 9.9 / 29.0 kW | 0.9236 | 0.9303 | 1.39 ms (accel. 0.58) |
| W8A16 per-row | fails to build: the batched path MatMul can't take per-row weights ("could not create op") | | | | |
| **Board CPU, ONNX Runtime 1 thread** (`b6_grid_lgbm_onnx.py`, `ort_bench`) | float32 ties only | max 5.8 kW | 0.9303 | – | **0.0035 ms** |

* **Feasible:** every op runs on the HTP (FullyConnected, ElementWiseBinary compare/add/mul, MatMul, ReduceSum,
  casts, reshapes), no CPU fallback; FP16 is as accurate as LightGBM. W8A16's loss is the 8-bit leaf values, not
  wrong leaves.
* **Pointless for speed:** the CPU runs the same trees in 3.5 µs (24 h: 5 µs), ~400× faster than any NPU call. A
  tree walks one path of ≤ 16 comparisons; the graph evaluates all 5,580 nodes and pays the NPU call overhead.
  (The "~2 ms for LightGBM on the board CPU" quoted before was the team's 288-booster model.)
* **Consequence:** grid LightGBM belongs on the CPU (STATUS item 23); distilling it into an NPU network (item 9) was
  dropped on speed, then reopened on 28 Nov as an accuracy experiment (see C4 / F1–F2 below). The NPU's case in this
  project is the fused solar LSTM.
* **Grid 24 h** (253 trees, depth ≤ 23, 3,775 test rows, emulator; LightGBM R² 0.8700): FP16 R² **0.8699**, RMSE
  0.85 kW, 32 % of rows with a leaf changed (0.6 trees / row); W8A16 per-tensor 0.8631 (0.8698 summed on the host);
  per-row fails the same way. Bigger trees, more flips, still harmless. CPU: 0.005 ms on the board.

## C3 and D1–D3: the grid LightGBM goes live (27 Nov)

Decided 27 Nov (STATUS item 23): grid = LightGBM on the board CPU, with the NPU trees alongside as an experiment.

**D1, which forecast should the anomaly check use?** ([results/d1_detector_api.md](results/d1_detector_api.md)) On the
API history (31k bins), each candidate's limits fitted with the anomaly.py rule (2-fold cross-fit by alternate weeks),
compared at the K that gives 2 % false flags. Faults: −40 % / +20 % on one bin, and for 1 h with the faulty readings
fed back into later inputs, as live.

| Candidate | R² (API) | K at 2 % | −40 %, 1st bin | −40 %, later bins of a 1 h fault | fault flagged at all |
|---|---|---|---|---|---|
| persistence | 0.688 | 15.1 | 18 % | 1 % | 19 % |
| +15 min LightGBM (2025 test R² 0.972) | 0.783 | 11.9 | 42 % | 1 % | 44 % |
| **1 h LightGBM, made 1 h earlier** | 0.756 | 6.0 | **51 %** | **50–52 %** | **64 %** |
| either of the last two | – | 13.6 / 7.2 | 43 % | ~40 % | 53 % |

Forecasts that read the latest value absorb a sustained fault after one bin; the lagged 1 h forecast doesn't. API
residuals are heavy-tailed (K = 6–15 MADs for 2 %), so catch rates are lower than on 2025 data. Not yet compared in
this harness: the registered `guided_h4` (70 % single-bin at 2.2 % in the M4 harness).

**D2, live inputs.** `gridfeat.ts` + `lgbm.ts` (TypeScript, float64) give **identical** predictions to this folder's
pipeline on all 31k API origins, 1 h and 24 h. One bug caught on the way: training's hour of day is `hour + minute/60`
of the bin midpoint, i.e. without its 30 s.

**D3, limits.** K = 6.0 on all API residuals: 78–421 kW by IST hour, 1.98 % flagged in-sample. In the live loop
(`gridshadow.ts`) as shadow models `grid_1h_lgbm`, `grid_24h_lgbm`, `grid_1h_lgbm_npu`; replay over 16 API days
(weather off): 1 h R² 0.713 vs 0.55–0.69 for the registered LSTMs, 1.8 % flagged.

**C3, the trees on the NPU live.** The C2 graph needs two inputs and returns two outputs; `nz_dashboard` takes one
window of 96 × n floats and returns the first output. Packing features and NaN mask into one `[1, 96]` input (sliced
inside the graph) and keeping only `pred` makes it run with no server change. FP16 on the board via `/api/run`: 2.5 ms
HTP execute, 0.6 kW mean / 6.1 kW max from LightGBM over 200 test rows (FP16 threshold ties, as C2). It stays an
experiment: the CPU runs the same trees ~700× faster.

## C4 and F1–F2: NPU floor, distilled MLPs, LSTM size (28 Nov)

Step by step: [WORKLOG_2026-11-28.md](../archive/worklogs/WORKLOG_2026-11-28.md).

**C4, the HTP's per-call floor** ([c4_npu_floor.sh](c4_npu_floor.sh); 1000 calls, burst, `qnn-net-run`):

| Network | Per call, average | Best call | HTP compute only |
|---|---|---|---|
| 96→1 (one matmul), FP16 / W8A16 | 722 / 803 µs | 394 / 355 µs | 9 µs |
| 96→64→64→1, FP16 / W8A16 | 812 / 743 µs | 368 / 407 µs | 11–16 µs |
| 96→256→256→1, FP16 / W8A16 | 828 / 812 µs | 352 / 378 µs | 18–33 µs |

~0.7–0.8 ms per call whatever the size, 85–90 % of it RPC. Even the compute alone (≥ 9 µs) is slower than the trees
on the board CPU (3.5 µs), so no NPU network wins on speed; at one check per 15 min, speed is not the question.

**F2, MLPs in place of the grid LightGBM** ([f2_mlp_distill.py](f2_mlp_distill.py), FP32, 3 seeds; full tables in
[results/f2_mlp_distill.md](results/f2_mlp_distill.md)). Grid 1 h, LightGBM test R² 0.930 / API 0.756:

| MLP | Params | Trained on truth | Distil | Distil+jit | API R² (distil) |
|---|---|---|---|---|---|
| 16×16 | 1.8k | 0.918 | 0.928 | 0.926 | 0.748 |
| **32×32** | **4.2k** | 0.919 | **0.931** | 0.930 | 0.750 |
| 64×64 | 10k | 0.921 | 0.930 | 0.930 | 0.752 |
| 256×256 | 91k | 0.922 | 0.931 | 0.934 | 0.752 |

* A 4k-parameter MLP matches LightGBM; distilling adds ~+0.01 over training on the truth at every size, and size
  barely matters. Grid 24 h (LightGBM 0.870 / 0.624): MLPs trail on the test weeks (best 0.842), level on the API.
* The API replay here (all 30.7k origins, with weather) gives LightGBM 0.756; STATUS item 7's 0.713 is 16 days with
  weather off.
* Not done: the 32×32 MLP on the NPU (FP16 / W8A16) and its accuracy on the board.

**F1, LSTM capacity** ([f1_lstm_capacity.py](f1_lstm_capacity.py), 4 seeds, [results/f1_lstm_capacity.md](results/f1_lstm_capacity.md)):
grid 1 h 0.908 (h16, 14k params) → 0.918 (h256, 887k), under the noise floor and still below LightGBM (0.931); grid
24 h no trend (0.749–0.788, seed SD 0.01–0.04). Size isn't what holds the LSTM back. Solar: not run yet.

## Fixed during the run (20 Nov)

* Solar output ReLU during training killed whole output units (step 1 predicted 0) → linear while training, ReLU in use.
* B2 and B3 scored baselines on a filled 0 where the origin or day-ago value was missing (grid 24 h same time yesterday
  came out −0.40 instead of +0.49). B2: every method now scored on rows where both exist; B3: missing day-ago value
  falls back to persistence; re-scored without retraining.
* B3 "skill, all steps" first used the baseline that was best at the last step; now the best per column.
* B3 had no same-time-last-week baseline for grid (it is the best grid 24 h baseline, 0.654); added.
* B2 and B3 on different rows, no intervals, deployed models never scored on the 2025 test weeks, no LSTM
  rolling-origin → E1 / E2 (the Results above).
* Emulator calibration set too narrow for grid → `c1_emulator.py` takes the calibration size and split.


## Appendix: the first pass (20 Nov morning)

B2 ([b2_lgbm_feature_test.py](b2_lgbm_feature_test.py), [results/b2_results.md](results/b2_results.md)) and B3
([b3_guided_lstm.py](b3_guided_lstm.py), [results/b3_results.md](results/b3_results.md)) were each scored on their
own test rows, without intervals, and without the deployed models. B2 is still the source for the feature-group
results (calendar +0.03–0.04 for grid at 6–24 h; forecast inputs within 0.01–0.02 of perfect weather; the 6 h horizon)
and for the gate priors. Where its numbers differ from the Results above, quote the Results. The older gates in
[plan_19112026.md](../archive/plan_19112026.md) (e.g. 24 h solar "above 0.915") were on the campus total including
nights and a chronological split: not comparable with either.
