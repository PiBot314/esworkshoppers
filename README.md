# Edge AI for Net-Zero

Forecasting IIIT-H campus energy (solar plants, grid draw) from the campus meters and running the forecasters on the
Qualcomm QIDK's NPU. The board runs on its own: every 15 minutes it fetches the campus API, forecasts on the NPU,
flags readings far from the forecast, and explains them through an on-board assistant. It measures and recommends; it
doesn't control anything.

## Results at a glance

| | |
|---|---|
| Forecast accuracy (R², real 2025 test weeks) | Grid 1 h **0.931** (best simple baseline 0.866), grid 24 h **0.873** (0.654), solar 1 h 0.846 (0.772), solar 24 h 0.818 (0.679): LightGBM |
| NPU fidelity on the board (W8A16, target 44 dB) | Solar fused 1 h / 24 h 52.9 / 46.4 dB; grid LSTM 50.8 dB |
| Speed on the board | 6 solar plants in one batched NPU call 11.5 ms (29.5 ms as 6 calls); grid trees 0.0035 ms on the CPU |
| Battery peak cut (hypothetical, offline) | 28 kW [17, 40] with our 24 h forecast, 7 kW with last week's profile |
| Net zero 2025 | About 2,337 t CO₂ net: not net zero ([ledger and caveats](reports/FINAL_REPORT.md)) |

Live today: the team's LSTMs on the NPU. The new grid LightGBM runs beside them in shadow; the new solar model is
board-tested, not live. The live API is synthetic 2026 data, so accuracy claims use the real 2025 meters only.

## Submission

| Item | Where |
|---|---|
| Final report | [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) |
| **Whole project, in full** | [reports/PROJECT_OVERVIEW.md](reports/PROJECT_OVERVIEW.md) |
| Presentation guide (slides, video, Q&A) | [reports/PRESENTATION_GUIDE.md](reports/PRESENTATION_GUIDE.md) |
| Final slides | [PPTX](reports/Final_Presentation.pptx), [PDF](reports/Final_Presentation.pdf) |
| Figures and dashboard screenshots | [reports/figures/](reports/figures/) |
| Demo video (94 s, recorded on the board) | [assets/demo.mp4](assets/demo.mp4) |

## Reproduce

Python packages are pinned in `env/`. Raw data and model binaries aren't in git (see *What git tracks*).

```bash
python3 forecast_2025/g1_peak_shaving.py          # battery study, from the saved test forecasts
python3 reports/make_figures.py                   # report and slide figures
(cd nz_live/runs/shadow_27nov_01dec && python3 score.py)   # score the live shadow run
sha256sum -c MODELS_SHA256.txt                    # check local model binaries
```

Training, evaluation, NPU conversion and board packages: [forecast_2025/README.md](forecast_2025/README.md). Board and
dashboard setup: [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) §9. The first command reads `e1_rows_grid_24h.parquet` (in git, 0.5 MB); see the
forecast README to rebuild the forecasts behind it.

## Start here

| Read | For |
|---|---|
| [STATUS.md](STATUS.md) | **What is true now**: what runs, deployed vs candidate models and their scores, decisions, open items |
| [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) | How the live system works, and how to set it up and operate it (§9) |
| [PROJECT_HISTORY.md](PROJECT_HISTORY.md) | How we got here, which slide comes from which work, which numbers belong together |
| [reports/WRITEUP_2026-11-20.md](reports/WRITEUP_2026-11-20.md) | The 20 Nov results: weather, calendar, LightGBM vs LSTM, NPU fusion, live anomaly limits |

**Live dashboard:** from the board's network, `http://<board-ip>:5173` (10.42.0.237 on the hotspot `QIDK_DevNet`, 10.42.0.28 on 27 Nov–1 Dec), or over USB: `adb forward tcp:5173 tcp:5173`, then http://localhost:5173. Its Results tab compares
every model with the persistence and same-time-yesterday baselines: check it before quoting an accuracy number.

## Folders

| Folder | What |
|---|---|
| `forecast_2025/` | The current forecasters (20 Nov): LightGBM and guided LSTM on real 2025 data with weather and calendar, NPU fusion and emulator checks, board packages. Results in its README |
| `datasets/` | `esw/` original 2025 meter dump (+ `nodes/` per-node parquet), `raw_data/` KH95 export, `Water/` water meters, `weather/` weather and clear-sky, `training_2025/` the training dataset, `api_2026/` mentors' API history (synthetic), `esw-netzero/` the synthetic 2026 generator |
| `nz_live/` | The live board setup: boot service and supervisor (`board/`), switchable models and their limits (`models/`), laptop USB relay (`laptop/`), scripts and test runs |
| `qidk_export/` | The dashboard (SvelteKit on Bun, served from the board) with the live loop (`dashboard/src/lib/server/live/`), and the Qwen3-4B assistant |
| `aimet_quantization/` | The October AIMET W8A16 quantization and QIDK deployment, the :8080 C++ dashboard and the Android app; final NPU builds in `release/` |
| `model2/` | The team's deployed LSTMs (training scripts, ONNX exports, reports) |
| `common/`, `cnn_lstm_hybrid/` | The baseline / guided LSTMs, LightGBM and CNN-LSTM used by the benchmark and the switcher |
| `benchmark_qidk/` | Board benchmark: NPU vs CPU speed, accuracy and power; the 19 Nov live check (`live_eval_2026-11-19/`) |
| `benchmark/` | Data cleaning and the per-node benchmark write-up (6 methods, WAPE) |
| `verify_api_lstm/` | Live-loop verification scripts and `replay_server.py`, a fake API for replaying cached days |
| `mideval_md/` | `explanation.md` (the quantization and deployment work in full) and viva prep on the slides |
| `extras/autoencoder/` | Earlier autoencoder anomaly detector (out of scope) |
| `reports/` | Final report, final slides, figures, write-ups |
| `archive/` | Finished plans, day-by-day worklogs (`worklogs/`), the October quantization logs and mid-eval prep. Not current: for the reasoning behind decisions. Code comments that cite a plan by name (e.g. `plan_19112026.md` §3) mean the copy here |
| `env/` | Pinned Python packages and the QAIRT Docker image fix |
| `qidk/` | Qualcomm's QIDK repository (builds the QAIRT Docker image); not in git |

Top-level files: the mid-evaluation presentation (`Edge AI for Net-Zero (revised).pptx`, 27 slides), `anomaly_test_window_294.csv`
(the sample window for the fault-injection demo), `MODELS_SHA256.txt` with `make_model_manifest.sh`, and `LICENSE.txt`
(MIT, from the team's first commit).

## What git tracks

Code, docs, configs and small results. **Not** data, builds, vendor SDKs and runtimes, or model binaries (see
`.gitignore`). Model binaries are fingerprinted in `MODELS_SHA256.txt`: rerun `./make_model_manifest.sh` after
training or building, and `sha256sum -c MODELS_SHA256.txt` checks the files on disk. The emulator and board-build
intermediates are in `archive/forecast_2025_emulator_work/` (regenerable). Python environments aren't in the folder:
recreate them from `env/` (SYSTEM_DESIGN.md §9.1).
