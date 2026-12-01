# Edge AI for Net Zero: the whole project

The complete account, from the problem to the final state (1 Dec 2026): what we did, why, what we found, and what is
unfinished. Short version: [FINAL_REPORT.md](FINAL_REPORT.md). Presenting: [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md).

**Contents:** [1 In brief](#1-in-brief) · [2 Problem](#2-the-problem) · [3 Timeline](#3-timeline) · [4 Data](#4-data) ·
[5 Mid-evaluation work](#5-mid-evaluation-work-to-october) · [6 Live system](#6-the-live-system-november) ·
[7 New forecasters](#7-new-forecasters-20-nov) · [8 NPU work](#8-on-the-npu) · [9 Detection](#9-anomaly-detection) ·
[10 Assistant](#10-the-assistant) · [11 Net zero and decisions](#11-net-zero-and-decisions) ·
[12 Live shadow run](#12-live-shadow-run-27-nov1-dec) · [13 What didn't work](#13-what-didnt-work) ·
[14 Limits](#14-limits) · [15 Not done](#15-not-done) · [16 Glossary](#16-glossary) · [17 Where things are](#17-where-things-are)

## 1. In brief

One Qualcomm QIDK board (Snapdragon 8 Gen 3) runs by itself. Every 15 minutes it fetches campus readings, forecasts
grid draw and a solar plant on its NPU, flags readings far from the forecast, and explains them through an on-board
language model. It starts on boot and catches up after outages. It measures and advises; it controls nothing.

Around it we built better forecasters on real 2025 data, measured which processor suits each, and tested what a
forecast is worth for a decision.

| Finding | Evidence |
|---|---|
| Our deployed 1 h grid model is no better than persistence | R² 0.862 vs 0.866, same test rows |
| LightGBM with weather and calendar is clearly better | Grid 1 h 0.931, 24 h 0.873 |
| Small trees belong on the CPU | 0.0035 ms vs 1.5 ms on the NPU, same accuracy |
| The NPU pays off when networks share a call | Six solar plants 29.5 → 11.5 ms |
| Simulation isn't proof | 8-bit: 41 dB simulated, 15 dB on the NPU |
| A better forecast makes a better decision | Battery peak cut 28 kW vs 7 kW (hypothetical, offline) |
| The campus isn't net zero | About 2,337 t CO₂ net in 323 days of 2025 |

## 2. The problem

The brief: net-zero platforms are mostly centralized dashboards, with little on-site analysis, optimization or local
decision-making, and they depend on the cloud. Build an edge platform on the QIDK that does multimodal processing,
prediction and optimization on the device: low latency, energy-efficient, private. How far we got on each point is in
the [report's table](FINAL_REPORT.md#1-problem-and-objectives). The partial ones are optimization (advisory only),
multimodality (no camera or audio), energy efficiency (no power meter) and distribution (one node).

## 3. Timeline

| When | What |
|---|---|
| Aug–Sep | Team: data cleaning, exploration, per-node benchmark of 6 methods, three LSTMs |
| 4–6 Oct | LSTMs quantized with AIMET and run on the NPU; board-served dashboard (mid-evaluation) |
| 11 Nov | Board benchmark: the CPU is 5–12 × faster than the NPU for one window |
| 16–19 Nov | Live system: API loop, boot start, assistant, interface, model switcher, shadow mode, resident NPU runner, USB fallback |
| 20 Nov | New forecasters on real 2025 data; deployed models rescored on the same rows |
| 21 Nov | Board checks, fusing, batching, trees on the NPU, weather recorder, assistant speed-up. The board then went down until 27 Nov (cause open) |
| 27 Nov | Grid LightGBM in shadow on the board; 2026 calendar; detector chosen |
| 28 Nov | NPU per-call floor; distilled networks; LSTM size sweep |
| 1 Dec | Shadow run reviewed, battery study, net-zero ledger written up, report, slides, video |

Details: [PROJECT_HISTORY.md](../PROJECT_HISTORY.md) and the [worklogs](../archive/worklogs/).

## 4. Data

| Source | Kind | Use |
|---|---|---|
| Campus meters 2025 | Real, 15 min: six solar plants, grid substation SB00 | Only training and accuracy target |
| Open-Meteo forecasts | Online | Inputs: 15-min forecast for 1 h models, issued a day before for 24 h |
| ERA5 | Online, observed | Upper bound and climate normals only |
| Clear-sky irradiance | Computed | What the sun would give with no clouds |
| Academic calendar | 2025 and 2026 almanacs | Term, exams, holidays, events |
| Campus API (mentors) | **Synthetic** 2026 data replayed in real time | Running, calibrating and testing the live system |

Cleaning: firmware versions with different column meanings were split, frozen meters dropped, one plant's inverted sign
corrected, units unified, sentinel values removed. Solar models use fault-free days only.

**Scoring rules.** Every method is compared on identical rows with 95 % intervals from resampling days. **Blocked** =
8 test weeks spread over the year. **Rolling-origin** = each month predicted from earlier months only. With 44–55 test
days, differences under about 0.02 R² are noise.

## 5. Mid-evaluation work (to October)

* **Benchmark (team):** six methods per meter, scored with WAPE. LightGBM best on average by small margins.
* **Three LSTMs (team):** campus 1 h, campus 24 h, and the Palash plant. These are different models from the
  benchmark's LSTM, and their numbers can't be compared with it.
* **Quantization:** AIMET, 8-bit weights and 16-bit activations (W8A16), without retraining. Setting the LSTM state
  range from theory ([−1, 1]) instead of sample data raised activation fidelity from 44 to 78 dB.

| Model | NPU time | vs FP32 | R² before → after | Same fault verdicts |
|---|---|---|---|---|
| Campus 1 h | 3.4 ms | 48 dB | 0.852 → 0.853 | 99.7 % |
| Campus 24 h | 3.4 ms | 46 dB | 0.339 → 0.335 | 99.8 % |
| One plant | 3.9 ms | 52 dB | 0.950 → 0.950 | 99.9 % |

W8A8 looked fine in simulation (41 dB) and failed on the NPU (15 dB for the 24 h model). Full account:
[explanation.md](../mideval_md/explanation.md).

## 6. The live system (November)

Three processes on the board, started by Android's init and restarted if they stop:

| Process | Job |
|---|---|
| `nz_dashboard` (C++, :8080) | Runs models on the NPU; NPU lab page |
| Bun + SvelteKit (:5173) | Live loop, dashboard, assistant tools |
| `llama-server` (:8090, local only) | Qwen3-4B on the CPU |

**One cycle,** 2 minutes after each 15-min bin closes: fetch and clean → build features → warm the NPU → forecast →
compare with the hourly limit → save, show, and score the shadow models. After an outage, up to 24 h of missed bins
are checked and marked late.

**Shadow mode:** other models forecast the same readings and are scored, but never raise a flag. This is how the new
models are tested without risk.

**Network:** two Wi-Fi networks and a USB relay through the laptop; the loop switches by itself. Android lacks the DNS
file our server's runtime expects, so weather lookups failed until we did DNS ourselves.

**Pages:** Live, Map (365 nodes), Net zero, Results, NPU lab. **Tests:** the live features match Python's; a replay of
16 API days; a power cycle recovers in about 5.5 min; the assistant chose the right tool 10 of 10 times (later 11 of
12 on a longer set). Details: [SYSTEM_DESIGN.md](../SYSTEM_DESIGN.md).

## 7. New forecasters (20 Nov)

* **LightGBM** on engineered inputs: recent, day-ago and week-ago values, calendar, weather, clear-sky.
* **Guided LSTM:** 2 layers of 64 units over 24 h of history; weather and calendar for the target hours go into a
  dense head; input weights start from LightGBM's importances. One solar model covers all six plants.

| R², blocked / rolling-origin | Best baseline | LightGBM | LSTM |
|---|---|---|---|
| Solar 1 h | 0.772 / 0.744 | 0.846 / 0.802 | 0.841 / 0.783 |
| Solar 24 h | 0.679 / 0.598 | 0.818 / 0.744 | 0.813 / 0.751 |
| Grid 1 h | 0.866 / 0.845 | **0.931 / 0.888** | 0.914 / 0.784 |
| Grid 24 h | 0.654 / 0.626 | **0.873** / 0.713 | 0.774 / 0.705 |

* **Against the deployed models:** grid 1 h +0.069, grid 24 h +0.213, campus solar 1 h +0.038; campus solar 24 h +0.047
  is not significant. On the three weeks the deployed models never saw, the grid gaps hold (+0.071, +0.141).
* **Weather helps a day ahead, not an hour ahead:** LightGBM solar 24 h +0.055, grid 24 h +0.029; about +0.004 at 1 h.
* **At +15 min persistence is nearly unbeatable on grid** (0.967); only a dedicated LightGBM beats it (0.972).
* **Size isn't the limit:** LSTMs from 14k to 887k parameters score 0.908–0.918 on grid 1 h.
* **Distillation:** a 4,200-parameter network trained on LightGBM's outputs matches it on grid 1 h (0.931 vs 0.930),
  but trails at 24 h (best 0.842 vs 0.870).

Details: [forecast_2025/README.md](../forecast_2025/README.md).

## 8. On the NPU

| Question | Answer |
|---|---|
| Can the new LSTMs keep their accuracy in W8A16? | Yes: solar fused 52.9 / 46.4 dB, grid 1 h 50.8 dB on the board (gate 44) |
| What made them pass? | Per-row weight scales, and calibration chosen per family (solar 100 windows; grid 500, including holidays) |
| Does fusing help? | Solar 1 h + 24 h: one 4.9 ms call vs 7.8 ms for two |
| Can everything be fused? | No: solar with grid drops to 19–26 dB, because they share activation scales |
| Does batching help? | Six plants in one call: 11.5 vs 29.5 ms |
| Does the emulator match the board? | Yes, 69–73 dB for these graphs |
| Can trees run on the NPU? | Yes, FP16 R² 0.9302 vs 0.9303, but 1.5 ms vs 0.0035 ms on the CPU |
| What's the fastest possible NPU call? | About 0.7–0.8 ms on average at any size; 85–90 % is the hand-over |

**Decision:** grid = LightGBM on the CPU, with the same trees on the NPU as an experiment; solar = fused LSTM on the NPU.

**Energy:** rail-voltage readings could not separate NPU runs from idle, and NPU runs left the chip 4–10 °C cooler. Per
forecast the CPU may still use less energy. We make no energy claim.

## 9. Anomaly detection

Flag a reading if |actual − forecast − usual error for that hour| exceeds that hour's limit.

* With limits fitted on 2025 data, every registered model flagged 3.4–13.7 % of normal API readings; refitted limits
  give 0.8–2.2 % on held-out data. They are on the board.
* Which forecast should the check use? At 2 % false flags on the synthetic API history, for −40 % faults lasting 1 h:

| Forecast | First faulty reading | Later ones | Flagged at all |
|---|---|---|---|
| Persistence | 18 % | 1 % | 19 % |
| LightGBM, 15 min ahead | 42 % | 1 % | 44 % |
| **LightGBM, made 1 h earlier** | **51 %** | **50–52 %** | **64 %** |

A forecast that reads the latest value follows the fault and goes blind; one made earlier doesn't.

## 10. The assistant

Qwen3-4B (4-bit) on the board's CPU. It answers by calling 12 tools (database, net-zero, live system); it can't switch
models or inject faults. Most of the delay was re-reading the prompt, so we made its start identical for every question
and cached it: first tool call after a cold start 49–60 s → 6–12 s. Small tests ran it on the GPU and NPU; no full
benchmark exists.

## 11. Net zero and decisions

**Ledger,** 2025, 323 days with data:

| | |
|---|---|
| Grid | 3,393 MWh, 2,375 t CO₂ |
| Solar (3 clean meters) | 273 MWh, 191 t avoided |
| Trees (estimate) | 38 t absorbed |
| **Net** | **2,337 t** |
| Doubling that solar | −191 t |
| Zero by solar alone | About 13 × today's measured solar, with storage or export |
| Without storage or export | At least 1,118 t stays (night load) |

Assumptions: 0.7 kg/kWh from the project document; diesel factor and tree growth assumed; a full year of trees against
323 days; only 3 solar meters counted, so the real multiple is lower.

**Battery study,** a hypothetical 500 kWh / 125 kW battery planned at midnight and replayed on 23 real test days:

| Plan from | Peak cut, kW [95 %] | Days made worse |
|---|---|---|
| Same time yesterday | −13.1 [−31.1, 5.1] | 15 / 23 |
| Same time last week | 6.9 [−9.9, 23.3] | 10 / 23 |
| Deployed 24 h LSTM | 2.6 [−14.5, 20.5] | 12 / 23 |
| New LSTM | 14.3 [−1.8, 30.4] | 8 / 23 |
| **LightGBM** | **28.2 [16.8, 39.9]** | 4 / 23 |
| Perfect forecast | 106.8 [97.3, 115.1] | 0 / 23 |

Open loop, 90 % round trip. It lowers peaks, not energy or carbon. Full results, including 1000 kWh:
[g1_peak_shaving.md](../forecast_2025/results/g1_peak_shaving.md).

## 12. Live shadow run (27 Nov–1 Dec)

383 of 383 grid readings checked, including bins caught up after API outages on 1 Dec. The LightGBM shadow has 378.

| Model | Made | R² | MAE (kW) | Flags |
|---|---|---|---|---|
| LightGBM 1 h (CPU, same on NPU) | 1 h ahead | 0.681 | 39.6 | 12 |
| Deployed LSTM | 15 min ahead | 0.653 | 48.5 | 10 |
| `guided_h4` | 15 min ahead | 0.700 | 39.2 | 10 |
| Persistence | 15 min ahead | 0.551 | 34.4 | – |
| LightGBM 24 h | 24 h ahead | 0.255 | 79.1 | – |

Synthetic data and different lead times: a system test, not a ranking. Of the 12 flags, 9 look like meter dropouts (5
read 0 kW) and 3 come exactly one hour after one. **Not promoted.**

## 13. What didn't work

| Tried | Result |
|---|---|
| 8-bit everywhere | Failed on the NPU |
| One graph for solar and grid | 19–26 dB |
| Pre-training on 10 simulated years | No gain |
| Giving the grid LSTM last week's load | 1 h +0.006, 24 h −0.024, neither significant |
| Bigger LSTMs | No gain on grid |
| Trees on the NPU | Work, but about 400 × slower than the CPU |
| 24 h LightGBM on the live feed | R² 0.255 |

## 14. Limits

One year of real data. The live feed is synthetic. Read-only access, so no measured savings. No power meter. One board.
The new models are in shadow (grid) or board-tested only (solar); the deployed LSTMs raise the live flags. Four days of
shadow is short. The board's 21–27 Nov outage is unexplained. In the phone layout the assistant panel runs off-screen.

## 15. Not done

From the proposal: MPC control, field trials, energy per inference. From our own list: a full shadow week and promotion;
solar live on the NPU; one resident process for the NPU graphs; the distilled network on the NPU; a fix for dropout
echoes; a full assistant benchmark on GPU and NPU; the solar LSTM size sweep. All in [STATUS.md](../STATUS.md).

## 16. Glossary

| Term | Meaning |
|---|---|
| QIDK | Qualcomm's development kit, our board |
| NPU / HTP / Hexagon | The chip's neural processor |
| FP32, FP16, W8A16 | 32-bit and 16-bit floats; 8-bit weights with 16-bit activations |
| SQNR (dB) | Closeness of the quantized output to FP32; higher is better, +20 dB = 10 × smaller error |
| R² | 1 = perfect, 0 = no better than the mean |
| MAE / WAPE | Average absolute error / the same as a share of the total |
| Persistence | "The next value equals the last one" |
| LightGBM | Gradient-boosted decision trees |
| LSTM | A recurrent neural network for sequences |
| AIMET / QAIRT | Qualcomm's quantization toolkit / its conversion and runtime SDK |
| Fused, batched | Several networks, or several inputs, in one call |
| Shadow mode | A model runs and is scored but takes no action |
| Distillation | Training a small network on another model's outputs |
| SB00, PL00 | Campus substation meter; Palash solar plant |

## 17. Where things are

| What | Where |
|---|---|
| Folder map and setup | [README.md](../README.md) |
| Current state, decisions, open items | [STATUS.md](../STATUS.md) |
| System design and operations | [SYSTEM_DESIGN.md](../SYSTEM_DESIGN.md) |
| Forecasting, NPU and battery code and results | [forecast_2025/](../forecast_2025/) |
| Dashboard and live loop | [qidk_export/dashboard/](../qidk_export/dashboard/) |
| Board services and shadow data | [nz_live/](../nz_live/) |
| Quantization and deployment | [aimet_quantization/](../aimet_quantization/) |
| Board benchmark | [benchmark_qidk/RESULTS.md](../benchmark_qidk/RESULTS.md) |
| Slides, figures, video | [reports/](.), [assets/demo.mp4](../assets/demo.mp4) |
