# Edge AI for Net-Zero: final report

*1 Dec 2026, team esworkingshoppers. Slides: [Final_Presentation.pptx](Final_Presentation.pptx).
Code layout and setup: [README](../README.md). Detailed current state: [STATUS](../STATUS.md).*

## 1. Problem and objectives

Net-zero platforms mostly collect and display; analytics and decisions happen in the cloud, if at all. The brief asks
for prediction and resource optimization **on the edge device** (Qualcomm QIDK): low latency, usable with unreliable
connectivity, private.

| Brief | What we built | Level |
|---|---|---|
| Continuous on-site analytics | A 15-min loop on the board: fetch → forecast → check → explain. All 383 grid readings from 27 Nov to 1 Dec were checked (bins missed while the API was unreachable were caught up) | done |
| Predictive modelling on the edge | LSTMs on the NPU (live); LightGBM on the board CPU and NPU (shadow) | done |
| Low latency | 3–12 ms per NPU call; 0.0035 ms for trees on the CPU | done |
| Unreliable connectivity | Two Wi-Fi networks, USB fallback, automatic catch-up; dashboard and assistant are local | done; new forecasts need the API |
| Privacy | Inference and the assistant run on the board; it fetches meter and weather data over the network | done |
| Resource optimization, localized decisions | On-board flags and explanations; solar what-if; offline battery-schedule study | partial: advisory, no control |
| Multimodal | Meters, weather and calendar in the models; water, air-quality and room sensors in the map and assistant | partial: no camera or audio |
| Energy efficiency | NPU runs left the chip 4–10 °C cooler than CPU runs | partial: no power meter, so no energy-per-inference claim |
| Distributed intelligence | One edge node | partial |

## 2. Data

* **Real 2025 campus meters** (15 min; six solar plants, grid substation): the only training and test target.
* **Online:** Open-Meteo forecasts and ERA5 weather; computed clear-sky irradiance; the institute's academic calendars.
* **Recorded on the board:** the live feed and every forecast since 27 Nov. The campus API serves *synthetic* 2026
  data, so it tests the system; it isn't evidence of accuracy.

## 3. Method

* **LightGBM** (grid 1 h / 24 h): lags, calendar, weather, clear-sky; evaluated on the board CPU.
* **Guided LSTM** (solar 1 h + 24 h): one 2 × 64 model for all plants, weather in a dense head; W8A16 on the NPU.
* **Detector:** flag a reading far from its forecast, with hourly limits fitted to 2 % false flags.
* **Optimizations:** 8-bit weights with 16-bit activations (W8A8 looked fine in simulation, failed on the board);
  per-row weights; per-family calibration; 1 h + 24 h fused in one graph; six plants in one batch; a static assistant
  prompt that can be cached.

## 4. Results

**Accuracy** (R², identical 2025 test rows, blocked weeks):

| | Best baseline | New LSTM | LightGBM |
|---|---|---|---|
| Grid 1 h | 0.866 | 0.914 | **0.931** |
| Grid 24 h | 0.654 | 0.774 | **0.873** |
| Solar 1 h | 0.772 | 0.841 | 0.846 |
| Solar 24 h | 0.679 | 0.813 | 0.818 |

The deployed 1 h grid LSTM scores 0.862: no better than persistence. Differences under about 0.02 are noise. On unseen
months (rolling-origin) LightGBM gets 0.888 / 0.713 on grid 1 h / 24 h.

![accuracy](figures/accuracy.png)

**On the board.** Fused solar graph 52.9 dB (1 h) and 46.4 dB (24 h) against FP32, grid LSTM 50.8 dB (target 44 dB).

![mapping](figures/mapping.png)

Small trees belong on the CPU; the NPU pays off when many networks go into one call. An NPU call costs about 0.7–0.8 ms
whatever its size. A 32 × 32 MLP distilled from LightGBM matches it on grid 1 h (0.931 vs 0.930, FP32 on the laptop,
not yet on the board). Larger LSTMs don't help grid.

**Live shadow run** (synthetic feed, 378 common bins, [scores](../nz_live/runs/shadow_27nov_01dec/score.txt)):
LightGBM made **1 h ahead** gets R² 0.681; made 15 min ahead, the deployed LSTM gets 0.653, `guided_h4` 0.700 and
persistence 0.551. NPU and CPU trees differ by 0.2 kW on average. The 24 h LightGBM is **weak live (0.255)**. Of the
1 h model's 12 flags, 9 look like meter dropouts; the other 3 come exactly 1 h after one, probably because the bad
reading fed the next forecast.

**From forecast to decision** ([G1](../forecast_2025/results/g1_peak_shaving.md)): a hypothetical 500 kWh / 125 kW
battery, scheduled at midnight from 24-h-ahead forecasts and replayed on 23 complete test days (mean daily peak
638 kW). LightGBM cuts the peak by 28 kW [17, 40], last week's profile by 7 [−10, 23], the deployed model by 3
[−15, 21]. That is 26 % of a perfect forecast's 107 kW. It shaves peaks; it doesn't save energy or carbon.

![battery](figures/peak_shaving.png)

**Net-zero ledger** (2025, 323 days with data): 3,393 MWh from the grid, 2,375 t CO₂; 273 MWh from 3 clean solar
meters, 191 t avoided; trees absorb about 38 t (estimate): **net about 2,337 t, not net zero.** Doubling that solar
removes 191 t. Zero by solar alone needs about 13 × today's measured solar *and* storage or export; without either,
night load leaves at least 1,118 t. The grid factor (0.7 kg/kWh) is from the project document; the diesel factor and
tree growth are assumed; the tree figure is a full year against 323 days; only 3 solar meters count.

## 5. Limits

* No control, so no measured savings. One year of real data. The live feed is synthetic.
* The new models are in shadow (grid) or board-tested only (solar); the deployed LSTMs still flag live readings. One
  window at a time, the deployed LSTMs run faster on the CPU.
* Not done from the proposal: MPC control, field trials, energy per inference (no current sensor).
