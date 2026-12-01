# Presentation guide

For every team member: what each slide says, where its numbers come from, what happens in the video, and what you may be
asked. Background and concepts: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md). Deck: [PPTX](Final_Presentation.pptx),
[PDF](Final_Presentation.pdf).

## 1. Say this if you only remember one thing

> We built a self-running system on the Qualcomm QIDK. Every 15 minutes it fetches campus energy readings, forecasts
> them on the board, flags unusual ones and explains them with an on-board assistant. We chose the model and the
> processor for each job by measuring, and we say what we could not show.

Three results to know by heart:

1. **Accuracy (real 2025 test weeks):** grid 1 h R² 0.931 against 0.866 for persistence; grid 24 h 0.873 against 0.654.
2. **NPU:** six solar plants in one batched call 11.5 ms instead of 29.5 ms; 46–53 dB against FP32 on the board.
3. **Placement:** the grid trees take 0.0035 ms on the CPU and 1.5 ms on the NPU with the same accuracy, so they run on
   the CPU.

## 2. Timing (10 minutes including the demo; buzzers at 5 and 10)

| Block | Slides | Ends at |
|---|---|---|
| A. Problem | Title, Problem Statement, Motivation | 1:00 |
| B. Method | Algorithm Description, Implementation Pipeline | 2:35 |
| C. Mapping and data | CPU / NPU Mapping, Dataset | 4:25 |
| D. Results | Performance Evaluation, Optimizations, Challenges | 6:50 |
| E. Demo | Working Demo | 8:50 |
| F. Close | Results on Collected Data, Project Outcomes | 10:00 |

Share the six blocks so that everyone speaks. There is no slack: if the first buzzer goes before Performance
Evaluation, shorten Challenges to one sentence. Pausing the video counts towards the 10 minutes.

## 3. Slide by slide

### Title
Give the one-line pitch. Fill in team number, members and professor first.

### 1. Problem Statement
**Say:** today's platforms collect and show data; the brief asks for prediction and advice on the device. The table
shows each objective at mid-evaluation and now.

### 2. Motivation
**Say:** the campus isn't net zero, and solar alone won't get it there.
**Numbers:** from the dashboard's Net zero page, on 2025 meter data (323 days). Net ≈ 2,337 t CO₂ = 2,375 t from 3,393
MWh of grid electricity (plus negligible diesel) − about 38 t absorbed by trees. "13 ×" means 13 times the output of
the 3 clean solar meters; the campus has more panels, so the true multiple is lower.
**Existing work:** the papers cited at mid-evaluation (LSTM and CNN-LSTM forecasting of sensor data).

### 3. Algorithm Description
**Say:** LightGBM is many small decision trees in sequence; the LSTM reads the last 24 hours step by step. LightGBM is
ahead or tied everywhere; the LSTM ties on solar, where one model covers all plants. The detector compares a reading
with its forecast.
**Numbers:** the detector catches 51 % of −40 % faults lasting one hour, at every faulty reading, and 64 % of them at
least once, at 2 % false flags. This was measured on the **synthetic** API history with injected faults.

### 4. Implementation Pipeline
**Say:** inputs → features → forecast → check → explain, all on the board after the fetch. Training and quantization
happen offline on the laptop. The live features give predictions identical to training's on 31,000 API origins.

### 5. CPU / NPU Mapping (the key slide)
**Say:** we measured rather than assumed. An NPU call costs about 0.7–0.8 ms whatever the network's size, mostly the
hand-over to the NPU. A tiny model is therefore better on the CPU. The NPU pays off when many networks share one call.
**Numbers:** trees 0.0035 ms CPU vs 1.5 ms NPU; solar 1 h + 24 h 4.9 ms fused vs 7.8 ms as two calls; six plants 11.5
ms batched vs 29.5 ms. **dB** is how close the quantized NPU output is to the full-precision model: 44 dB is our gate,
about 0.6 % error relative to the signal.
**Careful:** for one window at a time, the CPU is faster for our deployed LSTMs. Don't say the NPU is always faster.

### 6. Dataset
**Say:** training and accuracy use real 2025 campus meters only. The self-collected set is what our board recorded from
the live API, and that API serves synthetic 2026 data. We did not install sensors.

### 7. Performance Evaluation
**Say:** same test rows for every model, against simple baselines. Our own deployed model only equals persistence
(0.862 vs 0.866); finding that out is why we built new ones.
**Numbers:** R² 1 is perfect, 0 is no better than predicting the mean. Best baseline per target: grid 1 h persistence,
grid 24 h same time last week, solar clear-sky-index persistence. On months never seen in training LightGBM's grid
24 h drops from 0.873 to 0.713.

### 8. Optimizations
**Per-row weights:** one scale per row of a weight matrix instead of one for the whole matrix. **Calibration:** sample
inputs that set the ranges; 100 windows had no holiday, so holiday values were clipped. **Fusing:** two networks in one
graph. **Batching:** several plants in one call. **Prompt caching:** the assistant no longer re-reads a fixed ~2,000
token prefix. **Limits:** refitted on API data; 0.8–2.2 % false flags on held-out data.

### 9. Challenges
Best story: 8-bit looked fine in simulation (41 dB) and failed on the NPU (15 dB). Simulation wasn't enough, so every
new model is checked on the board.

### 10. Working Demo
Run it live if the board behaves; otherwise the video. Section 4.

### 11. Results on Collected Data
**Say:** 4 days, 378 bins common to all models. Ours forecasts 1 h ahead, the LSTMs and persistence 15 min ahead, so
this is not a like-for-like ranking. Persistence has the lowest mean error (34.4 kW) although its R² is lower: it is
hurt by a few large dropouts. The 24 h model is weak here (0.255). 9 of 12 flags look like meter dropouts; 3 come
exactly 1 h after one, because the bad reading was probably the forecast's input.

### 12. Project Outcomes
**Battery:** hypothetical 500 kWh / 125 kW, planned at midnight from 24 h forecasts, replayed on 23 real test days.
LightGBM cuts the average daily peak (638 kW) by 28 kW [17, 40]; last week's profile by 7 [−10, 23]; a perfect forecast
would cut 107. It cuts peaks, not energy or carbon. Close with the pitch.

### 13. Thank You / Q&A, then the Appendix
A brief coverage · B net-zero ledger · C accuracy · D distilled networks · E battery study · F mid-evaluation models.

## 4. The video ([assets/demo.mp4](../assets/demo.mp4), 94 s, silent)

Recorded with the board's own screen recorder, so it shows the QIDK's display.

| Time | On screen | Say |
|---|---|---|
| 0:00–0:21 | Live page: 4.5 ms inference, forecast vs actual. **Dropout** is tapped | The board fetches, forecasts and checks every 15 min. We queue a test fault on the next reading |
| 0:21–0:33 | 0 kW vs 447 kW forecast, ±168 kW allowed: red dot in a white ring | The 22:32 check flagged it. About 2 min of waiting is cut |
| 0:33–0:52 | **Ask** on that flag; the assistant reads event #41 | Qwen3-4B on the board's CPU. Played at 2× speed |
| 0:52–1:06 | The finished answer | It says the fault was injected. The panel is scrolled sideways (phone layout) |
| 1:06–1:34 | NPU lab: one run of `all_sensors_1h` on a real 2025 window | W8A16 LSTM on the Hexagon NPU; live result against recorded and actual |

The flag comes from the **deployed LSTM**, not the new LightGBM. The video shows the dashboard before the 1 Dec update (headings differ); since then LightGBM can be chosen in the switcher, but the deployed LSTM is the default. The assistant's remarks about 2–3 %
natural flags and neighbouring sensors are its own summary.

**Live demo checklist:** board on Wi-Fi with the API reachable; Live page open; no Wi-Fi panel in front; inject a fault
just before a check (about :02, :17, :32, :47) or show an existing flag; backup video open.

## 5. Likely questions

**Why edge AI, with only one forecast every 15 minutes?** Not for speed. It keeps inference on site, keeps the
dashboard and assistant available when links fail, and doesn't need a cloud service. Speed leaves room for many meters.

**Then why the NPU, if the CPU is faster for your LSTM?** One window at a time it is. The NPU pays when networks are
fused and batched, and it leaves the CPU free for the assistant. NPU runs also left the chip 4–10 °C cooler.

**Is it more energy-efficient?** We can't say. The board has no current sensor; we only saw lower temperature. Measuring
energy per inference needs an inline power meter.

**How much carbon did you save?** None measured. Access is read-only, so the system monitors and advises.

**Is the data real?** The 2025 meters are. The live API is synthetic, so it tests the system only.

**What is self-collected?** What our board recorded: readings from the API, every forecast, flags and weather since 27
Nov. We installed no sensors.

**The Results page has a section where baselines win. Why?** That section ("Earlier models") compares the older models on a different test split
(from 11 Nov 2025), with no weather inputs. At +15 min persistence is very hard to beat, which is one of our findings.

**You have 0.82, 0.862 and 0.853 for the same model.** Different tests: +15 min on the original split; +1 h on the new
test weeks (grid only); the solar–grid average on the rebuilt mid-evaluation split. Only compare numbers within a table.

**Why LightGBM rather than a deep network?** One year of data: one pass through each season. LightGBM was better in 4
of 8 comparisons and tied in 4. Making the LSTM 60 times larger gave +0.01 on grid 1 h.

**Can a network match it?** Yes on grid 1 h: a 4,200-parameter network trained on LightGBM's outputs scores 0.931. That
is FP32 on the laptop; it hasn't run on the NPU.

**Did the models train on the test data?** The new models didn't train on the test weeks, but the blocked split's
training data includes weeks after them. Rolling-origin (Appendix C) trains only on the past. The *deployed* models did
train on most of these weeks, which favours them, and they still lose.

**Is the weather input cheating?** For 24 h we use the forecast issued a day earlier. Observed weather was used only as
an upper bound.

**Why not promote the new model?** Four days of shadow, with a full week planned, and a dropout-echo problem to fix.

**What about the dropout echoes?** Ignoring checks whose starting reading was flagged would cut 12 flags to 9 here. But
that rule was chosen after seeing the data, and it would hide longer faults, so we left it as future work.

**Is the 51 % catch rate good?** It's modest. Those are −40 % faults on a noisy synthetic signal. A forecast using the
latest reading catches the first bin, then follows the fault (1 %). `guided_h4` caught 70 % of single-reading faults in
another test; we haven't compared them under the same conditions.

**How is it multimodal?** Meters, weather and calendar feed the models; water, air-quality and room sensors are in the
map and assistant. No camera or audio.

**What did you not do from the proposal?** MPC control, field trials, energy per inference. Read-only access, and no
power sensor.

**What happens when the API fails?** The loop retries, switches network or USB route, and checks missed readings when it
returns (up to 24 h). On 1 Dec it did this several times. It can't make new forecasts without new readings.

**Who did what?** Agree on this as a team before presenting.

## 6. Don't say

"The NPU is faster" without "when fused or batched" · "saves energy or carbon" · "real-time campus data" · "the new
model is live" · "we collected sensor data" · "works for a day ahead" without the live 0.255.
