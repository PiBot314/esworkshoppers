# What one live check costs on the board (27 Nov 2026)

Two checks profiled with [`nz_live/scripts/cycle_profile.sh`](../../scripts/cycle_profile.sh), on the build deployed
27 Nov 22:11 IST (grid LightGBM shadow + NPU trees experiment). Board on Wi-Fi `LanIsDown`, screen on, llama-server
idle. Raw captures: `prof_cycle_2217.txt.gz` (first version of the sampler: no runner rows, no `top`) and
`prof_cycle_2232.txt.gz` (summary: `python3 nz_live/scripts/cycle_profile.py prof_cycle_2232.txt.gz`).

## Result (22:32 check)

| Phase | When | Board CPU | Peak | Hottest CPU sensor | MemAvailable |
|---|---|---|---|---|---|
| Between checks | 22:25–22:31 | 0.47 cores (Android itself: `system_server`, `systemui`, touch IRQs; Bun 0.3 s and llama 0.02 s in 6.5 min) | – | 33–38 °C | 5.6 GB |
| **Runner warm-up** | 22:31:42–51 (20 s before the check) | **14.6 CPU-s**, of which the 7 `nz_runner`s 9.7 s | 3.4 cores | **87–89 °C** (most samples > 70 °C) | 4.6 GB |
| The check itself | 22:32:00–05 | ~1.5 CPU-s above baseline; Bun 0.25 s | 1.6 cores | 66 °C for 1 sample | 4.5 GB |

* The 7 runners (`all_sensors_1h`, `single_node`, the 5 switchable models) each load a QNN context: 0.35–1.85 s CPU,
  94–158 MB RSS each, **~1 GB together**, alive 61–65 s, used for ~5 ms of NPU execute each, then exit (`WARM_TTL`).
* So **~90 % of the live loop's CPU per check is runner start-up**, not inference: ~10 s × 96 checks ≈ 16 CPU-min a day,
  and ~1 GB of memory and a 10 s thermal spike every 15 min. Item 35 (two resident graphs instead of 7 warm-and-exit
  runners) would remove nearly all of it; this profile is the "before".
* The 22:17 check shows the same: a 10 s burst at 22:16:41–51 to 88.8 °C. On it the runners' CPU only shows up in
  `nz_dashboard`'s `cutime` when they exit (22:17:49), which is why the second sampler reads the runners themselves.
* The hottest sensor jumps from ~37 °C to 70–89 °C within one sample and back within one sample after the burst: one
  core's local hotspot at full clock, not the package heating. The board went down on 21 Nov during the llama.cpp
  GPU benchmark with the CPU at 91 °C (STATUS); the warm-up gets within ~2 °C of that for a few seconds every check.
  **Trip points** (the `cpu-*` zones' `trip_point_*`): the lowest is 95 °C (passive, i.e. throttling), the rest
  108–125 °C, all passive. So 89 °C doesn't even throttle, and **91 °C by itself is an unlikely cause of the 21 Nov
  shutdown**: that explanation is weaker than STATUS had it.
* llama-server used 1.55 s CPU during the warm-up window and ~0 otherwise (cause not looked into).
* Sampler overhead: ~1 core for ~1 s every 6th sample (`top -d 1`), visible as the small ~1-core blips once a minute.

Small sample (2 checks). The runner numbers are direct per-process readings; the temperatures are the maximum over
the `cpu*` thermal zones at ~0.7 s resolution.
