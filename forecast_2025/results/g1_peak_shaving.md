# G1: day-ahead battery peak shaving

Built by [g1_peak_shaving.py](../g1_peak_shaving.py). 23 complete 2025 test days; mean daily peak 637.9 kW. 95 % intervals resample days. Hypothetical battery, offline; it cuts peaks, not energy or carbon.

## 500 kWh / 125 kW

| Plan from | Mean peak cut (kW) [95 %] | Days worse | LightGBM better by (kW) |
|---|---|---|---|
| same time yesterday | -13.1 [-31.1, 5.1] | 15/23 | 41.3 [26.1, 57.6] |
| same time last week | 6.9 [-9.9, 23.3] | 10/23 | 21.3 [9.6, 32.1] |
| deployed guided_24h | 2.6 [-14.5, 20.5] | 12/23 | 25.6 [12.0, 39.1] |
| LSTM | 14.3 [-1.8, 30.4] | 8/23 | 13.9 [0.4, 26.8] |
| LightGBM | 28.2 [16.8, 39.9] | 4/23 | – |
| perfect forecast | 106.8 [97.3, 115.1] | 0/23 | – |

## 1000 kWh / 250 kW

| Plan from | Mean peak cut (kW) [95 %] | Days worse | LightGBM better by (kW) |
|---|---|---|---|
| same time yesterday | 2.5 [-19.1, 23.5] | 10/23 | 39.7 [22.0, 59.7] |
| same time last week | 6.1 [-15.2, 26.1] | 8/23 | 36.0 [22.1, 51.9] |
| deployed guided_24h | 12.9 [-5.5, 32.5] | 11/23 | 29.2 [14.0, 44.3] |
| LSTM | 28.5 [11.8, 45.7] | 7/23 | 13.6 [1.8, 25.6] |
| LightGBM | 42.1 [30.7, 54.0] | 1/23 | – |
| perfect forecast | 139.0 [125.6, 151.6] | 0/23 | – |
