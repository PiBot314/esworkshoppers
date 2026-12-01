# E1 at the first step (+15 min): all methods on identical test rows (21 Nov)

Built by [e1_compare.py](../e1_compare.py). R² at the FIRST step (+15 min, the step the live anomaly rule checks): each model's first output, LightGBM trained for +15 min, same origins as E1; '1h' / '24h' = which models (by horizon) are scored. 95 % intervals: day-block bootstrap over test days (2000 resamples). *Clean weeks* = the 3 test weeks the deployed models' weights never saw (8–15 Oct, 29 Oct–5 Nov, 24–31 Dec). Seeds: the ONNX models are seed 0; seed spread is in b3_results.md.

## solar_1h (solar per kWp, ok days; 14,044 rows, 55 days)

| Method | R² all test weeks [95 % CI] |
|---|---|
| LightGBM forecast | 0.902 [0.873, 0.926] |
| LightGBM noweather | 0.901 [0.873, 0.925] |
| LSTM forecast | 0.899 [0.868, 0.925] |
| LSTM noweather | 0.898 [0.868, 0.924] |
| LSTM forecast+pre | 0.893 [0.862, 0.920] |
| LSTM forecast+pre_unguided | 0.891 [0.859, 0.918] |
| baseline csi_persistence | 0.877 [0.839, 0.909] |
| baseline persistence | 0.862 [0.824, 0.895] |
| baseline same_time_yesterday | 0.672 [0.584, 0.754] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) |
|---|---|---|
| LSTM forecast  −  LSTM noweather | +0.001 [-0.003, +0.004] | 0.32 |
| LightGBM forecast  −  LightGBM noweather | +0.000 [-0.002, +0.003] | 0.37 |
| LSTM forecast  −  LightGBM forecast | -0.003 [-0.006, +0.001] | 0.94 |
| LSTM forecast  −  LSTM forecast+pre | +0.006 [+0.003, +0.009] | 0.00 |
| LSTM forecast+pre  −  LSTM forecast+pre_unguided | +0.002 [-0.001, +0.006] | 0.13 |
| LightGBM forecast  −  baseline csi_persistence | +0.025 [+0.015, +0.037] | 0.00 |
| LSTM forecast  −  baseline csi_persistence | +0.022 [+0.013, +0.033] | 0.00 |

by season: MSE skill vs baseline csi_persistence (nMAE)

| Method | monsoon (n 4,334, 14 d) | post-monsoon (n 3,509, 13 d) | summer (n 2,710, 11 d) | winter (n 3,491, 17 d) |
|---|---|---|---|---|
| LightGBM forecast | +0.20 (0.23) | +0.22 (0.20) | +0.12 (0.07) | +0.24 (0.03) |
| LightGBM noweather | +0.20 (0.23) | +0.21 (0.20) | +0.10 (0.07) | +0.11 (0.03) |
| LSTM forecast | +0.21 (0.23) | +0.18 (0.21) | +0.10 (0.07) | +0.01 (0.04) |
| LSTM noweather | +0.19 (0.24) | +0.17 (0.21) | +0.12 (0.07) | +0.20 (0.03) |
| LSTM forecast+pre | +0.16 (0.24) | +0.14 (0.21) | +0.04 (0.07) | -0.34 (0.05) |

by sky: MSE skill vs baseline csi_persistence (nMAE)

| Method | 1 cloudy (n 4,645, 23 d) | 2 mixed (n 4,710, 31 d) | 3 clear (n 4,689, 29 d) |
|---|---|---|---|
| LightGBM forecast | +0.22 (0.25) | +0.18 (0.13) | +0.20 (0.06) |
| LightGBM noweather | +0.22 (0.25) | +0.19 (0.13) | +0.15 (0.06) |
| LSTM forecast | +0.18 (0.26) | +0.17 (0.14) | +0.20 (0.06) |
| LSTM noweather | +0.19 (0.27) | +0.16 (0.13) | +0.17 (0.06) |
| LSTM forecast+pre | +0.15 (0.27) | +0.11 (0.14) | +0.10 (0.06) |

## grid_1h (grid SB00, MW; 3,998 rows, 46 days)

| Method | R² all test weeks [95 % CI] | R² clean weeks [95 % CI] |
|---|---|---|
| LightGBM noweather | 0.972 [0.963, 0.977] | 0.974 [0.962, 0.981] |
| LightGBM forecast | 0.972 [0.963, 0.977] | 0.974 [0.963, 0.981] |
| baseline persistence | 0.967 [0.957, 0.973] | 0.969 [0.955, 0.977] |
| LSTM forecast_skip | 0.950 [0.936, 0.959] | 0.951 [0.929, 0.964] |
| LSTM forecast | 0.949 [0.935, 0.957] | 0.951 [0.932, 0.962] |
| LSTM noweather_skip | 0.945 [0.931, 0.955] | 0.945 [0.925, 0.957] |
| LSTM v1 (no week) noweather | 0.945 [0.929, 0.955] | 0.942 [0.919, 0.955] |
| LSTM v1 (no week) forecast | 0.940 [0.923, 0.951] | 0.942 [0.918, 0.955] |
| LSTM noweather | 0.936 [0.918, 0.947] | 0.944 [0.923, 0.956] |
| LSTM forecast_unguided | 0.927 [0.906, 0.940] | 0.932 [0.905, 0.948] |
| LSTM v1 (no week) forecast_unguided | 0.925 [0.897, 0.943] | 0.923 [0.878, 0.950] |
| LSTM forecast_unguided_skip | 0.915 [0.879, 0.938] | 0.924 [0.863, 0.956] |
| deployed all_sensors_1h (live default) | 0.910 [0.881, 0.927] | 0.915 [0.881, 0.936] |
| deployed guided_h4 | 0.862 [0.817, 0.891] | 0.845 [0.779, 0.885] |
| deployed baseline_h4 | 0.847 [0.801, 0.877] | 0.852 [0.795, 0.885] |
| baseline same_time_last_week | 0.660 [0.473, 0.787] | 0.649 [0.357, 0.828] |
| baseline same_time_yesterday | 0.524 [0.320, 0.695] | 0.600 [0.345, 0.790] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) | clean weeks [95 % CI] |
|---|---|---|---|
| LSTM forecast  −  LSTM noweather | +0.013 [+0.008, +0.019] | 0.00 | +0.007 [+0.003, +0.013] |
| LightGBM forecast  −  LightGBM noweather | -0.000 [-0.001, +0.001] | 0.64 | +0.001 [+0.000, +0.001] |
| LSTM forecast  −  LightGBM forecast | -0.023 [-0.030, -0.018] | 1.00 | -0.023 [-0.034, -0.016] |
| LSTM forecast  −  LSTM forecast_unguided | +0.022 [+0.015, +0.031] | 0.00 | +0.019 [+0.010, +0.030] |
| LSTM forecast_skip  −  LSTM forecast | +0.002 [-0.003, +0.006] | 0.22 | -0.000 [-0.008, +0.007] |
| LSTM forecast  −  LSTM v1 (no week) forecast | +0.008 [+0.004, +0.014] | 0.00 | +0.010 [+0.004, +0.017] |
| LightGBM forecast  −  baseline persistence | +0.005 [+0.003, +0.007] | 0.00 | +0.005 [+0.003, +0.009] |
| LSTM forecast  −  baseline persistence | -0.018 [-0.026, -0.013] | 1.00 | -0.018 [-0.029, -0.010] |
| LSTM forecast  −  deployed all_sensors_1h (live default) | +0.039 [+0.026, +0.058] | 0.00 | +0.036 [+0.022, +0.058] |
| LightGBM forecast  −  deployed all_sensors_1h (live default) | +0.062 [+0.048, +0.085] | 0.00 | +0.059 [+0.043, +0.087] |
| deployed all_sensors_1h (live default)  −  baseline persistence | -0.057 [-0.080, -0.042] | 1.00 | -0.054 [-0.082, -0.037] |

by season: MSE skill vs baseline persistence (nMAE)

| Method | monsoon (n 1,033, 11 d) | post-monsoon (n 1,294, 14 d) | summer (n 471, 7 d) | winter (n 1,200, 14 d) |
|---|---|---|---|---|
| LightGBM noweather | +0.13 (0.03) | +0.17 (0.03) | +0.19 (0.03) | +0.06 (0.02) |
| LightGBM forecast | +0.08 (0.04) | +0.19 (0.03) | +0.19 (0.03) | +0.04 (0.02) |
| LSTM forecast_skip | -0.45 (0.05) | -0.47 (0.05) | -0.27 (0.04) | -1.25 (0.04) |
| LSTM forecast | -0.50 (0.05) | -0.36 (0.05) | -0.38 (0.04) | -2.05 (0.05) |
| LSTM noweather_skip | -0.55 (0.05) | -0.65 (0.06) | -0.35 (0.04) | -1.53 (0.04) |
| LSTM noweather | -1.30 (0.07) | -0.59 (0.05) | -0.68 (0.05) | -2.13 (0.05) |

by regime: MSE skill vs baseline persistence (nMAE)

| Method | calendar day (holiday/exam/event) (n 288, 6 d) | other hours (n 2,658, 45 d) | weekday 09-18 (n 1,052, 30 d) |
|---|---|---|---|
| LightGBM noweather | -0.21 (0.03) | +0.21 (0.02) | +0.13 (0.04) |
| LightGBM forecast | -0.31 (0.03) | +0.20 (0.02) | +0.14 (0.04) |
| LSTM forecast_skip | -4.96 (0.08) | -0.58 (0.04) | -0.19 (0.05) |
| LSTM forecast | -3.75 (0.07) | -0.68 (0.04) | -0.28 (0.05) |
| LSTM noweather_skip | -3.06 (0.07) | -1.00 (0.05) | -0.27 (0.05) |
| LSTM noweather | -4.92 (0.08) | -1.23 (0.05) | -0.49 (0.06) |

MAE (kW): LightGBM forecast 14, LightGBM noweather 14, baseline persistence 14, LSTM forecast_skip 21, LSTM forecast 22, LSTM v1 (no week) noweather 22, LSTM noweather_skip 23, LSTM v1 (no week) forecast 24

## solar_total_1h (campus solar total, kW, all days; 1,493 rows, 34 days)

| Method | R² all test weeks [95 % CI] | R² clean weeks [95 % CI] |
|---|---|---|
| LSTM forecast | 0.878 [0.840, 0.908] | 0.885 [0.822, 0.929] |
| LSTM noweather | 0.873 [0.836, 0.901] | 0.881 [0.822, 0.921] |
| baseline csi_persistence | 0.865 [0.821, 0.900] | 0.880 [0.807, 0.929] |
| deployed guided_h4 | 0.858 [0.822, 0.885] | 0.863 [0.804, 0.901] |
| deployed all_sensors_1h (live default) | 0.857 [0.822, 0.884] | 0.865 [0.806, 0.904] |
| baseline persistence | 0.850 [0.806, 0.887] | 0.864 [0.790, 0.915] |
| deployed baseline_h4 | 0.818 [0.782, 0.844] | 0.812 [0.755, 0.853] |
| baseline same_time_yesterday | 0.418 [0.206, 0.579] | 0.406 [0.058, 0.641] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) | clean weeks [95 % CI] |
|---|---|---|---|
| LSTM forecast  −  LSTM noweather | +0.005 [-0.004, +0.016] | 0.15 | +0.004 [-0.010, +0.020] |
| LSTM forecast  −  baseline csi_persistence | +0.013 [+0.002, +0.026] | 0.01 | +0.005 [-0.011, +0.022] |
| LSTM forecast  −  deployed guided_h4 | +0.020 [+0.007, +0.033] | 0.00 | +0.022 [+0.004, +0.041] |
| deployed guided_h4  −  baseline csi_persistence | -0.007 [-0.028, +0.014] | 0.73 | -0.017 [-0.044, +0.013] |

by season: MSE skill vs baseline csi_persistence (nMAE)

| Method | monsoon (n 694, 14 d) | post-monsoon (n 578, 14 d) | winter (n 221, 6 d) |
|---|---|---|---|
| LSTM forecast | +0.16 (0.20) | +0.06 (0.19) | -0.84 (0.07) |
| LSTM noweather | +0.11 (0.21) | +0.02 (0.20) | -0.25 (0.06) |
| deployed guided_h4 | +0.06 (0.23) | -0.06 (0.23) | -3.99 (0.11) |
| deployed all_sensors_1h (live default) | +0.03 (0.24) | -0.08 (0.23) | -2.58 (0.10) |
| deployed baseline_h4 | -0.10 (0.24) | -0.24 (0.25) | -16.55 (0.22) |

## solar_24h (solar per kWp, ok days; 11,955 rows, 47 days)

| Method | R² all test weeks [95 % CI] |
|---|---|
| LightGBM noweather | 0.907 [0.879, 0.932] |
| LightGBM forecast | 0.907 [0.878, 0.932] |
| baseline csi_persistence | 0.885 [0.847, 0.918] |
| baseline persistence | 0.870 [0.833, 0.903] |
| LSTM noweather | 0.860 [0.825, 0.890] |
| LSTM forecast+pre_unguided | 0.845 [0.799, 0.882] |
| LSTM forecast | 0.838 [0.793, 0.875] |
| LSTM forecast+pre | 0.832 [0.782, 0.872] |
| baseline same_time_yesterday | 0.682 [0.585, 0.770] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) |
|---|---|---|
| LSTM forecast  −  LSTM noweather | -0.022 [-0.039, -0.008] | 1.00 |
| LightGBM forecast  −  LightGBM noweather | -0.000 [-0.003, +0.002] | 0.51 |
| LSTM forecast  −  LightGBM forecast | -0.070 [-0.095, -0.049] | 1.00 |
| LSTM forecast  −  LSTM forecast+pre | +0.005 [-0.009, +0.023] | 0.25 |
| LSTM forecast+pre  −  LSTM forecast+pre_unguided | -0.013 [-0.021, -0.005] | 1.00 |
| LightGBM forecast  −  baseline csi_persistence | +0.022 [+0.012, +0.034] | 0.00 |
| LSTM forecast  −  baseline csi_persistence | -0.047 [-0.073, -0.025] | 1.00 |

by season: MSE skill vs baseline csi_persistence (nMAE)

| Method | monsoon (n 3,735, 12 d) | post-monsoon (n 2,959, 11 d) | summer (n 2,220, 9 d) | winter (n 3,041, 15 d) |
|---|---|---|---|---|
| LightGBM noweather | +0.21 (0.23) | +0.21 (0.19) | +0.01 (0.06) | +0.11 (0.04) |
| LightGBM forecast | +0.21 (0.23) | +0.20 (0.19) | +0.04 (0.06) | +0.24 (0.03) |
| LSTM noweather | -0.06 (0.29) | -0.17 (0.25) | -1.42 (0.13) | -1.50 (0.07) |
| LSTM forecast | -0.10 (0.29) | -0.52 (0.29) | -1.20 (0.12) | -2.29 (0.08) |
| LSTM forecast+pre | -0.42 (0.34) | -0.42 (0.27) | -0.77 (0.10) | -1.23 (0.06) |

by sky: MSE skill vs baseline csi_persistence (nMAE)

| Method | 1 cloudy (n 3,947, 21 d) | 2 mixed (n 4,007, 28 d) | 3 clear (n 4,001, 26 d) |
|---|---|---|---|
| LightGBM noweather | +0.23 (0.24) | +0.17 (0.12) | +0.15 (0.07) |
| LightGBM forecast | +0.22 (0.24) | +0.16 (0.12) | +0.20 (0.06) |
| LSTM noweather | -0.09 (0.32) | -0.18 (0.16) | -0.76 (0.13) |
| LSTM forecast | -0.26 (0.33) | -0.37 (0.17) | -1.03 (0.14) |
| LSTM forecast+pre | -0.49 (0.36) | -0.37 (0.17) | -0.56 (0.10) |

## grid_24h (grid SB00, MW; 3,457 rows, 46 days)

| Method | R² all test weeks [95 % CI] | R² clean weeks [95 % CI] |
|---|---|---|
| LightGBM noweather | 0.971 [0.961, 0.977] | 0.974 [0.962, 0.982] |
| LightGBM forecast | 0.971 [0.961, 0.977] | 0.975 [0.962, 0.982] |
| baseline persistence | 0.966 [0.956, 0.974] | 0.970 [0.956, 0.979] |
| LSTM v1 (no week) forecast | 0.820 [0.757, 0.859] | 0.835 [0.768, 0.874] |
| LSTM forecast | 0.818 [0.762, 0.852] | 0.834 [0.770, 0.873] |
| LSTM v1 (no week) forecast_unguided | 0.815 [0.756, 0.852] | 0.812 [0.741, 0.855] |
| LSTM forecast_unguided | 0.808 [0.723, 0.860] | 0.800 [0.685, 0.868] |
| LSTM noweather | 0.806 [0.743, 0.848] | 0.831 [0.759, 0.872] |
| LSTM v1 (no week) noweather | 0.800 [0.732, 0.841] | 0.824 [0.746, 0.871] |
| deployed guided_24h | 0.792 [0.701, 0.846] | 0.858 [0.798, 0.893] |
| LSTM noweather_skip | 0.736 [0.645, 0.795] | 0.779 [0.692, 0.837] |
| LSTM forecast_unguided_skip | 0.726 [0.626, 0.791] | 0.734 [0.618, 0.810] |
| deployed baseline_24h | 0.707 [0.602, 0.768] | 0.775 [0.696, 0.815] |
| LSTM forecast_skip | 0.681 [0.569, 0.756] | 0.742 [0.635, 0.810] |
| baseline same_time_last_week | 0.616 [0.398, 0.761] | 0.600 [0.269, 0.811] |
| baseline same_time_yesterday | 0.437 [0.198, 0.636] | 0.535 [0.235, 0.755] |
| deployed cnn_lstm_24h | 0.311 [0.047, 0.473] | 0.389 [0.040, 0.576] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) | clean weeks [95 % CI] |
|---|---|---|---|
| LSTM forecast  −  LSTM noweather | +0.012 [-0.023, +0.045] | 0.20 | +0.003 [-0.052, +0.052] |
| LightGBM forecast  −  LightGBM noweather | -0.000 [-0.001, +0.001] | 0.70 | +0.001 [+0.000, +0.001] |
| LSTM forecast  −  LightGBM forecast | -0.153 [-0.203, -0.120] | 1.00 | -0.140 [-0.196, -0.104] |
| LSTM forecast  −  LSTM forecast_unguided | +0.010 [-0.026, +0.059] | 0.33 | +0.034 [-0.023, +0.122] |
| LSTM forecast_skip  −  LSTM forecast | -0.137 [-0.221, -0.074] | 1.00 | -0.092 [-0.179, -0.014] |
| LSTM forecast  −  LSTM v1 (no week) forecast | -0.003 [-0.027, +0.021] | 0.56 | -0.001 [-0.038, +0.033] |
| LightGBM forecast  −  baseline persistence | +0.004 [+0.002, +0.006] | 0.00 | +0.004 [+0.002, +0.007] |
| LSTM forecast  −  baseline persistence | -0.148 [-0.201, -0.116] | 1.00 | -0.136 [-0.193, -0.099] |
| LSTM forecast  −  deployed guided_24h | +0.026 [-0.026, +0.103] | 0.21 | -0.024 [-0.068, +0.022] |
| LightGBM forecast  −  deployed guided_24h | +0.179 [+0.128, +0.264] | 0.00 | +0.116 [+0.086, +0.173] |
| deployed guided_24h  −  baseline persistence | -0.175 [-0.259, -0.123] | 1.00 | -0.112 [-0.169, -0.081] |

by season: MSE skill vs baseline persistence (nMAE)

| Method | monsoon (n 941, 11 d) | post-monsoon (n 1,110, 14 d) | summer (n 379, 7 d) | winter (n 1,027, 14 d) |
|---|---|---|---|---|
| LightGBM noweather | +0.13 (0.04) | +0.15 (0.03) | +0.17 (0.03) | +0.00 (0.02) |
| LightGBM forecast | +0.09 (0.04) | +0.17 (0.03) | +0.18 (0.03) | -0.02 (0.02) |
| LSTM forecast | -4.36 (0.10) | -3.41 (0.09) | -2.85 (0.07) | -13.64 (0.09) |
| LSTM noweather | -4.46 (0.11) | -4.14 (0.10) | -3.61 (0.08) | -12.04 (0.09) |
| deployed guided_24h | -4.05 (0.10) | -2.53 (0.08) | -8.76 (0.10) | -19.03 (0.11) |
| LSTM noweather_skip | -7.02 (0.12) | -5.67 (0.12) | -7.47 (0.11) | -12.08 (0.10) |

by regime: MSE skill vs baseline persistence (nMAE)

| Method | calendar day (holiday/exam/event) (n 288, 6 d) | other hours (n 2,333, 45 d) | weekday 09-18 (n 836, 24 d) |
|---|---|---|---|
| LightGBM noweather | -0.21 (0.03) | +0.18 (0.03) | +0.12 (0.04) |
| LightGBM forecast | -0.31 (0.03) | +0.17 (0.03) | +0.13 (0.04) |
| LSTM forecast | -26.24 (0.17) | -4.80 (0.08) | -2.47 (0.09) |
| LSTM noweather | -15.28 (0.12) | -5.65 (0.09) | -3.30 (0.10) |
| deployed guided_24h | -15.63 (0.13) | -7.25 (0.10) | -2.78 (0.08) |
| LSTM noweather_skip | -22.20 (0.16) | -7.76 (0.10) | -4.96 (0.12) |

MAE (kW): LightGBM noweather 14, LightGBM forecast 14, baseline persistence 14, LSTM forecast 41, LSTM forecast_unguided 42, LSTM v1 (no week) forecast 42, deployed guided_24h 42, LSTM v1 (no week) forecast_unguided 43

## solar_total_24h (campus solar total, kW, all days; 1,285 rows, 29 days)

| Method | R² all test weeks [95 % CI] | R² clean weeks [95 % CI] |
|---|---|---|
| baseline csi_persistence | 0.875 [0.836, 0.909] | 0.900 [0.837, 0.944] |
| baseline persistence | 0.861 [0.820, 0.896] | 0.884 [0.817, 0.931] |
| LSTM noweather | 0.818 [0.773, 0.854] | 0.833 [0.765, 0.884] |
| LSTM forecast | 0.771 [0.712, 0.819] | 0.762 [0.672, 0.834] |
| deployed baseline_24h | 0.707 [0.607, 0.778] | 0.744 [0.621, 0.829] |
| deployed guided_24h | 0.700 [0.605, 0.766] | 0.699 [0.569, 0.796] |
| deployed cnn_lstm_24h | 0.606 [0.475, 0.697] | 0.603 [0.440, 0.723] |
| baseline same_time_yesterday | 0.402 [0.159, 0.574] | 0.382 [-0.019, 0.646] |

Paired differences (A − B, R²; P = share of resamples with A ≤ B):

| A − B | all weeks [95 % CI] | P(A ≤ B) | clean weeks [95 % CI] |
|---|---|---|---|
| LSTM forecast  −  LSTM noweather | -0.047 [-0.076, -0.021] | 1.00 | -0.071 [-0.113, -0.034] |
| LSTM forecast  −  baseline csi_persistence | -0.105 [-0.153, -0.061] | 1.00 | -0.138 [-0.198, -0.082] |
| LSTM forecast  −  deployed baseline_24h | +0.064 [-0.012, +0.151] | 0.05 | +0.018 [-0.083, +0.132] |
| deployed baseline_24h  −  baseline csi_persistence | -0.168 [-0.271, -0.092] | 1.00 | -0.156 [-0.289, -0.069] |

by season: MSE skill vs baseline csi_persistence (nMAE)

| Method | monsoon (n 615, 12 d) | post-monsoon (n 493, 12 d) | winter (n 177, 5 d) |
|---|---|---|---|
| LSTM noweather | -0.28 (0.27) | -0.68 (0.26) | +0.19 (0.04) |
| LSTM forecast | -0.37 (0.27) | -1.38 (0.31) | -0.87 (0.07) |
| deployed baseline_24h | -1.17 (0.38) | -1.41 (0.32) | -7.49 (0.16) |
| deployed guided_24h | -0.88 (0.34) | -1.89 (0.35) | -6.21 (0.14) |
| deployed cnn_lstm_24h | -1.45 (0.40) | -2.83 (0.42) | -7.67 (0.16) |
