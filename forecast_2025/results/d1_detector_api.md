# Item 31: detector choice on API data (27 Nov)

Built by [d1_detector_api.py](../d1_detector_api.py); API 2026-01-01 00:15:00 .. 2026-11-19 23:45:00 IST, 31007 bins. Limits per IST hour (median ± max(K × 1.4826 × MAD, 17.7 kW)), 2-fold cross-fit by alternate weeks; catch rates at the K that gives 2 % false flags (columns after 'K'); 3,000 random fault starts.

| Candidate | R² (API) | MAE kW | False flags at K = 4 | K for 2 % false | −40 % single bin | −40 % 1 h: per bin (any) | +20 % single | +20 % 1 h: per bin (any) |
|---|---|---|---|---|---|---|---|---|
| persistence | 0.688 | 34.9 | 5.27% | 15.061 | 17% | 18% 1% 1% 1% (19%) | 2% | 2% 3% 2% 3% (7%) |
| lgbm_15min | 0.783 | 30.7 | 4.70% | 11.886 | 41% | 42% 1% 1% 1% (44%) | 3% | 3% 3% 2% 3% (7%) |
| lgbm_1h_lagged | 0.756 | 39.8 | 3.33% | 5.999 | 51% | 51% 50% 52% 51% (64%) | 11% | 11% 11% 11% 10% (24%) |
| either (15 min or 1 h lagged) | – | – | – | 13.619 / 7.219 | 42% | 43% 40% 40% 39% (53%) | 6% | 6% 6% 6% 6% (15%) |
