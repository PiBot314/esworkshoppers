# F1: LSTM capacity sweep (B3 template, guided 'forecast' variant)

Built by [f1_lstm_capacity.py](../f1_lstm_capacity.py). Blocked test windows (identical across sizes); R² at the last step (+1 h / +24 h), mean ± SD over seeds. Solar: per kWp, daytime; grid: SB00 MW. Only the size changes; training as b3_guided_lstm.py. Differences below ~0.02 are not findings (README, scoring).

## grid 1h (3,998 test windows; best baseline persistence 0.866)

| LSTM | Params | R² last step | R² all steps | Seeds |
|---|---|---|---|---|
| h16 | 14,276 | 0.908 ± 0.004 | 0.921 | 4 |
| h32 | 26,756 | 0.912 ± 0.004 | 0.925 | 4 |
| h64 (deployed) | 70,148 | 0.912 ± 0.005 | 0.927 | 4 |
| h128 | 230,660 | 0.914 ± 0.003 | 0.930 | 4 |
| h256 | 887,300 | 0.918 ± 0.003 | 0.936 | 4 |
| h128 x3 layers | 362,756 | 0.918 ± 0.003 | 0.932 | 4 |

## grid 24h (3,464 test windows; best baseline same_time_last_week 0.654)

| LSTM | Params | R² last step | R² all steps | Seeds |
|---|---|---|---|---|
| h16 | 191,008 | 0.778 ± 0.017 | 0.775 | 4 |
| h32 | 203,488 | 0.773 ± 0.029 | 0.776 | 4 |
| h64 (deployed) | 246,880 | 0.767 ± 0.023 | 0.776 | 4 |
| h128 | 407,392 | 0.749 ± 0.039 | 0.765 | 4 |
| h256 | 1,240,672 | 0.788 ± 0.016 | 0.785 | 4 |
| h128 x3 layers | 539,488 | 0.756 ± 0.009 | 0.763 | 4 |
