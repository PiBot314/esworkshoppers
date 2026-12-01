"""Anomaly limits for the 24 h grid LightGBM (1 Dec), so the model switcher can select it. Same rule and 2 % target as
D1/D3 (K cross-fitted on alternate weeks of the synthetic API history; limits then fitted on all of it).
  python3 forecast_2025/d4_grid_24h_limits.py  -> adds "anomaly_24h" to nz_live/models/grid_lgbm/meta.json
"""
import json, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import api_frame, b2_lgbm_feature_test as B2  # noqa: E401,E402
META = HERE.parent / "nz_live/models/grid_lgbm/meta.json"; FLOOR = 0.02 * 887250.7668833333; H = 96
df = api_frame.build(); y = (df["grid_W"] / 1e6).to_numpy()
feats = [f["name"] for f in json.load(open(HERE / "models/grid_24h_lgbm.json"))["features"]]
f, _ = B2.frame_for(df, df["grid_W"] / 1e6, H, "grid")
p = lgb.Booster(model_file=str(HERE / "models/grid_24h_lgbm.txt")).predict(f[feats].to_numpy(float))
fc = np.full(len(y), np.nan); fc[H:] = np.where(np.isnan(f["y_t"].to_numpy()[:-H]), np.nan, p[:-H])
res = (y - fc) * 1e6; ok = ~np.isnan(res); hours = (df.index - pd.Timedelta(minutes=15)).hour.to_numpy()
week = ((df.index - df.index[0]).days // 7).to_numpy() % 2 == 0
med, mad = np.empty(len(y)), np.empty(len(y))
for tr in (week, ~week):
    for h in range(24):
        r = res[tr & ok & (hours == h)]; te = ~tr & (hours == h)
        med[te] = np.median(r); mad[te] = 1.4826 * np.median(np.abs(r - np.median(r)))
rate = lambda K: (np.abs(res - med) > np.maximum(K * mad, FLOOR))[ok].mean()
lo, hi = .5, 30.
for _ in range(40):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if rate(m) > .02 else (lo, m)
K = round(hi, 3); caught = (np.abs(y * 1e6 * .6 - fc * 1e6 - med) > np.maximum(K * mad, FLOOR))[ok].mean()
M, L = [], []
for h in range(24):
    r = res[ok & (hours == h)]; m = float(np.median(r)); M.append(m); L.append(float(max(K * 1.4826 * np.median(np.abs(r - m)), FLOOR)))
d = json.load(open(META))
d["anomaly_24h"] = {"detector": "24h forecast for bin T made at T - 24 h", "K": K, "floor_W": FLOOR, "median_W": M, "limit_W": L,
    "hour": "IST hour of the bin start", "false_flag_rate_crossfit": round(float(rate(K)), 4), "catch_single_-40%": round(float(caught), 3),
    "R2_api": round(float(1 - np.nansum(res[ok] ** 2) / np.sum(((y[ok] - y[ok].mean()) * 1e6) ** 2)), 3), "made_by": "forecast_2025/d4_grid_24h_limits.py"}
json.dump(d, open(META, "w"), indent=1)
print({k: v for k, v in d["anomaly_24h"].items() if not isinstance(v, list)}, f"limits {min(L)/1e3:.0f}-{max(L)/1e3:.0f} kW")
