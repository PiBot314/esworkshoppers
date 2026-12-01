"""Board package for the grid LightGBM shadow (27 Nov; STATUS items 17, 23, 7): model files + anomaly limits.

Detector (item 31, results/d1_detector_api.md): the 1 h LightGBM's forecast for bin T made at T - 1 h. Limits: the
anomaly.py rule per IST hour (median, max(K x 1.4826 x MAD, 2 % of 887 kW)) fitted on ALL API residuals (as
apply_api_limits.py), with K = the value that gave 2 % false flags cross-fitted on the API history (d1_detector_api.json).
The 24 h model is forecast-only (no limits: a day-ahead forecast is too wide to flag 15-min faults).

  python3 forecast_2025/d3_grid_lgbm_package.py   -> nz_live/models/grid_lgbm/ (meta.json + grid_{1h,24h}_lgbm.txt)
  then: adb push nz_live/models/grid_lgbm /data/local/tmp/nz_live/models/
"""
import json, shutil, sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
sys.path.insert(0, str(HERE))
import api_frame  # noqa: E402
import b2_lgbm_feature_test as B2  # noqa: E402

OUT = FINAL / "nz_live" / "models" / "grid_lgbm"
FLOOR_W = 0.02 * 887250.7668833333


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    K = json.load(open(HERE / "results" / "d1_detector_api.json"))["candidates"]["lgbm_1h_lagged"]["at_2pct"]["K"]
    df = api_frame.build()
    y = (df["grid_W"] / 1e6).to_numpy()
    feats = [f["name"] for f in json.load(open(HERE / "models" / "grid_1h_lgbm.json"))["features"]]
    f, _ = B2.frame_for(df, df["grid_W"] / 1e6, 4, "grid")
    p = lgb.Booster(model_file=str(HERE / "models" / "grid_1h_lgbm.txt")).predict(f[feats].to_numpy(float))
    fc = np.full(len(y), np.nan)
    fc[4:] = np.where(np.isnan(f["y_t"].to_numpy()[:-4]), np.nan, p[:-4])
    resid = (y - fc) * 1e6                                           # W
    hours = (df.index - pd.Timedelta(minutes=15)).hour.to_numpy()     # = the live loop's istHour(bin start)
    ok = ~np.isnan(resid)
    med, lim = [], []
    for h in range(24):
        r = resid[ok & (hours == h)]
        m = float(np.median(r))
        med.append(m)
        lim.append(float(max(K * 1.4826 * np.median(np.abs(r - m)), FLOOR_W)))
    flag = ok & (np.abs(resid - np.array(med)[hours]) > np.array(lim)[hours])
    for h in ("1h", "24h"):
        shutil.copy(HERE / "models" / f"grid_{h}_lgbm.txt", OUT / f"grid_{h}_lgbm.txt")
    meta = {
        "id": "grid_lgbm", "label": "Grid LightGBM (2025 real data + weather + calendar), board CPU",
        "target": "SB00 gd_power (substation), W; KH95 not included (as in training)",
        "models": {"1h": {"file": "grid_1h_lgbm.txt", "H": 4}, "24h": {"file": "grid_24h_lgbm.txt", "H": 96}},
        "units_out": "MW",
        "anomaly": {"detector": "1h forecast for bin T made at T - 1 h", "K": K, "floor_W": FLOOR_W,
                    "median_W": med, "limit_W": lim, "hour": "IST hour of the bin start",
                    "fitted_on": f"API {df.index[0]} .. {df.index[-1]} (all bins, in-sample)",
                    "in_sample_flag_rate": round(float(flag[ok].mean()), 4)},
        "data_files": ["campus_calendar_2026.csv", "clearsky_2026.csv", "clim_normals_doy.csv"],
        "made_by": "forecast_2025/d3_grid_lgbm_package.py",
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    print(f"K {K}, in-sample flag rate {flag[ok].mean():.2%}, limits {min(lim)/1e3:.0f}-{max(lim)/1e3:.0f} kW -> {OUT}")


if __name__ == "__main__":
    main()
