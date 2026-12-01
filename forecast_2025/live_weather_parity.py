"""Parity: the live loop's weather alignment (TypeScript, qidk_export/dashboard/src/lib/server/live/weather.ts) vs the
training builder's rules (datasets/training_2025/build_dataset.py), on the same Open-Meteo responses (21 Nov, STATUS
item 14). A 15-min shift or a wrong hourly spread here would silently cost R² live, so every column is compared.

  python3 forecast_2025/live_weather_parity.py [--offline DIR]
Fetches the live forecast + previous-runs responses (as weather.ts does), saves them to forecast_2025/results/
weather_parity/, runs scripts/weather_align.ts with the repo's Bun, rebuilds the table in pandas, compares.
"""
import json, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
BUN = FINAL / "nz_live/third_party/bun/bun-linux-x64/bun"
DASH = FINAL / "qidk_export/dashboard"
NORMALS = FINAL / "nz_live/data/clim_normals_doy.csv"
OUT = HERE / "results/weather_parity"
LAT, LON = 17.4456, 78.3487
UA = {"User-Agent": "campus-energy-forecasting-research/1.0"}
M15 = ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "temperature_2m"]
HOURLY = ["cloud_cover", "cloud_cover_low", "relative_humidity_2m", "precipitation", "wind_speed_10m"]
PREV = ["shortwave_radiation", "cloud_cover", "temperature_2m", "relative_humidity_2m", "precipitation"]


def get(url, params):
    q = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=60) as r:
        return json.load(r)


def hourly_df(d, cols, rename):
    df = pd.DataFrame({rename(c): d["hourly"][c] for c in cols}, dtype=float)
    df.index = pd.to_datetime(d["hourly"]["time"])
    return df


def python_table(fc, prev):
    """build_dataset.py's rules on the live responses."""
    m = fc["minutely_15"]
    f15 = pd.DataFrame({f"fc15_{v}": m[v] for v in M15}, dtype=float, index=pd.to_datetime(m["time"]))
    h1 = hourly_df(fc, HOURLY, lambda c: f"fc_{c}")
    d1 = hourly_df(prev, [f"{v}_previous_day1" for v in PREV], lambda c: "d1_" + c.replace("_previous_day1", ""))
    lo = min(f15.index.min(), h1.index.min() - pd.Timedelta(minutes=45), d1.index.min() - pd.Timedelta(minutes=45))
    hi = max(f15.index.max(), h1.index.max(), d1.index.max())
    IDX = pd.date_range(lo, hi, freq="15min")

    def hourly_to_15(df):                     # as build_dataset.hourly_to_15
        return df.reindex(df.index.union(IDX)).sort_index().bfill(limit=3).reindex(IDX)

    out = pd.DataFrame(index=IDX).join([f15.reindex(IDX), hourly_to_15(h1), hourly_to_15(d1)])
    nm = pd.read_csv(NORMALS, index_col=0)
    days = (out.index - pd.Timedelta(minutes=15)).normalize()
    dd = np.minimum(pd.DatetimeIndex(days).dayofyear, 365)
    d1_daily = out[["d1_shortwave_radiation", "d1_temperature_2m", "d1_cloud_cover"]].groupby(days).transform("mean")
    out["anom_ghi_d1"] = d1_daily["d1_shortwave_radiation"].to_numpy() - nm["clim_ghi_day"].reindex(dd).to_numpy()
    out["anom_temp_d1"] = d1_daily["d1_temperature_2m"].to_numpy() - nm["clim_temp_day"].reindex(dd).to_numpy()
    out["anom_cloud_d1"] = d1_daily["d1_cloud_cover"].to_numpy() - nm["clim_cloud_day"].reindex(dd).to_numpy()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--offline" not in sys.argv:
        base = dict(latitude=LAT, longitude=LON, timezone="Asia/Kolkata", past_days=1, forecast_days=2)
        fc = get("https://api.open-meteo.com/v1/forecast", dict(base, minutely_15=",".join(M15), hourly=",".join(HOURLY)))
        prev = get("https://previous-runs-api.open-meteo.com/v1/forecast",
                   dict(base, hourly=",".join(f"{v}_previous_day1" for v in PREV)))
        json.dump(fc, open(OUT / "fc.json", "w")); json.dump(prev, open(OUT / "prev.json", "w"))
    fc, prev = json.load(open(OUT / "fc.json")), json.load(open(OUT / "prev.json"))
    ts = subprocess.run([str(BUN), "scripts/weather_align.ts", str(OUT / "fc.json"), str(OUT / "prev.json"), str(NORMALS)],
                        cwd=DASH, capture_output=True, text=True, check=True)
    t = pd.DataFrame.from_dict(json.loads(ts.stdout), orient="index").astype(float)
    t.index = pd.to_datetime(t.index)
    p = python_table(fc, prev)
    rows = t.index.intersection(p.index)
    res = {"ts_bins": len(t), "python_bins": len(p), "common_bins": len(rows), "columns": {}}
    ok = True
    for c in p.columns:
        a, b = p.loc[rows, c].to_numpy(float), t.loc[rows, c].to_numpy(float) if c in t else np.full(len(rows), np.nan)
        both = np.isfinite(a) & np.isfinite(b)
        nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
        md = float(np.max(np.abs(a[both] - b[both]))) if both.any() else None
        res["columns"][c] = {"compared": int(both.sum()), "max_abs_diff": md, "nan_mismatch": nan_mismatch}
        ok &= (md is None or md < 1e-6) and nan_mismatch == 0
    only_ts = sorted(set(t.index) - set(p.index))
    res["bins_only_in_ts"] = [str(x) for x in only_ts[:5]]
    res["pass"] = bool(ok)
    json.dump(res, open(OUT / "parity.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
