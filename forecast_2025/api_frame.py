"""The mentors' API data (2026) rebuilt EXACTLY like the 2025 training table (datasets/training_2025/build_dataset.py),
so the new models can be scored, calibrated and parity-tested on what the live system sees (27 Nov; STATUS items 16,
17, 31).

Same conventions as training:
  * IST naive, every value at t = mean over (t-15 min, t]; SB00 gd_power (abs, as the live loop), gaps <= 1 h filled
  * weather: hist_forecast 15-min and hourly (hourly value at H -> bins H-45 .. H), previous_day1, ERA5 day-of-year
    normals from 2015-2024 (anomalies), clear-sky table; time features at the bin midpoint (t - 7.5 min)
  * calendar: campus_calendar.py (2026 transcribed from the almanacs on 27 Nov)
ERA5 columns are left NaN (no model we deploy uses them). Grid only (solar on the API is 3 plants; option A, 27 Nov).

  import api_frame; df = api_frame.build()   # cached in datasets/api_2026/api_train_format.parquet
"""
import gzip, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
API = FINAL / "datasets" / "api_2026"
W = FINAL / "datasets" / "weather"
CACHE = API / "api_train_format.parquet"
sys.path.insert(0, str(FINAL / "datasets" / "training_2025"))
import campus_calendar as cal  # noqa: E402


def load_raw(node):
    rows = []
    for f in sorted((API / "nodes" / node).glob("*.json.gz")):
        rows += json.load(gzip.open(f, "rt"))
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d["created_at"], utc=True)
    return d.sort_index()


def fill_short(v, max_bins):
    """= build_dataset.fill_short: NaN runs of <= max_bins filled forward, longer runs stay NaN."""
    isna = v.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    short = isna & (run_len <= max_bins) & v.ffill().notna()
    return v.where(~short, v.ffill()), short


def load_om(name, key="hourly"):
    d = json.load(gzip.open(W / f"{name}.json.gz", "rt"))[key]
    df = pd.DataFrame(d)
    df.index = pd.to_datetime(df.pop("time"))
    return df


def build(refresh=False):
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE)
    raw = load_raw("EM-CR-SB00-00")
    g = pd.to_numeric(raw["gdpower"], errors="coerce").dropna().abs()
    g.index = g.index.tz_convert("Asia/Kolkata").tz_localize(None)
    hf15 = load_om("hist_forecast", "minutely_15")
    end = min(g.index.max().ceil("15min"), hf15.index.max())
    idx = pd.date_range("2026-01-01 00:15", end, freq="15min")
    r = g.resample("15min", label="right", closed="right")
    out = pd.DataFrame(index=idx)
    out.index.name = "time"
    out["grid_W"], filled = fill_short(r.mean().reindex(idx), 4)
    out["grid_filled"] = filled.astype("int8")
    out["grid_samples"] = r.count().reindex(idx).fillna(0).astype(int)

    cs = pd.read_csv(W / "clearsky_15min.csv.gz", index_col=0, parse_dates=True).reindex(idx)
    out["ghi_clearsky"], out["zenith_deg"] = cs["ghi_clearsky"], cs["zenith_deg"]

    def hourly_to_15(df):
        return df.reindex(df.index.union(idx)).sort_index().bfill(limit=3).reindex(idx)

    fc15 = hf15.reindex(idx).add_prefix("fc15_")
    fch = hourly_to_15(load_om("hist_forecast")[["cloud_cover", "cloud_cover_low", "relative_humidity_2m",
                                                   "precipitation", "wind_speed_10m"]]).add_prefix("fc_")
    pd1 = hourly_to_15(load_om("previous_day1")).rename(
        columns=lambda c: "d1_" + c.replace("_previous_day1", "") if c.endswith("day1") else "d2_" + c.replace("_previous_day2", ""))
    out = out.join([fc15, fch, pd1])
    for c in ["era5_shortwave_radiation", "era5_direct_radiation", "era5_diffuse_radiation", "era5_cloud_cover",
              "era5_cloud_cover_low", "era5_temperature_2m", "era5_relative_humidity_2m", "era5_precipitation"]:
        out[c] = np.nan

    h = load_om("era5_2015_2024")
    daily = h[["shortwave_radiation", "temperature_2m", "cloud_cover", "relative_humidity_2m"]].resample("1D").mean()
    doy = daily.groupby(np.minimum(daily.index.dayofyear, 365)).mean()
    doy = pd.concat([doy.iloc[-7:], doy, doy.iloc[:7]]).rolling(15, center=True).mean().iloc[7:-7]
    days = (out.index - pd.Timedelta(minutes=15)).normalize()
    dd = np.minimum(pd.DatetimeIndex(days).dayofyear, 365)
    for c, name in (("shortwave_radiation", "ghi"), ("temperature_2m", "temp"), ("cloud_cover", "cloud")):
        out[f"clim_{name}_day"] = doy[c].reindex(dd).to_numpy()
    d1_daily = out[["d1_shortwave_radiation", "d1_temperature_2m", "d1_cloud_cover"]].groupby(days).transform("mean")
    out["anom_ghi_d1"] = d1_daily["d1_shortwave_radiation"] - out["clim_ghi_day"]
    out["anom_temp_d1"] = d1_daily["d1_temperature_2m"] - out["clim_temp_day"]
    out["anom_cloud_d1"] = d1_daily["d1_cloud_cover"] - out["clim_cloud_day"]

    ist = out.index - pd.Timedelta(minutes=7, seconds=30)
    hod = ist.hour + ist.minute / 60
    for name, val, period in (("hod", hod, 24.0), ("dow", ist.dayofweek, 7.0), ("doy", ist.dayofyear, 365.25)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * np.asarray(val) / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * np.asarray(val) / period)
    out["is_weekend"] = (ist.dayofweek >= 5).astype("int8")
    flags = cal.daily_flags(ist)
    day_key = pd.DatetimeIndex(ist).normalize()
    for c in ("in_session", "holiday", "exam", "event"):
        out[c] = flags[c].reindex(day_key).to_numpy().astype("int8")
    out["month"] = out.index.month
    out["split_blocked"] = "api"
    out.to_parquet(CACHE)
    return out


if __name__ == "__main__":
    df = build(refresh=True)
    print(df.shape, df.index[0], df.index[-1], "grid coverage", f"{df.grid_W.notna().mean():.1%}",
          "weather NaN", f"{df.fc15_shortwave_radiation.isna().mean():.1%}")
