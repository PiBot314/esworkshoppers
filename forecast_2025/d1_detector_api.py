"""STATUS item 31 (27 Nov): which +15 min forecast should the grid anomaly check compare the reading against?

Scored on the mentors' API data (2026, synthetic; api_frame.py rebuilds it exactly like the training table). Candidates
(each gives a forecast for bin T, compared with the actual SB00 grid reading at T):
  persistence        y(T-1)
  lgbm_15min         a +15 min LightGBM (E1 'LightGBM forecast' config at H=1: trained here on 2025 train, early stop
                     on val; saved as models/grid_15min_lgbm.txt), origin T-1
  lgbm_1h_lagged     the deployable grid_1h_lgbm.txt, forecast for T made at T-4 (1 h earlier)
Rule (= anomaly.py / m4_flag_rates.py): flag <=> |resid - median[hour]| > max(4 x 1.4826 x MAD[hour], 2 % x 887 kW),
per IST hour, fitted on API residuals with a 2-fold cross-fit by alternate weeks (fit on one half, score the other).
Faults (−40 % and +20 % of the reading):
  single   one bin wrong, the forecast's inputs clean (as M4)
  1 h      four bins wrong from T0; the inputs of later bins see the faulty readings (as live). Reported: share of
           faulty bins flagged, and share of faults flagged at least once
Out: results/d1_detector_api.json, results/d1_detector_api.md
  python3 forecast_2025/d1_detector_api.py
"""
import json, sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import api_frame  # noqa: E402
import b2_lgbm_feature_test as B2  # noqa: E402

K, FLOOR_MW = 4.0, 0.02 * 0.88725   # anomaly.py K; floor = 2 % of the grid capacity in the deployed meta
FAULTS = {"-40%": 0.6, "+20%": 1.2}
log = lambda *a: print(*a, flush=True)


def feats_1h():
    return [f["name"] for f in json.load(open(HERE / "models" / "grid_1h_lgbm.json"))["features"]]


def train_15min():
    path = HERE / "models" / "grid_15min_lgbm.txt"
    if path.exists():
        return lgb.Booster(model_file=str(path))
    df = pd.read_parquet(B2.DATA / "data_15min.parquet")
    f, groups = B2.build(df, "grid", 1)
    feats = groups["base"] + groups["calendar"] + groups["clearsky"] + groups["forecast"]
    tr, va, te = (f["split"] == s for s in ("train", "val", "test"))
    m = B2.fit(f.loc[tr, feats], f.loc[tr, "target"], f.loc[va, feats], f.loc[va, "target"])
    te &= f["eval"]
    r2 = B2.metrics(f.loc[te, "target"], m.predict(f.loc[te, feats], num_iteration=m.best_iteration))["R2"]
    m.save_model(str(path), num_iteration=m.best_iteration)
    json.dump({"horizon": "15min", "H": 1, "rounds": int(m.best_iteration), "test_R2_blocked": round(r2, 4),
               "units": "MW (SB00 gd_power)", "features": [{"name": c} for c in feats],
               "made_by": "d1_detector_api.py (item 31; a detector candidate, not a deployed forecaster)"},
              open(path.with_suffix(".json"), "w"), indent=1)
    log(f"trained grid_15min_lgbm: {m.best_iteration} rounds, 2025 test R2 {r2:.4f}")
    return lgb.Booster(model_file=str(path))


def lag_feats(y, o):
    """B2.frame_for's history features at origin index o, from the numpy series y (NaN = missing)."""
    w4, w96 = y[max(0, o - 3):o + 1], y[max(0, o - 95):o + 1]
    n96 = np.count_nonzero(~np.isnan(w96))
    return {"y_t": y[o], "y_t1": y[o - 1], "y_t2": y[o - 2], "y_t4": y[o - 4],
            "y_mean1h": np.nanmean(w4) if np.any(~np.isnan(w4)) else np.nan,
            "y_mean24h": np.nanmean(w96) if n96 >= 24 else np.nan}


class Candidate:
    def __init__(self, name, lag, booster=None, H=None, feats=None):
        self.name, self.lag, self.b, self.H, self.feats = name, lag, booster, H, feats

    def frame(self, df):
        f, _ = B2.frame_for(df, df["grid_W"] / 1e6, self.H, "grid")
        return f

    def predict_clean(self, df, y):
        """Forecast for every bin T (index-aligned with df); NaN where it can't be made."""
        if self.b is None:
            return np.r_[np.nan, y[:-1]]
        f = self.frame(df)
        p = self.b.predict(f[self.feats].to_numpy())
        out = np.full(len(y), np.nan)
        out[self.H:] = p[:-self.H]             # origin t -> target t + H
        ok = ~np.isnan(f["y_t"].to_numpy())
        out[self.H:][~ok[:-self.H]] = np.nan
        return out

    def predict_rows(self, Xclean, y_faulty, targets):
        """Forecasts for bins `targets` when the series is y_faulty (history features recomputed)."""
        if self.b is None:
            return y_faulty[targets - 1]
        origins = targets - self.H
        X = Xclean[origins].copy()
        cols = {c: i for i, c in enumerate(self.feats)}
        for r, o in enumerate(origins):
            for k, v in lag_feats(y_faulty, o).items():
                X[r, cols[k]] = v
        return self.b.predict(X)


def fit_limits(resid, hours, mask):
    m_h, l_h = np.full(24, np.nan), np.full(24, np.nan)
    for h in range(24):
        r = resid[mask & (hours == h)]
        r = r[~np.isnan(r)]
        m_h[h] = np.median(r)
        l_h[h] = max(K * 1.4826 * np.median(np.abs(r - m_h[h])), FLOOR_MW)
    return m_h, l_h


def main():
    df = api_frame.build()
    y = (df["grid_W"] / 1e6).to_numpy()
    idx = df.index
    hours = (idx - pd.Timedelta(minutes=15)).hour.to_numpy()   # IST hour the bin (t-15, t] lies in
    months = idx.month.to_numpy()
    week = ((idx - idx[0]).days // 7) % 2 == 0
    day = (hours >= 8) & (hours < 16)
    cands = [Candidate("persistence", 1),
             Candidate("lgbm_15min", 1, train_15min(), 1, feats_1h()),
             Candidate("lgbm_1h_lagged", 4, lgb.Booster(model_file=str(HERE / "models" / "grid_1h_lgbm.txt")), 4,
                       feats_1h())]
    rng = np.random.default_rng(0)
    res = {"data": f"API {idx[0]} .. {idx[-1]} IST, {len(idx)} bins", "floor_MW": FLOOR_MW, "K": K, "candidates": {}}
    n_all = np.arange(len(y))
    valid_any = ~np.isnan(y)
    starts = rng.choice(np.where(valid_any & (n_all > 700) & (n_all < len(y) - 8))[0], 3000, replace=False)
    P = {}   # per candidate: clean forecast, robust stats per bin (cross-fitted), forecasts under 1 h faults
    for c in cands:
        fc = c.predict_clean(df, y)
        resid = y - fc
        valid = ~np.isnan(resid)
        med, mad = np.empty(len(y)), np.empty(len(y))     # hour median / scaled MAD from the OTHER half of the weeks
        for tr in (week, ~week):
            for h in range(24):
                r = resid[tr & valid & (hours == h)]
                te = ~tr & (hours == h)
                med[te] = np.median(r)
                mad[te] = 1.4826 * np.median(np.abs(r - np.median(r)))
        f = c.frame(df) if c.b is not None else None
        Xc = f[c.feats].to_numpy() if f is not None else None
        fault = {}
        for k, mult in FAULTS.items():
            pr = np.empty((len(starts), 4))
            for i, s0 in enumerate(starts):
                yf = y.copy()
                yf[s0:s0 + 4] *= mult
                pr[i] = c.predict_rows(Xc, yf, np.arange(s0, s0 + 4))
            fault[k] = pr
        P[c.name] = dict(fc=fc, resid=resid, valid=valid, med=med, mad=mad, fault=fault)

    T = starts[:, None] + np.arange(4)[None, :]

    def hits(name, Kc):
        """(flags on clean data, {fault: hits [starts x 4], single: hits on all bins})"""
        d = P[name]
        lim = np.maximum(Kc * d["mad"], FLOOR_MW)
        flag = d["valid"] & (np.abs(d["resid"] - d["med"]) > lim)
        out = {}
        for k, mult in FAULTS.items():
            out[f"1h_{k}"] = np.abs(y[T] * mult - d["fault"][k] - d["med"][T]) > lim[T]
            out[f"single_{k}"] = d["valid"] & (np.abs(y * mult - d["fc"] - d["med"]) > lim)
        return flag, out, lim

    def summary(flag, out, valid, lim=None):
        r = {"false_flag_rate": float(flag[valid].mean()), "false_flag_rate_day_8_16": float(flag[valid & day].mean()),
             "false_flag_by_month": {int(m): round(float(flag[valid & (months == m)].mean()), 4) for m in np.unique(months)}}
        if lim is not None:
            r["limit_median_kW"] = float(np.median(lim[valid]) * 1000)
        for k in FAULTS:
            r[f"catch_single_{k}"] = float(out[f"single_{k}"][valid].mean())
            r[f"catch_1h_{k}_per_bin"] = [round(float(x), 3) for x in out[f"1h_{k}"].mean(0)]
            r[f"catch_1h_{k}_bins"] = float(out[f"1h_{k}"].mean())
            r[f"catch_1h_{k}_any"] = float(out[f"1h_{k}"].any(1).mean())
        return r

    def k_for(name, target, valid):
        lo, hi = 0.5, 30.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if hits(name, mid)[0][valid].mean() > target:
                lo = mid
            else:
                hi = mid
        return hi

    common = np.logical_and.reduce([P[c.name]["valid"] for c in cands])
    TARGET = 0.02
    for c in cands:
        d = P[c.name]
        r = {"R2_api": float(1 - np.nansum(d["resid"][common] ** 2) / np.sum((y[common] - y[common].mean()) ** 2)),
             "MAE_kW": float(np.mean(np.abs(d["resid"][common])) * 1000), "n_common": int(common.sum())}
        f0, o0, l0 = hits(c.name, K)
        r["at_K4"] = summary(f0, o0, common, l0)
        kc = k_for(c.name, TARGET, common)
        f1, o1, l1 = hits(c.name, kc)
        r["at_2pct"] = dict(K=round(kc, 3), **summary(f1, o1, common, l1))
        res["candidates"][c.name] = r
        log(f"{c.name:15s} R2 {r['R2_api']:.3f} MAE {r['MAE_kW']:5.1f} | K=4: false {r['at_K4']['false_flag_rate']:.2%} "
            f"| 2 %: K {kc:.2f} single -40% {r['at_2pct']['catch_single_-40%']:.0%} 1h -40% bins "
            f"{r['at_2pct']['catch_1h_-40%_per_bin']} any {r['at_2pct']['catch_1h_-40%_any']:.0%}")
    # combined: flag if either the 15-min LightGBM or the lagged 1 h LightGBM flags; one K scale each, chosen so the
    # union flags 2 % (both at the same false-flag share on their own)
    a, b = "lgbm_15min", "lgbm_1h_lagged"
    lo, hi = 0.0005, TARGET
    for _ in range(30):
        mid = (lo + hi) / 2
        ka, kb = k_for(a, mid, common), k_for(b, mid, common)
        u = (hits(a, ka)[0] | hits(b, kb)[0])[common].mean()
        lo, hi = (mid, hi) if u < TARGET else (lo, mid)
    ka, kb = k_for(a, lo, common), k_for(b, lo, common)
    fa, oa, _ = hits(a, ka)
    fb, ob, _ = hits(b, kb)
    r = dict(K_15min=round(ka, 3), K_1h_lagged=round(kb, 3), each_alone_false=round(lo, 4),
             **summary(fa | fb, {k: oa[k] | ob[k] for k in oa}, common))
    res["candidates"]["either (15 min or 1 h lagged)"] = {"at_2pct": r}
    log(f"either           2 %: K {ka:.2f}/{kb:.2f} single -40% {r['catch_single_-40%']:.0%} 1h -40% bins "
        f"{r['catch_1h_-40%_per_bin']} any {r['catch_1h_-40%_any']:.0%}")
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(res, open(HERE / "results" / "d1_detector_api.json", "w"), indent=1)
    pc = lambda v: " ".join(f"{x:.0%}" for x in v)
    rows = ["| Candidate | R² (API) | MAE kW | False flags at K = 4 | K for 2 % false | −40 % single bin | −40 % 1 h: per bin (any) | +20 % single | +20 % 1 h: per bin (any) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n_, r in res["candidates"].items():
        q = r["at_2pct"]
        kk = q["K"] if "K" in q else f"{q['K_15min']} / {q['K_1h_lagged']}"
        rows.append(f"| {n_} | {r.get('R2_api', float('nan')):.3f} | {r.get('MAE_kW', float('nan')):.1f} | "
                    f"{r['at_K4']['false_flag_rate']:.2%} | " if "at_K4" in r else f"| {n_} | – | – | – | ")
        rows[-1] += (f"{kk} | {q['catch_single_-40%']:.0%} | {pc(q['catch_1h_-40%_per_bin'])} ({q['catch_1h_-40%_any']:.0%}) | "
                     f"{q['catch_single_+20%']:.0%} | {pc(q['catch_1h_+20%_per_bin'])} ({q['catch_1h_+20%_any']:.0%}) |")
    (HERE / "results" / "d1_detector_api.md").write_text(
        "# Item 31: detector choice on API data (27 Nov)\n\nBuilt by [d1_detector_api.py](../d1_detector_api.py); "
        f"{res['data']}. Limits per IST hour (median ± max(K × 1.4826 × MAD, 17.7 kW)), 2-fold cross-fit by alternate "
        "weeks; catch rates at the K that gives 2 % false flags (columns after 'K'); 3,000 random fault starts.\n\n"
        + "\n".join(rows) + "\n")
    log("saved results/d1_detector_api.{json,md}")


if __name__ == "__main__":
    main()
