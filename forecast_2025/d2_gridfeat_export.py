"""Reference for the live grid feature builder (27 Nov; STATUS item 16): the grid LightGBM's input rows and predictions
on the whole API history, built by the TRAINING code path (api_frame.py + b2 frame_for), for
qidk_export/dashboard/scripts/gridfeat_parity.ts to compare against gridfeat.ts + lgbm.ts on the same raw readings.

  python3 forecast_2025/d2_gridfeat_export.py   -> datasets/api_2026/parity/ (ignored by git; ~20 MB)
"""
import json, sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import api_frame  # noqa: E402
import b2_lgbm_feature_test as B2  # noqa: E402

OUT = api_frame.API / "parity"


def main():
    OUT.mkdir(exist_ok=True)
    df = api_frame.build(refresh=True)
    wcols = [c for c in df.columns if c.startswith(("fc15_", "fc_", "d1_", "anom_"))]
    w = df[wcols].astype(float)
    weather = {t.strftime("%Y-%m-%d %H:%M"): {c: (None if np.isnan(v) else float(v)) for c, v in zip(wcols, row)}
               for t, row in zip(w.index, w.to_numpy())}
    json.dump(weather, open(OUT / "weather.json", "w"))
    info = {"end0_ist": df.index[0].strftime("%Y-%m-%d %H:%M"), "n": len(df)}
    for hname, H in (("1h", 4), ("24h", 96)):
        feats = [f["name"] for f in json.load(open(HERE / "models" / f"grid_{hname}_lgbm.json"))["features"]]
        f, _ = B2.frame_for(df, df["grid_W"] / 1e6, H, "grid")
        X = f[feats].to_numpy(float)
        p = lgb.Booster(model_file=str(HERE / "models" / f"grid_{hname}_lgbm.txt")).predict(X)
        X.astype("<f8").tofile(OUT / f"X_{hname}.f64")
        p.astype("<f8").tofile(OUT / f"pred_{hname}.f64")
        info[hname] = {"H": H, "features": feats}
    json.dump(info, open(OUT / "info.json", "w"), indent=1)
    print("wrote", OUT, info["n"], "origins from", info["end0_ist"])


if __name__ == "__main__":
    main()
