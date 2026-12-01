"""Grid LightGBM -> ONNX tree ensemble (ai.onnx.ml TreeEnsembleRegressor) for ONNX Runtime on the board CPU (21 Nov).

The like-for-like CPU reference for C2 (trees on the HTP): the same models/grid_<h>_lgbm.txt, timed on the board with
benchmark_qidk's ort_bench (ONNX Runtime 1.20 for Android), as the 11 Nov benchmark did for the team LightGBM.
Needs onnxmltools (not in env/requirements-main.txt; a venv with --system-site-packages + `pip install onnxmltools`).

  <venv>/bin/python forecast_2025/b6_grid_lgbm_onnx.py
-> models/grid_<h>_lgbm.onnx (input "input" [1, F] raw features, NaN allowed), trees_npu/grid_<h>_row0.raw (one test row)
   parity vs LightGBM on every test row -> models/grid_<h>_lgbm.json["onnx"]
"""
import json, sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2_lgbm_feature_test as B2   # noqa: E402

df = pd.read_parquet(B2.DATA / "data_15min.parquet")
for hname, H in (("1h", 4), ("24h", 96)):
    mj = HERE / "models" / f"grid_{hname}_lgbm.json"
    meta = json.load(open(mj))
    feats = [f["name"] for f in meta["features"]]
    b = lgb.Booster(model_file=str(HERE / "models" / f"grid_{hname}_lgbm.txt"))
    onx = convert_lightgbm(b, initial_types=[("input", FloatTensorType([1, len(feats)]))], target_opset=15,
                           zipmap=False)
    out = HERE / "models" / f"grid_{hname}_lgbm.onnx"
    out.write_bytes(onx.SerializeToString())
    f, _ = B2.build(df, "grid", H)
    te = (f["split"] == "test") & f["eval"]
    X = f.loc[te, feats].to_numpy(np.float32)
    ref = b.predict(X.astype(float))
    s = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = np.array([s.run(None, {"input": X[i:i + 1]})[0].ravel()[0] for i in range(len(X))])
    d = np.abs(got - ref)
    X[:1].tofile(HERE / "trees_npu" / f"grid_{hname}_row0.raw")
    meta["onnx"] = {"file": out.name, "max_abs_diff_vs_lightgbm_MW": float(d.max()),
                    "rows_diff_over_1e-4_MW": int((d > 1e-4).sum()), "test_rows": int(len(X)),
                    "note": "float32 inputs; differences are float32 threshold ties"}
    json.dump(meta, open(mj, "w"), indent=1)
    print(hname, out.name, f"{out.stat().st_size / 1e6:.2f} MB", meta["onnx"], flush=True)
