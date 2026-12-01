"""C3 (27 Nov): the grid LightGBM trees on the HTP as a LIVE shadow model, with no change to the board's C++ server.

nz_dashboard's /api/run takes one input of 96 x n float32 and returns the first output (registry line `<id> <n> <dir>`).
The C2 graph (c2_trees_npu.py) has two inputs (x, m) and two outputs (pred, leaves), so here the same graph is wrapped:
  input  p [1, 96]: p[0:F] = normalised features (NaN -> normalised raw 0), p[F:2F] = NaN mask, rest 0
  Slice -> x, m; the C2 nodes unchanged; output "pred" [1, 1] only (MW, SB00 grid at T + 1 h)
and registered with n = 1. FP16 on the HTP (C2: matches LightGBM, R2 0.9302 vs 0.9303), FP32 on the CPU as the
fallback slot. Experimental, shadow only: the deployed grid forecaster is the same trees on the CPU (lgbm.ts).

  python3 forecast_2025/c3_trees_packed.py [1h|24h]
-> forecast_2025/trees_npu/grid_<h>_packed/  grid_<h>_lgbm_packed.onnx, libw8a16.so (= FP16 HTP build; the slot
   name nz_dashboard expects), libfp32.so (CPU), meta.json (feature order, lo, hi), test_rows.f32 + test_pred.f64
"""
import json, os, subprocess, sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
sys.path.insert(0, str(HERE))
import c2_trees_npu as C2  # noqa: E402

IMAGE = os.environ.get("IMAGE", "qairt-fixed:2.47")
P = 96


def pack(xn, m):
    F = xn.shape[1]
    out = np.zeros((len(xn), P), np.float32)
    out[:, :F], out[:, F:2 * F] = xn, m
    return out


def build_packed(c2_onnx, F, path):
    m = onnx.load(c2_onnx)
    g = m.graph
    inits = list(g.initializer) + [numpy_helper.from_array(np.array(v, np.int64), n) for n, v in
                                   [("s0", [0]), ("sF", [F]), ("s2F", [2 * F]), ("ax", [1])]]
    N = helper.make_node
    nodes = [N("Slice", ["p", "s0", "sF", "ax"], ["x"]), N("Slice", ["p", "sF", "s2F", "ax"], ["m"])] + list(g.node)
    # drop the "leaves" output (still an intermediate of pred)
    ng = helper.make_graph(nodes, "grid_lgbm_packed", [helper.make_tensor_value_info("p", TensorProto.FLOAT, [1, P])],
                           [helper.make_tensor_value_info("pred", TensorProto.FLOAT, [1, 1])], inits)
    nm = helper.make_model(ng, opset_imports=[helper.make_opsetid("", 13)])
    nm.ir_version = 8
    onnx.checker.check_model(nm)
    onnx.save(nm, path)


def main(hname="1h"):
    s = C2.setup(hname, "lgb")
    F = len(s["feats"])
    W = HERE / "trees_npu" / f"grid_{hname}_packed"
    W.mkdir(parents=True, exist_ok=True)
    c2_onnx = HERE / "trees_npu" / f"grid_{hname}_lgb" / f"grid_{hname}_lgbm_gemm.onnx"
    path = W / f"grid_{hname}_lgbm_packed.onnx"
    build_packed(str(c2_onnx), F, str(path))
    rows = pack(s["xn"], s["m"])
    sess = ort.InferenceSession(str(path))
    p = np.array([sess.run(None, {"p": r[None]})[0][0, 0] for r in rows])
    d = np.abs(p - s["p_lgb"])
    print(f"{hname}: packed ONNX FP32 vs LightGBM on {len(rows)} test rows: max {d.max():.4f} MW, "
          f"{(d > 1e-3).mean():.1%} rows > 1 kW (float32 threshold ties, as C2)", flush=True)
    rows[:200].tofile(W / "test_rows.f32")
    s["p_lgb"][:200].astype(np.float64).tofile(W / "test_pred.f64")
    json.dump({"id": f"grid_{hname}_lgbm_npu", "horizon": hname, "packed_len": P, "F": F, "features": s["feats"],
               "lo": s["lo"].tolist(), "hi": s["hi"].tolist(), "units": "MW (SB00 gd_power)",
               "variants": {"aimet_w8a16": "FP16 on the HTP (slot name kept for nz_dashboard)", "fp32": "FP32 on the CPU"},
               "made_by": "c3_trees_packed.py"}, open(W / "meta.json", "w"), indent=1)
    rel = W.relative_to(FINAL)
    cmd = f"""
source /usr/venv/bin/activate; source $QAIRT_SDK_ROOT/bin/envsetup.sh >/dev/null
set -eo pipefail
export PATH=$ANDROID_NDK_ROOT:$PATH
cd /local/{rel}
for V in fp16 fp32; do
  FL=""; [ $V = fp16 ] && FL="--float_bitwidth 16"
  qnn-onnx-converter --input_network grid_{hname}_lgbm_packed.onnx --input_dim p 1,{P} --no_simplification \
     --preserve_io layout $FL --output_path $V.cpp > conv_$V.log 2>&1
  qnn-model-lib-generator -c $V.cpp -b $V.bin -o lib_$V -t aarch64-android > libgen_$V.log 2>&1
done
cp lib_fp16/aarch64-android/libfp16.so libw8a16.so
cp lib_fp32/aarch64-android/libfp32.so libfp32.so
echo built
"""
    r = subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                        "-v", f"{FINAL}:/local:z", IMAGE, "bash", "-c", cmd], capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-2000:], flush=True)
    if r.returncode:
        sys.exit(r.returncode)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1h")
