"""C2 (STATUS item 8): can the grid LightGBM trees themselves run on the HTP? Feasibility on the x86 HTP emulator.

The trees are turned into dense tensor ops (the "GEMM" strategy from Hummingbird, written out here so the graph is
shaped for the QNN quantizer instead of needing hummingbird-ml + torch):

  host:  xn = (x - lo) / (hi - lo) per feature (train-split range), NaN -> 0;  m = isnan(x)     [1, F] each
  A   = Gemm(xn, W1, bias = -tn)        W1 one-hot feature selector [F, I], tn = normalised thresholds (32-bit bias,
                                        so thresholds aren't squeezed into 8-bit weights)
  cmp = A <= 0                          LightGBM's "x <= threshold" -> go left
  mn  = m @ (W1 * nan_node)             1 where the node's feature is NaN and the node has missing_type NaN
  B   = cmp + mn * (dl - cmp)           NaN goes to the node's default side at missing_type NaN nodes (see NOTE)
  C   = B[T,1,62] @ W2[T,62,63]         W2 = +1 left ancestor, -1 right ancestor
  ind = C > D - 0.5                     D = number of left ancestors: leaf reached iff all its ancestors agree
  out "leaves" = ind [1, T*63];  out "pred" = ReduceSum(Gemm(ind, Vblk))   Vblk block-diagonal [T*63, T] so per-row
                                        quantization gives each tree's leaf values their own 8-bit scale

NOTE missing_type None: LightGBM maps NaN to 0 in raw units; the host's 0 is in normalised units, so for those nodes
the host instead feeds xn = (0 - lo) / (hi - lo). Done by filling NaN with the normalised raw zero, and m marks NaN.

Checks, per horizon: (1) numpy reference of the graph maths == lgb predict (float64); (2) ONNX Runtime FP32 graph vs
LightGBM; (3) in the qairt-fixed:2.47 container: W8A16 per-tensor, W8A16 per-row, FP16 -> x86 HTP emulator. Scores:
share of rows with any leaf changed vs LightGBM, trees changed per row, max |pred - lgb|, R2 vs truth (pure NPU pred,
and NPU leaves summed exactly on the host).

  python3 forecast_2025/c2_trees_npu.py [1h|24h|both] [N_TEST (0 = all, default)] [N_CAL (500)] [lgb,mid]
Thresholds: 'lgb' = LightGBM's own (only the +-1e-35 zero splits moved; exact in float64), 'mid' = all moved to the
midpoint of neighbouring train+val values (widest margin).
Results -> forecast_2025/trees_npu/grid_<h>_<mode>.npu.json; work files in forecast_2025/trees_npu/grid_<h>_<mode>/.
"""
import json, os, subprocess, sys, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
sys.path.insert(0, str(HERE))
import b2_lgbm_feature_test as B2   # noqa: E402

IMAGE = os.environ.get("IMAGE", "qairt-fixed:2.47")
OUT = HERE / "trees_npu"
H_OF = {"1h": 4, "24h": 96}


# ---------------------------------------------------------------- trees -> tensors
def zero_threshold(t, vals):
    """LightGBM splits 'exactly 0 vs not' with thresholds of +-1e-35 (kZeroThreshold). After scaling (and in any
    quantised / FP16 graph) that gap vanishes, so move the threshold to the midpoint between 0 and the nearest training
    value on the far side: same decision for every value that occurs, and the widest margin. vals: sorted unique train
    values of the feature, with 0 added (NaN acts as 0 at missing_type None nodes)."""
    if t < 0:
        neg = vals[vals < 0]
        return neg[-1] / 2 if len(neg) else -1.0
    pos = vals[vals > 0]
    return pos[0] / 2 if len(pos) else 1.0


def tree_tensors(booster, lo, hi, Xtr, mid=False):
    """mid=True: every threshold moved to the midpoint of the neighbouring known values (Xtr rows) for the widest
    margin; same decision for every known value, may differ for unseen values in the gap."""
    uniq = [np.union1d(np.unique(c[~np.isnan(c)]), [0.0]) for c in Xtr.T]
    d = booster.dump_model()
    trees = d["tree_info"]
    T, F = len(trees), len(lo)
    NI, NL = 62, 63
    W1 = np.zeros((F, T * NI)); tn = np.zeros(T * NI); dl = np.zeros(T * NI); nan_node = np.zeros(T * NI)
    W2 = np.zeros((T, NI, NL)); D = np.zeros((T, NL)); V = np.zeros((T, NL))
    for t, tr in enumerate(trees):
        def walk(n, path):
            if "leaf_index" in n:
                li = n["leaf_index"]; V[t, li] = n["leaf_value"]
                for node, left in path:
                    W2[t, node, li] = 1 if left else -1
                    D[t, li] += left
                return
            j = n["split_index"]; g = t * NI + j; f = n["split_feature"]
            assert n["decision_type"] == "<=" and n["missing_type"] in ("None", "NaN")
            W1[f, g] = 1
            thr = n["threshold"]
            if mid:
                v = uniq[f]; t0 = (0.0 if thr > 0 else -1e-300) if abs(thr) < 1e-30 else thr
                a, c = v[v <= t0], v[v > t0]
                if len(a) and len(c):
                    thr = (a[-1] + c[0]) / 2
                elif abs(thr) < 1e-30:
                    thr = zero_threshold(thr, uniq[f])
            elif abs(thr) < 1e-30:
                thr = zero_threshold(thr, uniq[f])
            tn[g] = (thr - lo[f]) / (hi[f] - lo[f])
            dl[g] = float(n["default_left"]); nan_node[g] = float(n["missing_type"] == "NaN")
            walk(n["left_child"], path + [(j, True)]); walk(n["right_child"], path + [(j, False)])
        walk(tr["tree_structure"], [])
        assert tr["num_leaves"] == NL, "graph assumes full 63-leaf trees"
    return dict(T=T, F=F, NI=NI, NL=NL, W1=W1, tn=tn, dl=dl, nan_node=nan_node, W2=W2, D=D, V=V)


def host_inputs(X, lo, hi):
    """Normalised features with NaN -> normalised raw 0 (LightGBM's missing_type None), and the NaN mask."""
    m = np.isnan(X)
    xn = (np.where(m, 0.0, X) - lo) / (hi - lo)
    return xn, m.astype(float)


def reference(tt, xn, m, chunk=512):
    """The graph's maths in float64 numpy, in row chunks (memory). Returns (pred, leaf one-hot [N, T, NL] as uint8)."""
    ps, inds = [], []
    for s in range(0, len(xn), chunk):
        p, ind = _reference(tt, xn[s:s + chunk], m[s:s + chunk])
        ps.append(p); inds.append(ind.astype(np.uint8))
    return np.concatenate(ps), np.concatenate(inds)


def _reference(tt, xn, m):
    A = xn @ tt["W1"] - tt["tn"]
    cmp = (A <= 0).astype(float)
    mn = m @ (tt["W1"] * tt["nan_node"])
    B = cmp + mn * (tt["dl"] - cmp)
    C = np.einsum("nti,til->ntl", B.reshape(len(xn), tt["T"], tt["NI"]), tt["W2"])
    ind = (C > tt["D"] - 0.5).astype(float)
    return np.einsum("ntl,tl->n", ind, tt["V"]), ind


def lgb_leaves(booster, X, tt):
    li = booster.predict(X, pred_leaf=True).astype(int)            # [N, T]
    oh = np.zeros((len(X), tt["T"], tt["NL"]), np.uint8); np.put_along_axis(oh, li[:, :, None], 1, axis=2)
    return oh


# ---------------------------------------------------------------- ONNX graph
def build_onnx(tt, path):
    T, F, NI, NL = tt["T"], tt["F"], tt["NI"], tt["NL"]
    f32 = lambda a: np.asarray(a, np.float32)
    Vblk = np.zeros((T * NL, T), np.float32)
    for t in range(T):
        Vblk[t * NL:(t + 1) * NL, t] = tt["V"][t]
    inits = [numpy_helper.from_array(f32(a), n) for n, a in [
        ("W1", tt["W1"]), ("negT", -tt["tn"]), ("W1nan", tt["W1"] * tt["nan_node"]), ("dl", tt["dl"][None]),
        ("zero", np.zeros((1, 1))), ("W2", tt["W2"]), ("Dm", (tt["D"] - 0.5)[:, None, :]), ("Vblk", Vblk)]]
    inits += [numpy_helper.from_array(np.array(s, np.int64), n) for n, s in
              [("shpB", [T, 1, NI]), ("shpL", [1, T * NL]), ("ax1", [1])]]
    N = helper.make_node
    nodes = [
        N("Gemm", ["x", "W1", "negT"], ["A"]),
        N("LessOrEqual", ["A", "zero"], ["cmp_b"]), N("Cast", ["cmp_b"], ["cmp"], to=TensorProto.FLOAT),
        N("MatMul", ["m", "W1nan"], ["mn"]),
        N("Sub", ["dl", "cmp"], ["dlc"]), N("Mul", ["mn", "dlc"], ["mdl"]), N("Add", ["cmp", "mdl"], ["B"]),
        N("Reshape", ["B", "shpB"], ["B3"]), N("MatMul", ["B3", "W2"], ["C"]),
        N("Sub", ["C", "Dm"], ["Cd"]), N("Greater", ["Cd", "zero"], ["ind_b"]),
        N("Cast", ["ind_b"], ["ind"], to=TensorProto.FLOAT),
        N("Reshape", ["ind", "shpL"], ["leaves"]),
        N("Gemm", ["leaves", "Vblk"], ["per_tree"]),
        N("ReduceSum", ["per_tree", "ax1"], ["pred"], keepdims=1),
    ]
    g = helper.make_graph(nodes, "grid_lgbm_gemm",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, F]),
                           helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, F])],
                          [helper.make_tensor_value_info("pred", TensorProto.FLOAT, [1, 1]),
                           helper.make_tensor_value_info("leaves", TensorProto.FLOAT, [1, T * NL])], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return Vblk


# ---------------------------------------------------------------- emulator
VARIANTS = {
    "w8a16_pertensor": "--input_list {cal} --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32",
    "w8a16_perrow": "--input_list {cal} --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32 "
                    "--use_per_row_quantization --enable_per_row_quantized_bias",
    "fp16": "--float_bitwidth 16",
}


def write_raw(work, sub, xn, m):
    d = work / sub; d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.raw"):
        f.unlink()
    lines = []
    for i in range(len(xn)):
        px, pm = d / f"x_{i:05d}.raw", d / f"m_{i:05d}.raw"
        xn[i:i + 1].astype(np.float32).tofile(px); m[i:i + 1].astype(np.float32).tofile(pm)
        rel = lambda p: "/local/" + str(p.relative_to(FINAL))
        lines.append(f"x:={rel(px)} m:={rel(pm)}")
    (work / f"{sub}.txt").write_text("\n".join(lines) + "\n")


def run_container(work, onnx_path, F):
    rel = lambda p: "/local/" + str(Path(p).relative_to(FINAL))
    parts = []
    for V, flags in VARIANTS.items():
        fl = flags.format(cal=rel(work / "raw_cal.txt"))
        parts.append(f"""
rm -rf out_{V} lib_{V}; echo "== {V}"
if qnn-onnx-converter --input_network {rel(onnx_path)} --input_dim x 1,{F} --input_dim m 1,{F} --no_simplification --preserve_io layout \\
     {fl} --output_path {V}.cpp > conv_{V}.log 2>&1 \\
 && qnn-model-lib-generator -c {V}.cpp -b {V}.bin -o lib_{V} -t x86_64-linux-clang > libgen_{V}.log 2>&1; then
  s=$(date +%s%N)
  if qnn-net-run --backend $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so --model lib_{V}/x86_64-linux-clang/lib{V}.so \\
       --input_list {rel(work / 'raw_test.txt')} --output_dir out_{V} > run_{V}.log 2>&1; then
    echo "{V} ran $(( ($(date +%s%N) - s) / 1000000 )) ms"
  else echo "{V} RUN FAILED"; tail -5 run_{V}.log; fi
else echo "{V} BUILD FAILED"; tail -5 conv_{V}.log; tail -5 libgen_{V}.log 2>/dev/null; fi""")
    script = ("source /usr/venv/bin/activate; source $QAIRT_SDK_ROOT/bin/envsetup.sh >/dev/null\n"
              f"cd {rel(work)}\n" + "\n".join(parts))
    r = subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                        "-v", f"{FINAL}:/local:z", IMAGE, "bash", "-c", script], capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
    return r.stdout


def op_summary(work, V):
    """Op types in the converted graph (from the generated .cpp)."""
    p = work / f"{V}.cpp"
    if not p.exists():
        return None
    import re
    ops = re.findall(r'"(\w+)",\s*// Qnn Node Type', p.read_text())
    from collections import Counter
    return dict(Counter(ops))


# ---------------------------------------------------------------- main
def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def setup(hname, mode):
    """Model, data, tensors and the test rows' reference answers for one horizon and threshold mode."""
    H = H_OF[hname]
    meta = json.load(open(HERE / "models" / f"grid_{hname}_lgbm.json"))
    feats = [f["name"] for f in meta["features"]]
    booster = lgb.Booster(model_file=str(HERE / "models" / f"grid_{hname}_lgbm.txt"))
    df = pd.read_parquet(B2.DATA / "data_15min.parquet")
    f, _ = B2.build(df, "grid", H)
    tr = f["split"] == "train"
    te = (f["split"] == "test") & f["eval"]
    Xtr = f.loc[tr, feats].to_numpy(float)
    lo, hi = np.nanmin(Xtr, 0), np.nanmax(Xtr, 0)
    hi = np.where(hi > lo, hi, lo + 1)
    trv = tr | (f["split"] == "val")
    tt = tree_tensors(booster, lo, hi, f.loc[trv, feats].to_numpy(float) if mode == "mid" else Xtr, mid=mode == "mid")
    Xte, yte = f.loc[te, feats].to_numpy(float), f.loc[te, "target"].to_numpy(float)
    p_lgb = booster.predict(Xte)
    xn, m = host_inputs(Xte, lo, hi)
    L_lgb = lgb_leaves(booster, Xte, tt)
    return dict(f=f, feats=feats, tr=tr, lo=lo, hi=hi, tt=tt, yte=yte, p_lgb=p_lgb, xn=xn, m=m, L_lgb=L_lgb)


def score_outputs(outd, c, sel):
    """Score qnn-net-run outputs (Result_i/{pred,leaves}.raw, i over sel) against LightGBM and the truth."""
    tt, L_lgb, p_lgb, yte, m = c["tt"], c["L_lgb"], c["p_lgb"], c["yte"], c["m"]
    pp = np.array([np.fromfile(outd / f"Result_{i}" / "pred.raw", np.float32)[0] for i in range(len(sel))])
    ll = np.stack([np.fromfile(outd / f"Result_{i}" / "leaves.raw", np.float32) for i in range(len(sel))])
    ll = ll.reshape(len(sel), tt["T"], tt["NL"])
    hard = (ll > 0.5).astype(float)
    changed = (hard != L_lgb[sel]).any(axis=2)                     # [n, T] tree's leaf changed
    host_sum = np.einsum("ntl,tl->n", hard, tt["V"])
    res = {
        "status": "ok",
        "rows_any_leaf_changed": round(float(np.mean(changed.any(axis=1))), 4),
        "trees_changed_per_row_mean": round(float(changed.sum(axis=1).mean()), 3),
        "trees_changed_per_row_max": int(changed.sum(axis=1).max()),
        "trees_not_exactly_one_leaf": round(float(np.mean(hard.sum(axis=2) != 1)), 5),
        "pred_max_abs_diff_vs_lgb_MW": round(float(np.max(np.abs(pp - p_lgb[sel]))), 5),
        "pred_rmse_vs_lgb_MW": round(float(np.sqrt(np.mean((pp - p_lgb[sel]) ** 2))), 5),
        "R2_npu_pred": round(r2(yte[sel], pp), 4),
        "R2_npu_leaves_host_sum": round(r2(yte[sel], host_sum), 4),
        "R2_lgb_same_rows": round(r2(yte[sel], p_lgb[sel]), 4),
    }
    nanrows = m[sel].any(axis=1)
    if nanrows.any():
        res["rows_any_leaf_changed_nan_rows"] = round(float(np.mean(changed[nanrows].any(axis=1))), 4)
    return res, pp


def run(hname, n_test, n_cal, mode="lgb"):
    c = setup(hname, mode)
    f, feats, tr, lo, hi, tt = c["f"], c["feats"], c["tr"], c["lo"], c["hi"], c["tt"]
    yte, p_lgb, xn, m, L_lgb = c["yte"], c["p_lgb"], c["xn"], c["m"], c["L_lgb"]
    log = {"horizon": hname, "thresholds": mode, "trees": tt["T"], "features": tt["F"], "internal_nodes": tt["T"] * tt["NI"],
           "W2_entries": int(tt["W2"].size), "W1_entries": int(tt["W1"].size)}
    print(hname, log, flush=True)
    p_ref, ind_ref = reference(tt, xn, m)
    log["numpy_ref"] = {"max_abs_pred_diff": float(np.max(np.abs(p_ref - p_lgb))),
                        "rows_any_leaf_diff": float(np.mean((ind_ref != L_lgb).any(axis=(1, 2)))), "n": len(xn)}
    log["lgb_test_R2"] = round(r2(yte, p_lgb), 4)

    work = OUT / f"grid_{hname}_{mode}"; work.mkdir(parents=True, exist_ok=True)
    onnx_path = work / f"grid_{hname}_lgbm_gemm.onnx"
    build_onnx(tt, str(onnx_path))
    log["onnx_MB"] = round(onnx_path.stat().st_size / 2**20, 2)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    po, lo_ = [], []
    t0 = time.perf_counter()
    for i in range(len(xn)):
        a, b = sess.run(None, {"x": xn[i:i + 1].astype(np.float32), "m": m[i:i + 1].astype(np.float32)})
        po.append(a[0, 0]); lo_.append(b[0])
    ort_ms = (time.perf_counter() - t0) / len(xn) * 1e3
    po, lo_ = np.array(po), np.array(lo_).reshape(len(xn), tt["T"], tt["NL"])
    log["onnx_fp32"] = {"max_abs_pred_diff": float(np.max(np.abs(po - p_lgb))),
                        "rows_any_leaf_diff": float(np.mean((lo_ != L_lgb).any(axis=(1, 2)))),
                        "R2": round(r2(yte, po), 4), "ms_per_row_x86_ort": round(ort_ms, 3)}
    print(json.dumps(log, indent=1), flush=True)

    # emulator: test subset + calibration rows (train+val, NaN rows included as they occur)
    rng = np.random.default_rng(0)
    sel = np.arange(len(xn)) if n_test == 0 else np.sort(rng.choice(len(xn), min(n_test, len(xn)), replace=False))
    cal_ix = np.where(tr | (f["split"] == "val"))[0]
    cal_ix = rng.choice(cal_ix, n_cal, replace=False)
    xc, mc = host_inputs(f.iloc[cal_ix][feats].to_numpy(float), lo, hi)
    write_raw(work, "raw_test", xn[sel], m[sel]); write_raw(work, "raw_cal", xc, mc)
    stdout = run_container(work, onnx_path, tt["F"])
    log["emulator"] = {"test_rows": int(len(sel)), "cal_rows": n_cal}
    for V in VARIANTS:
        res = {"ops": op_summary(work, V)}
        outd = work / f"out_{V}"
        if not (outd / "Result_0").exists():
            res["status"] = "failed"
            for lg in (f"conv_{V}.log", f"libgen_{V}.log", f"run_{V}.log"):
                p = work / lg
                if p.exists():
                    tail = [l for l in p.read_text().splitlines() if "ERROR" in l.upper()][-5:]
                    if tail:
                        res[lg] = tail
            log["emulator"][V] = res
            continue
        res.update(score_outputs(outd, c, sel)[0])
        log["emulator"][V] = res
    log["emulator"]["stdout"] = stdout.strip().splitlines()[-12:]
    json.dump(log, open(OUT / f"grid_{hname}_{mode}.npu.json", "w"), indent=1)
    print(json.dumps(log["emulator"], indent=1), flush=True)
    return log


def score_board(hname, mode, V):
    """Score a board run of trees_npu/grid_<h>_<mode>_<V>_board (c2_trees_board.sh) and merge it into the json."""
    c = setup(hname, mode)
    B = OUT / f"grid_{hname}_{mode}_{V}_board"
    n = len([l for l in (B / "test_list.txt").read_text().splitlines() if l.strip()])
    res, pp = score_outputs(B / "device_out", c, np.arange(n))
    emu = OUT / f"grid_{hname}_{mode}" / f"out_{V}"
    if (emu / "Result_0").exists():
        pe = np.array([np.fromfile(emu / f"Result_{i}" / "pred.raw", np.float32)[0] for i in range(n)])
        res["pred_max_abs_diff_vs_emulator_MW"] = round(float(np.max(np.abs(pp - pe))), 6)
    j = OUT / f"grid_{hname}_{mode}.npu.json"
    log = json.load(open(j)) if j.exists() else {}
    log.setdefault("board", {})[V] = res
    json.dump(log, open(j, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "--board":          # python3 c2_trees_npu.py --board 1h lgb fp16
        score_board(a[2], a[3], a[4]); sys.exit()
    which = a[1] if len(a) > 1 else "both"
    n_test = int(a[2]) if len(a) > 2 else 0
    n_cal = int(a[3]) if len(a) > 3 else 500
    modes = a[4].split(",") if len(a) > 4 else ["lgb", "mid"]
    for h in (["1h", "24h"] if which == "both" else [which]):
        for mode in modes:
            run(h, n_test, n_cal, mode)
