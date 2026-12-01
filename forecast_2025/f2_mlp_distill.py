"""F2 (28 Nov; STATUS item 9): can a small dense network (MLP) stand in for the grid LightGBM? Sizes x training targets.

Input: exactly the packed vector the live NPU trees take (c3_trees_packed.py): p[96] = normalised features
(c2_trees_npu.host_inputs: train-split min/max, NaN -> normalised raw 0) | NaN mask | zeros. So any of these MLPs
could replace grid_1h_lgbm_npu on the board with no server change.
Students: 2-layer ReLU MLPs of width 16 / 32 / 64 / 128 / 256, and 3 x 256. Training targets:
  truth        the real SB00 value (an MLP trained on its own; the control)
  distil       the teacher's (grid_<h>_lgbm.txt) predictions on the train rows
  distil+jit   the teacher's predictions on train rows jittered every epoch (Gaussian, 0.03 of the range on the
               non-binary features; binary/one-hot-like features and the mask kept) -- the teacher labels new inputs
Early stopping on val MSE against the TRUTH (all modes, so they are judged on the same thing). AdamW, batch 512.
Scored: 2025 blocked test rows (as b6_grid_lgbm_export.py: target known, y_t and y_yday known), R² vs truth and
agreement with the teacher (R² of student vs teacher); API replay (api_frame, 2026): R² vs truth on every origin
with a target and y_t, teacher scored on the same rows.

  python3 forecast_2025/f2_mlp_distill.py [--h 1h|24h|both] [--seeds N]
-> results/f2_mlp_distill.json, results/f2_mlp_distill.md
"""
import argparse, json, sys, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import api_frame  # noqa: E402
import b2_lgbm_feature_test as B2  # noqa: E402
import c2_trees_npu as C2  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZES = [("16x16", [16, 16]), ("32x32", [32, 32]), ("64x64", [64, 64]), ("128x128", [128, 128]),
         ("256x256", [256, 256]), ("256x256x256", [256, 256, 256])]
MODES = ["truth", "distil", "distil+jit"]
OUT = HERE / "results" / "f2_mlp_distill.json"
log = lambda *a: print(*a, flush=True)


def mlp(widths):
    layers, a = [], 96
    for w in widths:
        layers += [nn.Linear(a, w), nn.ReLU()]; a = w
    layers.append(nn.Linear(a, 1))
    return nn.Sequential(*layers)


def pack(X, lo, hi):
    xn, m = C2.host_inputs(X, lo, hi)
    p = np.zeros((len(X), 96), np.float32)
    F = X.shape[1]
    p[:, :F], p[:, F:2 * F] = xn, m
    return p


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def fit(widths, Ptr, ytr, Pva, yva, jit_cols, teacher_fn, seed, mode):
    torch.manual_seed(seed); np.random.seed(seed)
    net = mlp(widths).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    Xt = torch.tensor(Ptr, device=DEV); Yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    Xv = torch.tensor(Pva, device=DEV); Yv = torch.tensor(yva, dtype=torch.float32, device=DEV)
    jc = torch.tensor(jit_cols, device=DEV)
    best, state, bad = np.inf, None, 0
    for ep in range(400):
        net.train()
        X, Y = Xt, Yt
        if mode == "distil+jit":                                  # new inputs each epoch, labelled by the teacher
            X = Xt.clone()
            X[:, jc] += 0.03 * torch.randn(len(X), len(jc), device=DEV)
            Y = torch.tensor(teacher_fn(X.cpu().numpy()), dtype=torch.float32, device=DEV)
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = ((net(X[b]).squeeze(1) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xv).squeeze(1) - Yv) ** 2).mean())
        sched.step(v)
        if v < best - 1e-7:
            best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 25:
                break
    net.load_state_dict(state)
    net.eval()
    return net, ep + 1


def predict(net, P):
    with torch.no_grad():
        return net(torch.tensor(P, device=DEV)).squeeze(1).cpu().numpy().astype(float)


def run_h(hname, seeds):
    H = {"1h": 4, "24h": 96}[hname]
    feats = [f["name"] for f in json.load(open(HERE / "models" / f"grid_{hname}_lgbm.json"))["features"]]
    teacher = lgb.Booster(model_file=str(HERE / "models" / f"grid_{hname}_lgbm.txt"))
    df = pd.read_parquet(B2.DATA / "data_15min.parquet")
    f, _ = B2.build(df, "grid", H)
    tr, va, te = (f["split"] == s for s in ("train", "val", "test"))
    te = te & f["eval"]
    Xtr, Xva, Xte = (f.loc[m, feats].to_numpy(float) for m in (tr, va, te))
    ytr, yva, yte = (f.loc[m, "target"].to_numpy(float) for m in (tr, va, te))
    lo, hi = np.nanmin(Xtr, 0), np.nanmax(Xtr, 0)
    hi = np.where(hi > lo, hi, lo + 1)
    Ptr, Pva, Pte = pack(Xtr, lo, hi), pack(Xva, lo, hi), pack(Xte, lo, hi)
    F = len(feats)
    binary = [j for j in range(F) if set(np.unique(Xtr[:, j][~np.isnan(Xtr[:, j])])) <= {0.0, 1.0}]
    jit_cols = [j for j in range(F) if j not in binary]

    def teacher_fn(P):                                           # packed -> raw features -> teacher
        xn, m = P[:, :F].astype(float), P[:, F:2 * F] > 0.5
        X = xn * (hi - lo) + lo
        X[m] = np.nan
        return teacher.predict(X)

    t_tr, t_te = teacher.predict(Xtr), teacher.predict(Xte)
    # API replay (2026), every origin with a target and a current value
    adf = api_frame.build()
    af, _ = B2.frame_for(adf, adf["grid_W"] / 1e6, H, "grid")
    am = af["target"].notna() & af["y_t"].notna()
    Xapi, yapi = af.loc[am, feats].to_numpy(float), af.loc[am, "target"].to_numpy(float)
    Papi, t_api = pack(Xapi, lo, hi), teacher.predict(Xapi)
    res = {"horizon": hname, "features": F, "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
           "api": int(am.sum())}, "jittered_features": [feats[j] for j in jit_cols],
           "teacher": {"rounds": teacher.num_trees(), "R2_test": r2(yte, t_te), "R2_api": r2(yapi, t_api)},
           "students": {}}
    log(f"[grid {hname}] teacher test R2 {res['teacher']['R2_test']:.4f}, API R2 {res['teacher']['R2_api']:.4f}; "
        f"rows {res['rows']}")
    for sname, widths in SIZES:
        for mode in MODES:
            y_fit = {"truth": ytr, "distil": t_tr, "distil+jit": t_tr}[mode]
            runs = []
            for seed in range(seeds):
                ts = time.time()
                net, eps = fit(widths, Ptr, y_fit, Pva, yva, jit_cols, teacher_fn, seed, mode)
                p_te, p_api = predict(net, Pte), predict(net, Papi)
                runs.append({"R2_test": r2(yte, p_te), "agree_test": r2(t_te, p_te), "R2_api": r2(yapi, p_api),
                             "agree_api": r2(t_api, p_api), "epochs": eps, "s": round(time.time() - ts, 1)})
            params = int(sum(p.numel() for p in mlp(widths).parameters()))
            agg = {k: float(np.mean([r[k] for r in runs])) for k in ("R2_test", "agree_test", "R2_api", "agree_api")}
            sd = {k: float(np.std([r[k] for r in runs])) for k in ("R2_test", "R2_api")}
            res["students"][f"{sname} {mode}"] = {"widths": widths, "mode": mode, "params": params, **agg,
                                                  "sd": sd, "runs": runs}
            log(f"  {sname:12s} {mode:10s} {params:7,d} params: test R2 {agg['R2_test']:.4f} ± {sd['R2_test']:.4f} "
                f"(agree {agg['agree_test']:.4f}), API R2 {agg['R2_api']:.4f} ± {sd['R2_api']:.4f}")
    return res


def report(allres):
    L = ["# F2: small MLPs in place of the grid LightGBM (STATUS item 9)", "",
         "Built by [f2_mlp_distill.py](../f2_mlp_distill.py). Input = the live NPU trees' packed `p[96]` "
         "(normalised features | NaN mask | 0). *truth* = trained on the real value; *distil* = on LightGBM's "
         "predictions; *distil+jit* = on LightGBM's predictions for jittered train inputs. Early stopping on val vs "
         "the truth. *Agree* = R² of the MLP against LightGBM. Mean ± SD over seeds. FP32 (no NPU quantization).", ""]
    for h, r in allres.items():
        t = r["teacher"]
        L += [f"## Grid {h} (test {r['rows']['test']:,} rows, API {r['rows']['api']:,})", "",
              f"Teacher LightGBM ({t['rounds']} trees): test R² **{t['R2_test']:.3f}**, API R² **{t['R2_api']:.3f}**.", "",
              "| MLP | Trained on | Params | Test R² | Agree (test) | API R² | Agree (API) |", "|---|---|---|---|---|---|---|"]
        for n, s in r["students"].items():
            L.append(f"| {n.split()[0]} | {s['mode']} | {s['params']:,} | {s['R2_test']:.3f} ± {s['sd']['R2_test']:.3f} | "
                     f"{s['agree_test']:.3f} | {s['R2_api']:.3f} ± {s['sd']['R2_api']:.3f} | {s['agree_api']:.3f} |")
        L.append("")
    (HERE / "results" / "f2_mlp_distill.md").write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", default="both", choices=["1h", "24h", "both"])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    allres = json.load(open(OUT)) if OUT.exists() else {}
    for h in (["1h", "24h"] if a.h == "both" else [a.h]):
        allres[h] = run_h(h, a.seeds)
        json.dump(allres, open(OUT, "w"), indent=1)
        report(allres)
