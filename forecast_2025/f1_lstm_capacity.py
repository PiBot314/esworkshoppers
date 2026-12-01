"""F1 (28 Nov): does a bigger LSTM forecast better? Capacity sweep of the B3 template on the identical blocked windows.

The B3 'forecast' variant (guided gate, weather forecasts as the board has them), trained exactly as b3_guided_lstm.py
(same data, windows, loss, optimiser, early stopping), with only the size changed:
  LSTM hidden 16 / 32 / 64 (= the deployed template) / 128 / 256 (head 256), and 128 with 3 layers.
Scored at the last step (+1 h / +24 h) on the blocked test windows, mean +- SD over seeds; baselines on the same rows.
Nothing is exported; models/ and the b3 results are untouched.

  python3 forecast_2025/f1_lstm_capacity.py [--family grid|solar|all] [--seeds N]
-> results/f1_lstm_capacity.json (merged per task), results/f1_lstm_capacity.md
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b3_guided_lstm as B3  # noqa: E402

OUT = HERE / "results" / "f1_lstm_capacity.json"
CONFIGS = [  # name, hidden, head, layers
    ("h16", 16, 128, 2), ("h32", 32, 128, 2), ("h64 (deployed)", 64, 128, 2),
    ("h128", 128, 128, 2), ("h256", 256, 256, 2), ("h128 x3 layers", 128, 128, 3)]
log = B3.log


class NetC(B3.Net):
    def __init__(self, F, Cf, H, n_nodes, gp, gc, solar, hidden, head, layers):
        super().__init__(F, Cf, H, n_nodes, gp, gc, guided=True, solar=solar, hidden=hidden)
        self.lstm = nn.LSTM(F, hidden, num_layers=layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
        self.fc1 = nn.Linear(hidden + H * Cf + n_nodes, head)
        self.fc2 = nn.Linear(head, H)


def n_params(net):
    return int(sum(p.numel() for n, p in net.named_parameters() if not n.startswith("gate")))


def task(family, hname, seeds, df):
    H = {"1h": 4, "24h": 96}[hname]
    if family == "solar":
        ser, names_p, names_c, *_ = B3.series_solar(df, H); n_nodes = len(B3.PLANTS)
    else:
        ser, names_p, names_c, *_ = B3.series_grid(df, H); n_nodes = 1
    gp, gc = B3.gate_prior(family, hname, names_p, names_c)
    W = B3.Windows(ser, H, n_nodes)
    log(f"[{family} {hname}] windows " + ", ".join(f"{k} {len(v):,}" for k, v in W.idx.items()))
    res = {"family": family, "horizon": hname, "test_windows": int(len(W.idx["test"])), "configs": {}}
    y0 = d0 = t0 = None
    for name, hid, head, layers in CONFIGS:
        runs = []
        for seed in range(seeds):
            torch.manual_seed(seed); np.random.seed(seed)
            net = NetC(len(names_p), len(names_c), H, n_nodes, gp, gc, family == "solar", hid, head, layers).to(B3.DEV)
            ts = time.time()
            B3.train(net, W, 30, 2e-3, tag=f"{family} {hname} {name} s{seed}")
            o, y, d, t = B3.predict(net, W, "test")
            sc = B3.scores(o, y, d)
            runs.append({"R2_last": sc["last_step"]["R2"], "R2_all": sc["all_steps"]["R2"],
                         "nMAE_last": sc["last_step"]["nMAE"], "train_s": round(time.time() - ts)})
            if y0 is None:
                y0, d0, t0 = y, d, t
            log(f"  {family} {hname} {name} seed {seed}: R2 last {runs[-1]['R2_last']:.4f} all {runs[-1]['R2_all']:.4f} "
                f"({runs[-1]['train_s']} s)")
        r2 = [r["R2_last"] for r in runs]
        res["configs"][name] = {"hidden": hid, "head": head, "layers": layers, "params": n_params(net),
                                "R2_last_mean": float(np.mean(r2)), "R2_last_sd": float(np.std(r2)),
                                "R2_all_mean": float(np.mean([r["R2_all"] for r in runs])), "runs": runs}
    res["baselines"] = {b: B3.scores(p, y0, d0)["last_step"]["R2"]
                        for b, p in B3.baseline_preds(W, t0.to(B3.DEV), H, family).items()}
    return res


def report(allres):
    L = ["# F1: LSTM capacity sweep (B3 template, guided 'forecast' variant)", "",
         "Built by [f1_lstm_capacity.py](../f1_lstm_capacity.py). Blocked test windows (identical across sizes); R² at "
         "the last step (+1 h / +24 h), mean ± SD over seeds. Solar: per kWp, daytime; grid: SB00 MW. Only the size "
         "changes; training as b3_guided_lstm.py. Differences below ~0.02 are not findings (README, scoring).", ""]
    for key in sorted(allres):
        r = allres[key]
        bb = max(r["baselines"], key=r["baselines"].get)
        L += [f"## {r['family']} {r['horizon']} ({r['test_windows']:,} test windows; best baseline {bb} "
              f"{r['baselines'][bb]:.3f})", "", "| LSTM | Params | R² last step | R² all steps | Seeds |",
              "|---|---|---|---|---|"]
        for n, c in r["configs"].items():
            L.append(f"| {n} | {c['params']:,} | {c['R2_last_mean']:.3f} ± {c['R2_last_sd']:.3f} | "
                     f"{c['R2_all_mean']:.3f} | {len(c['runs'])} |")
        L.append("")
    (HERE / "results" / "f1_lstm_capacity.md").write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="all", choices=["grid", "solar", "all"])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    df = pd.read_parquet(B3.DATA / "data_15min.parquet")
    allres = json.load(open(OUT)) if OUT.exists() else {}
    for fam in (["grid", "solar"] if a.family == "all" else [a.family]):
        for h in ("1h", "24h"):
            allres[f"{fam}_{h}"] = task(fam, h, a.seeds, df)
            json.dump(allres, open(OUT, "w"), indent=1)
            report(allres)
    report(allres)
