import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
THRESH = 1e-3
MAX_ITERS = 30_000
N_TRAIN = 512
LR = 1e-3

def make_net(act="tanh"):
    A = {"tanh": nn.Tanh, "relu": nn.ReLU}[act]
    return nn.Sequential(nn.Linear(1, 64), A(), nn.Linear(64, 64), A(), nn.Linear(64, 1))

def log_barrier(x):
    return -torch.log(1 - x ** 2)

def inv_barrier(x):
    return 1.0 / (1 - x ** 2) - 1.0

def shifted_log_barrier(s):
    return lambda x: -torch.log(1 + s - x ** 2) + np.log(1 + s)


MAIN_TARGETS = {
    "x^2": (lambda x: x ** 2, (-1, 1), "x²"),
    "x^10": (lambda x: x ** 10, (-1, 1), "x¹⁰"),
    "log barrier": (log_barrier, (-0.99, 0.99), "-log(1-x²), |x|≤0.99"),
    "inverse barrier": (inv_barrier, (-0.99, 0.99), "1/(1-x²) - 1, |x|≤0.99"),
    "shifted log barrier": (shifted_log_barrier(0.1), (-1, 1), "-log(1.1-x²)+log 1.1, |x|≤1"),
}
POWER_SWEEP = [2, 4, 6, 8, 10, 14, 20]
EPS_SWEEP = [0.3, 0.1, 0.03, 0.01, 0.003] 
SHIFT_SWEEP = [1.0, 0.3, 0.1, 0.03, 0.01] 


def fit(f, domain, seed, act="tanh", record_every=50):
    torch.manual_seed(seed)
    x = torch.linspace(domain[0], domain[1], N_TRAIN).unsqueeze(1)
    y = f(x)
    net = make_net(act)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    curve = []
    hit = None
    for it in range(1, MAX_ITERS + 1):
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lv = loss.item()
        if it % record_every == 0 or it == 1:
            curve.append((it, lv))
        if lv < THRESH:
            hit = it
            curve.append((it, lv))
            break
    with torch.no_grad():
        xt = torch.linspace(domain[0], domain[1], 2001).unsqueeze(1)
        pred = net(xt)
        yt = f(xt)
        test_mse = ((pred - yt) ** 2).mean().item()
        max_err = (pred - yt).abs().max().item()
    return dict(iters=hit, final_loss=lv, test_mse=test_mse, max_abs_err=max_err,
                y_range=float(y.max() - y.min()), curve=curve,
                x_plot=xt[::10, 0].tolist(), pred_plot=pred[::10, 0].tolist(), true_plot=yt[::10, 0].tolist())


def run_group(name, targets, seeds, act="tanh"):
    out = {}
    for key, (f, dom, label) in targets.items():
        t0 = time.time()
        runs = [fit(f, dom, s, act) for s in seeds]
        its = [r["iters"] for r in runs]
        ok = [i for i in its if i is not None]
        print(f"[{name}|{act}] {key:>24s}: reached {len(ok)}/{len(seeds)}, "
              f"median iters {np.median(ok) if ok else float('nan'):8.0f}  ({time.time() - t0:5.1f}s)", flush=True)
        out[key] = dict(label=label, domain=dom, runs=runs)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = list(range(3 if a.quick else 10))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    res = {}
    res["main"] = run_group("main", MAIN_TARGETS, seeds)
    res["main_relu"] = run_group("main", MAIN_TARGETS, seeds, act="relu")
    res["power"] = run_group("power", {f"x^{n}": ((lambda n: lambda x: x ** n)(n), (-1, 1), f"x^{n}")
                                       for n in POWER_SWEEP}, seeds)
    res["eps"] = run_group("log-barrier edge", {f"eps={e}": (log_barrier, (-(1 - e), 1 - e), f"|x|<={1 - e:g}")
                                                for e in EPS_SWEEP}, seeds)
    res["shift"] = run_group("shifted barrier", {f"s={s}": (shifted_log_barrier(s), (-1, 1), f"s={s}")
                                                 for s in SHIFT_SWEEP}, seeds)
    meta = dict(thresh=THRESH, max_iters=MAX_ITERS, n_train=N_TRAIN, lr=LR, seeds=seeds,
                net="1-64-64-1 tanh (and ReLU for main_relu)", optimizer="Adam full batch")
    with open(os.path.join(HERE, "results", "fit_results.json"), "w") as fh:
        json.dump(dict(meta=meta, results=res), fh)

    lines = ["group,target,activation,reached,median_iters,mean_iters,std_iters,median_test_mse,y_range"]
    for g, grp in res.items():
        act = "relu" if g.endswith("relu") else "tanh"
        for k, v in grp.items():
            its = [r["iters"] for r in v["runs"] if r["iters"] is not None]
            tm = np.median([r["test_mse"] for r in v["runs"]])
            lines.append(f"{g},{k},{act},{len(its)}/{len(v['runs'])},"
                         f"{np.median(its) if its else ''},{np.mean(its) if its else ''},"
                         f"{np.std(its) if its else ''},{tm:.2e},{v['runs'][0]['y_range']:.3g}")
    with open(os.path.join(HERE, "results", "summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
