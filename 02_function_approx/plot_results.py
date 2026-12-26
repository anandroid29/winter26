import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "fit_results.json")))
META, RES = R["meta"], R["results"]
CAP = META["max_iters"]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9ca3af"


def its(group, key):
    v = [r["iters"] for r in RES[group][key]["runs"]]
    return np.array([CAP if i is None else i for i in v], float), np.array([i is None for i in v])


def style(ax):
    ax.grid(alpha=0.3, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def strip(ax, groups_keys, labels, colors, offsets):
    rng = np.random.default_rng(0)
    for (g, keys), col, off, lab in zip(groups_keys, colors, offsets, labels):
        for i, k in enumerate(keys):
            y, fail = its(g, k)
            x = i + off + rng.uniform(-0.06, 0.06, len(y))
            ax.scatter(x[~fail], y[~fail], s=18, color=col, alpha=0.8, label=lab if i == 0 else None, zorder=3)
            ax.scatter(x[fail], y[fail], s=26, marker="x", color=col, zorder=3)
            ok = y[~fail]
            if len(ok):
                ax.hlines(np.median(ok), i + off - 0.15, i + off + 0.15, color=col, lw=2.5, zorder=4)
    ax.axhline(CAP, color=GREY, ls="--", lw=1)
    ax.text(ax.get_xlim()[1] if False else len(groups_keys[0][1]) - 0.5, CAP * 1.08,
            f"gave up at {CAP:,} (x = never reached)", ha="right", fontsize=8, color="#555")
    ax.set_yscale("log")
    style(ax)


def main_plot():
    keys = list(RES["main"].keys())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    strip(ax, [("main", keys), ("main_relu", keys)], ["tanh", "ReLU"], [BLUE, ORANGE], [-0.17, 0.17])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([RES["main"][k]["label"] for k in keys], fontsize=9)
    ax.set_ylabel(f"Adam steps until MSE < {META['thresh']:g}")
    ax.set_title("Same network (1-64-64-1), same optimizer: how long each function takes to learn. "
                 "Dots = 10 seeds, bar = median", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "iterations_main.png"), dpi=130)


def fits_plot():
    keys = list(RES["main"].keys())
    fig, axes = plt.subplots(2, len(keys), figsize=(3.4 * len(keys), 6.2))
    for c, k in enumerate(keys):
        r = RES["main"][k]["runs"][0]
        ax = axes[0, c]
        ax.plot(r["x_plot"], r["true_plot"], color="#111", lw=2.2, label="true f(x)")
        ax.plot(r["x_plot"], r["pred_plot"], color=BLUE, lw=1.4, ls="--", label="network")
        ax.set_title(RES["main"][k]["label"], fontsize=9)
        style(ax)
        ax = axes[1, c]
        for s, run in enumerate(RES["main"][k]["runs"]):
            it, l = zip(*run["curve"])
            ax.plot(it, l, color=BLUE, alpha=0.35, lw=1)
        ax.axhline(META["thresh"], color=ORANGE, lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Adam step")
        style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_ylabel("training MSE (10 seeds)")
    fig.suptitle("Top: fit at the moment MSE first drops below 1e-3 (seed 0).  Bottom: loss curves, "
                 "orange line = threshold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "fits_main.png"), dpi=120)


def sweeps_plot():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    specs = [("power", "exponent n in f(x) = xⁿ", lambda k: float(k.split("^")[1]), False),
             ("eps", "distance to the wall ε  (log barrier on |x| ≤ 1-ε)", lambda k: float(k.split("=")[1]), True),
             ("shift", "shift s  (−log(1+s−x²), finite at |x| = 1)", lambda k: float(k.split("=")[1]), True)]
    for ax, (g, xl, fx, logx) in zip(axes, specs):
        xs, med, lo, hi, nfail = [], [], [], [], []
        for k in RES[g]:
            y, fail = its(g, k)
            xs.append(fx(k))
            med.append(np.median(y))
            lo.append(np.percentile(y, 10))
            hi.append(np.percentile(y, 90))
            nfail.append(fail.sum())
        xs, med, lo, hi = map(np.array, (xs, med, lo, hi))
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="o-", color=BLUE, capsize=3, lw=1.6)
        for x, m, nf in zip(xs, med, nfail):
            if nf:
                ax.annotate(f"{nf}/10 never", (x, m), textcoords="offset points", xytext=(4, 6), fontsize=8,
                            color=ORANGE)
        ax.axhline(CAP, color=GREY, ls="--", lw=1)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
            ax.invert_xaxis()
        ax.set_xlabel(xl, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Adam steps to MSE < 1e-3\n(median, bars = 10th-90th percentile)")
    axes[0].set_title("Sharper polynomials", fontsize=10)
    axes[1].set_title("Barrier sampled closer to its wall  →", fontsize=10)
    axes[2].set_title("Smaller shift = closer to a true barrier  →", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "sweeps.png"), dpi=130)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    main_plot()
    fits_plot()
    sweeps_plot()
    print("saved plots/iterations_main.png, plots/fits_main.png, plots/sweeps.png")
