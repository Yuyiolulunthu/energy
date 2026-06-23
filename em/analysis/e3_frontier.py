# E3 / H1. Build the global energy-accuracy Pareto frontier, overlay the
# memory-optimal config's own curve, and test gap(A) = E_memopt(A) - E_frontier(A)
# with a problem-level bootstrap. H1 holds on the A-interval where the 95% CI of
# gap(A) clears zero.
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import util as U


def memopt_config(configs, acc_at, A):
    # smallest-memory config that reaches A at some budget
    cand = [c for c in configs if acc_at.get(c, -1) >= A]
    return min(cand, key=C.memory_gb) if cand else None


def gap_curve(acc_c, en_c, task, A_grid):
    a = acc_c[acc_c.task == task]; e = en_c[en_c.task == task]
    pts = a.merge(e, on=["task", "config", "budget"])
    if pts.empty: return np.full(len(A_grid), np.nan), None
    frontier = U.pareto_energy_to_reach(pts[["acc", "energy"]], A_grid)
    configs = pts.config.unique()
    best_acc = pts.groupby("config")["acc"].max().to_dict()
    gap = np.full(len(A_grid), np.nan)
    for i, A in enumerate(A_grid):
        mc = memopt_config(configs, best_acc, A)
        if mc is None or np.isnan(frontier[i]): continue
        sub = pts[(pts.config == mc) & (pts.acc >= A)]
        if sub.empty: continue
        gap[i] = sub.energy.min() - frontier[i]
    return gap, pts


def run(acc_dir, e2_dir, task, out_dir, n_boot=1000, n_grid=40, level=None):
    acc = U.load_acc(acc_dir); en = U.load_energy(e2_dir)
    if level is not None:
        acc = acc[acc.level == level]; en = en[en.level == level]
    tag = task if level is None else f"{task}_L{level}"
    A_grid = np.linspace(0.05, 0.95, n_grid)

    g0, pts = gap_curve(U.acc_curve(acc), U.energy_curve(en), task, A_grid)

    ids_a = acc.id.unique(); ids_e = en.id.unique()
    rng = np.random.default_rng(0)
    boots = np.full((n_boot, n_grid), np.nan)
    for b in range(n_boot):
        wa = U.boot_weights(ids_a, rng); we = U.boot_weights(ids_e, rng)
        gb, _ = gap_curve(U.acc_curve(acc, wa), U.energy_curve(en, we),
                          task, A_grid)
        boots[b] = gb
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)

    div = (lo > 0)
    interval = [float(A_grid[div].min()), float(A_grid[div].max())] if div.any() else None

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"A": A_grid, "gap": g0, "lo": lo, "hi": hi}) \
        .to_csv(out_dir / f"gap_{tag}.csv", index=False)
    json.dump({"task": task, "level": level, "h1_divergence_interval": interval,
               "h1_holds": interval is not None},
              open(out_dir / f"h1_{tag}.json", "w"), indent=2)

    # Figure 1: frontier + memory-optimal curve
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for cfg, gp in pts.groupby("config"):
        gp = gp.sort_values("acc")
        ax[0].plot(gp.acc, gp.energy, "-o", ms=3, alpha=.6, label=cfg)
    mc = memopt_config(pts.config.unique(),
                       pts.groupby("config")["acc"].max().to_dict(), 0.3)
    ax[0].set(xlabel="accuracy", ylabel="energy to produce (J)",
              title=f"{tag}: energy-accuracy frontier")
    ax[0].legend(fontsize=7); ax[0].set_yscale("log")
    ax[1].plot(A_grid, g0, "k-"); ax[1].fill_between(A_grid, lo, hi, alpha=.25)
    ax[1].axhline(0, color="r", lw=.8)
    if interval: ax[1].axvspan(*interval, color="g", alpha=.12)
    ax[1].set(xlabel="target accuracy A", ylabel="gap(A) = E_memopt - E_frontier (J)",
              title="H1 divergence (CI>0 = green)")
    fig.tight_layout(); fig.savefig(out_dir / f"fig1_{tag}.png", dpi=160)
    print(f"[E3] {tag}: divergence interval = {interval} -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--acc", default=str(C.RESULTS / "acc"))
    p.add_argument("--energy", default=str(C.RESULTS / "e2"))
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--out", default=str(C.RESULTS / "e3"))
    p.add_argument("--nboot", type=int, default=1000)
    p.add_argument("--level", type=int, default=None)
    a = p.parse_args()
    run(a.acc, a.energy, a.task, a.out, a.nboot, level=a.level)
