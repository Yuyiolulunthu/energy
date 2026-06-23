# E4 / H2. Per model size: for each accuracy A reachable by both precisions,
# E_prec(A) = min energy to reach A within that precision. dE(A) = E_bf16 - E_int4.
# Crossover A* is the sign change; below it bf16 is cheaper to reach the target,
# above it int4's longer reasoning overtakes (or vice versa). Bootstrap A*.
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import util as U


def e_to_reach(pts, A_grid):
    out = np.full(len(A_grid), np.nan)
    a = pts.acc.values; e = pts.energy.values
    for i, A in enumerate(A_grid):
        m = a >= A
        if m.any(): out[i] = e[m].min()
    return out


def dE(acc_c, en_c, task, size, A_grid):
    pts = acc_c.merge(en_c, on=["task", "config", "budget"])
    pts = pts[(pts.task == task) & (pts.config.map(C.size_of) == size)]
    bf = pts[pts.config.map(C.prec_of) == "bf16"]
    iq = pts[pts.config.map(C.prec_of) == "int4"]
    if bf.empty or iq.empty: return None, None, None
    eb = e_to_reach(bf[["acc", "energy"]], A_grid)
    ei = e_to_reach(iq[["acc", "energy"]], A_grid)
    return eb - ei, eb, ei


def crossover_A(d, A_grid):
    ok = ~np.isnan(d)
    if ok.sum() < 2: return None
    s = np.sign(d[ok]); A = A_grid[ok]
    idx = np.where(np.diff(s) != 0)[0]
    if len(idx) == 0: return None
    i = idx[0]
    # linear interp of the zero crossing
    x0, x1, y0, y1 = A[i], A[i + 1], d[ok][i], d[ok][i + 1]
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def run(acc_dir, e2_dir, task, size, out_dir, n_boot=1000, n_grid=40, level=None):
    acc = U.load_acc(acc_dir); en = U.load_energy(e2_dir)
    if level is not None:
        acc = acc[acc.level == level]; en = en[en.level == level]
    tag = f"{task}_{size}" if level is None else f"{task}_L{level}_{size}"
    A_grid = np.linspace(0.05, 0.95, n_grid)
    d0, eb, ei = dE(U.acc_curve(acc), U.energy_curve(en), task, size, A_grid)
    star0 = crossover_A(d0, A_grid)

    ids_a, ids_e = acc.id.unique(), en.id.unique()
    rng = np.random.default_rng(1); stars = []
    for _ in range(n_boot):
        wa, we = U.boot_weights(ids_a, rng), U.boot_weights(ids_e, rng)
        db, _, _ = dE(U.acc_curve(acc, wa), U.energy_curve(en, we),
                      task, size, A_grid)
        s = crossover_A(db, A_grid)
        if s is not None: stars.append(s)
    ci = [float(np.percentile(stars, 2.5)), float(np.percentile(stars, 97.5))] \
        if stars else None
    real = ci is not None and not (ci[0] <= 0 <= ci[1]) and len(stars) > n_boot * 0.5

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"task": task, "size": size, "level": level, "crossover_A": star0,
               "crossover_CI": ci, "real_crossover": bool(real),
               "n_boot_with_crossing": len(stars)},
              open(out_dir / f"h2_{tag}.json", "w"), indent=2)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(A_grid, eb, "-o", ms=3, label=f"{size} bf16")
    ax.plot(A_grid, ei, "-s", ms=3, label=f"{size} int4")
    if star0: ax.axvline(star0, color="r", ls="--", lw=.9, label=f"crossover {star0:.2f}")
    ax.set(xlabel="target accuracy A", ylabel="energy to reach A (J)",
           title=f"{tag}: H2 crossover"); ax.set_yscale("log"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / f"fig2_{tag}.png", dpi=160)
    print(f"[E4] {tag}: A*={star0}, CI={ci}, real={real}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--acc", default=str(C.RESULTS / "acc"))
    p.add_argument("--energy", default=str(C.RESULTS / "e2"))
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--size", required=True)
    p.add_argument("--out", default=str(C.RESULTS / "e4"))
    p.add_argument("--level", type=int, default=None)
    a = p.parse_args()
    run(a.acc, a.energy, a.task, a.size, a.out, level=a.level)
