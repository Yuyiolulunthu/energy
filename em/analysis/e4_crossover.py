# E4 / H2. Within a model size: E_prec(A) = min energy to reach accuracy A in
# that precision, and dE(A) = E_bf16(A) - E_int4(A). int4 cheaper => dE>0.
#
# A *real* H2 crossover is dE going from POSITIVE (int4 cheaper) to NEGATIVE
# (bf16 cheaper) as A rises, i.e. int4's longer reasoning finally costs more.
# Two guards keep us from the step-function artifact that the naive
# "first sign change" detector reported:
#   (1) search only where BOTH curves are off the minimum-budget floor; the
#       floor is where int4 momentarily jumps a ladder rung before bf16 and
#       dE flickers sign for non-H2 reasons.
#   (2) require the +->- flip to PERSIST (int4 stays the more expensive one for
#       the rest of the jointly-reachable range), not flip back a step later.
# If no such persistent crossover exists, return None -- which, on this data,
# is the common and correct outcome: int4 stays energy-dominant.
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import util as U

FLOOR_B = min(C.BUDGETS)
PERSIST = 0.80          # fraction of post-flip valid points that must stay dE<0


def reach(pts, A_grid):
    # returns (energy_to_reach, budget_used) per A; NaN where A unreachable
    e = np.full(len(A_grid), np.nan); b = np.full(len(A_grid), np.nan)
    a, en, bd = pts.acc.values, pts.energy.values, pts.budget.values
    for i, A in enumerate(A_grid):
        m = a >= A
        if m.any():
            j = np.argmin(en[m]); e[i] = en[m][j]; b[i] = bd[m][j]
    return e, b


def curves(acc_c, en_c, task, size, A_grid):
    pts = acc_c.merge(en_c, on=["task", "config", "budget"])
    pts = pts[(pts.task == task) & (pts.config.map(C.size_of) == size)]
    bf = pts[pts.config.map(C.prec_of) == "bf16"]
    iq = pts[pts.config.map(C.prec_of) == "int4"]
    if bf.empty or iq.empty:
        return None
    eb, bb = reach(bf[["acc", "energy", "budget"]], A_grid)
    ei, bi = reach(iq[["acc", "energy", "budget"]], A_grid)
    d = eb - ei
    valid = (~np.isnan(d)) & (bb > FLOOR_B) & (bi > FLOOR_B)   # both off the floor
    return dict(eb=eb, ei=ei, d=d, valid=valid)


def find_crossover(d, valid, A_grid):
    idx = np.where(valid)[0]
    if len(idx) < 3:
        return None
    dv, Av = d[idx], A_grid[idx]
    for k in range(len(idx) - 1):
        if dv[k] > 0 and dv[k + 1] < 0:                  # +-> - flip
            after = dv[k + 1:]
            if (after < 0).mean() >= PERSIST:            # persists
                x0, x1, y0, y1 = Av[k], Av[k + 1], dv[k], dv[k + 1]
                return float(x0 - y0 * (x1 - x0) / (y1 - y0))
    return None


def dominance(d, valid):
    dv = d[valid]
    return float((dv > 0).mean()) if dv.size else float("nan")   # frac int4 cheaper


def run(acc_dir, e2_dir, task, size, out_dir, n_boot=1000, n_grid=40, level=None):
    acc = U.load_acc(acc_dir); en = U.load_energy(e2_dir)
    if level is not None:
        acc = acc[acc.level == level]; en = en[en.level == level]
    tag = f"{task}_{size}" if level is None else f"{task}_L{level}_{size}"
    A_grid = np.linspace(0.05, 0.95, n_grid)

    c0 = curves(U.acc_curve(acc), U.energy_curve(en), task, size, A_grid)
    if c0 is None:
        print(f"[E4] {tag}: missing a precision, skipped"); return
    star0 = find_crossover(c0["d"], c0["valid"], A_grid)
    dom0 = dominance(c0["d"], c0["valid"])
    vA = A_grid[c0["valid"]]
    vrange = [float(vA.min()), float(vA.max())] if vA.size else None

    ids_a, ids_e = acc.id.unique(), en.id.unique()
    rng = np.random.default_rng(1); stars = []
    for _ in range(n_boot):
        wa, we = U.boot_weights(ids_a, rng), U.boot_weights(ids_e, rng)
        cb = curves(U.acc_curve(acc, wa), U.energy_curve(en, we), task, size, A_grid)
        s = find_crossover(cb["d"], cb["valid"], A_grid) if cb else None
        if s is not None:
            stars.append(s)
    boot_frac = len(stars) / n_boot
    ci = ([float(np.percentile(stars, 2.5)), float(np.percentile(stars, 97.5))]
          if len(stars) >= 0.05 * n_boot else None)
    # a crossover is "real" only if most resamples find one AND its CI is bounded
    real = bool(boot_frac > 0.5 and ci is not None)

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"task": task, "size": size, "level": level,
               "crossover_A": star0 if real else None,
               "crossover_CI": ci if real else None,
               "real_crossover": real, "boot_crossover_frac": round(boot_frac, 3),
               "int4_dominant_frac": round(dom0, 3) if dom0 == dom0 else None,
               "valid_A_range": vrange},
              open(out_dir / f"h2_{tag}.json", "w"), indent=2)

    # figure: curves + shaded valid window; crossover line only when real
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(A_grid, c0["eb"], "-o", ms=3, label=f"{size} bf16")
    ax.plot(A_grid, c0["ei"], "-s", ms=3, label=f"{size} int4")
    if vrange:
        ax.axvspan(*vrange, color="0.85", alpha=.5, label="search window")
    if real and star0 is not None:
        ax.axvline(star0, color="r", ls="--", lw=.9, label=f"crossover {star0:.2f}")
    elif vrange is None or dom0 != dom0:
        ax.text(.5, .92, "no off-floor region\n(saturated)",
                transform=ax.transAxes, ha="center", va="top", fontsize=8,
                bbox=dict(fc="white", ec="0.7"))
    else:
        ax.text(.5, .92, f"no crossover\n(int4 cheaper on {dom0:.0%} of window)",
                transform=ax.transAxes, ha="center", va="top", fontsize=8,
                bbox=dict(fc="white", ec="0.7"))
    ax.set(xlabel="target accuracy A", ylabel="energy to reach A (J)",
           title=f"{tag}: H2"); ax.set_yscale("log"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / f"fig2_{tag}.png", dpi=160)
    print(f"[E4] {tag}: real={real} A*={star0 if real else None} "
          f"boot_frac={boot_frac:.2f} int4_dom={dom0:.2f} window={vrange}")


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