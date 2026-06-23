# E6 dependency summary + E7 budget-forcing bias + E8 fake-quant cross-check.
# Small scripts, each reads outputs already produced upstream.
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from .. import config as C
from . import util as U


def e6(e4_dir, out_dir):
    # tabulate crossover A* across (task, size, level): task-type AND difficulty
    # dependence of the crossover (H3). With MATH levels this is the headline H3
    # figure: does the crossover budget move monotonically with difficulty.
    import glob, json, re
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in glob.glob(f"{e4_dir}/h2_*.json"):
        d = json.load(open(f))
        rows.append({"task": d["task"], "size": d["size"], "level": d.get("level"),
                     "crossover_A": d["crossover_A"], "real": d["real_crossover"]})
    df = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "e6_dependency.csv", index=False)
    print("[E6]\n", df.sort_values(["task", "size", "level"]).to_string(index=False))

    md = df[(df.task == "math") & df.level.notna() & df.crossover_A.notna()]
    if not md.empty:
        fig, ax = plt.subplots(figsize=(5.2, 4))
        for size, g in md.groupby("size"):
            g = g.sort_values("level")
            ax.plot(g.level, g.crossover_A, "-o", label=size)
            mono = bool((g.crossover_A.diff().dropna() >= -1e-6).all() or
                        (g.crossover_A.diff().dropna() <= 1e-6).all())
            print(f"[E6] math {size}: crossover_A monotonic in level = {mono}")
        ax.set(xlabel="MATH difficulty level", ylabel="crossover accuracy A*",
               title="H3: crossover vs difficulty"); ax.legend()
        fig.tight_layout(); fig.savefig(Path(out_dir) / "fig_h3_difficulty.png", dpi=160)


def e7(acc_dir, out_dir, window=0.25):
    # forced-truncation accuracy at budget b vs natural accuracy of traces whose
    # natural length lands near b. Quantifies the budget-forcing bias.
    acc = U.load_acc(acc_dir)
    rows = []
    for (task, cfg), g in acc.groupby(["task", "config"]):
        for b in C.BUDGETS:
            forced = g[(g.budget == b) & (g["mode"] == "forced")]["correct"]
            lo, hi = b * (1 - window), b * (1 + window)
            nat = g[(g["mode"] == "natural") &
                    (g.n_think.between(lo, hi))]["correct"]
            if len(forced) and len(nat):
                rows.append({"task": task, "config": cfg, "budget": b,
                             "acc_forced": forced.mean(), "acc_natural": nat.mean(),
                             "bias": forced.mean() - nat.mean(),
                             "n_forced": len(forced), "n_natural": len(nat)})
    df = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("[E7] no natural-vs-forced overlap found; check budgets/n_think.")
        return
    df.to_csv(Path(out_dir) / "e7_forcing_bias.csv", index=False)
    print(f"[E7] mean |bias| = {df.bias.abs().mean():.3f} -> e7_forcing_bias.csv")


def e8(real_parquet, fake_parquet, out_dir):
    # accuracy alignment between real AWQ int4 and fake-quant. Energy never uses
    # fake; this only confirms the accuracy side matches.
    r = pd.read_parquet(real_parquet); f = pd.read_parquet(fake_parquet)
    ra = r.groupby("budget")["correct"].mean()
    fa = f.groupby("budget")["correct"].mean()
    df = pd.DataFrame({"budget": ra.index, "acc_real": ra.values,
                       "acc_fake": fa.reindex(ra.index).values})
    df["abs_diff"] = (df.acc_real - df.acc_fake).abs()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "e8_fakequant_check.csv", index=False)
    print(f"[E8] max |acc diff| = {df.abs_diff.max():.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a6 = sub.add_parser("e6"); a6.add_argument("--e4", default=str(C.RESULTS / "e4"))
    a6.add_argument("--out", default=str(C.RESULTS / "e6"))
    a7 = sub.add_parser("e7"); a7.add_argument("--acc", default=str(C.RESULTS / "acc"))
    a7.add_argument("--out", default=str(C.RESULTS / "e7"))
    a8 = sub.add_parser("e8"); a8.add_argument("--real", required=True)
    a8.add_argument("--fake", required=True); a8.add_argument("--out", default=str(C.RESULTS / "e8"))
    a = p.parse_args()
    if a.cmd == "e6": e6(a.e4, a.out)
    elif a.cmd == "e7": e7(a.acc, a.out)
    elif a.cmd == "e8": e8(a.real, a.fake, a.out)
