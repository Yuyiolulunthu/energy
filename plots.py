#!/usr/bin/env python3
"""

用法:
  python plots.py --table table.csv --target-acc 0.5 --size Qwen/Qwen3-14B --outdir figs
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PREC_COLOR = {"bf16": "#1f4e79", "int4": "#c0392b"}
PREC_LABEL = {"bf16": "bf16", "int4": "INT4 AWQ"}


def pareto_front(energy, acc):
    # 留下沒有任何其他點同時更省焦耳又更準的點
    order = np.argsort(energy)
    e = np.asarray(energy)[order]
    a = np.asarray(acc)[order]
    keep, best_acc = [], -np.inf
    for i in range(len(e)):
        if a[i] > best_acc:
            keep.append(order[i])
            best_acc = a[i]
    return keep


def min_energy_to_reach(sub, target):
    # 在某 precision 下,達到準確率 target 所需的最小焦耳。達不到回 nan
    ok = sub[sub["accuracy"] >= target]
    return ok["total_j"].min() if len(ok) else np.nan


def figure1(df, target_acc, outdir):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for prec, g in df.groupby("precision"):
        for model, gm in g.groupby("model"):
            ax.scatter(
                gm["total_j"], gm["accuracy"],
                c=PREC_COLOR.get(prec, "#555"), s=34, alpha=0.7,
                marker="o" if "8B" in model else "^",
                label=f"{PREC_LABEL.get(prec, prec)} {model.split('/')[-1]}",
            )

    keep = pareto_front(df["total_j"].values, df["accuracy"].values)
    pf = df.iloc[keep].sort_values("total_j")
    ax.plot(pf["total_j"], pf["accuracy"], color="#444", lw=1.4, zorder=1, label="Pareto front")

    ax.axhline(target_acc, color="#888", ls="--", lw=1)

    feasible = df[df["accuracy"] >= target_acc]
    if len(feasible):
        e_opt = feasible.loc[feasible["total_j"].idxmin()]
        m_opt = feasible.loc[feasible["peak_mem_gb"].idxmin()]

        ax.scatter(e_opt["total_j"], e_opt["accuracy"], s=240, facecolors="none",
                   edgecolors="#27ae60", linewidths=2.2, zorder=5)
        ax.annotate("energy-optimal", (e_opt["total_j"], e_opt["accuracy"]),
                    textcoords="offset points", xytext=(8, -14), color="#27ae60")

        ax.scatter(m_opt["total_j"], m_opt["accuracy"], s=240, facecolors="none",
                   edgecolors="#8e44ad", linewidths=2.2, zorder=5)
        ax.annotate("memory-optimal", (m_opt["total_j"], m_opt["accuracy"]),
                    textcoords="offset points", xytext=(8, 8), color="#8e44ad")

        same = (e_opt.name == m_opt.name)
        note = "optima coincide" if same else "optima differ, H1 holds"
        ax.set_title(f"iso-accuracy at {target_acc:.0%}: {note}", fontsize=10)

    ax.set_xlabel("energy per query [J]")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, outdir, "figure1_energy_accuracy_pareto")


def figure2(df, size, outdir):
    sub = df[df["model"] == size]
    if sub.empty:
        print(f"figure2 跳過,表裡沒有 {size}")
        return

    lo = sub["accuracy"].min()
    hi = sub["accuracy"].max()
    grid = np.linspace(lo, hi, 60)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    curves = {}
    for prec, g in sub.groupby("precision"):
        ys = [min_energy_to_reach(g, t) for t in grid]
        curves[prec] = np.array(ys, dtype=float)
        ax.plot(grid, curves[prec], color=PREC_COLOR.get(prec, "#555"),
                lw=1.8, label=PREC_LABEL.get(prec, prec))

    if "bf16" in curves and "int4" in curves:
        diff = curves["int4"] - curves["bf16"]
        valid = ~np.isnan(diff)
        sign = np.sign(diff[valid])
        gx = grid[valid]
        cross = np.where(np.diff(sign) != 0)[0]
        if len(cross):
            xc = gx[cross[0]]
            ax.axvline(xc, color="#888", ls="--", lw=1)
            ax.annotate(f"crossover ≈ {xc:.0%}", (xc, ax.get_ylim()[1]),
                        textcoords="offset points", xytext=(6, -14), fontsize=9)

    ax.set_xlabel("target accuracy")
    ax.set_ylabel("min energy to reach target [J]")
    ax.set_title(f"iso-accuracy energy crossover: {size.split('/')[-1]}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, outdir, "figure2_isoaccuracy_crossover")


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="table.csv")
    ap.add_argument("--target-acc", type=float, default=0.5)
    ap.add_argument("--size", default="Qwen/Qwen3-14B")
    ap.add_argument("--outdir", default="figs")
    args = ap.parse_args()

    df = pd.read_csv(args.table)
    figure1(df, args.target_acc, args.outdir)
    figure2(df, args.size, args.outdir)


if __name__ == "__main__":
    main()
