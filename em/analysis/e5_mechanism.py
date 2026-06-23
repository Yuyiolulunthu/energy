# E5. Mechanism. Three things from the energy table:
#   (1) two-factor decomposition  E = (J/token) x (tokens)
#   (2) erosion: j_per_token vs budget (KV length proxy), bf16 vs int4 -> Fig 3
#   (3) dequant check: at matched output length, is int4's per-token energy
#       actually lower, or eaten by the dequant kernel?
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import util as U


def run(e2_dir, task, out_dir):
    en = U.load_energy(e2_dir)
    en = en[en.task == task]
    g = (en.groupby(["config", "budget"])
         .agg(j_per_tok=("j_per_tok", "mean"),
              decode_j=("decode_j", "mean"),
              n_out=("n_out", "mean"),
              sm_mhz=("sm_mhz", "mean"),
              throttled=("throttled", "mean")).reset_index())
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    g.to_csv(out_dir / f"mechanism_{task}.csv", index=False)

    # erosion figure: per-token energy vs budget, by precision/size
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for cfg, gp in g.groupby("config"):
        gp = gp.sort_values("budget")
        ls = "-" if C.prec_of(cfg) == "bf16" else "--"
        ax[0].plot(gp.budget, gp.j_per_tok, ls, marker="o", ms=3, label=cfg)
    ax[0].set(xscale="log", xlabel="budget (KV length proxy)",
              ylabel="J / decode token", title=f"{task}: per-token energy (erosion)")
    ax[0].legend(fontsize=7)

    # int4/bf16 per-token energy ratio vs budget, per size: erosion = ratio -> 1
    for size in g.config.map(C.size_of).unique():
        bf = g[g.config == f"qwen3_{size.lower()}_bf16"].set_index("budget").j_per_tok
        iq = g[g.config == f"qwen3_{size.lower()}_int4"].set_index("budget").j_per_tok
        common = bf.index.intersection(iq.index)
        if len(common):
            ax[1].plot(common, (iq[common] / bf[common]).values, "-o", ms=3,
                       label=f"{size} int4/bf16")
    ax[1].axhline(1, color="r", lw=.8)
    ax[1].set(xscale="log", xlabel="budget", ylabel="int4 / bf16  J per token",
              title="erosion: ratio rising toward 1 = advantage shrinking")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / f"fig3_{task}.png", dpi=160)

    # dequant check at the largest common budget (matched length-ish)
    dq = {}
    for size in g.config.map(C.size_of).unique():
        sub = g[g.config.map(C.size_of) == size]
        b = sub.budget.max()
        bf = sub[(sub.config.str.endswith("bf16")) & (sub.budget == b)].j_per_tok
        iq = sub[(sub.config.str.endswith("int4")) & (sub.budget == b)].j_per_tok
        if len(bf) and len(iq):
            dq[size] = {"budget": int(b), "j_per_tok_bf16": float(bf.iloc[0]),
                        "j_per_tok_int4": float(iq.iloc[0]),
                        "int4_truly_cheaper": bool(iq.iloc[0] < bf.iloc[0])}
    json.dump(dq, open(out_dir / f"dequant_{task}.json", "w"), indent=2)
    print(f"[E5] {task}: dequant check {dq} -> {out_dir}")
    if (g.throttled > 0.05).any():
        print("[E5] WARN >5% throttled windows in some cells; check telemetry.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--energy", default=str(C.RESULTS / "e2"))
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--out", default=str(C.RESULTS / "e5"))
    a = p.parse_args()
    run(a.energy, a.task, a.out)
