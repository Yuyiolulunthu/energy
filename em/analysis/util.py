# Shared loaders + cluster bootstrap. The resampling unit is the problem id
# (carry all of its seeds/reps together) — that's the right unit because seeds
# within a problem are not independent draws of difficulty.
import glob
import numpy as np
import pandas as pd
from .. import config as C


def load_acc(acc_dir):
    fs = glob.glob(f"{acc_dir}/acc_*.parquet")
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def load_energy(e2_dir):
    fs = glob.glob(f"{e2_dir}/energy_*.jsonl")
    df = pd.concat([pd.read_json(f, lines=True) for f in fs], ignore_index=True)
    df["decode_j"] = df["energy_idle_sub"] - df["prefill_j"]
    df["j_per_tok"] = df["decode_j"] / df["n_out"].clip(lower=1)
    return df


def _wmean(df, by, val, weights):
    w = df["id"].map(weights).fillna(0.0).values
    g = df.assign(_w=w, _wv=w * df[val].values).groupby(by)
    return (g["_wv"].sum() / g["_w"].sum()).rename(val).reset_index()


def acc_curve(acc, ids_weight=None):
    if ids_weight is None:
        return (acc.groupby(["task", "config", "budget"])["correct"]
                .mean().rename("acc").reset_index())
    return _wmean(acc, ["task", "config", "budget"], "correct", ids_weight) \
        .rename(columns={"correct": "acc"})


def energy_curve(en, ids_weight=None, col="energy_idle_sub", name="energy"):
    if ids_weight is None:
        return (en.groupby(["task", "config", "budget"])[col]
                .mean().rename(name).reset_index())
    return _wmean(en, ["task", "config", "budget"], col, ids_weight) \
        .rename(columns={col: name})


def boot_weights(ids, rng):
    s = rng.choice(ids, size=len(ids), replace=True)
    u, c = np.unique(s, return_counts=True)
    return dict(zip(u, c))


def pareto_energy_to_reach(points, A_grid):
    # points: DataFrame[acc, energy]. E(A) = min energy among points with acc>=A.
    out = np.full(len(A_grid), np.nan)
    a = points["acc"].values; e = points["energy"].values
    for i, A in enumerate(A_grid):
        mask = a >= A
        if mask.any(): out[i] = e[mask].min()
    return out
