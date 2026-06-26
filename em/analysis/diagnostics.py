# Measurement diagnostics for Rig-E. Under active DVFS the headline claim
# ("INT4 is energy-dominant") only stands if the energy numbers are repeatable
# and not contaminated by throttling or by a systematic clock difference between
# the precisions being compared. This reads the energy jsonl + telemetry columns
# and reports exactly what a reviewer will ask for. Pure pandas, no GPU.
#
#   per-cell repeatability  : CV of idle-subtracted energy across the R repeats
#                             of the same (config, id, budget), then summarised
#   throttling              : fraction of windows flagged throttled by NVML
#   cap adherence           : did decode actually reach the budget cap, or stop
#                             early (n_out < budget) -> energy/budget mismatch
#   idle power              : the subtracted baseline, per run
#   cross-config clock skew : mean SM clock per config at matched budget; a
#                             systematic gap means DVFS is biasing the A vs B
#                             comparison and must be regressed out / reported
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import util as U


def cv(x):
    x = np.asarray(x, float); m = x.mean()
    return float(x.std(ddof=1) / m) if len(x) > 1 and m else float("nan")


def run(e2_dir, out_dir, cv_warn=0.08, throttle_warn=0.05, clock_skew_warn=0.05):
    en = U.load_energy(e2_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # --- per-cell repeatability over repeats -------------------------------
    cell = (en.groupby(["task", "config", "level", "id", "budget"])
              .agg(energy_cv=("energy_idle_sub", cv),
                   n_rep=("rep", "nunique"),
                   throttled=("throttled", "mean"),
                   n_out=("n_out", "mean"),
                   sm_mhz=("sm_mhz", "mean"),
                   temp_c=("temp_c", "max"))
              .reset_index())
    cell["cap_hit"] = (cell["n_out"] >= cell["budget"]).astype(int)
    cell.to_csv(Path(out_dir) / "diag_cells.csv", index=False)

    # --- summary per (task, config, budget) --------------------------------
    grp = (cell.groupby(["task", "config", "budget"])
               .agg(med_cv=("energy_cv", "median"),
                    p95_cv=("energy_cv", lambda s: np.nanpercentile(s, 95)),
                    throttle=("throttled", "mean"),
                    cap_hit_rate=("cap_hit", "mean"),
                    sm_mhz=("sm_mhz", "mean"),
                    temp_max=("temp_c", "max"))
               .reset_index())
    grp.to_csv(Path(out_dir) / "diag_summary.csv", index=False)

    idle = en.groupby(["task"])["p_idle_w"].agg(["mean", "std"]).reset_index()

    # --- cross-config clock skew at matched (task, budget) -----------------
    piv = (cell.groupby(["task", "budget", "config"])["sm_mhz"].mean()
               .reset_index())
    skew = []
    for (task, b), g in piv.groupby(["task", "budget"]):
        v = g["sm_mhz"].dropna()
        if len(v) >= 2 and v.mean():
            skew.append({"task": task, "budget": b,
                         "clock_spread_frac": float((v.max() - v.min()) / v.mean())})
    skew = pd.DataFrame(skew)

    # --- headline JSON + warnings ------------------------------------------
    report = {
        "median_energy_cv": float(np.nanmedian(cell["energy_cv"])),
        "p95_energy_cv": float(np.nanpercentile(cell["energy_cv"], 95)),
        "max_throttle_frac": float(cell["throttled"].max()),
        "frac_cells_throttled": float((cell["throttled"] > 0).mean()),
        "min_cap_hit_rate": float(grp["cap_hit_rate"].min()),
        "max_clock_skew_frac": float(skew["clock_spread_frac"].max()) if len(skew) else None,
        "idle_power_w": idle.to_dict("records"),
    }
    report["gate"] = {
        "cv_ok": report["p95_energy_cv"] <= cv_warn,
        "throttle_ok": report["max_throttle_frac"] <= throttle_warn,
        "clock_skew_ok": (report["max_clock_skew_frac"] or 0) <= clock_skew_warn,
    }
    json.dump(report, open(Path(out_dir) / "diag_report.json", "w"), indent=2)

    # --- figures -----------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(cell["energy_cv"].dropna(), bins=30)
    ax[0].axvline(cv_warn, color="r", ls="--", lw=.9, label=f"warn {cv_warn}")
    ax[0].set(xlabel="per-cell energy CV (across repeats)", ylabel="cells",
              title="repeatability under DVFS"); ax[0].legend()
    for cfg, g in grp.groupby("config"):
        g = g.sort_values("budget")
        ax[1].plot(g.budget, g.sm_mhz, "-o", ms=3, label=cfg)
    ax[1].set(xscale="log", xlabel="budget", ylabel="mean SM clock (MHz)",
              title="clock by config (skew = DVFS bias)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(Path(out_dir) / "diag_overview.png", dpi=160)

    print(json.dumps(report, indent=2))
    g = report["gate"]
    if not all(g.values()):
        print("[diag] WARNING:",
              "; ".join(k for k, v in g.items() if not v),
              "-- inspect diag_summary.csv before trusting energy claims.")
    else:
        print("[diag] energy measurements pass CV / throttle / clock-skew gates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--energy", default=str(C.RESULTS / "e2"))
    p.add_argument("--out", default=str(C.RESULTS / "diag"))
    a = p.parse_args()
    run(a.energy, a.out)
