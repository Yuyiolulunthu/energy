# E2 / Rig-E. Batch-1 energy at every ladder cap, with Zeus. No clock lock on the
# cluster, so the controls are: warm to thermal steady state, round-robin the
# configs inside each problem, repeat, log telemetry, subtract idle as power x
# window-time (not a fixed-energy offset).
#
# Unlike Rig-A this loads every config in turn -> run it as ONE job that holds the
# GPU for the whole sweep, otherwise warm-up state and idle baseline drift between
# jobs. Configs share the GPU sequentially via separate vLLM engines.
import argparse, json, time, gc
from pathlib import Path
import torch
from zeus.monitor import ZeusMonitor
from . import config as C, tasks as T
from .engine import build_engine, chat_ids, sampling
from .telemetry import Telemetry, nvml_init, nvml_shutdown


def measure_idle(monitor, seconds=60):
    monitor.begin_window("idle")
    time.sleep(seconds)
    m = monitor.end_window("idle")
    return m.total_energy / m.time          # watts


def warmup(llm, tok):
    ids = chat_ids(tok, "Warm up the device. Count slowly.")
    llm.generate([{"prompt_token_ids": ids}], sampling(C.WARMUP_TOKENS, 0))


def measure(llm, monitor, tele, p_idle, prompt_ids, cap, tag):
    t0 = time.time()
    monitor.begin_window(tag)
    out = llm.generate([{"prompt_token_ids": prompt_ids}], sampling(cap, C.ENERGY_SEED))
    m = monitor.end_window(tag)
    t1 = time.time()
    n_out = len(out[0].outputs[0].token_ids)
    tl = tele.summary(t0, t1)
    e_corr = m.total_energy - p_idle * m.time
    return dict(energy_j=m.total_energy, energy_idle_sub=e_corr, time_s=m.time,
                n_out=n_out, **tl)


def run(task, out_dir, subset=None, repeats=C.ENERGY_REPEATS, gpu=0):
    rows = T.load_task(task, seed=0, per_level=C.TASKS[task].get("per_level"))
    lvl = {r["id"]: r["level"] for r in rows}

    # energy subset: stratify across difficulty for MATH so every Level is
    # represented (the crossover-vs-difficulty figure needs all of them);
    # otherwise a flat index-strided slice.
    if C.TASKS[task].get("per_level"):
        per = C.TASKS[task]["energy_per_lvl"]
        chosen = []
        for L in C.LEVELS:
            chosen += [r for r in rows if r["level"] == L][:per]
    else:
        n = subset or C.TASKS[task]["energy_subset"]
        chosen = rows[:: max(1, len(rows) // n)][:n]
    ids_user = [r["id"] for r in chosen]

    nvml_init(); tele = Telemetry(gpu=gpu); tele.start()
    monitor = ZeusMonitor(gpu_indices=[gpu])
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fp = open(out_dir / f"energy_{task}.jsonl", "w")

    p_idle = measure_idle(monitor)
    print(f"[E2] idle power = {p_idle:.1f} W")

    # round-robin: outer loop over configs is unavoidable (engine reload is
    # expensive), but we interleave at the repeat level by sweeping all problems
    # and budgets per config, many repeats, and tag every row with telemetry so
    # any cross-config DVFS drift is visible and regressable post-hoc.
    for cfg in C.CONFIGS:
        llm, tok = build_engine(cfg, seed=C.ENERGY_SEED)
        pmap = {r["id"]: chat_ids(tok, T.prompt_for(r)) for r in chosen}
        warmup(llm, tok)

        for rep in range(repeats):
            for rid in ids_user:
                pid = pmap[rid]
                # prefill-only reference for the decode/prefill split
                pf = measure(llm, monitor, tele, p_idle, pid, 1,
                             f"{cfg}-{rid}-pf-{rep}")
                for b in C.BUDGETS:
                    row = measure(llm, monitor, tele, p_idle, pid, b,
                                  f"{cfg}-{rid}-{b}-{rep}")
                    row.update(dict(config=cfg, task=task, id=rid, budget=b,
                                    level=lvl[rid], rep=rep,
                                    prefill_j=pf["energy_idle_sub"], p_idle_w=p_idle))
                    fp.write(json.dumps(row) + "\n"); fp.flush()
            print(f"[E2] {cfg} rep {rep+1}/{repeats} done")

        del llm; gc.collect(); torch.cuda.empty_cache()

    fp.close(); tele.stop(); nvml_shutdown()
    print(f"[E2] {task} -> {out_dir/('energy_'+task+'.jsonl')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--out", default=str(C.RESULTS / "e2"))
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--repeats", type=int, default=C.ENERGY_REPEATS)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    run(a.task, a.out, a.subset, a.repeats, a.gpu)
