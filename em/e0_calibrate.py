# E0. Calibration + gate. On the cluster the gate is no longer "can we lock the
# clock" but "is the noise floor low enough that gap(A) can clear zero". Four
# checks; the last one is the glue between Rig-A and Rig-E.
import argparse, json, time, statistics as st
from pathlib import Path
from zeus.monitor import ZeusMonitor
from . import config as C, tasks as T
from .engine import build_engine, chat_ids, sampling, split_think
from .telemetry import Telemetry, nvml_init, nvml_shutdown


def cv(xs):
    m = st.mean(xs); return st.pstdev(xs) / m if m else float("nan")


def run(cfg, task, out_dir, gpu=0, n_repeat=8, cap=4096, cv_target=0.05):
    rows = T.load_task(task, seed=0)
    probe = rows[len(rows) // 2]
    nvml_init(); tele = Telemetry(gpu=gpu); tele.start()
    mon = ZeusMonitor(gpu_indices=[gpu])
    llm, tok = build_engine(cfg, seed=C.ENERGY_SEED)
    pid = chat_ids(tok, T.prompt_for(probe))
    rep = {}

    # 1. idle power
    mon.begin_window("idle"); time.sleep(60); mi = mon.end_window("idle")
    p_idle = mi.total_energy / mi.time
    rep["idle_power_w"] = p_idle

    # warm
    llm.generate([{"prompt_token_ids": pid}], sampling(C.WARMUP_TOKENS, 0))

    # 2. repeatability CV at fixed seed/config/problem
    es = []
    for i in range(n_repeat):
        t0 = time.time(); mon.begin_window(f"r{i}")
        llm.generate([{"prompt_token_ids": pid}], sampling(cap, C.ENERGY_SEED))
        m = mon.end_window(f"r{i}"); t1 = time.time()
        es.append(m.total_energy - p_idle * m.time)
    rep["energy_cv"] = cv(es)
    rep["energy_mean_j"] = st.mean(es)

    # 3. prefill / decode split sanity
    mon.begin_window("pf")
    llm.generate([{"prompt_token_ids": pid}], sampling(1, C.ENERGY_SEED))
    mp = mon.end_window("pf")
    rep["prefill_j"] = mp.total_energy - p_idle * mp.time
    rep["decode_j_est"] = rep["energy_mean_j"] - rep["prefill_j"]

    # 4. determinism: cap=B prefix must equal first B tokens of cap=MAX.
    full = llm.generate([{"prompt_token_ids": pid}],
                        sampling(C.MAX_BUDGET, C.ENERGY_SEED))[0].outputs[0].token_ids
    ok = True
    for b in (256, 1024, 4096):
        if b >= len(full): continue
        short = llm.generate([{"prompt_token_ids": pid}],
                             sampling(b, C.ENERGY_SEED))[0].outputs[0].token_ids
        ok &= (list(short) == list(full[:len(short)]))
    rep["prefix_determinism"] = bool(ok)

    tele.stop(); nvml_shutdown()
    rep["gate_pass"] = bool(rep["energy_cv"] <= cv_target and rep["prefix_determinism"])

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out_dir / f"e0_{task}_{cfg}.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))
    if not rep["prefix_determinism"]:
        print("[E0] FAIL determinism: ladder will not align with truncation. "
              "Check vLLM per-request seeding before running E2.")
    if rep["energy_cv"] > cv_target:
        print(f"[E0] WARN CV={rep['energy_cv']:.3f} > {cv_target}. Raise repeats "
              "or rerun the gap(A) pilot to confirm the effect still clears it.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="qwen3_8b_bf16", choices=list(C.CONFIGS))
    p.add_argument("--task", default="aime", choices=list(C.TASKS))
    p.add_argument("--out", default=str(C.RESULTS / "e0"))
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    run(a.config, a.task, a.out, a.gpu)
