# E1 / Rig-A. Generate one full-length trace per (problem, seed) at MAX_BUDGET,
# high throughput. Budget axis is reconstructed later by truncate.py. One config
# per job (pass --config); models are too big to co-resident.
import argparse, json, time
from pathlib import Path
from . import config as C, tasks as T
from .engine import build_engine, chat_ids, split_think, sampling


def run(cfg, task, out_dir, k=None, limit=None):
    k = k or C.TASKS[task]["k"]
    rows = T.load_task(task, seed=0, per_level=C.TASKS[task].get("per_level"))
    if limit: rows = rows[:limit]

    llm, tok = build_engine(cfg)
    close_ids = tok.encode("</think>", add_special_tokens=False)

    # flatten (problem, seed) into one batch so vLLM schedules it as one big run
    reqs, meta = [], []
    for r in rows:
        pid_ids = chat_ids(tok, T.prompt_for(r))
        for s in C.SEEDS(k):
            reqs.append({"prompt_token_ids": pid_ids})
            meta.append((r, s, pid_ids))

    t0 = time.time()
    outs = llm.generate(reqs, [sampling(C.MAX_BUDGET, s) for _, s, _ in meta])
    dt = time.time() - t0

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / f"traces_{task}_{cfg}.jsonl"
    n_unclosed = 0
    with open(fpath, "w") as f:
        for (r, s, pid_ids), o in zip(meta, outs):
            out_ids = list(o.outputs[0].token_ids)
            think, ans_ids, jclose = split_think(tok, out_ids, close_ids)
            if jclose == len(out_ids): n_unclosed += 1
            ans_text = tok.decode(ans_ids) if ans_ids else tok.decode(out_ids)
            pred, ok = T.extract(task, ans_text)
            f.write(json.dumps({
                "id": r["id"], "task": task, "config": cfg, "seed": s,
                "level": r["level"], "subject": r["subject"],
                "gold": r["gold"], "n_prompt": len(pid_ids),
                "think_ids": think, "n_think": len(think),
                "nat_pred": pred, "nat_parsed": ok,
                "nat_correct": T.score(task, pred, r["gold"]),
            }) + "\n")
    print(f"[E1] {cfg} {task}: {len(meta)} traces in {dt:.0f}s, "
          f"unclosed={n_unclosed} -> {fpath}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=list(C.CONFIGS))
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--out", default=str(C.RESULTS / "e1"))
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)   # smoke test
    a = p.parse_args()
    run(a.config, a.task, a.out, a.k, a.limit)
