# Reconstruct accuracy-vs-budget from E1 traces. Truncate the think block at each
# ladder budget, force a close, re-elicit the answer in one batched pass. Output
# is the per-(id,seed,config,budget) accuracy table consumed by E3/E4, plus the
# natural-length column the E7 bias check needs.
import argparse, json
from pathlib import Path
import pandas as pd
from . import config as C, tasks as T
from .engine import build_engine, chat_ids, truncated_prompt_ids, sampling


def run(cfg, task, trace_file, out_dir, answer_tokens=512):
    rows = [json.loads(l) for l in open(trace_file)]
    gold = {r["id"]: r["gold"] for r in rows}
    level = {r["id"]: r["level"] for r in rows}
    llm, tok = build_engine(cfg)

    # prompt token ids per problem, built once
    src = T.load_task(task, per_level=C.TASKS[task].get("per_level"))
    pmap = {r["id"]: chat_ids(tok, T.prompt_for(r)) for r in src}

    reqs, meta, recs = [], [], []
    for r in rows:
        n = r["n_think"]
        for b in C.BUDGETS:
            if b >= n:                      # trace ends before this cap
                recs.append((r["id"], r["seed"], cfg, task, r["level"], b,
                             r["nat_correct"], r["nat_parsed"], n, "natural"))
            else:
                ids = truncated_prompt_ids(pmap[r["id"]], r["think_ids"], b, tok)
                reqs.append({"prompt_token_ids": ids})
                meta.append((r["id"], r["seed"], b, n))

    if reqs:
        outs = llm.generate(reqs, [sampling(answer_tokens, 0) for _ in reqs])
        for (rid, s, b, n), o in zip(meta, outs):
            pred, ok = T.extract(task, tok.decode(o.outputs[0].token_ids))
            recs.append((rid, s, cfg, task, level[rid], b,
                         T.score(task, pred, gold[rid]), ok, n, "forced"))

    df = pd.DataFrame(recs, columns=["id", "seed", "config", "task", "level",
                                     "budget", "correct", "parsed", "n_think", "mode"])
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"acc_{task}_{cfg}.parquet"
    df.to_parquet(fp, index=False)
    print(f"[trunc] {cfg} {task}: {len(df)} rows, "
          f"parse_fail={1 - df['parsed'].mean():.3f} -> {fp}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=list(C.CONFIGS))
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--traces", required=True)
    p.add_argument("--out", default=str(C.RESULTS / "acc"))
    a = p.parse_args()
    run(a.config, a.task, a.traces, a.out)
