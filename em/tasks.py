# Task loading, answer extraction, scoring. MATH carries Level 1-5 and subject so
# difficulty is a controlled factor; GPQA-Diamond is the knowledge contrast for
# the task-type half of H3. Every parse failure is recorded, never silently 0.
import re, random
from datasets import load_dataset
from .math_equiv import is_equiv, gold_from_solution, pred_from_output

CHOICE = re.compile(r"\b([ABCD])\b")
MATH_DS = "qwedsacf/competition_math"   # re-host the official repo now points to
LEVELS = [1, 2, 3, 4, 5]


def _level_int(s):
    m = re.search(r"(\d)", str(s))
    return int(m.group(1)) if m else None


def load_math(seed=0, per_level=50, levels=LEVELS, split="test"):
    # 5000-problem test set; subsample a balanced, subject-spread slice per level
    # so the difficulty axis is balanced and compute stays sane.
    ds = load_dataset(MATH_DS, split=split)
    by_level = {l: [] for l in levels}
    for i, r in enumerate(ds):
        lv = _level_int(r["level"])
        if lv not in by_level: continue
        gold = gold_from_solution(r["solution"])
        if gold is None: continue                       # ungradeable, drop
        by_level[lv].append({"task": "math", "level": lv, "subject": r["type"],
                             "id": f"math-L{lv}-{i}", "question": r["problem"],
                             "gold": gold})
    rng = random.Random(seed)
    rows = []
    for lv in levels:
        pool = by_level[lv]; rng.shuffle(pool)
        rows += pool[:per_level]
    return rows


def load_gpqa(seed=0, **_):
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    rng = random.Random(seed)
    rows = []
    for i, r in enumerate(ds):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"],
                r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = [0, 1, 2, 3]; rng.shuffle(order)
        gold = "ABCD"[order.index(0)]
        block = "\n".join(f"{c}) {opts[o]}" for c, o in zip("ABCD", order))
        rows.append({"task": "gpqa", "level": 0, "subject": "gpqa", "id": f"gpqa-{i}",
                     "gold": gold, "question": f"{r['Question']}\n\n{block}"})
    return rows


def load_aime(seed=0, **_):    # optional hard anchor above MATH L5
    rows = []
    for ds_id in ("Maxwell-Jia/AIME_2024", "yentinglin/aime_2025"):
        ds = load_dataset(ds_id, split="train")
        for i, r in enumerate(ds):
            q = r.get("Problem") or r.get("problem") or r.get("question")
            a = r.get("Answer") or r.get("answer")
            rows.append({"task": "aime", "level": 6, "subject": "aime",
                         "id": f"{ds_id.split('/')[-1]}-{i}",
                         "question": q, "gold": str(a).strip()})
    return rows


LOADERS = {"math": load_math, "gpqa": load_gpqa, "aime": load_aime}


def load_task(name, seed=0, **kw):
    return LOADERS[name](seed=seed, **kw)


def prompt_for(row):
    if row["task"] == "math":
        return (row["question"] + "\n\nSolve step by step. Put the final answer "
                "in \\boxed{}.")
    if row["task"] == "aime":
        return (row["question"] + "\n\nReason step by step, then give the final "
                "integer answer in \\boxed{}.")
    return (row["question"] + "\n\nReason step by step, then answer with the "
            "single letter (A, B, C or D) in \\boxed{}.")


def extract(task, text):
    # returns (answer_or_None, parsed_ok)
    if task in ("math",):
        p = pred_from_output(text)
        return (p, p is not None)
    if task == "aime":
        p = pred_from_output(text)
        if p is not None:
            d = re.search(r"-?\d{1,4}", p)
            if d: return d.group(0), True
        tail = re.findall(r"-?\d{1,4}", text[-200:])
        return (tail[-1], False) if tail else (None, False)
    p = pred_from_output(text)                          # gpqa
    if p:
        c = CHOICE.search(p.upper())
        if c: return c.group(1), True
    c = CHOICE.search(text[-100:].upper())
    return (c.group(1), False) if c else (None, False)


def score(task, pred, gold):
    if pred is None: return 0
    if task == "math":
        return int(is_equiv(pred, gold))
    if task == "aime":
        try: return int(int(pred) == int(gold))
        except ValueError: return 0
    return int(pred.upper() == gold.upper())
