# The contract. Rig-A (accuracy) and Rig-E (energy) both import from here.
# If a budget cap, a config id, or a seed lives in only one rig, E3/E4 will not join.
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# --- configs: model x precision ----------------------------------------------
# NOTE verify the exact HF repo ids before the first download. Qwen ships the
# official AWQ checkpoints separately; do not self-quantize.
CONFIGS = {
    "qwen3_8b_bf16":  {"hf": "Qwen/Qwen3-8B",      "dtype": "bfloat16", "quant": None},
    "qwen3_8b_int4":  {"hf": "Qwen/Qwen3-8B-AWQ",  "dtype": "float16",  "quant": "awq_marlin"},
    "qwen3_14b_bf16": {"hf": "Qwen/Qwen3-14B",     "dtype": "bfloat16", "quant": None},
    "qwen3_14b_int4": {"hf": "Qwen/Qwen3-14B-AWQ", "dtype": "float16",  "quant": "awq_marlin"},
    # optional third size point, sits near the 8-bit 4B threshold of the memory paper
    # "qwen3_4b_bf16":  {"hf": "Qwen/Qwen3-4B",     "dtype": "bfloat16", "quant": None},
    # "qwen3_4b_int4":  {"hf": "Qwen/Qwen3-4B-AWQ", "dtype": "float16",  "quant": "awq_marlin"},
}

SIZE_OF = {"qwen3_8b": "8B", "qwen3_14b": "14B", "qwen3_4b": "4B"}
def size_of(cfg):  return SIZE_OF[cfg.rsplit("_", 1)[0]]
def prec_of(cfg):  return cfg.rsplit("_", 1)[1]          # bf16 | int4
def family_of(cfg): return cfg.rsplit("_", 1)[0]         # qwen3_8b ...

# effective bytes/param for the cross-framework memory axis (E3 / memory paper).
# bf16 = 2.0; AWQ int4 w/ group scales ~0.5-0.6. CONFIRM against the memory paper's
# accounting (do they include KV / activations?) before reporting Fig 1.
BYTES_PER_PARAM = {"bf16": 2.0, "int4": 0.55}
PARAMS_B = {"8B": 8.19, "14B": 14.77, "4B": 4.02}        # billions, from model cards
def memory_gb(cfg):
    return PARAMS_B[size_of(cfg)] * BYTES_PER_PARAM[prec_of(cfg)]

# --- budget ladder (think-token caps) ----------------------------------------
# Rig-A truncates accuracy at exactly these positions; Rig-E measures energy at
# exactly these max_tokens caps. Same list = the join key works.
BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384]
MAX_BUDGET = max(BUDGETS)

# --- sampling (Qwen3 thinking mode, official recommendation) ------------------
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)

# --- tasks -------------------------------------------------------------------
# MATH is the difficulty-graded math task (Level 1-5 is a controlled factor);
# GPQA-Diamond is the knowledge contrast for the task-type half of H3. Energy
# rig uses ENERGY_SEED only (fixed), repeated.
#   per_level      : problems sampled per MATH level (balanced difficulty axis)
#   k              : seeds per problem (math has more problems -> fewer seeds)
#   energy_per_lvl : problems per level taken into the batch-1 energy subset
LEVELS = [1, 2, 3, 4, 5]
TASKS = {
    "math": {"k": 8,  "per_level": 50, "energy_per_lvl": 4},
    "gpqa": {"k": 8,  "per_level": None, "energy_subset": 16},
    # "aime": {"k": 32, "per_level": None, "energy_subset": 16},  # optional anchor
}
ENERGY_SEED = 0
ENERGY_REPEATS = 8          # DVFS is on, so noise floor is higher than locked-clock
WARMUP_TOKENS = 4096        # dummy decode to push the GPU to thermal steady state
SEEDS = lambda k: list(range(k))

# answer-eliciting suffix appended after a forced </think> when truncating
FORCE_CLOSE = "\n</think>\n\n"
ANSWER_CUE = "Final answer: "
