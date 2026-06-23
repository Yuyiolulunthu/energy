# vLLM wrapper + Qwen3 thinking-mode prompting + the think/answer split that the
# whole budget axis depends on.
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from . import config as C


def build_engine(cfg, max_model_len=20480, gpu_mem=0.92, seed=C.ENERGY_SEED):
    m = C.CONFIGS[cfg]
    llm = LLM(model=m["hf"], dtype=m["dtype"], quantization=m["quant"],
              max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
              enforce_eager=False, seed=seed, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(m["hf"], trust_remote_code=True)
    return llm, tok


def chat_ids(tok, user_text):
    msgs = [{"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                   enable_thinking=True)


def sampling(max_tokens, seed):
    return SamplingParams(max_tokens=max_tokens, seed=seed, **C.SAMPLING)


# </think> may be one or several tokens; find it as a subsequence so the split is
# exact at token level rather than guessing from decoded char offsets.
def _find_subseq(hay, needle):
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return -1


def split_think(tok, out_ids, close_ids=None):
    if close_ids is None:
        close_ids = tok.encode("</think>", add_special_tokens=False)
    j = _find_subseq(out_ids, close_ids)
    if j < 0:                                   # never closed -> all of it is think
        return list(out_ids), [], len(out_ids)
    return list(out_ids[:j]), list(out_ids[j + len(close_ids):]), j


def truncated_prompt_ids(prompt_ids, think_ids, budget, tok):
    # prompt + first `budget` think tokens + forced close + answer cue.
    # Matches Rig-E's max_tokens cap at the same budget (prefix is identical
    # under a fixed seed; only the forced-close tokens differ, energy of which
    # is negligible and noted in the method).
    cue = tok.encode(C.FORCE_CLOSE + C.ANSWER_CUE, add_special_tokens=False)
    return list(prompt_ids) + list(think_ids[:budget]) + cue
