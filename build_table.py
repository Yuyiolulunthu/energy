#!/usr/bin/env python3


import argparse
import glob

import pandas as pd
from transformers import AutoConfig

# 標稱參數量,單位個。INT4 與 bf16 共用同一個權重數,差別在每參數 bytes
NOMINAL_PARAMS = {
    "Qwen/Qwen3-4B": 4.0e9,
    "Qwen/Qwen3-8B": 8.19e9,
    "Qwen/Qwen3-14B": 14.8e9,
    "Qwen/Qwen3-32B": 32.8e9,
}

# 每參數 bytes。AWQ INT4 含 scale 與 zero point,略高於 0.5,用 0.55 近似
BYTES_PER_PARAM = {"bf16": 2.0, "int4": 0.55}


def norm_precision(q):
    if q is None or str(q).lower() in ("", "none", "bf16", "fp16", "float16"):
        return "bf16"
    return "int4"  # awq awq_marlin gptq 一律歸 int4


def base_model_id(model_id):
    # AWQ 權重的 repo 名常帶 -AWQ,記憶體要對到同尺寸的 base 取架構與參數量
    return model_id.replace("-AWQ", "").replace("-awq", "")


def peak_mem_gb(model_id, precision, n_tokens, kv_bytes, prompt_tokens):
    base = base_model_id(model_id)
    cfg = AutoConfig.from_pretrained(base)
    n_layers = cfg.num_hidden_layers
    n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    params = NOMINAL_PARAMS.get(base, NOMINAL_PARAMS.get(model_id))
    weight_bytes = params * BYTES_PER_PARAM[precision]

    seq = prompt_tokens + n_tokens
    kv_cache_bytes = 2 * n_layers * n_kv * head_dim * seq * kv_bytes

    return (weight_bytes + kv_cache_bytes) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--energy-glob", required=True)
    ap.add_argument("--accuracy", required=True)
    ap.add_argument("--out", default="table.csv")
    ap.add_argument("--kv-bytes", type=float, default=2.0)  # KV cache 元素 bytes,fp16 為 2
    ap.add_argument("--prompt-tokens", type=int, default=64)
    args = ap.parse_args()

    energy_files = sorted(glob.glob(args.energy_glob))
    if not energy_files:
        raise SystemExit(f"找不到 energy CSV:{args.energy_glob}")
    energy = pd.concat([pd.read_csv(f) for f in energy_files], ignore_index=True)

    energy["precision"] = energy["quantization"].apply(norm_precision)
    energy = energy.rename(columns={"max_tokens": "budget"})
    energy_cols = ["model", "precision", "budget", "total_j", "decode_j", "n_tokens"]
    energy = energy[energy_cols]

    acc = pd.read_csv(args.accuracy)
    acc["precision"] = acc["precision"].apply(norm_precision)
    acc = acc[["model", "precision", "budget", "accuracy"]]

    df = pd.merge(energy, acc, on=["model", "precision", "budget"], how="inner")
    if df.empty:
        raise SystemExit("merge 後是空的,檢查 model precision budget 三欄對不對得上")

    df["peak_mem_gb"] = df.apply(
        lambda r: peak_mem_gb(
            r["model"], r["precision"], r["n_tokens"], args.kv_bytes, args.prompt_tokens
        ),
        axis=1,
    )

    df = df[
        ["model", "precision", "budget", "accuracy",
         "total_j", "decode_j", "n_tokens", "peak_mem_gb"]
    ].sort_values(["model", "precision", "budget"])

    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {args.out},共 {len(df)} 列")


if __name__ == "__main__":
    main()
