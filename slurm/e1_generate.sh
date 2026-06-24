#!/bin/bash
#SBATCH --job-name=em_e1
#SBATCH --account=MST114556
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e1_%A_%a.log
#SBATCH --error=logs/e1_%A_%a.err
#SBATCH --array=0-7

# Rig-A: high-throughput trace generation + post-hoc truncation.
# 8 array tasks = 4 configs x 2 tasks. Clock is irrelevant here, so any node.

module purge
module load cuda/12.4
module load miniconda3/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate energy
cd "$HOME/energy-memory"
export HF_HOME=$HOME/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TOKENIZERS_PARALLELISM=false
# GPQA is gated: export HF_TOKEN below or huggingface-cli login on the login node.
# If compute nodes are offline, prefetch first then uncomment:
# export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
source .env 2>/dev/null || true

CONFIGS=(qwen3_8b_bf16 qwen3_8b_int4 qwen3_14b_bf16 qwen3_14b_int4)
TASKS=(math gpqa)
CFG=${CONFIGS[$((SLURM_ARRAY_TASK_ID / 2))]}
TSK=${TASKS[$((SLURM_ARRAY_TASK_ID % 2))]}

echo "=== E1: generate + truncate ==="
echo "Job $SLURM_JOB_ID.$SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME"
echo "config=$CFG task=$TSK"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Started: $(date)"

python -m em.e1_generate --config "$CFG" --task "$TSK" --out results/e1
python -m em.truncate    --config "$CFG" --task "$TSK" \
    --traces "results/e1/traces_${TSK}_${CFG}.jsonl" --out results/acc

echo "Finished: $(date)"
