#!/bin/bash
#SBATCH --job-name=em_e2
#SBATCH --account=MST114556
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/e2_%j.log
#SBATCH --error=logs/e2_%j.err

# Rig-E: batch-1 energy sweep. ONE job holds the GPU for the whole sweep so the
# idle baseline and thermal state stay consistent across configs. No clock lock
# on this cluster -> DVFS is on; telemetry.py logs SM clock/temp/throttle per
# window and e5/analysis regress it out. Do not co-schedule other GPU work here.
#
# Note: a Taiwania-3 node holds several GPUs; gres=gpu:1 gives one, but node-level
# thermal coupling from neighbours is the residual noise source we cannot remove,
# only average over (round-robin + repeats). If a clock-locked single card ever
# becomes available, run this there instead and the numbers get much tighter.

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
export CUDA_VISIBLE_DEVICES=0
source .env 2>/dev/null || true

TSK=${1:-math}

echo "=== E2: batch-1 energy sweep (DVFS-active) ==="
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME"
echo "task=$TSK repeats=${EM_REPEATS:-8}"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Started: $(date)"

python -m em.e2_energy --task "$TSK" --out results/e2 \
    --repeats "${EM_REPEATS:-8}" --gpu 0

echo "Finished: $(date)"
