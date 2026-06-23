#!/bin/bash
#SBATCH --job-name=em_e0
#SBATCH --account=MST114556
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e0_%j.log
#SBATCH --error=logs/e0_%j.err

module purge
module load cuda/12.4
module load miniconda3/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate energy
cd "$HOME/energy-memory"
export HF_HOME=$HOME/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TOKENIZERS_PARALLELISM=false
source .env 2>/dev/null || true

echo "=== E0: harness calibration + gate ==="
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Started: $(date)"

python -m em.e0_calibrate --config qwen3_8b_bf16 --task math
python -m em.e0_calibrate --config qwen3_8b_int4 --task math

echo "Finished: $(date)"
