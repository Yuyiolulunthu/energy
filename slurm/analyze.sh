#!/bin/bash
#SBATCH --job-name=em_analyze
#SBATCH --account=MST114556
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/analyze_%j.log
#SBATCH --error=logs/analyze_%j.err

# All analysis is CPU-only (no --gres). Run after E1+truncate and E2 finish.

module purge
module load miniconda3/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate energy
cd "$HOME/energy-memory"

echo "=== analysis: E3 E4 E5 E6 E7 ==="
echo "Started: $(date)"

# pooled (all difficulties) + per-task mechanism
for T in math gpqa; do
  python -m em.analysis.e3_frontier  --task "$T"
  python -m em.analysis.e5_mechanism --task "$T"
  for S in 8B 14B; do
    python -m em.analysis.e4_crossover --task "$T" --size "$S"
  done
done

# MATH difficulty axis: gap(A) and crossover per Level -> the H3 difficulty figure
for L in 1 2 3 4 5; do
  python -m em.analysis.e3_frontier --task math --level "$L"
  for S in 8B 14B; do
    python -m em.analysis.e4_crossover --task math --size "$S" --level "$L"
  done
done

python -m em.analysis.e6_e7_e8 e6
python -m em.analysis.e6_e7_e8 e7

echo "Finished: $(date)"
