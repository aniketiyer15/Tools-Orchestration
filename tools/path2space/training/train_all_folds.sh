#!/usr/bin/env bash
#SBATCH --job-name=p2s-regression
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-97
#SBATCH --output=logs/regression_%A_%a.out
#SBATCH --error=logs/regression_%A_%a.err

set -e

DATA_DIR="${1:-${DATA_DIR:-$HOME/scratch/path2space_data}}"
TRAINING_DIR="$HOME/Tools-Orchestration/tools/path2space/training"

N_INNER=7
IK_FOLD=$((SLURM_ARRAY_TASK_ID / N_INNER))
IL_FOLD=$((SLURM_ARRAY_TASK_ID % N_INNER))

echo "=== Regression fold ik=${IK_FOLD} il=${IL_FOLD} (task ${SLURM_ARRAY_TASK_ID}/97) ==="
echo "Data dir: ${DATA_DIR}"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo none)"

source "$HOME/Tools-Orchestration/.venv/bin/activate"
cd "$TRAINING_DIR"
mkdir -p logs

python train_regression.py \
    "${DATA_DIR}/input_data" \
    "${DATA_DIR}/output_data" \
    "${IK_FOLD}" \
    "${IL_FOLD}" \
    500

echo "=== Done: ik=${IK_FOLD} il=${IL_FOLD} ==="
