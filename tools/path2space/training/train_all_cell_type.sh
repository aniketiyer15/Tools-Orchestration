#!/usr/bin/env bash
#SBATCH --job-name=p2s-celltype
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/celltype_%A_%a.out
#SBATCH --error=logs/celltype_%A_%a.err

set -e

DATA_DIR="${1:-${DATA_DIR:-$HOME/scratch/path2space_data}}"
TRAINING_DIR="$HOME/Tools-Orchestration/tools/path2space/training"

IK_FOLD=${SLURM_ARRAY_TASK_ID}

echo "=== Cell type fold ${IK_FOLD} (task ${SLURM_ARRAY_TASK_ID}/4) ==="
echo "Data dir: ${DATA_DIR}"

source "$HOME/Tools-Orchestration/.venv/bin/activate"
cd "$TRAINING_DIR"
mkdir -p logs

python train_cell_type.py \
    "${IK_FOLD}" \
    "${DATA_DIR}/input_data" \
    "${DATA_DIR}/output_data/Cell_type_fraction_model"

echo "=== Done: fold ${IK_FOLD} ==="
