# Path2Space Model Training

Training scripts for the Path2Space regression and cell type fraction models.
Run these on a GPU cluster (e.g., Cluster Phoenix) to produce the full set of
pre-trained models needed for inference.

## Quick Start

```bash
# 1. Download training data from Zenodo (3.8GB + 232MB)
bash download_training_data.sh /scratch/$USER/path2space_data

# 2. Activate the venv
source /path/to/Tools-Orchestration/.venv/bin/activate

# 3. Train all 98 regression folds (SLURM array job)
cd tools/path2space/training
DATA_DIR=/scratch/$USER/path2space_data sbatch train_all_folds.sh

# 4. Train all 5 cell type folds
DATA_DIR=/scratch/$USER/path2space_data sbatch train_all_cell_type.sh

# 5. Copy trained models back into the repo
bash copy_models_to_repo.sh /scratch/$USER/path2space_data /path/to/Tools-Orchestration/tools
```

## What Gets Trained

| Model | Folds | Output | GPU | Est. Time |
|---|---|---|---|---|
| Regression MLP (768 → 14K genes) | 14 outer × 7 inner = 98 | `result_<ik>_<il>/model_trained.pth` | Yes | ~2-3 hrs total (array) |
| Cell type sklearn MLP (1K genes → 3 fractions) | 5 | `model_fold_<i>.joblib` | No (CPU) | ~1 hr total (array) |

## Files

| File | Purpose |
|---|---|
| `download_training_data.sh` | Download input_data.zip + output_data.zip from Zenodo |
| `train_regression.py` | Train one regression fold |
| `train_all_folds.sh` | SLURM array job for all 98 regression folds |
| `train_cell_type.py` | Train one cell type fold |
| `train_all_cell_type.sh` | SLURM array job for all 5 cell type folds |
| `copy_models_to_repo.sh` | Copy trained .pth/.joblib into tools/path2space/models/ |
| `model_MLP.py` | MLP model definitions + training/predict loops (from Path2Space) |
| `utils.py` | Dataset class, data loading, metrics (from Path2Space) |
