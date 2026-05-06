#!/usr/bin/env bash
# Download Path2Space training data from Zenodo.
# Run this on the cluster where you have disk space.
#
# Usage: bash download_training_data.sh /path/to/data_dir

set -e

DATA_DIR="${1:-.}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "=== Downloading Path2Space training data from Zenodo ==="
echo "Target: $DATA_DIR"

# input_data.zip (3.8GB) — contains:
#   ge_actual.pkl           — ground truth gene expression
#   gene_file.pkl           — gene names
#   train_valid_test_idx.npz — cross-validation split indices (14 outer x 7 inner)
#   spots/                  — spot coordinates for ST slides
#   slides/                 — sample slide files
#   metadata.csv            — slide metadata
if [ ! -f "input_data.zip" ]; then
    echo "Downloading input_data.zip (3.8 GB)..."
    curl -L -o input_data.zip "https://zenodo.org/records/14729337/files/input_data.zip"
else
    echo "input_data.zip already exists, skipping download"
fi

# output_data.zip (232MB) — contains:
#   features.pkl            — pre-computed CTransPath features for ST slides
#   result_0_0/             — demo trained model (1 fold)
#   Cell_type_fraction_model/ — demo cell type model (1 fold)
if [ ! -f "output_data.zip" ]; then
    echo "Downloading output_data.zip (232 MB)..."
    curl -L -o output_data.zip "https://zenodo.org/records/14729337/files/output_data.zip"
else
    echo "output_data.zip already exists, skipping download"
fi

echo ""
echo "=== Extracting ==="

if [ ! -d "input_data" ]; then
    echo "Extracting input_data.zip..."
    unzip -q input_data.zip
else
    echo "input_data/ already exists, skipping extraction"
fi

if [ ! -d "output_data" ]; then
    echo "Extracting output_data.zip..."
    unzip -q output_data.zip
else
    echo "output_data/ already exists, skipping extraction"
fi

echo ""
echo "=== Done ==="
echo ""
echo "Directory structure:"
echo "  $DATA_DIR/input_data/   — training inputs (gene expression, splits)"
echo "  $DATA_DIR/output_data/  — pre-computed features + output dir for trained models"
echo ""
echo "Next steps:"
echo "  1. Train regression models (98 folds):  sbatch train_all_folds.sh $DATA_DIR"
echo "  2. Train cell type models (5 folds):    sbatch train_all_cell_type.sh $DATA_DIR"
echo "  3. Copy trained models to repo:         bash copy_models_to_repo.sh $DATA_DIR"
