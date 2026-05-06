#!/usr/bin/env bash
# Copy trained models from the training data directory into the repo.
#
# Usage: bash copy_models_to_repo.sh /path/to/data [/path/to/repo]
#
# This copies ONLY model_trained.pth files (not the large label/pred text files)
# and the cell type models into tools/path2space/models/.

set -e

DATA_DIR="${1:?Usage: bash copy_models_to_repo.sh <data_dir> [repo_dir]}"
REPO_DIR="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
MODELS_DIR="$REPO_DIR/path2space/models"

echo "=== Copying trained models ==="
echo "Source: $DATA_DIR/output_data"
echo "Target: $MODELS_DIR"
echo ""

# --- Regression models ---
REGRESSION_DIR="$MODELS_DIR/regression"
count=0
for d in "$DATA_DIR/output_data"/result_*_*; do
    if [ -f "$d/model_trained.pth" ]; then
        fold_name=$(basename "$d")
        mkdir -p "$REGRESSION_DIR/$fold_name"
        cp "$d/model_trained.pth" "$REGRESSION_DIR/$fold_name/"
        count=$((count + 1))
    fi
done
echo "Copied $count regression model folds"

# --- Cell type models ---
CT_SRC="$DATA_DIR/output_data/Cell_type_fraction_model"
CT_DST="$MODELS_DIR/cell_type"
ct_count=0
if [ -d "$CT_SRC" ]; then
    mkdir -p "$CT_DST"
    for f in "$CT_SRC"/model_fold_*.joblib; do
        [ -f "$f" ] && cp "$f" "$CT_DST/" && ct_count=$((ct_count + 1))
    done
    for f in "$CT_SRC"/best_features_fold_*.txt; do
        [ -f "$f" ] && cp "$f" "$CT_DST/"
    done
fi
echo "Copied $ct_count cell type model folds"

# --- Gene file ---
if [ -f "$DATA_DIR/input_data/gene_file.pkl" ]; then
    cp "$DATA_DIR/input_data/gene_file.pkl" "$MODELS_DIR/"
    echo "Copied gene_file.pkl"
fi

echo ""
echo "=== Done ==="
echo "Total regression folds: $count (expected: 98)"
echo "Total cell type folds: $ct_count (expected: 5)"
echo ""
echo "Next: git add and commit the new model files"
du -sh "$REGRESSION_DIR" "$CT_DST" 2>/dev/null
