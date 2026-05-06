"""Predict cell type fractions (TILs, Stromal, Epithelial) from predicted gene expression.

Adapted from Path2Space predict_cell_type.py (inference only).
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("path2space.cell_type_prediction")


def predict_cell_type_fractions(
    models_dir: str,
    X: pd.DataFrame,
    cell_types: list = None,
) -> pd.DataFrame:
    """Predict cell type fractions from predicted gene expression values.

    Args:
        models_dir: Directory containing model_fold_<i>.joblib and
                     best_features_fold_<i>.txt for each fold.
        X: DataFrame where columns are gene names (predicted ST values).
        cell_types: List of cell type names (default: TILs, Stromal, Epithelial).

    Returns:
        DataFrame with columns for each cell type, indexed by tile name.
    """
    if cell_types is None:
        cell_types = ["TILs", "Stromal", "Epithelial"]

    models_dir = Path(models_dir)

    # Discover fold models
    fold_models = sorted(models_dir.glob("model_fold_*.joblib"))
    if not fold_models:
        raise FileNotFoundError(f"No model_fold_*.joblib files found in {models_dir}")

    num_folds = len(fold_models)
    logger.info("Found %d cell type fold models in %s", num_folds, models_dir)

    predictions = []

    for fold in range(num_folds):
        model_path = models_dir / f"model_fold_{fold}.joblib"
        feature_path = models_dir / f"best_features_fold_{fold}.txt"

        if not model_path.exists() or not feature_path.exists():
            logger.warning("Missing model or features for fold %d, skipping", fold)
            continue

        model = joblib.load(model_path)

        with open(feature_path, "r") as f:
            best_features = [line.strip() for line in f if line.strip()]

        # Filter to features that exist in X
        available = [g for g in best_features if g in X.columns]
        if len(available) < len(best_features):
            logger.warning(
                "Fold %d: %d/%d features available in predictions",
                fold,
                len(available),
                len(best_features),
            )

        X_subset = X.loc[:, available]
        y_pred = model.predict(X_subset)
        predictions.append(y_pred)

    if not predictions:
        raise RuntimeError("No cell type predictions could be made (all folds failed)")

    mean_prediction = np.mean(predictions, axis=0)

    return pd.DataFrame(
        mean_prediction,
        index=X.index,
        columns=cell_types,
    )
