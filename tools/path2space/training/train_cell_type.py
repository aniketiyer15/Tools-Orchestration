#!/usr/bin/env python3
"""Train a single cell type fraction model fold.

Usage:
    python train_cell_type.py <ik_fold> <path2input> <path2output>

Trains sklearn MLPRegressor to predict TILs/Stromal/Epithelial fractions
from predicted gene expression. One fold per run.

To train all 5 folds, use the SLURM script:
    sbatch train_all_cell_type.sh
"""

import numpy as np
import pandas as pd
import os
import sys
import joblib
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV

np.random.seed(42)

# --- Parse args ---
try:
    ik_fold = int(sys.argv[1])
    path2input = sys.argv[2]
    path2output = sys.argv[3]
except IndexError:
    print("Usage: python train_cell_type.py <ik_fold> <path2input> <path2output>")
    sys.exit(1)

os.makedirs(path2output, exist_ok=True)

# --- Config ---
k = 1000  # top features to select
cell_types = ["TILs", "Stromal", "Epithelial"]

# --- Load data ---
path2genes = f"{path2input}/gene_file.pkl"
split_file_path = f"{path2input}/train_test_idx_split.npz"
path_to_features_labels = f"{path2input}/features_labels.pkl"

X = pd.read_pickle(path_to_features_labels)
genes = pd.read_pickle(path2genes)["gene"].values

y = X.loc[:, cell_types].copy()
X = X.loc[:, genes].copy()


def split_data(split_file, X, y, ik_fold):
    train_test_idx = np.load(split_file, allow_pickle=True)
    train_idx = train_test_idx["train_idx"][ik_fold]
    test_idx = train_test_idx["test_idx"][ik_fold]
    X_train, y_train = X.iloc[:, train_idx], y.iloc[:, train_idx]
    X_test, y_test = X.iloc[:, test_idx], y.iloc[:, test_idx]
    if X_test.ndim == 1:
        X_test = X_test[np.newaxis, :]
        y_test = np.array([y_test])
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, y_train, X_test, y_test


def select_k_best_features_overall(X, y, k, cell_types):
    n_features = X.shape[1]
    max_scores = np.zeros(n_features)
    for col in cell_types:
        selector = SelectKBest(score_func=f_regression, k="all")
        selector.fit(X, y.loc[:, col])
        max_scores = np.maximum(max_scores, selector.scores_)
    top_k_indices = np.argsort(max_scores)[-k:]
    return X.iloc[:, top_k_indices], X.iloc[:, top_k_indices].columns


# --- Split and select features ---
X_train, y_train, X_test, y_test = split_data(split_file_path, X.T, y.T, ik_fold)
X_train, best_feat = select_k_best_features_overall(X_train.T, y_train.T, k, cell_types)
np.savetxt(f"{path2output}/best_features_fold_{ik_fold}.txt", best_feat, fmt="%s")
X_test = X_test.T.loc[:, best_feat].copy()

# --- Train with GridSearchCV ---
# Full hyperparameter grid from manuscript:
hyper_parameters = {
    "mlpregressor__hidden_layer_sizes": [
        (32,), (64,), (128,), (256,), (512,),
        (256, 128, 32, 16), (256, 128),
        (512, 256), (512, 256, 128),
        (512, 256, 128, 32), (512, 256, 128, 32, 16),
    ],
    "mlpregressor__activation": ["tanh", "relu"],
    "mlpregressor__solver": ["sgd", "adam"],
    "mlpregressor__alpha": [0.0001, 0.001, 0.1, 0.5, 0.8],
    "mlpregressor__learning_rate_init": [0.001, 0.0001, 0.00001],
    "mlpregressor__learning_rate": ["constant", "adaptive"],
    "mlpregressor__max_iter": [1000000],
}

print(f"\n--- Training cell type fold {ik_fold} ---")

mlp_model = MLPRegressor(early_stopping=True, validation_fraction=0.2, n_iter_no_change=50)
pipeline = Pipeline([
    ("scaler", MinMaxScaler()),
    ("mlpregressor", mlp_model),
])

grid = GridSearchCV(
    estimator=pipeline, param_grid=hyper_parameters,
    cv=5, n_jobs=-1, scoring="neg_mean_squared_error", refit=True,
)
grid_result = grid.fit(X_train, y_train.T)

best_model = grid_result.best_estimator_
joblib.dump(best_model, f"{path2output}/model_fold_{ik_fold}.joblib")

# --- Predict and save ---
y_pred = best_model.predict(X_test)
df_pred = pd.DataFrame(y_pred, index=X_test.index, columns=[f"{x}_predicted" for x in cell_types])
label = y_test.copy().T
label.columns = [f"{x}_label" for x in cell_types]
label.index = X_test.index
df_pred = label.join(df_pred)
df_pred.to_pickle(f"{path2output}/predictions_test_fold_{ik_fold}.pkl")

print(f"--- Fold {ik_fold} completed ---")
print(f"Model: {path2output}/model_fold_{ik_fold}.joblib")
