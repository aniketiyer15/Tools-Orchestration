"""Train cell type model with reduced hyperparameter grid (fits in 4hrs)."""
import numpy as np
import pandas as pd
import os, sys, joblib
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV

np.random.seed(42)

ik_fold = int(sys.argv[1])
path2input = sys.argv[2]
path2output = sys.argv[3]
os.makedirs(path2output, exist_ok=True)

k = 1000
cell_types = ["TILs", "Stromal", "Epithelial"]

X = pd.read_pickle(f"{path2input}/features_labels.pkl")
genes = pd.read_pickle(f"{path2input}/gene_file.pkl")["gene"].values
y = X.loc[:, cell_types].copy()
X = X.loc[:, genes].copy()

# Split
split = np.load(f"{path2input}/train_test_idx_split.npz", allow_pickle=True)
train_idx = split["train_idx"][ik_fold]
test_idx = split["test_idx"][ik_fold]
X_train, y_train = X.T.iloc[:, train_idx], y.T.iloc[:, train_idx]
X_test, y_test = X.T.iloc[:, test_idx], y.T.iloc[:, test_idx]

# Feature selection
n_features = X_train.T.shape[1]
max_scores = np.zeros(n_features)
for col in cell_types:
    sel = SelectKBest(score_func=f_regression, k="all")
    sel.fit(X_train.T, y_train.T.loc[:, col])
    max_scores = np.maximum(max_scores, sel.scores_)
top_k = np.argsort(max_scores)[-k:]
X_train_sel = X_train.T.iloc[:, top_k]
best_feat = X_train_sel.columns
np.savetxt(f"{path2output}/best_features_fold_{ik_fold}.txt", best_feat, fmt="%s")
X_test_sel = X_test.T.loc[:, best_feat]

# Reduced grid (still thorough, but ~50x fewer combos)
hyper_parameters = {
    "mlpregressor__hidden_layer_sizes": [(64,), (256,), (256, 128), (512, 256, 128)],
    "mlpregressor__activation": ["relu"],
    "mlpregressor__solver": ["adam"],
    "mlpregressor__alpha": [0.001, 0.1, 0.8],
    "mlpregressor__learning_rate_init": [0.001, 0.0001],
    "mlpregressor__learning_rate": ["constant", "adaptive"],
    "mlpregressor__max_iter": [100000],
}

print(f"Training cell type fold {ik_fold} (reduced grid)")
mlp = MLPRegressor(early_stopping=True, validation_fraction=0.2, n_iter_no_change=50)
pipe = Pipeline([("scaler", MinMaxScaler()), ("mlpregressor", mlp)])
grid = GridSearchCV(pipe, hyper_parameters, cv=5, n_jobs=-1, scoring="neg_mean_squared_error", refit=True)
grid.fit(X_train_sel, y_train.T)

best_model = grid.best_estimator_
joblib.dump(best_model, f"{path2output}/model_fold_{ik_fold}.joblib")
print(f"Best params: {grid.best_params_}")

y_pred = best_model.predict(X_test_sel)
df_pred = pd.DataFrame(y_pred, index=X_test_sel.index, columns=[f"{x}_predicted" for x in cell_types])
df_pred.to_pickle(f"{path2output}/predictions_test_fold_{ik_fold}.pkl")
print(f"Done: fold {ik_fold}")
