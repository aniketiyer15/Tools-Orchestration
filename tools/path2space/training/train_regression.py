#!/usr/bin/env python3
"""Train a single MLP regression fold for Path2Space.

Usage:
    python train_regression.py <path2input> <path2output> <ik_fold> <il_fold> [max_epochs]

This is the original Path2Space training script, cleaned up for use on
the HPC cluster. Trains one (ik_fold, il_fold) combination.

To train all 98 folds, use the SLURM array job script:
    sbatch train_all_folds.sh
"""

import numpy as np
import pandas as pd
import torch
import os
import sys

from model_MLP import MLP_regression_relu_two, fit, analyze_result
from utils import init_random_seed, load_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

init_random_seed(random_seed=42)

# --- Hyperparameters ---
n_inputs = 768
n_hiddens = 768
dropout = 0.2
batch_size = 32
learning_rate = 0.0001

# --- Parse args ---
try:
    path2input = sys.argv[1]
    path2output = sys.argv[2]
    ik_fold = int(sys.argv[3])
    il_fold = int(sys.argv[4])
    max_epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 500
except IndexError:
    print("Usage: python train_regression.py <path2input> <path2output> <ik_fold> <il_fold> [max_epochs]")
    sys.exit(1)

patience = max_epochs // 10

# --- Load data ---
path2features = f"{path2output}/features.pkl"
path2target = f"{path2input}/ge_actual.pkl"
path2split = f"{path2input}/train_valid_test_idx.npz"
path2gene_file = f"{path2input}/gene_file.pkl"

genes = pd.read_pickle(path2gene_file)["gene"].values
print(f"Genes: {len(genes)}")

result_dir = f"{path2output}/result_{ik_fold}_{il_fold}"
os.makedirs(result_dir, exist_ok=True)

train_set, valid_set, test_set = load_dataset(
    path2features, path2target, path2split, ik_fold, il_fold, genes
)

# --- Init model ---
bias_init = torch.nn.Parameter(
    torch.Tensor(
        np.mean([sample[1].detach().cpu().numpy() for sample in train_set], axis=0)
    ).to(device)
)

n_outputs = len(genes)
model = MLP_regression_relu_two(n_inputs, n_hiddens, n_outputs, dropout, bias_init)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- Train ---
print(f"\n--- Training fold ik={ik_fold} il={il_fold} (max_epochs={max_epochs}, patience={patience}) ---")
model, train_loss, train_coef, valid_loss, valid_coef, valid_labels, valid_preds = fit(
    model, optimizer, train_set, valid_set, max_epochs, patience, batch_size
)

# --- Save results ---
analyze_result(
    result_dir, genes, model, train_loss, train_coef,
    valid_loss, valid_coef, valid_labels, valid_preds, test_set
)

print(f"--- Fold ik={ik_fold} il={il_fold} completed ---")
print(f"Model saved to: {result_dir}/model_trained.pth")
