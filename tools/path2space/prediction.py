"""Predict spatial transcriptomics from CTransPath features using pre-trained MLP ensemble.

Adapted from Path2Space TCGA_Prediction.py (inference only).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

logger = logging.getLogger("path2space.prediction")


class SlideDataset(Dataset):
    """Dataset wrapping a list of (tile_name, feature_vector) tuples."""

    def __init__(self, features_list):
        self.features = features_list
        self.dim = self.features[0][1].shape[0]

    def __getitem__(self, index):
        return torch.tensor(self.features[index][1], dtype=torch.float32).unsqueeze(0)

    def __len__(self):
        return len(self.features)


class MLP_regression(nn.Module):
    """MLP: Linear(768,768) -> ReLU -> Dropout -> Linear(768, n_genes) -> ReLU -> mean."""

    def __init__(self, n_inputs, n_hiddens, n_outputs, dropout=0.2):
        super().__init__()
        self.layer0 = nn.Sequential(
            nn.Linear(n_inputs, n_hiddens),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layer1 = nn.Sequential(
            nn.Linear(n_hiddens, n_outputs),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        return torch.mean(x, dim=0)


def _predict_batch(model, dataset, device):
    """Run inference on a dataset, returns (n_tiles, n_genes) array."""
    model.eval()
    preds = []
    with torch.no_grad():
        for x in dataset:
            y = model(x.float().to(device))
            if y.dim() == 1:
                y = y.unsqueeze(0)
            preds.append(y.detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def predict_st(
    features_list: list,
    models_dir: str,
    genes: list,
    device: str = "cpu",
    n_inputs: int = 768,
    n_hiddens: int = 768,
) -> pd.DataFrame:
    """Predict spatial transcriptomics from features using pre-trained MLP ensemble.

    Args:
        features_list: List of (tile_name, 768-dim numpy array) tuples.
        models_dir: Directory containing result_<ik>_<il>/model_trained.pth files.
        genes: List of gene names.
        device: PyTorch device string.
        n_inputs: Number of input features (768 for CTransPath).
        n_hiddens: Number of hidden units.

    Returns:
        DataFrame of shape (n_tiles, n_genes), indexed by tile name.
    """
    models_dir = Path(models_dir)
    dataset = SlideDataset(features_list)
    n_genes = len(genes)

    # Discover available fold directories
    fold_dirs = sorted(models_dir.glob("result_*_*"))
    if not fold_dirs:
        raise FileNotFoundError(f"No result_*_* directories found in {models_dir}")

    # Parse fold indices
    folds = []
    for d in fold_dirs:
        model_path = d / "model_trained.pth"
        if model_path.exists():
            parts = d.name.replace("result_", "").split("_")
            if len(parts) == 2:
                folds.append((int(parts[0]), int(parts[1]), model_path))

    if not folds:
        raise FileNotFoundError(f"No model_trained.pth files found in {models_dir}/result_*_*")

    logger.info("Found %d fold models in %s", len(folds), models_dir)

    # Group by outer fold
    ik_folds = sorted(set(ik for ik, _, _ in folds))

    model = MLP_regression(n_inputs, n_hiddens, n_genes)
    preds_ik = np.zeros((len(ik_folds), len(features_list), n_genes))

    for ik_idx, ik_fold in enumerate(ik_folds):
        il_models = [(il, p) for ik, il, p in folds if ik == ik_fold]
        preds_il = np.zeros((len(il_models), len(features_list), n_genes))

        for il_idx, (il_fold, model_path) in enumerate(il_models):
            logger.info("Loading model fold ik=%d il=%d", ik_fold, il_fold)
            state_dict = torch.load(str(model_path), map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(device)

            pred = _predict_batch(model, dataset, device)
            preds_il[il_idx, :, :] = pred

        preds_ik[ik_idx, :, :] = np.mean(preds_il, axis=0)

    preds_mean = np.mean(preds_ik, axis=0)
    tile_names = [name for name, _ in features_list]

    return pd.DataFrame(preds_mean, columns=genes, index=tile_names)
