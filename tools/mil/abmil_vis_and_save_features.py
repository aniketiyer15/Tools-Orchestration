import logging
import os

import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import pandas as pd
import argparse
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from trident.slide_encoder_models import ABMILSlideEncoder
from trident import OpenSlideWSI, visualize_heatmap
from tqdm import tqdm

try:
    from tools._shared.device import get_device, gpu_id
except ImportError:

    def get_device(r="auto"):
        import torch

        if r == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def gpu_id(d):
        import torch

        if d == "cpu":
            return -1
        return int(d.split(":")[1]) if ":" in d else 0


logger = logging.getLogger("mil")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")


def run_abmil_pipeline(
    clinical_csv: str,
    feats_path: str,
    slides_path: str,
    output_csv: str,
    job_dir: str,
    fm_feature_dim: int = 512,
    batch_size: int = 8,
    num_epochs: int = 20,
    seed: int = 1234,
    learning_rate: float = 4e-4,
):
    """
    Runs the full ABMIL training, evaluation, and heatmap-based feature extraction pipeline.

    Args:
        clinical_csv: Path to CSV with clinical data and 'slide_id' and 'event' columns.
        feats_path: Directory containing per-slide .h5 files with 'features' and 'coords'.
        slides_path: Directory of WSI files (.ndpi) to visualize.
        output_csv: Path to save the final DataFrame with aggregated features.
        job_dir: Base directory to save heatmap visualizations per slide.
        fm_feature_dim: Dimensionality of per-patch feature vectors (default 512).
        batch_size: Batch size for training (default 8).
        num_epochs: Number of training epochs (default 20).
        seed: Random seed for reproducibility (default 1234).
        learning_rate: Learning rate for Adam optimizer (default 4e-4).
    """
    # Set deterministic behavior
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load and split clinical data
    df = pd.read_csv(clinical_csv)
    train_ids, test_ids = train_test_split(
        df.index, test_size=0.2, stratify=df["event"], random_state=seed
    )
    df["fold_0"] = "train"
    df.loc[test_ids, "fold_0"] = "test"

    # Define model
    class BinaryClassificationModel(nn.Module):
        def __init__(
            self,
            input_feature_dim: int = fm_feature_dim,
            n_heads: int = 1,
            head_dim: int = fm_feature_dim,
            dropout: float = 0.0,
            gated: bool = True,
            hidden_dim: int = 256,
        ):
            super().__init__()
            self.feature_encoder = ABMILSlideEncoder(
                input_feature_dim=input_feature_dim,
                n_heads=n_heads,
                head_dim=head_dim,
                dropout=dropout,
                gated=gated,
            )
            self.classifier = nn.Sequential(
                nn.Linear(input_feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
            )

        def forward(self, x, return_raw_attention: bool = False):
            if return_raw_attention:
                features, attn = self.feature_encoder(x, return_raw_attention=True)
            else:
                features = self.feature_encoder(x)
            logits = self.classifier(features).squeeze(1)
            return (logits, attn) if return_raw_attention else logits

    # Dataset
    class H5Dataset(Dataset):
        def __init__(
            self, feats_path: str, df: pd.DataFrame, split: str, num_features: int = fm_feature_dim
        ):
            self.df = df[df["fold_0"] == split].reset_index(drop=True)
            self.feats_path = feats_path
            self.num_features = num_features
            self.split = split

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            slide_id = row["slide_id"]
            with h5py.File(os.path.join(self.feats_path, slide_id + ".h5"), "r") as f:
                features = torch.from_numpy(f["features"][:])

            if self.split == "train":
                num_available = features.shape[0]
                if num_available >= self.num_features:
                    indices = torch.randperm(
                        num_available, generator=torch.Generator().manual_seed(seed)
                    )[: self.num_features]
                else:
                    indices = torch.randint(
                        num_available,
                        (self.num_features,),
                        generator=torch.Generator().manual_seed(seed),
                    )
                features = features[indices]

            label = torch.tensor(row["event"], dtype=torch.float32)
            return features, label

    # Device, model, data loaders
    device = torch.device(get_device())
    model = BinaryClassificationModel().to(device)

    train_ds = H5Dataset(feats_path, df, "train")
    test_ds = H5Dataset(feats_path, df, "test")
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, worker_init_fn=lambda _: np.random.seed(seed)
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, worker_init_fn=lambda _: np.random.seed(seed)
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for features, labels in train_loader:
            inputs = {"features": features.to(device)}
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        logger.info(
            "Epoch %d/%d, Loss: %.4f", epoch + 1, num_epochs, total_loss / len(train_loader)
        )

    # Evaluation
    model.eval()
    all_outputs, all_labels = [], []
    correct = total = 0
    with torch.no_grad():
        for features, labels in test_loader:
            inputs = {"features": features.to(device)}
            labels = labels.to(device)
            outputs = model(inputs)
            preds = (outputs > 0).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_outputs.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    all_outputs = np.concatenate(all_outputs)
    all_labels = np.concatenate(all_labels)
    auc = roc_auc_score(all_labels, all_outputs)
    accuracy = correct / total
    logger.info("Test AUC: %.4f", auc)
    logger.info("Test Accuracy: %.4f", accuracy)

    # Feature aggregation & heatmap generation
    all_slides = os.listdir(slides_path)
    feats_cols = [f"feature_{i}" for i in range(fm_feature_dim)]
    feats_df = pd.DataFrame(0.0, index=df.index, columns=feats_cols)
    df_full = pd.concat([df, feats_df], axis=1)

    for slide_name in tqdm(all_slides):
        slide_id = os.path.splitext(slide_name)[0]
        slide = OpenSlideWSI(slide_path=os.path.join(slides_path, slide_name), lazy_init=False)
        h5_name = f"{slide_id}.h5"
        with h5py.File(os.path.join(feats_path, h5_name), "r") as f:
            coords = f["coords"][:]
            patch_features = f["features"][:]
            coords_attrs = dict(f["coords"].attrs)

        batch = {"features": torch.from_numpy(patch_features).float().to(device).unsqueeze(0)}
        logits, attention = model(batch, return_raw_attention=True)
        scores = attention.cpu().numpy().squeeze()
        scores = torch.softmax(torch.from_numpy(scores).float(), dim=0).numpy()

        # Attention-weighted feature aggregation: slide features = patches^T * attention_scores
        final_features = np.dot(patch_features.T, scores)

        df_full.loc[df_full["slide_id"] == slide_id, feats_cols] = final_features
        df_full[feats_cols] = df_full[feats_cols].round(4)

        viz_dir = os.path.join(job_dir, slide_id)
        _ = visualize_heatmap(
            wsi=slide,
            scores=scores,
            coords=coords,
            vis_level=3,
            patch_size_level0=coords_attrs["patch_size_level0"],
            normalize=True,
            num_top_patches_to_save=10,
            output_dir=viz_dir,
        )
    df_full.to_csv(output_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ABMIL pipeline: training, evaluation, and heatmap-based feature extraction."
    )
    parser.add_argument(
        "--clinical_csv", type=str, required=True, help="Path to clinical CSV file."
    )
    parser.add_argument(
        "--feats_path", type=str, required=True, help="Directory containing slide H5 features."
    )
    parser.add_argument(
        "--slides_path", type=str, required=True, help="Directory containing WSI files."
    )
    parser.add_argument(
        "--output_csv", type=str, required=True, help="Path for saving final features CSV."
    )
    parser.add_argument(
        "--job_dir", type=str, required=True, help="Base directory for heatmap outputs."
    )
    parser.add_argument(
        "--fm_feature_dim", type=int, default=512, help="Dimensionality of patch features."
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--num_epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for reproducibility.")
    parser.add_argument(
        "--learning_rate", type=float, default=4e-4, help="Learning rate for optimizer."
    )
    args = parser.parse_args()

    run_abmil_pipeline(
        clinical_csv=args.clinical_csv,
        feats_path=args.feats_path,
        slides_path=args.slides_path,
        output_csv=args.output_csv,
        job_dir=args.job_dir,
        fm_feature_dim=args.fm_feature_dim,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )
