"""Tile evaluation, transforms, and CTransPath feature extraction."""

import numpy as np
import cv2
import torch
import torchvision.transforms as transforms

from .ctrans_model import CTransPath


def evaluate_tile(img_np, edge_mag_thrsh=15, edge_fraction_thrsh=0.5):
    """Evaluate if a tile has sufficient tissue content via Sobel edge detection.

    Returns 1 if the tile passes (enough edges / tissue), 0 otherwise.
    """
    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0)
    sobely = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1)
    sobelx1 = cv2.convertScaleAbs(sobelx)
    sobely1 = cv2.convertScaleAbs(sobely)
    mag = cv2.addWeighted(sobelx1, 0.5, sobely1, 0.5, 0)

    unique, counts = np.unique(mag, return_counts=True)
    edge_mag = counts[np.argwhere(unique < edge_mag_thrsh)].sum() / (
        img_np.shape[0] * img_np.shape[1]
    )
    return 0 if edge_mag > edge_fraction_thrsh else 1


def init_random_seed(random_seed=42):
    """Set a consistent random seed for reproducibility."""
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tile_transform(tiles_list, device, data_mean=None, data_std=None):
    """Resize tiles to 224x224, normalize, and stack into a tensor."""
    if data_mean is None:
        data_mean = [0.485, 0.456, 0.406]
    if data_std is None:
        data_std = [0.229, 0.224, 0.225]

    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=data_mean, std=data_std),
        ]
    )

    tiles = [transform(t).unsqueeze(0).to(device) for t in tiles_list]
    return torch.cat(tiles, dim=0)


def tiles2features(tiles_list, model_path, batch_size=128, device=None):
    """Extract 768-dim CTransPath features from a list of PIL tiles.

    Args:
        tiles_list: List of PIL Images (224x224 RGB).
        model_path: Path to ctranspath.pth weights.
        batch_size: Batch size for feature extraction.
        device: PyTorch device string (e.g. "cuda:0" or "cpu").

    Returns:
        numpy array of shape (n_tiles, 768).
    """
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = CTransPath(num_classes=0).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    model.eval()

    tiles = tile_transform(tiles_list, device)

    n_tiles = tiles.shape[0]
    features = []
    for idx_start in range(0, n_tiles, batch_size):
        idx_end = min(idx_start + batch_size, n_tiles)
        with torch.no_grad():
            y = model(tiles[idx_start:idx_end])
        features.append(y.detach().cpu().numpy())

    features = np.concatenate(features)
    return features
