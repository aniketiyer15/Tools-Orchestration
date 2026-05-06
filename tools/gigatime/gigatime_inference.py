#!/usr/bin/env python3
"""GigaTIME inference — predict virtual mIF (23 channels) from H&E patches."""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "repo" / "scripts"))
try:
    from tools._shared.device import get_device, gpu_id
except ImportError:

    def get_device(r="auto"):
        import torch

        if r in ("cpu", "-1"):
            return "cpu"
        if not torch.cuda.is_available():
            return "cpu"
        if r == "auto":
            return "cuda:0"
        if r.isdigit():
            return f"cuda:{r}"
        return r if r.startswith("cuda") else "cuda:0"

    def gpu_id(d):
        if d == "cpu":
            return -1
        return int(d.split(":")[1]) if ":" in d else 0


from huggingface_hub import snapshot_download

try:
    import archs
except ImportError:
    archs = None

logger = logging.getLogger("gigatime")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

CHANNELS = [
    "DAPI",
    "TRITC",
    "Cy5",
    "PD-1",
    "CD14",
    "CD4",
    "T-bet",
    "CD34",
    "CD68",
    "CD16",
    "CD11c",
    "CD138",
    "CD20",
    "CD3",
    "CD8",
    "PD-L1",
    "CK",
    "Ki67",
    "Tryptase",
    "Actin-D",
    "Caspase3-D",
    "PHH3-B",
    "Transgelin",
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(device=None):
    device = device or get_device()
    """Load GigaTIME model from HuggingFace."""
    if archs is None:
        raise ImportError(
            "Cannot import 'archs' module. Clone the GigaTIME repo into "
            "tools/gigatime/repo/ — see setup instructions."
        )
    logger.info("Downloading/loading GigaTIME model")
    model = archs.gigatime(num_classes=len(CHANNELS), input_channels=3)
    local_dir = snapshot_download(repo_id="prov-gigatime/GigaTIME")
    state_dict = torch.load(Path(local_dir) / "model.pth", map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def load_image(path, size=512):
    """Load and preprocess H&E image. Returns (tensor, original_size)."""
    img = Image.open(path).convert("RGB")
    original_size = img.size
    if size:
        img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0), original_size


def inference(image, model, window_size=256, device=None):
    device = device or get_device()
    """Sliding window inference. Returns (1, 23, H, W) sigmoid probabilities."""
    _, _, h, w = image.shape
    output = torch.zeros(1, len(CHANNELS), h, w, device=device)
    for i in range(0, h, window_size):
        for j in range(0, w, window_size):
            window = image[:, :, i : i + window_size, j : j + window_size].to(device)
            with torch.no_grad():
                output[:, :, i : i + window_size, j : j + window_size] = torch.sigmoid(
                    model(window)
                )
    return output


def save_results(pred, output_dir, threshold=0.5):
    """Save probabilities, binary masks, visualization grid, and immune composite."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_np = pred.squeeze(0).cpu().numpy()  # (23, H, W)
    pred_binary = (pred_np > threshold).astype(np.float32)

    np.save(output_dir / "predicted_mif.npy", pred_np)
    np.save(output_dir / "predicted_mif_binary.npy", pred_binary)

    # Channel grid visualization
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    for i, ax in enumerate(axes.flatten()):
        if i < len(CHANNELS):
            ax.imshow(pred_binary[i], cmap="gray")
            ax.set_title(CHANNELS[i], fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_mif_visualization.png", dpi=150)
    plt.close()

    # Immune composite: CD3=red, CD68=green, CD20=blue
    cd3 = pred_binary[CHANNELS.index("CD3")]
    cd68 = pred_binary[CHANNELS.index("CD68")]
    cd20 = pred_binary[CHANNELS.index("CD20")]
    composite = np.stack([cd3, cd68, cd20], axis=2)
    Image.fromarray((composite * 255).astype(np.uint8)).save(
        output_dir / "immune_composite_CD3_CD68_CD20.png"
    )
    logger.info("Saved results to %s", output_dir)


def main():
    parser = argparse.ArgumentParser(description="GigaTIME: virtual mIF from H&E patches")
    parser.add_argument("--input", "-i", required=True, help="Input H&E image")
    parser.add_argument("--output_dir", "-o", required=True, help="Output directory")
    parser.add_argument("--window_size", type=int, default=256)
    parser.add_argument(
        "--input_size", type=int, default=512, help="Resize input (model trained on 512)"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    args = parser.parse_args()

    device = get_device(args.device)
    model = load_model(device)
    image, orig_size = load_image(args.input, size=args.input_size)
    logger.info("Input: %s (%s -> %dx%d)", args.input, orig_size, args.input_size, args.input_size)

    pred = inference(image, model, args.window_size, device)
    save_results(pred, args.output_dir, args.threshold)


if __name__ == "__main__":
    main()
