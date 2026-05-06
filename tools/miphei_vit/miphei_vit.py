#!/usr/bin/env python3
"""MIPHEI-ViT: predict 16 multiplex IF channels from H&E slides (inference only)."""

import argparse
import logging
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from tools._shared.device import get_device
    from tools._shared.log import setup_logger
except ImportError:

    def get_device(requested="auto"):
        import torch

        if requested in ("cpu", "-1"):
            return "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def setup_logger(name, level="INFO"):
        _logger = logging.getLogger(name)
        if not _logger.handlers:
            h = logging.StreamHandler(sys.stderr)
            h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
            _logger.addHandler(h)
        _logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        return _logger


logger = setup_logger("miphei_vit")


def main():
    parser = argparse.ArgumentParser(
        description="MIPHEI-ViT: predict 16 multiplex IF channels from H&E slides",
    )
    parser.add_argument("--slide_path", required=True, help="H&E whole-slide image")
    parser.add_argument("--output_dir", required=True, help="Output directory for OME-TIFF")
    parser.add_argument(
        "--checkpoint_dir",
        default=str(SCRIPT_DIR / "models" / "MIPHEI-vit"),
        help="Checkpoint directory",
    )
    parser.add_argument("--tile_size", type=int, default=512, help="Tile size (default: 512)")
    parser.add_argument("--tile_overlap", type=int, default=20, help="Tile overlap (default: 20)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--mpp_target", type=float, default=0.5, help="Target MPP (default: 0.5)")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda")
    parser.add_argument("--num_workers", type=int, default=-1, help="DataLoader workers")
    parser.add_argument("--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("miphei_vit").setLevel(logging.DEBUG)

    device = get_device(args.device)
    logger.info("Using device: %s", device)
    os.makedirs(args.output_dir, exist_ok=True)

    from run_wsi_inference import wsi_inference

    logger.info("Running MIPHEI-ViT on %s", args.slide_path)
    wsi_inference(
        slide_path=args.slide_path,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        batch_size=args.batch_size,
        mpp_target=args.mpp_target,
        level=0,
        num_workers=args.num_workers,
    )
    logger.info("Done. Output in %s", args.output_dir)


if __name__ == "__main__":
    main()
