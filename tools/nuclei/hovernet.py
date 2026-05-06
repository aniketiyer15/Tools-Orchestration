#!/usr/bin/env python3
"""Run HoverNet nuclei segmentation on patient patches.

This is a thin wrapper that calls the hovernet tool's inference script.
Used as step 1 of the nuclei feature extraction pipeline.
"""

import sys
from pathlib import Path

# Import from the hovernet tool
HOVERNET_TOOL = Path(__file__).resolve().parent.parent / "hovernet"
sys.path.insert(0, str(HOVERNET_TOOL))

from hovernet_inference import run_hovernet_inference

DEFAULT_MODEL = HOVERNET_TOOL / "hovernet_fast_pannuke_type_tf2pytorch.tar"


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run HoverNet on patient patches (nuclei tool)")
    parser.add_argument("input_dir", help="Patient directory or patients folder")
    parser.add_argument(
        "--model_path", default=str(DEFAULT_MODEL), help="HoverNet model checkpoint"
    )
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda")
    args = parser.parse_args()

    input_path = Path(args.input_dir)

    # Determine if this is a single patient or a patients folder
    if (input_path / "tumor").exists() or (input_path / "tissue").exists():
        # Single patient dir — wrap it
        patients_dir = input_path.parent
    else:
        patients_dir = input_path

    try:
        from tools._shared.device import get_device, gpu_id as _gpu_id

        device = get_device(args.device)
        gid = str(_gpu_id(device))
    except ImportError:
        gid = "0"

    run_hovernet_inference(
        patients_folder_path=str(patients_dir),
        model_path=args.model_path,
        gpu_id=gid,
    )


if __name__ == "__main__":
    main()
