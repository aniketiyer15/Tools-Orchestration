#!/usr/bin/env python3
"""SpaTIL pipeline — HoverNet segmentation, SVM classification, spatial feature extraction."""

import argparse
import logging
import sys
from pathlib import Path


from hovernet_inference import run_hovernet_inference
from svm_classifier_wrapper import run_svm_classification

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


from spatil_features_wrapper import run_spatil_extraction

logger = logging.getLogger("spatil")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

DEFAULT_ROIS = ["tumor", "periphery", "tissue"]


def run_full_pipeline(
    patients_folder_path,
    hovernet_model_path,
    output_base_dir=None,
    gpu_id=None,
    svm_model="lymp_svm_matlab_wsi.mat",
    hovernet_batch_size=32,
    skip_hovernet=False,
    skip_svm=False,
    skip_spatil=False,
    aggregate_features=True,
    rois=None,
):
    """Run the 3-step SpaTIL pipeline. Returns True on success."""
    patients_path = Path(patients_folder_path)
    output_path = Path(output_base_dir) if output_base_dir else patients_path
    rois = rois or DEFAULT_ROIS

    if not patients_path.exists():
        logger.error("Patients folder not found: %s", patients_path)
        return False

    _gpu = str(gpu_id) if gpu_id is not None else str(gpu_id(get_device()))
    logger.info("SpaTIL pipeline: %s -> %s (ROIs: %s)", patients_path, output_path, rois)

    # Step 1: HoverNet
    if not skip_hovernet:
        model = Path(hovernet_model_path) if hovernet_model_path else None
        if not model or not model.exists():
            logger.error("HoverNet model not found: %s", model)
            return False
        logger.info("Step 1/3: HoverNet nuclei segmentation")
        try:
            run_hovernet_inference(
                patients_folder_path=patients_path,
                output_base_dir=output_path,
                model_path=model,
                gpu_id=_gpu,
                batch_size=hovernet_batch_size,
                rois=rois,
            )
        except Exception as e:
            logger.error("Step 1 failed: %s", e)
            return False
    else:
        logger.info("Step 1/3: HoverNet [skipped]")

    # Step 2: SVM classification
    if not skip_svm:
        logger.info("Step 2/3: SVM lymphocyte classification")
        try:
            run_svm_classification(
                patients_folder_path=patients_path,
                output_base_dir=output_path,
                model_name=svm_model,
                use_compiled=False,
                rois=rois,
            )
        except Exception as e:
            logger.error("Step 2 failed (requires MATLAB): %s", e)
            return False
    else:
        logger.info("Step 2/3: SVM [skipped]")

    # Step 3: SpaTIL features
    if not skip_spatil:
        logger.info("Step 3/3: SpaTIL spatial feature extraction")
        try:
            run_spatil_extraction(
                patients_folder_path=patients_path,
                output_base_dir=output_path,
                aggregate=aggregate_features,
                rois=rois,
            )
        except Exception as e:
            logger.error("Step 3 failed (requires MATLAB): %s", e)
            return False
    else:
        logger.info("Step 3/3: SpaTIL [skipped]")

    logger.info("Pipeline complete. Output: %s", output_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="SpaTIL analysis pipeline")
    parser.add_argument("--patients_folder_path", required=True)
    parser.add_argument(
        "--hovernet_model",
        default=None,
        help="HoverNet checkpoint (required unless --skip_hovernet)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--svm_model", default="lymp_svm_matlab_wsi.mat")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--no_aggregate", action="store_true")
    parser.add_argument("--skip_hovernet", action="store_true")
    parser.add_argument("--skip_svm", action="store_true")
    parser.add_argument("--skip_spatil", action="store_true")
    parser.add_argument("--rois", nargs="+", default=None, choices=["tumor", "periphery", "tissue"])
    args = parser.parse_args()

    if not args.skip_hovernet and not args.hovernet_model:
        parser.error("--hovernet_model required unless --skip_hovernet")

    ok = run_full_pipeline(
        patients_folder_path=args.patients_folder_path,
        hovernet_model_path=args.hovernet_model,
        output_base_dir=args.output_dir,
        gpu_id=str(gpu_id(get_device(args.device))),
        svm_model=args.svm_model,
        hovernet_batch_size=args.batch_size,
        skip_hovernet=args.skip_hovernet,
        skip_svm=args.skip_svm,
        skip_spatil=args.skip_spatil,
        aggregate_features=not args.no_aggregate,
        rois=args.rois,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
