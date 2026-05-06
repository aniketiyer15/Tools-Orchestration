#!/usr/bin/env python3
"""
SpaTIL Feature Extraction Wrapper
Computes spatial TIL features from images and lymphocyte classification CSV files.
Requires: images in tumor/images/ and CSV files in csv_dump/ from SVM classifier.
Outputs: .mat files with spatial features for each patch, and aggregated CSV.
"""

import argparse
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.io import loadmat

SCRIPT_DIR = Path(__file__).parent
SPATIL_MATLAB_DIR = SCRIPT_DIR / "spatil_matlab"
SPATIL_MATLAB_SCRIPT = SPATIL_MATLAB_DIR / "run_spatil_features.m"


def aggregate_spatil_features(patients_folder_path, output_csv=None):
    """
    Aggregate SpaTIL features from all patients into a single CSV file.

    Args:
        patients_folder_path: Path to folder containing patient subfolders
        output_csv: Output CSV file path (default: spatil_features_aggregated.csv)
    """

    patients_folder_path = Path(patients_folder_path)

    if output_csv is None:
        output_csv = patients_folder_path / "spatil_features_aggregated.csv"
    else:
        output_csv = Path(output_csv)

    print(f"\nAggregating SpaTIL features...")

    all_features = []

    patients = [
        p for p in patients_folder_path.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]

    for patient_dir in sorted(patients):
        patient_name = patient_dir.name
        spatil_results_dir = patient_dir / "spatil_results"

        if not spatil_results_dir.exists():
            print(f"  Skipping {patient_name}: no spatil_results folder")
            continue

        mat_files = list(spatil_results_dir.glob("*_spatil_features.mat"))

        if not mat_files:
            print(f"  Skipping {patient_name}: no .mat files found")
            continue

        print(f"  Processing {patient_name}: {len(mat_files)} patches")

        # Aggregate features for this patient
        patient_features = {"patient": patient_name, "num_patches": len(mat_files)}

        # Collect all features from patches
        patch_features_list = []
        feature_names = None

        for mat_file in mat_files:
            try:
                mat_data = loadmat(mat_file)
                feat = mat_data["feat"].flatten()

                if feature_names is None:
                    # Extract feature names from first file
                    feat_names_raw = mat_data["featNames"]
                    if feat_names_raw.dtype.kind == "O":
                        feature_names = [
                            str(name[0]) if len(name) > 0 else f"feat_{i}"
                            for i, name in enumerate(feat_names_raw.flatten())
                        ]
                    else:
                        feature_names = [f"feat_{i}" for i in range(len(feat))]

                patch_features_list.append(feat)

            except Exception as e:
                print(f"    Warning: Error reading {mat_file.name}: {e}")
                continue

        if not patch_features_list:
            print(f"    Warning: No valid features found for {patient_name}")
            continue

        # Compute statistics across patches
        patch_features_array = np.array(patch_features_list)

        for i, feat_name in enumerate(feature_names):
            patient_features[f"{feat_name}_mean"] = np.mean(patch_features_array[:, i])
            patient_features[f"{feat_name}_std"] = np.std(patch_features_array[:, i])
            patient_features[f"{feat_name}_median"] = np.median(patch_features_array[:, i])
            patient_features[f"{feat_name}_min"] = np.min(patch_features_array[:, i])
            patient_features[f"{feat_name}_max"] = np.max(patch_features_array[:, i])

        all_features.append(patient_features)

    if not all_features:
        print("  Warning: No features to aggregate")
        return None

    # Create DataFrame and save
    df = pd.DataFrame(all_features)
    df.to_csv(output_csv, index=False)

    print(f"\n✓ Aggregated features saved to: {output_csv}")
    print(f"  Patients: {len(all_features)}")
    print(f"  Features: {len(df.columns) - 2}")  # -2 for patient and num_patches

    return output_csv


def run_spatil_extraction(patients_folder_path, output_base_dir=None, aggregate=True, rois=None):
    """
    Run SpaTIL feature extraction on patient patches.

    Args:
        patients_folder_path: Path to folder containing patient subfolders
        output_base_dir: Base directory for outputs (default: same as patients_folder_path)
        aggregate: Whether to aggregate features into a single CSV
        rois: List of ROIs to process (default: ['tumor', 'periphery', 'tissue'])
    """

    patients_folder_path = Path(patients_folder_path).resolve()
    output_base_dir = Path(output_base_dir).resolve() if output_base_dir else patients_folder_path

    if not patients_folder_path.exists():
        raise ValueError(f"Patients folder not found: {patients_folder_path}")

    # Get patient count for end index
    patients = [
        p for p in patients_folder_path.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    num_patients = len(patients)

    print(f"\n{'='*80}")
    print("SpaTIL Feature Extraction")
    print(f"{'='*80}")
    print(f"Patients folder: {patients_folder_path}")
    print(f"Output folder: {output_base_dir}")
    print(f"Number of patients: {num_patients}")
    print(f"{'='*80}\n")

    # Build MATLAB command to call the static function
    matlab_func_call = (
        f"run_spatil_features("
        f"'{patients_folder_path}', "
        f"'{SPATIL_MATLAB_DIR}', "
        f"1, "
        f"{num_patients})"
    )

    cmd = [
        "matlab",
        "-nodisplay",
        "-nosplash",
        "-nodesktop",
        "-r",
        f"addpath('{SPATIL_MATLAB_DIR}'); try; {matlab_func_call}; catch ME; disp(ME.message); disp(ME.stack); end; quit;",
    ]

    try:
        print(f"Running MATLAB function: {SPATIL_MATLAB_SCRIPT}")
        print(f"\nExecuting command:")
        print(" ".join(cmd))
        print()

        result = subprocess.run(cmd, check=True, capture_output=False, text=True)

        print(f"\n✓ SpaTIL feature extraction completed successfully")

        # Aggregate features
        if aggregate:
            aggregate_spatil_features(patients_folder_path)

    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running SpaTIL feature extraction")
        raise
    except FileNotFoundError:
        print(f"\n✗ MATLAB not found. Please ensure MATLAB is installed and in PATH")
        print(f"  You can run the MATLAB function manually:")
        print(
            f"  run_spatil_features('{patients_folder_path}', '{SPATIL_MATLAB_DIR}', 1, {num_patients})"
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SpaTIL feature extraction on patient patches")
    parser.add_argument(
        "--patients_folder_path",
        type=str,
        required=True,
        help="Path to patients folder (expects tumor/images/ and csv_dump/ subdirs)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: same as patients_folder_path)",
    )
    parser.add_argument(
        "--no_aggregate", action="store_true", help="Skip aggregating features into a single CSV"
    )

    args = parser.parse_args()

    run_spatil_extraction(
        patients_folder_path=args.patients_folder_path,
        output_base_dir=args.output_dir,
        aggregate=not args.no_aggregate,
    )
