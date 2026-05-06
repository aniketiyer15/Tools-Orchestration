#!/usr/bin/env python3
"""Combine per-patient feature CSVs from multiple tools into a single matrix.

Scans tool output directories for CSV files with per-patient features
(mitosis, collagen, tubules, nuclei, etc.) and merges them into one
combined feature CSV with tool-prefixed column names.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger("combine_features")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

# Tool output CSV patterns to look for
TOOL_PATTERNS = {
    "mitosis": ["*mitosis*summary*.csv", "*mitosis*features*.csv"],
    "collagen": ["*cfod*features*.csv", "*collagen*features*.csv"],
    "tubules": ["*tubule*features*.csv"],
    "nuclei": ["*nuclei*features*.csv", "*nuclear*features*.csv"],
    "path2space": ["*predictions*.csv"],
}


def find_feature_csvs(base_dir):
    """Find all tool feature CSVs in a base directory."""
    base = Path(base_dir)
    found = {}

    # Look for CSVs matching known patterns
    for tool, patterns in TOOL_PATTERNS.items():
        for pattern in patterns:
            matches = list(base.rglob(pattern))
            if matches:
                found[tool] = matches[0]  # take first match
                break

    # Also pick up any CSV with "features" in the name
    for csv_path in base.rglob("*features*.csv"):
        name = csv_path.stem.split("_")[0]
        if name not in found:
            found[name] = csv_path

    return found


def combine(feature_dirs, output_csv, clinical_csv=None):
    """Merge feature CSVs from multiple tools."""
    base = Path(feature_dirs)
    csvs = find_feature_csvs(base)

    if not csvs:
        logger.error("No feature CSVs found in %s", base)
        sys.exit(1)

    logger.info("Found %d feature sources:", len(csvs))
    for tool, path in csvs.items():
        logger.info("  %s: %s", tool, path)

    # Load and prefix columns
    frames = []
    for tool, path in csvs.items():
        df = pd.read_csv(path)

        # Try to identify the patient/ID column
        id_cols = [
            c for c in df.columns if c.lower() in ("patient", "patient_id", "id", "slide", "sample")
        ]
        if id_cols:
            id_col = id_cols[0]
        elif df.columns[0].lower() not in ("unnamed: 0",):
            id_col = df.columns[0]
        else:
            id_col = None

        # Prefix feature columns with tool name
        renamed = {}
        for col in df.columns:
            if col == id_col:
                renamed[col] = "patient_id"
            else:
                renamed[col] = f"{tool}_{col}"
        df = df.rename(columns=renamed)

        if "patient_id" in df.columns:
            df = df.set_index("patient_id")

        frames.append(df)

    # Merge all on patient_id
    if len(frames) == 1:
        combined = frames[0]
    else:
        combined = frames[0]
        for df in frames[1:]:
            combined = combined.join(df, how="outer")

    # Add clinical data if provided
    if clinical_csv and os.path.exists(clinical_csv):
        clinical = pd.read_csv(clinical_csv)
        if "patient_id" in clinical.columns:
            clinical = clinical.set_index("patient_id")
        combined = combined.join(clinical, how="left")
        logger.info("Added clinical data: %d columns", len(clinical.columns))

    # Save
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output)
    logger.info(
        "Saved combined features: %s (%d patients x %d features)",
        output,
        len(combined),
        len(combined.columns),
    )


def main():
    parser = argparse.ArgumentParser(description="Combine per-patient features from multiple tools")
    parser.add_argument("--feature_dirs", required=True, help="Base directory with tool outputs")
    parser.add_argument("--output_csv", required=True, help="Output combined CSV path")
    parser.add_argument("--clinical_csv", default=None, help="Optional clinical data CSV to merge")
    args = parser.parse_args()

    combine(args.feature_dirs, args.output_csv, args.clinical_csv)


if __name__ == "__main__":
    main()
