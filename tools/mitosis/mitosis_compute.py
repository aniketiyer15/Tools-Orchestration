#!/usr/bin/env python3
"""Compute mitosis/tumor index per patient from mitosis CSVs and HoverNet JSON outputs."""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("mitosis_compute")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

FIELDNAMES = ["patient", "count_mitosis", "count_tumor", "mitosis_index_cell", "mitosis_index_patch"]


def count_csv_rows(csv_path: Path) -> int:
    """Count non-empty data rows in a CSV (excluding header)."""
    if not csv_path.exists():
        logger.warning("CSV not found: %s", csv_path)
        return 0
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            return sum(1 for row in reader if row and any(cell.strip() for cell in row))
    except Exception as e:
        logger.error("Failed reading %s: %s", csv_path, e)
        return 0


def count_tumor_nuclei(json_dir: Path) -> Tuple[int, int]:
    """Count type-1 nuclei and patches from HoverNet JSON outputs.

    Returns:
        (tumor_nuclei_count, patch_count)
    """
    if not json_dir.is_dir():
        logger.warning("JSON dir not found: %s", json_dir)
        return 0, 0

    tumor_total = 0
    patch_count = 0

    for jf in sorted(json_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            nuc_dict = data.get("nuc", {})
            if isinstance(nuc_dict, dict):
                tumor_total += sum(
                    1 for nuc in nuc_dict.values()
                    if isinstance(nuc, dict) and nuc.get("type") in (1, "1")
                )
            patch_count += 1
        except Exception as e:
            logger.error("Failed parsing %s: %s", jf.name, e)

    return tumor_total, patch_count


def discover_patients(train_root: Path) -> List[str]:
    """Find patients that have {patient}/{patient}.csv under train_root."""
    if not train_root.is_dir():
        logger.error("Train dir not found: %s", train_root)
        return []
    return sorted(
        d.name for d in train_root.iterdir()
        if d.is_dir() and (d / f"{d.name}.csv").exists()
    )


def process_patient(patient: str, train_root: Path, dump_root: Path) -> Dict:
    """Compute mitosis indices for one patient."""
    count_mitosis = count_csv_rows(train_root / patient / f"{patient}.csv")
    count_tumor, count_patches = count_tumor_nuclei(dump_root / patient / "hovernet_results" / "json")

    return {
        "patient": patient,
        "count_mitosis": count_mitosis,
        "count_tumor": count_tumor,
        "mitosis_index_cell": count_mitosis / count_tumor if count_tumor else None,
        "mitosis_index_patch": count_mitosis / count_patches if count_patches else None,
    }


def write_csv(rows: List[Dict], out_path: Path):
    """Write results to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else (v if v is not None else "") for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description="Compute mitosis/tumor indices per patient")
    parser.add_argument("--train_dir", required=True, help="Train superfolder path")
    parser.add_argument("--dump_dir", required=True, help="HoverNet dump folder path")
    parser.add_argument("--output_csv", default="mitosis_index_summary.csv")
    parser.add_argument("--patients", nargs="*", default=[], help="Patient whitelist")
    args = parser.parse_args()

    train_root = Path(args.train_dir)
    dump_root = Path(args.dump_dir)

    patients = sorted(set(args.patients)) if args.patients else discover_patients(train_root)
    if not patients:
        logger.error("No patients found")
        sys.exit(1)

    logger.info("Processing %d patients", len(patients))
    results = []
    for i, patient in enumerate(patients, 1):
        logger.info("[%d/%d] %s", i, len(patients), patient)
        results.append(process_patient(patient, train_root, dump_root))

    write_csv(results, Path(args.output_csv))
    logger.info("Wrote %s", args.output_csv)


if __name__ == "__main__":
    main()
