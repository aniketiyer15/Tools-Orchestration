#!/usr/bin/env python3
"""Wrap the existing MediVLM CT pipeline as a Tool-Orchestration tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ct_core import build_structured_findings, generate_report

TOOL_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MediVLM CT report pipeline.")
    parser.add_argument(
        "--ct_path",
        type=Path,
        required=True,
        help="Path to a CT NIfTI volume such as CT_img.nii.gz.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where outputs will be written.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=TOOL_DIR / "report_example",
        help="Path to the CT report template.",
    )
    parser.add_argument(
        "--model_id",
        default="google/medgemma-1.5-4b-it",
        help="Hugging Face model id used for report generation.",
    )
    parser.add_argument(
        "--max_slices",
        type=int,
        default=32,
        help="Maximum number of CT slices to send to the model.",
    )
    parser.add_argument(
        "--window",
        choices=["soft_tissue", "triple"],
        default="soft_tissue",
        help="Windowing strategy for CT slices.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1200,
        help="Maximum number of generated tokens.",
    )
    return parser.parse_args()


def run_pipeline(
    ct_path: Path,
    output_dir: Path,
    template: Path,
    model_id: str,
    max_slices: int,
    window_mode: str,
    max_new_tokens: int,
) -> None:
    if not ct_path.is_file():
        raise FileNotFoundError(f"CT NIfTI file not found: {ct_path}")
    if not template.is_file():
        raise FileNotFoundError(f"Template file not found: {template}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Processing CT file: {ct_path.name}")
    print(f"Input file: {ct_path}")
    print(f"Output directory: {output_dir}")

    findings = build_structured_findings(ct_path, output_dir)

    findings_path = output_dir / "structured_findings.json"
    findings_path.write_text(
        json.dumps(findings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved structured findings to {findings_path}")

    template_text = template.read_text(encoding="utf-8", errors="ignore").strip()
    report = generate_report(
        findings=findings,
        template_text=template_text,
        model_id=model_id,
        max_slices=max_slices,
        window_mode=window_mode,
        max_new_tokens=max_new_tokens,
    )

    report_path = output_dir / "medgemma_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved CT report to {report_path}")
    print(report)


def main() -> None:
    args = parse_args()
    run_pipeline(
        ct_path=args.ct_path,
        output_dir=args.output_dir,
        template=args.template,
        model_id=args.model_id,
        max_slices=args.max_slices,
        window_mode=args.window,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
