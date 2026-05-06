#!/usr/bin/env python3
"""Wrap MedASR as a Tool-Orchestration tool."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DEFAULT_MODEL_ID = "google/medasr"


def format_medical_report(text: str) -> str:
    text = text.replace("{period}", ".").replace("{comma}", ",").replace("{colon}", ":")
    text = text.replace("{new paragraph}", "\n")
    text = re.sub(r"\[(.*?)\]", r"\n\1:", text)
    text = text.replace("</s>", "")
    return text.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedASR on a medical audio file.")
    parser.add_argument(
        "--audio_path",
        type=Path,
        required=True,
        help="Path to an input audio file.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where transcript outputs will be written.",
    )
    parser.add_argument(
        "--model_id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id for MedASR.",
    )
    parser.add_argument(
        "--chunk_length_s",
        type=int,
        default=20,
        help="Chunk size in seconds for inference.",
    )
    parser.add_argument(
        "--stride_length_s",
        type=int,
        default=2,
        help="Stride overlap in seconds for inference.",
    )
    return parser.parse_args()


def run_pipeline(
    audio_path: Path,
    output_dir: Path,
    model_id: str,
    chunk_length_s: int,
    stride_length_s: int,
) -> None:
    try:
        import static_ffmpeg

        static_ffmpeg.add_paths()
    except ImportError:
        static_ffmpeg = None

    from transformers import pipeline

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Processing audio file: {audio_path}")
    print(f"Output directory: {output_dir}")

    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        trust_remote_code=True,
    )
    result = asr_pipe(
        str(audio_path),
        chunk_length_s=chunk_length_s,
        stride_length_s=stride_length_s,
    )

    transcript = result["text"] if isinstance(result, dict) else str(result)
    formatted = format_medical_report(transcript)

    result_json = output_dir / "result.json"
    raw_txt = output_dir / "raw_transcript.txt"
    formatted_txt = output_dir / "formatted_report.txt"

    result_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raw_txt.write_text(transcript, encoding="utf-8")
    formatted_txt.write_text(formatted, encoding="utf-8")

    print(f"Saved raw transcript to {raw_txt}")
    print(f"Saved formatted transcript to {formatted_txt}")
    print(f"Saved JSON result to {result_json}")
    print(formatted)


def main() -> None:
    args = parse_args()
    run_pipeline(
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        model_id=args.model_id,
        chunk_length_s=args.chunk_length_s,
        stride_length_s=args.stride_length_s,
    )


if __name__ == "__main__":
    main()
