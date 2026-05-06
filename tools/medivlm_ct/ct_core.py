#!/usr/bin/env python3
"""Self-contained CT reporting core for the medivlm_ct tool."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import struct
from array import array
from pathlib import Path

import numpy as np
import PIL.Image
import torch
import transformers


TYPE_INFO = {
    2: ("B", 1, "uint8"),
    4: ("h", 2, "int16"),
    8: ("i", 4, "int32"),
    16: ("f", 4, "float32"),
}


def configure_hf_cache() -> None:
    """Set a writable HF cache if the caller did not already configure one."""
    if os.environ.get("HF_HOME"):
        return
    cache_dir = os.path.expanduser("~/scratch/hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = cache_dir
    os.environ["TRANSFORMERS_CACHE"] = cache_dir


def load_nifti(path: Path) -> dict:
    import gzip

    with gzip.open(path, "rb") as f:
        raw = f.read()

    header = raw[:348]
    sizeof_hdr = struct.unpack("<I", header[0:4])[0]
    if sizeof_hdr != 348:
        raise ValueError(f"{path} is not a valid NIfTI-1 file")

    dims = struct.unpack("<8h", header[40:56])
    ndim = dims[0]
    shape = tuple(int(v) for v in dims[1 : ndim + 1])
    datatype = struct.unpack("<h", header[70:72])[0]
    pixdim = struct.unpack("<8f", header[76:108])
    spacing = [float(pixdim[1]), float(pixdim[2]), float(pixdim[3])]
    vox_offset = int(struct.unpack("<f", header[108:112])[0])

    if datatype not in TYPE_INFO:
        raise ValueError(f"Unsupported datatype {datatype} in {path}")

    typecode, _, dtype_name = TYPE_INFO[datatype]
    values = array(typecode)
    values.frombytes(raw[vox_offset:])

    return {
        "path": str(path),
        "shape": shape,
        "spacing_mm": spacing,
        "datatype": datatype,
        "dtype_name": dtype_name,
        "values": values,
    }


def build_prompt_summary(findings: dict) -> str:
    ct = findings["ct_volume"]
    derived = findings["derived_report_fields"]

    lines = [
        f"Case ID: {findings['case_id']}",
        f"CT volume shape: {ct['shape'][0]} x {ct['shape'][1]} x {ct['shape'][2]}",
        (
            "Voxel spacing (mm): "
            f"{ct['spacing_mm'][0]:.3f}, {ct['spacing_mm'][1]:.3f}, {ct['spacing_mm'][2]:.3f}"
        ),
        f"Slice thickness: {ct['slice_thickness_mm']:.3f} mm",
        "Segmentation masks are not available for this case.",
        "Measurements and staging are not available from preprocessing.",
        "Limitations:",
    ]
    for item in derived["limitations"]:
        lines.append(f"- {item}")

    return "\n".join(lines)


def build_structured_findings(ct_path: Path, output_dir: Path) -> dict:
    ct_info = load_nifti(ct_path)
    case_id = ct_path.stem.replace(".nii", "")
    findings = {
        "case_id": case_id,
        "case_dir": str(output_dir),
        "source_files": {
            "ct": str(ct_path),
        },
        "ct_volume": {
            "shape": list(ct_info["shape"]),
            "spacing_mm": ct_info["spacing_mm"],
            "slice_thickness_mm": ct_info["spacing_mm"][2],
            "voxel_dtype": ct_info["dtype_name"],
        },
        "derived_report_fields": {
            "clinical_indication": "Head and neck CT for structured radiology report generation",
            "limitations": [
                "This case summary is CT-only and does not include tumor or nodal segmentation masks",
                "Measurements, staging, and exact laterality are not available from preprocessing alone",
                "Subsite, enhancement pattern, local extension, airway involvement, vascular encasement, and osseous invasion must be inferred cautiously from CT images only",
            ],
        },
    }
    findings["prompt_summary"] = build_prompt_summary(findings)
    return findings


def even_indices(length: int, max_items: int) -> list[int]:
    if length <= 0:
        return []
    if length <= max_items:
        return list(range(length))
    return np.linspace(0, length - 1, max_items, dtype=int).tolist()


def volume_to_numpy(ct_path: Path) -> np.ndarray:
    nifti = load_nifti(ct_path)
    shape = tuple(nifti["shape"])
    np_dtype = np.dtype(nifti["dtype_name"])
    volume = np.asarray(nifti["values"], dtype=np_dtype).reshape(shape, order="F")
    return volume.astype(np.float32)


def norm(ct_slice: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    ct_slice = np.clip(ct_slice, vmin, vmax)
    ct_slice = ct_slice.astype(np.float32)
    ct_slice -= vmin
    ct_slice /= (vmax - vmin)
    ct_slice *= 255.0
    return ct_slice.astype(np.uint8)


def apply_window(ct_slice: np.ndarray, mode: str) -> np.ndarray:
    if mode == "triple":
        channels = [
            norm(ct_slice, -1024, 1024),
            norm(ct_slice, -135, 215),
            norm(ct_slice, 0, 80),
        ]
        return np.stack(channels, axis=-1)
    return norm(ct_slice, -135, 215)


def encode_image(image_data: np.ndarray) -> str:
    with io.BytesIO() as img_bytes:
        with PIL.Image.fromarray(image_data) as img:
            img.save(img_bytes, format="JPEG")
        encoded = base64.b64encode(img_bytes.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def build_prompt(findings: dict, template_text: str) -> str:
    summary = findings.get("prompt_summary", "").strip()
    return f"""
You are a careful radiology report generator for head and neck CT.

Use the CT images as the primary source of information.
Use the structured case summary only as auxiliary metadata such as case id, volume shape, and slice thickness.
You are only responsible for generating the report body from [FINDINGS] through [RECOMMENDATION].
Do not generate the title or the sections before [FINDINGS].

Rules:
1. Start exactly with [FINDINGS]
2. Then output, in order: [FINDINGS], [RADIOLOGIC TNM STAGING], [IMPRESSION], [RECOMMENDATION]
3. Keep those section headers exactly as written.
4. Output only the report body from [FINDINGS] through [RECOMMENDATION].
5. Do not output JSON, code fences, comments, or explanations.
6. Use cautious medical language.
7. Base specific observations on the CT slices, not on the auxiliary summary.
8. If a field cannot be confidently determined from the CT images, write exactly: Not confidently determined from provided images
9. Do not invent specific nodal levels, exact staging, measurements, laterality, or extension unless they are clearly supported by the CT images.
10. Prefer conservative wording over specific but uncertain claims.
11. Use 1. instead of 1.1. or repeat the number.
12. For section 4. CERVICAL LYMPH NODES (LEVELS I-VI), report only lymph node findings that are directly and confidently observable on the CT images. Do not enumerate nodal levels unless they are unmistakably visible on the CT images.

Structured case summary:
{summary}

Template:
{template_text}
""".strip()


def build_messages(prompt: str, encoded_slices: list[str]) -> list[dict]:
    user_content = [{"type": "text", "text": prompt}]
    for image_data in encoded_slices:
        user_content.append({"type": "image", "image": image_data})

    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a radiology assistant specialized in structured reporting. "
                        "Be conservative and avoid unsupported claims."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]


def fill_template_prefix(template_text: str, findings: dict) -> str:
    prefix, _, _ = template_text.partition("[FINDINGS]")
    clinical_indication = findings.get("derived_report_fields", {}).get(
        "clinical_indication",
        "Not confidently determined from provided images",
    )
    slice_thickness = findings["ct_volume"]["slice_thickness_mm"]

    replacements = {
        "- Name:": f"- Name: {findings.get('case_id', '')}",
        "- Age / Sex:": "- Age / Sex: Not provided",
        "- Medical Record Number:": "- Medical Record Number: Not provided",
        "- Date of Examination:": "- Date of Examination: Not provided",
        "- Referring Physician:": "- Referring Physician: Not provided",
        "- [e.g., Oropharyngeal mass, Dysphagia, or Suspected squamous cell carcinoma]": f"- {clinical_indication}",
        "- Slice thickness: [Insert Value]": f"- Slice thickness: {slice_thickness:.3f} mm",
    }

    for source, target in replacements.items():
        prefix = prefix.replace(source, target)

    return prefix.rstrip() + "\n\n"


def dedupe_sentences(text: str) -> str:
    def _normalize_fragment(fragment: str) -> str:
        fragment = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", fragment)
        fragment = re.sub(r"\s+", " ", fragment)
        return fragment.strip()

    def _dedupe_line(line: str) -> str:
        stripped = line.strip()
        if not stripped.startswith("- "):
            return _normalize_fragment(line)

        content = stripped[2:]
        if ":" in content:
            label, value = content.split(":", 1)
            label = label.strip()
            value = _normalize_fragment(value)
        else:
            label = ""
            value = _normalize_fragment(content)

        sentence_pattern = re.compile(r".+?(?:(?<!\d)\.(?!\d)|$)")
        sentences = []
        for match in sentence_pattern.finditer(value):
            sentence = _normalize_fragment(match.group(0).rstrip("."))
            if sentence:
                sentences.append(sentence)

        deduped = []
        seen = set()
        for sentence in sentences:
            key = sentence.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(sentence)

        rebuilt_value = ". ".join(deduped)
        if rebuilt_value and value.endswith("."):
            rebuilt_value += "."

        if label:
            return f"- {label}: {rebuilt_value}".rstrip()
        return f"- {rebuilt_value}".rstrip()

    return "\n".join(_dedupe_line(line) for line in text.splitlines())


def normalize_report_body(report_text: str) -> str:
    body = report_text.replace("\r\n", "\n").strip()

    start_candidates = ["[FINDINGS]", "FINDINGS"]
    start_index = -1
    start_token = ""
    for token in start_candidates:
        idx = body.find(token)
        if idx != -1 and (start_index == -1 or idx < start_index):
            start_index = idx
            start_token = token

    if start_index != -1:
        body = body[start_index:]
        if start_token == "FINDINGS":
            body = "[FINDINGS]" + body[len("FINDINGS") :]

    body = body.replace("\nFINDINGS\n", "\n[FINDINGS]\n")
    body = body.replace("\nRADIOLOGIC TNM STAGING\n", "\n[RADIOLOGIC TNM STAGING]\n")
    body = body.replace("\nIMPRESSION\n", "\n[IMPRESSION]\n")
    body = body.replace("\nRECOMMENDATION\n", "\n[RECOMMENDATION]\n")
    body = body.replace(
        "CERVICAL LYMPH NODES (LEVELS I-VI)",
        "4. CERVICAL LYMPH NODES (LEVELS I-VI)",
    )
    body = body.replace(
        "PRIMARY TUMOR (OROPHARYNX)",
        "1. PRIMARY TUMOR (OROPHARYNX)",
    )
    body = body.replace("LOCAL TUMOR EXTENSION", "2. LOCAL TUMOR EXTENSION")
    body = body.replace("\nAIRWAY\n", "\n3. AIRWAY\n")
    body = body.replace("OTHER STRUCTURES", "5. OTHER STRUCTURES")

    body = dedupe_sentences(body)

    cleaned_lines = []
    for line in body.splitlines():
        stripped = line.strip()
        if cleaned_lines and stripped and stripped == cleaned_lines[-1].strip():
            continue
        cleaned_lines.append(line.rstrip())

    return "\n".join(cleaned_lines).strip()


def trim_model_echo(processor, generated_sequence, inputs) -> str:
    response = processor.post_process_image_text_to_text(
        generated_sequence, skip_special_tokens=True
    )[0]
    decoded_inputs = processor.post_process_image_text_to_text(
        inputs["input_ids"], skip_special_tokens=True
    )[0]
    index_input_text = response.find(decoded_inputs)
    if 0 <= index_input_text <= 2:
        response = response[index_input_text + len(decoded_inputs) :]
    return response.strip()


def sample_encoded_slices(ct_path: Path, max_slices: int, window_mode: str) -> list[str]:
    volume = volume_to_numpy(ct_path)
    depth = volume.shape[2]
    encoded_slices = []
    for idx in even_indices(depth, max_slices):
        processed = apply_window(volume[:, :, idx], window_mode)
        encoded_slices.append(encode_image(processed))
    return encoded_slices


def generate_report(
    findings: dict,
    template_text: str,
    model_id: str,
    max_slices: int,
    window_mode: str,
    max_new_tokens: int,
) -> str:
    configure_hf_cache()

    ct_path = Path(findings["source_files"]["ct"])
    encoded_slices = sample_encoded_slices(ct_path, max_slices, window_mode)
    prompt = build_prompt(findings, template_text)
    messages = build_messages(prompt, encoded_slices)

    report_dir = Path(findings["case_dir"])
    (report_dir / "messages_full.json").write_text(
        json.dumps(messages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    model_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "offload_buffers": True,
        "trust_remote_code": True,
    }

    processor = transformers.AutoProcessor.from_pretrained(
        model_id,
        use_fast=True,
        **model_kwargs,
    )
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        model_id,
        **model_kwargs,
    )

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        tokenize=True,
        return_dict=True,
    )

    with torch.inference_mode():
        inputs = inputs.to(model.device, dtype=torch.bfloat16)
        generated_sequence = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    raw_report = trim_model_echo(processor, generated_sequence, inputs)
    report_prefix = fill_template_prefix(template_text, findings)
    report_body = normalize_report_body(raw_report)
    return f"{report_prefix}{report_body}\n"
