import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


TARGET_FIELDS = [
    "Tumor Type",
    "Tumor Grade",
    "Mitotic Activity",
    "Necrosis",
    "Tumor-to-Stroma Ratio",
    "Surrounding Epithelium",
    "Lymphovascular Invasion",
    "Peritumoral Invasion",
]

LOCALIZABLE_FIELDS = {
    "Necrosis",
    "Mitotic Activity",
    "Lymphovascular Invasion",
    "Peritumoral Invasion",
    "Tumor-to-Stroma Ratio",
}

_FIELD_BLOCK_RE = re.compile(
    r"###\s*(?P<field>" + "|".join(re.escape(f) for f in TARGET_FIELDS) + r")\s*"
    r"(?P<body>.*?)(?=###|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_LINE_RE = re.compile(
    r"(?P<key>Assessment|Supporting patches|Evidence|Confidence)"
    r":\s*(?P<value>.*?)(?=Assessment:|Supporting patches:|Evidence:|Confidence:|###|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def load_patch_registry(slide_dir: str) -> Dict[str, Dict]:
    manifest_path = os.path.join(slide_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return {}
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    return {p["patch_name"]: p for p in manifest.get("patches", [])}


def _patch_bbox(entry: Dict) -> Tuple[int, int, int, int]:
    if "x_level0" in entry:
        x0 = entry["x_level0"]
        y0 = entry["y_level0"]
        size = entry["patch_size_level0"]
        return x0, y0, x0 + size, y0 + size
    x0 = entry["x_level2"]
    y0 = entry["y_level2"]
    size = entry["patch_size"]
    return x0, y0, x0 + size, y0 + size


def _bbox_to_polygon(x0: int, y0: int, x1: int, y1: int) -> Dict:
    return {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }


_CANONICAL_MAP: Dict[str, List[str]] = {
    "Not identified": [
        "not identified",
        "not seen",
        "not observed",
        "no evidence",
        "none identified",
        "absent",
        "no .* identified",
        "no .* seen",
        "no .* observed",
        "not present",
    ],
    "Not applicable": [
        "not applicable",
        "n/a",
        "cannot be assessed",
        "cannot be determined",
        "not assessable",
    ],
    "None": ["none", "no necrosis", "no mitotic", "absent"],
    "Indeterminate": ["indeterminate", "uncertain", "equivocal", "cannot determine"],
    "Low": ["low", "mild", "minimal", "rare", "scant", "few"],
    "Moderate": ["moderate", "intermediate"],
    "High": ["high", "marked", "prominent", "numerous", "extensive", "significant"],
    "Present": ["present", "identified", "observed", "seen", "positive"],
    "Well differentiated": ["well differentiated", "grade 1", "grade i"],
    "Moderately differentiated": [
        "moderately differentiated",
        "grade 2",
        "grade ii",
        "moderate atypia",
    ],
    "Poorly differentiated": [
        "poorly differentiated",
        "grade 3",
        "grade iii",
        "high grade",
        "high-grade",
    ],
    "Squamous cell carcinoma": [
        "squamous cell carcinoma",
        "squamous carcinoma",
        "scc",
        "squamous epithelial pattern",
    ],
    "Lymphoid aggregate": ["lymphoid aggregate", "lymphoid tissue"],
    "Carcinoma": ["carcinoma"],
    "Intact": ["intact", "normal", "unremarkable"],
    "Atypical": ["atypical", "dysplastic", "atypia"],
}

_CANONICAL_PATTERNS = []
for label, patterns in _CANONICAL_MAP.items():
    for pat in sorted(patterns, key=len, reverse=True):
        _CANONICAL_PATTERNS.append((label, re.compile(pat, re.IGNORECASE)))
_CANONICAL_PATTERNS.sort(key=lambda x: len(x[1].pattern), reverse=True)


def _normalize_assessment(raw: str) -> str:
    text = raw.strip().rstrip(".")
    for label, pattern in _CANONICAL_PATTERNS:
        if pattern.search(text):
            return label
    return text


def parse_batch_attributions(batch_outputs: List[Dict]) -> List[Dict]:
    records = []
    for batch in batch_outputs:
        report = batch.get("batch_report", "")
        batch_index = batch.get("batch_index")
        known_patches = set(batch.get("patches", []))

        for match in _FIELD_BLOCK_RE.finditer(report):
            field = match.group("field")
            body = match.group("body")

            parsed = {}
            for line in _LINE_RE.finditer(body):
                key = line.group("key").strip().lower()
                val = line.group("value").strip()
                parsed[key] = val

            raw_patches = parsed.get("supporting patches", "none")
            cited = [
                p.strip().strip("[]")
                for p in re.split(r"[,;]+", raw_patches)
                if p.strip().strip("[]") in known_patches
            ]

            records.append(
                {
                    "field": field,
                    "assessment": parsed.get("assessment", ""),
                    "supporting_patches": cited,
                    "evidence": parsed.get("evidence", ""),
                    "confidence": parsed.get("confidence", ""),
                    "batch_index": batch_index,
                }
            )
    return records


def build_geojson(
    attributions: List[Dict],
    patch_registry: Dict[str, Dict],
    fields_to_map: Optional[List[str]] = None,
) -> Dict:
    allowed = set(fields_to_map) if fields_to_map else LOCALIZABLE_FIELDS
    features = []
    coord_space = (
        "level-0" if any("x_level0" in e for e in patch_registry.values()) else "level-2"
    )

    for record in attributions:
        field = record["field"]
        if field not in allowed or not record["supporting_patches"]:
            continue

        assessment = record["assessment"].lower()
        if any(
            neg in assessment
            for neg in (
                "not identified",
                "absent",
                "none",
                "not applicable",
                "indeterminate",
            )
        ):
            continue

        for patch_name in record["supporting_patches"]:
            entry = patch_registry.get(patch_name)
            if entry is None:
                continue

            x0, y0, x1, y1 = _patch_bbox(entry)
            features.append(
                {
                    "type": "Feature",
                    "geometry": _bbox_to_polygon(x0, y0, x1, y1),
                    "properties": {
                        "field": field,
                        "assessment": record["assessment"],
                        "confidence": record["confidence"],
                        "evidence": record["evidence"],
                        "patch_name": patch_name,
                        "patch_type": entry.get("patch_type", ""),
                        "batch_index": record["batch_index"],
                        "coordinate_space": coord_space,
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


def summarize_attributions(attributions: List[Dict]) -> Dict[str, Dict]:
    confidence_rank = {"High": 3, "Medium": 2, "Low": 1, "": 0}

    agg: Dict[str, Dict] = defaultdict(
        lambda: {
            "assessments": [],
            "normalized": [],
            "patches": [],
            "evidences": [],
            "min_confidence": "High",
        }
    )

    for record in attributions:
        field = record["field"]
        normalized = _normalize_assessment(record["assessment"])
        agg[field]["assessments"].append(record["assessment"])
        agg[field]["normalized"].append(normalized)
        agg[field]["patches"].extend(record["supporting_patches"])
        if record["evidence"]:
            agg[field]["evidences"].append(record["evidence"])
        if confidence_rank.get(record["confidence"], 0) < confidence_rank.get(
            agg[field]["min_confidence"], 3
        ):
            agg[field]["min_confidence"] = record["confidence"]

    result = {}
    for field, data in agg.items():
        normalized = data["normalized"]
        counts = Counter(normalized)
        majority = counts.most_common(1)[0][0] if counts else ""
        result[field] = {
            "consensus_assessment": majority,
            "all_assessments": data["assessments"],
            "normalized_assessments": normalized,
            "supporting_patches": list(dict.fromkeys(data["patches"])),
            "min_confidence": data["min_confidence"],
            "evidence_samples": data["evidences"][:3],
        }
    return result
