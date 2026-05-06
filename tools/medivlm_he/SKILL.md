---
name: medivlm_he
version: "1.0.0"
display_name: "MediVLM HE Slide Analysis"
summary: "Run the full self-contained MediVLM histopathology pipeline from an NDPI whole-slide image to patch outputs, slide report, and localization GeoJSON"
category: foundation

inputs:
  - name: ndpi_path
    type: file
    description: "Path to a raw H&E NDPI whole-slide image"
    required: true
  - name: output_dir
    type: directory
    description: "Directory where patch-level outputs, report text, and findings GeoJSON will be written"
    required: false
    default: "./output"

outputs:
  - name: output_dir
    type: directory
    format: json,txt,geojson
    description: "Directory containing patch_level_outputs.json, slide_report.txt, and findings.geojson"

runtime:
  type: local
  python: "3.11"
  gpu_required: true
  estimated_runtime_minutes: 10

steps:
  - name: run
    command: "python ${TOOL_DIR}/medivlm_he.py --ndpi_path ${ndpi_path} --output_dir ${output.output_dir}"

depends_on: []
pipeline_hints:
  typical_predecessors: []
  typical_successors: []
---

# MediVLM HE Slide Analysis

Wraps a self-contained copy of the MediVLM HE slide analysis pipeline as a Tool-Orchestration plugin.

The tool accepts a raw NDPI slide and internally runs:
- tiling into patch PNGs plus manifest
- patch-level inference
- slide-level summary generation
- localization to GeoJSON

## Detailed Usage

### Parameters
- `--ndpi_path`: Path to a raw NDPI slide (required)
- `--output_dir`: Output directory for generated artifacts

### Example
```bash
python medivlm_he.py --ndpi_path /data/example.ndpi --output_dir /tmp/medivlm_he
```
