---
name: mitosis
version: "1.0.0"
display_name: "Mitosis Detection"
summary: "YOLOv8-based mitosis detection and counting in tumor patches"
category: handcrafted

inputs:
  - name: patients_folder_path
    type: directory
    description: "Path to patients folder with extracted patches"
    required: true
  - name: model
    type: file
    description: "Path to YOLO model weights"
    default: "${TOOL_DIR}/mitosis_yolo_v8.pt"

outputs:
  - name: results_dir
    type: directory
    description: "Mitosis detection results per patient"
  - name: features_csv
    type: file
    format: csv
    columns: [mitosis_count, mitosis_density, mitosis_spatial_distribution]

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: detect
    command: "python ${TOOL_DIR}/mitosis_detection.py --patients_folder_path ${patients_folder_path} --model ${model}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features]
---

# Mitosis Detection

YOLOv8-based mitosis detection in tumor patches. Processes only tumor/images/ subdirectories.

**Inputs:** Patients folder from patch_extraction
**Outputs:** CSV with mitosis counts + GeoJSON for visualization

## Detailed Usage

### Parameters
- `--patients_folder_path`: Path to patients folder (required, batch mode)
- `--input`: Single image path (alternative to batch)
- `--model`: YOLO model weights (default: bundled mitosis_yolo_v8.pt)
- `--output-dir`: Output directory (default: within patients folder)

### Output
- CSV with mitosis_count, mitosis_density per patch
- GeoJSON files for overlay visualization
- Only saves patches with >0 detections
