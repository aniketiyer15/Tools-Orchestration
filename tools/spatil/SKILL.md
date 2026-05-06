---
name: spatil
version: "1.0.0"
display_name: "SpaTIL Spatial Analysis"
summary: "Spatial tumor-infiltrating lymphocyte analysis: HoverNet + SVM + spatial features"
category: spatial

inputs:
  - name: patients_folder_path
    type: directory
    description: "Path to patients folder with patches"
    required: true
  - name: hovernet_model
    type: file
    description: "HoverNet model checkpoint"
    required: true
  - name: rois
    type: string
    description: "ROIs to process"
    default: "tumor periphery tissue"
  - name: gpu
    type: integer
    default: "0"

outputs:
  - name: features_csv
    type: file
    format: csv
    description: "Aggregated spatial TIL features"

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: pipeline
    command: "python ${TOOL_DIR}/spatil_pipeline.py --patients_folder_path ${patients_folder_path} --hovernet_model ${hovernet_model} --rois ${rois} --gpu ${gpu}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features, survival_analysis]
---

# SpaTIL Spatial Analysis

Three-step pipeline for spatial tumor-infiltrating lymphocyte analysis:
1. HoverNet nuclei segmentation (PyTorch)
2. SVM lymphocyte classification (MATLAB)
3. SpaTIL spatial feature extraction (MATLAB)

**Inputs:** Patients folder from patch_extraction + HoverNet model

**Requires MATLAB** for SVM classification and spatial feature extraction. Do NOT use  (conflicts with PyTorch CUDA). Instead add MATLAB to PATH:

**Outputs:** Aggregated spatial features CSV (lymphocyte density, clustering, nearest-neighbor distances)

## Detailed Usage

### Full Pipeline
```bash
python spatil_pipeline.py --patients_folder_path /data/patients --hovernet_model /path/to/model.tar --gpu 0
```

### Notes
- Requires MATLAB runtime for SVM and SpaTIL steps
- Compiled standalone executables included in spatil_matlab/
