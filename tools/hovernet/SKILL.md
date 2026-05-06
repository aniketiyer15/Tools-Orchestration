---
name: hovernet
version: "1.0.0"
display_name: "HoverNet Nuclei Segmentation"
summary: "Deep learning nuclei segmentation and classification in histopathology images"
category: handcrafted

inputs:
  - name: patients_folder_path
    type: directory
    description: "Path to patients folder with patches"
    required: true
  - name: rois
    type: string
    description: "ROIs to process (space-separated: tumor periphery tissue)"
    default: "tumor periphery tissue"
  - name: device
    type: string
    description: "Device: auto, cpu, cuda, or GPU ID"
    default: "auto"

outputs:
  - name: results_dir
    type: directory
    description: "HoverNet outputs: JSON contours, PNG masks"

runtime:
  type: local
  python: "3.6"
  gpu_required: true

steps:
  - name: inference
    command: "python ${TOOL_DIR}/hovernet_inference.py --patients_folder_path ${patients_folder_path} --rois ${rois} --device ${device}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [spatil, nuclei]
---

# HoverNet Nuclei Segmentation

PyTorch-based deep learning tool for simultaneous nuclei segmentation and classification. Used standalone or as part of SpaTIL/Nuclei pipelines.

**Inputs:** Patients folder with patches organized as patient/roi/images/
**Outputs:** JSON nuclei contours, classified cell types, PNG masks

## Detailed Usage

### Parameters
- `--patients_folder_path`: Path to patients folder (required)
- `--rois`: ROIs to process (default: tumor periphery tissue)
- `--model_path`: HoverNet model checkpoint (default: bundled hovernet_fast_pannuke)
- `--device`: Device: auto, cpu, cuda, or GPU ID (default: auto)
- `--nr_types`: Number of cell types (default: 6)
- `--batch_size`: Inference batch size (default: 32)

### Environment
Uses the shared `.venv` — no separate environment needed.
