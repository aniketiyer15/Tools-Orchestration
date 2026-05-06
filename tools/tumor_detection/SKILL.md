---
name: tumor_detection
version: "1.0.1"
display_name: "Tumor Detection"
summary: "Tumor segmentation masks and percentage calculation from patches"
category: handcrafted

inputs:
  - name: input_dir
    type: file
    description: "Path to input image"
    required: true
  - name: output_dir
    type: directory
    description: "Output directory for masks"
    default: "./masks"
  - name: threshold
    type: float
    description: "Minimum tumor percentage to consider"
    default: "1.0"

outputs:
  - name: masks_dir
    type: directory
    format: png
    description: "tumor_mask.png and binary_mask.png"

runtime:
  type: local
  python: "3.8"
  gpu_required: false

steps:
  - name: detect
    command: "python ${TOOL_DIR}/tumor_detection.py --input_dir ${input_dir} --output_dir ${output.masks_dir} --threshold ${threshold}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features]
---

# Tumor Detection

Generates tumor segmentation masks and calculates tumor percentage using a pretrained FCN-ResNet50 model (BCSS). Now accepts CLI arguments (previously hardcoded).

**Inputs:** Single image path from patch_extraction
**Outputs:** tumor_mask.png, binary_mask.png in output directory

## Detailed Usage

### Parameters
- `--input_dir`: Path to input image (required)
- `--output_dir`: Output directory for masks (default: ./masks)
- `--threshold`: Minimum tumor percentage to keep (default: 1.0)

### Example
```bash
python tumor_detection.py --input_dir /data/patch.png --output_dir ./masks --threshold 1.0
```
