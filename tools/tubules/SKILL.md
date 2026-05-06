---
name: tubules
version: "1.0.0"
display_name: "Tubule Analysis"
summary: "Tubule segmentation and morphological feature extraction from H&E patches"
category: handcrafted

inputs:
  - name: input_dir
    type: directory
    description: "Directory containing histopathology patches"
    required: true
  - name: model_path
    type: file
    description: "Path to tubule segmentation model"
    default: "${TOOL_DIR}/model.h5"

outputs:
  - name: masks_dir
    type: directory
    format: png
  - name: features_csv
    type: file
    format: csv
    columns: [Image_File, Percent_White_Area, Total_Tubules, Avg_Bounding_Box_Fraction, Avg_Bounding_Ellipse_Fraction, Num_Nodes, Num_Edges, Avg_Clustering, Avg_Centrality, Avg_Degree]

runtime:
  type: local
  python: "3.7"
  gpu_required: true
  gpu_memory_mb: 4000

steps:
  - name: segment
    command: "python ${TOOL_DIR}/tubule_segmentation.py --input_dir ${input_dir} --output_dir ${output.masks_dir} --recursive --gpu 0"
  - name: extract_features
    command: "python ${TOOL_DIR}/tubule_feature_extraction.py --input_dir ${output.masks_dir} --output_csv ${output.features_csv} --recursive"
    depends_on: [segment]

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features, survival_analysis]
---

# Tubule Analysis

Two-step pipeline: segments tubules using DenseNet/ResNet50, then extracts morphological and graph-based features.

**Inputs:** Patches from patch_extraction
**Outputs:** Segmentation masks (PNG) + features CSV with 10+ columns

## Detailed Usage

### Step 1: Segmentation
```bash
python tubule_segmentation.py --input_dir /data/patches --output_dir /data/masks --recursive --gpu 0
```

### Step 2: Feature Extraction
```bash
python tubule_feature_extraction.py --input_dir /data/masks --output_csv /data/features.csv --recursive
```

### Notes
- Requires TF 2.1
- GPU with 4GB+ VRAM recommended
- Model expects RGB images, resizes to 512x512 internally
