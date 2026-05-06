---
name: patch_extraction
version: "1.1.0"
display_name: "Patch Extraction"
summary: "Extract and classify WSI patches into tumor/tissue/periphery ROIs"
category: preprocessing

inputs:
  - name: input_dir
    type: directory
    description: "Directory containing whole-slide images"
    required: true
  - name: checkpoint
    type: file
    description: "Path to DeepLabV3 model checkpoint"
    required: true
    default: "${TOOL_DIR}/fine_tune_1_backbone_deeplabv3_best_1_5nec_3_model.pth"
  - name: output_dir
    type: directory
    description: "Output directory for extracted patches"
    default: "./Output/Patches"
  - name: patch_size
    type: integer
    description: "Patch size in pixels"
    default: "2048"
  - name: stride
    type: integer
    description: "Stride between patches"
    default: "2048"

outputs:
  - name: patches_dir
    type: directory
    description: "Organized patches: patient/roi/images/"
  - name: coordinates_geojson
    type: file
    format: geojson
    description: "Patch coordinates + classifications for WSI viewer overlay"

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: extract
    command: "python ${TOOL_DIR}/patch_extraction.py --input_dir ${input_dir} --checkpoint ${checkpoint} --output_dir ${output.patches_dir} --patch_size ${patch_size} --stride ${stride}"

depends_on: []
pipeline_hints:
  typical_predecessors: []
  typical_successors: [tumor_detection, mitosis, tubules, nuclei, collagen, hovernet, gigatime, spatil]
---

# Patch Extraction

Extracts tissue patches from WSIs, classifies each as tumor or non-tumor using DeepLabV3, computes periphery regions via mask dilation, and organizes patches into ROI subdirectories.

**Inputs:** Directory of WSI files (.svs, .ndpi, .tiff)
**Outputs:** patient/tumor/images/, patient/tissue/images/, patient/periphery/images/

## Detailed Usage

### Parameters
- `--input_dir`: WSI directory (required)
- `--checkpoint`: DeepLabV3 model weights (required)
- `--output_dir`: Output base directory (default: ./Output/Patches)
- `--patch_size`: Patch size in pixels (default: 2048)
- `--stride`: Stride between patches (default: 2048)

### Pipeline Steps
1. Generate tissue mask from thumbnail (saturation thresholding)
2. Find valid patch coordinates (>5% tissue overlap)
3. Classify each patch (tumor/stroma segmentation)
4. Stitch tumor masks and compute periphery via dilation
5. Move overlapping tissue patches to periphery
6. Save summary visualization

### Example
```bash
python patch_extraction.py --input_dir /data/wsis --output_dir ./Output/Patches \
  --checkpoint ./fine_tune_1_backbone_deeplabv3_best_1_5nec_3_model.pth
```
