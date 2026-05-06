---
name: collagen
version: "1.1.0"
display_name: "Collagen Fiber Analysis"
summary: "Collagen fiber orientation disorder (CFOD) feature extraction from H&E patches"
category: handcrafted

inputs:
  - name: patients_folder_path
    type: directory
    description: "Path to patients folder with patches"
    required: true
  - name: save_path
    type: directory
    description: "Output directory for features"
    required: true

outputs:
  - name: features_csv
    type: file
    format: csv
  - name: heatmap_geojson
    type: file
    format: geojson
    description: "CFOD heatmap for WSI viewer overlay"

runtime:
  type: local
  python: "3.8"

steps:
  - name: extract
    command: "python ${TOOL_DIR}/cfod_feat_extract.py --patients_folder_path ${patients_folder_path} --save_path ${save_path}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features]
---

# Collagen Fiber Analysis

Extracts collagen fiber masks using BIF features, then computes orientation disorder (CFOD) metrics at 9 window sizes (200-1000px). Processes both tumor and periphery ROIs, aggregates per-patient statistics, and merges into a single CSV.

**Inputs:** Patients folder from patch_extraction (needs stroma_masks)
**Outputs:** cfod_features.csv with mean/max/std/min/median/skewness/kurtosis per window size

## Detailed Usage

### Parameters
- `--patients_folder_path`: Path to patients folder (required)
- `--save_path`: Output directory (required)

### Pipeline
1. Extract collagen mask per patch (BIF features + stroma mask)
2. Compute fiber orientation and binning
3. Calculate CFOD contrast-entropy at 9 window sizes
4. Aggregate statistics per patient
5. Merge tumor + periphery features

### Example
```bash
python cfod_feat_extract.py --patients_folder_path /data/patients --save_path /data/patients
```
