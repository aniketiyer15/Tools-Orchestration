---
name: mil
version: "1.0.0"
display_name: "Attention-Based MIL"
summary: "Aggregate patch-level foundation model features to slide-level using ABMIL"
category: aggregation

inputs:
  - name: clinical_csv
    type: file
    description: "CSV with slide_id and event columns"
    required: true
  - name: feats_path
    type: directory
    description: "Directory of per-slide HDF5 feature files from TRIDENT"
    required: true
  - name: slides_path
    type: directory
    description: "Directory of WSI files"
    required: true
  - name: output_csv
    type: file
    description: "Path to save aggregated features CSV"
    required: true
  - name: job_dir
    type: directory
    description: "Directory for heatmap outputs"
    required: true
  - name: fm_feature_dim
    type: integer
    description: "Feature dimensionality of the foundation model"
    required: true
    default: "512"
  - name: batch_size
    type: integer
    default: "8"
  - name: num_epochs
    type: integer
    default: "20"
  - name: seed
    type: integer
    default: "1234"
  - name: learning_rate
    type: float
    default: "4e-4"

outputs:
  - name: aggregated_csv
    type: file
    format: csv
  - name: heatmaps_dir
    type: directory
    format: png

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: aggregate
    command: "python ${TOOL_DIR}/abmil_vis_and_save_features.py --clinical_csv ${clinical_csv} --feats_path ${feats_path} --slides_path ${slides_path} --output_csv ${output_csv} --job_dir ${job_dir} --fm_feature_dim ${fm_feature_dim} --batch_size ${batch_size} --num_epochs ${num_epochs} --seed ${seed} --learning_rate ${learning_rate}"

depends_on: [trident]
pipeline_hints:
  typical_predecessors: [trident]
  typical_successors: [combine_features, survival_analysis]
---

# Attention-Based MIL

Aggregates patch-level foundation model features to slide-level using ABMIL. Trains a binary classifier, extracts attention-weighted features, and generates per-slide heatmaps.

**Inputs:** HDF5 features from TRIDENT + clinical CSV + WSI directory
**Outputs:** Aggregated features CSV + attention heatmaps

## Detailed Usage

### Encoder Dimensions
| Encoder | Dim | Patch Size |
|---------|-----|-----------|
| UNI v1 | 1024 | 256 |
| CONCH v1.5 | 768 | 512 |
| Virchow/2 | 2560 | 224 |
| Phikon | 768 | 224 |
| Gigapath | 1536 | 256 |
| H-Optimus | 1536 | 224 |

### Example
```bash
python abmil_vis_and_save_features.py \
  --clinical_csv /data/clinical.csv \
  --feats_path /data/trident/features_uni_v1 \
  --slides_path /data/wsis \
  --output_csv /data/mil_features.csv \
  --job_dir /data/heatmaps \
  --fm_feature_dim 1024
```
