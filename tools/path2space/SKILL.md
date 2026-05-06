---
name: path2space
version: "1.0.0"
display_name: "Path2Space — Spatial Transcriptomics Prediction"
summary: "Predict spatial gene expression and cell type fractions from H&E slides using CTransPath features"
category: spatial

inputs:
  - name: patients_folder_path
    type: directory
    description: "Directory containing SVS slides (or path to a single SVS file)"
    required: true
  - name: models_dir
    type: directory
    description: "Pre-trained regression models (contains result_<ik>_<il>/model_trained.pth)"
    required: true
    default: "${TOOL_DIR}/models/regression"
  - name: gene_file
    type: file
    description: "Gene names pickle file (gene_file.pkl)"
    required: true
    default: "${TOOL_DIR}/models/gene_file.pkl"
  - name: output_dir
    type: directory
    description: "Output directory for predictions"
    required: true
  - name: ctranspath_weights
    type: file
    description: "CTransPath model weights (Swin Transformer)"
    default: "${TOOL_DIR}/models/ctranspath.pth"
    required: false
  - name: cell_type_models_dir
    type: directory
    description: "Cell type fraction models directory (optional, for TILs/Stromal/Epithelial)"
    required: false
  - name: device
    type: string
    description: "Device: auto, cpu, cuda"
    default: "auto"
    required: false

outputs:
  - name: predictions_csv
    type: file
    format: csv
    description: "Predicted gene expression per tile per slide (~14K genes)"
    columns: [tile_name, x, y, gene1, gene2, ...]
  - name: cell_types_csv
    type: file
    format: csv
    description: "Cell type fractions per tile (if cell_type_models_dir provided)"
    columns: [tile_name, x, y, TILs, Stromal, Epithelial]
  - name: gene_expression_geojson
    type: file
    format: geojson
    description: "Gene expression heatmap for WSI viewer overlay"
  - name: summary_csv
    type: file
    format: csv
    description: "Per-slide summary statistics and top SPAND genes"

runtime:
  type: local
  python: "3.11"
  gpu_required: false
  gpu_memory_mb: 4096
  estimated_runtime_minutes: 30

steps:
  - name: predict
    command: "python ${TOOL_DIR}/path2space.py --patients_folder_path ${patients_folder_path} --models_dir ${models_dir} --gene_file ${gene_file} --output_dir ${output_dir} --ctranspath_weights ${ctranspath_weights} --device ${device}"

depends_on: []
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features, survival_analysis]
---

# Path2Space — Spatial Transcriptomics Prediction

Predicts spatial gene expression (~14K genes) and cell type fractions from H&E whole-slide images. Uses CTransPath (Swin Transformer) for feature extraction and a pre-trained MLP ensemble for gene expression regression. Inference only.

**Inputs:** SVS whole-slide images + pre-trained model weights (bundled)
**Outputs:** Per-tile gene expression CSV, cell type fractions CSV, GeoJSON heatmap overlay, SPAND analysis

## Detailed Usage

### Pipeline stages
1. **Feature extraction** — tiles SVS at 20x, Macenko stain normalization, CTransPath → 768-dim features per tile
2. **ST prediction** — MLP ensemble (14 outer × 7 inner folds) → ~14K gene expression values per tile
3. **Spatial smoothing** — KDTree neighbor averaging (radius=2 grid units)
4. **Cell type fractions** (optional) — sklearn MLP → TILs, Stromal, Epithelial per tile
5. **SPAND** — Moran's I / mean expression for spatial autocorrelation analysis

### Parameters
- `--patients_folder_path`: Directory with SVS slides, or path to a single SVS file (required)
- `--models_dir`: Directory with `result_<ik>_<il>/model_trained.pth` regression models (required)
- `--gene_file`: Path to `gene_file.pkl` with gene names (required)
- `--output_dir`: Output directory (required)
- `--ctranspath_weights`: Path to ctranspath.pth (default: bundled in models/)
- `--cell_type_models_dir`: Directory with `model_fold_<i>.joblib` + `best_features_fold_<i>.txt` (optional)
- `--device`: auto, cpu, or cuda (default: auto)
- `--batch_size`: CTransPath batch size (default: 128)
- `--smoothing_radius`: KDTree smoothing radius in grid units (default: 2)

### Pre-trained models
The following model files are bundled under `tools/path2space/models/` (tracked via Git LFS):
- `ctranspath.pth` — CTransPath feature extractor weights
- `regression/result_<ik>_<il>/model_trained.pth` — 98 MLP regression models
- `gene_file.pkl` — gene name list

### Output structure
```
output_dir/
├── <slide_name>/
│   ├── features.pkl                    # cached CTransPath features
│   ├── <slide_name>_predictions.csv    # gene expression per tile
│   ├── <slide_name>_cell_types.csv     # cell type fractions (optional)
│   ├── <slide_name>_spand.csv          # SPAND scores for top genes
│   └── <slide_name>_gene_expression.geojson  # viewer overlay
└── path2space_summary.csv              # per-slide summary
```

### References
- Shulman & Campagnolo, "Path2Space", Zenodo DOI: 10.5281/zenodo.14729337
- Wang et al., "Transformer-based Unsupervised Contrastive Learning for Histopathological Image Classification", Medical Image Analysis, 2022 (CTransPath)
