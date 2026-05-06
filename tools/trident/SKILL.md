---
name: trident
version: "1.0.0"
display_name: "TRIDENT Feature Extraction"
summary: "Foundation model feature extraction from WSIs (UNI, CONCH, Virchow, Phikon, etc.)"
category: foundation

inputs:
  - name: wsi_dir
    type: directory
    description: "Directory containing whole-slide images"
    required: true
  - name: job_dir
    type: directory
    description: "Output directory"
    required: true
    default: "./Output/trident_processed"
  - name: task
    type: string
    description: "Task to run: seg, coords, feat, all"
    default: "all"
  - name: patch_encoder
    type: string
    description: "Patch encoder model name"
    default: "conch_v15"
  - name: mag
    type: integer
    description: "Magnification level"
    default: "20"
  - name: patch_size
    type: integer
    description: "Patch size in pixels"
    default: "512"
  - name: gpu
    type: integer
    default: "0"

outputs:
  - name: features_dir
    type: directory
    format: h5
    description: "HDF5 feature files per slide"

runtime:
  type: local
  python: "3.10"
  gpu_required: true
  gpu_memory_mb: 8000

steps:
  - name: extract
    command: "python ${TOOL_DIR}/run_batch_of_slides.py --task ${task} --wsi_dir ${wsi_dir} --job_dir ${job_dir} --patch_encoder ${patch_encoder} --mag ${mag} --patch_size ${patch_size} --gpu ${gpu}"
  - name: copy_outputs
    command: "cp ${wsi_dir}/*.h5 ${wsi_dir}/*.geojson ${wsi_dir}/*.jpg ${job_dir}/ 2>/dev/null; echo outputs copied to job_dir"
    depends_on: [extract]

depends_on: []
pipeline_hints:
  typical_predecessors: []
  typical_successors: [mil]
---

# TRIDENT Feature Extraction

Extracts patch-level and slide-level features from WSIs using foundation models. Handles tissue segmentation, patch coordinate extraction, and feature extraction in one pipeline.

**Inputs:** WSI directory (no nested folders)
**Outputs:** HDF5 feature files per slide, organized by encoder and magnification

## Detailed Usage

### Supported Encoders
uni_v1, conch_v15, virchow, virchow2, phikon, phikon_v2, gigapath, hoptimus0, musk, midnight12k, resnet50, ctranspath, and more.

### Example: Full Pipeline
```bash
python run_batch_of_slides.py --task all --wsi_dir ./wsis --job_dir ./Output/trident_processed \
  --patch_encoder uni_v1 --mag 20 --patch_size 256
```

### Output Structure
```
Output/trident_processed/
└── 20x_256px_0px_overlap/
    ├── features_uni_v1/
    │   ├── slide1.h5
    │   └── slide2.h5
    └── features_conch_v15/
```
