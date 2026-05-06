---
name: nuclei
version: "1.0.0"
display_name: "Nuclear Feature Extraction"
summary: "Nuclei segmentation with HoverNet and comprehensive nuclear feature extraction"
category: handcrafted

inputs:
  - name: input_dir
    type: directory
    description: "Directory containing tissue patches"
    required: true

outputs:
  - name: features_csv
    type: file
    format: csv
    columns: [nuclei_count, nuclei_density, nuclei_pleomorphism_score, nuclei_size_mean, nuclei_size_std, nuclei_shape_irregularity]

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: segment
    command: "python ${TOOL_DIR}/hovernet.py ${input_dir}"
  - name: extract_features
    command: "python ${TOOL_DIR}/CodeNuclearFeatureExtractionPython/extracting_nuclei_features_2024.py --input_dir ${input_dir} --output_csv ${output.features_csv}"
    depends_on: [segment]

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features]
---

# Nuclear Feature Extraction

Segments nuclei using HoverNet, then extracts comprehensive morphological features using 39 specialized Python modules.

**Inputs:** Patches from patch_extraction
**Outputs:** CSV with nuclear count, density, pleomorphism, size, and shape features
