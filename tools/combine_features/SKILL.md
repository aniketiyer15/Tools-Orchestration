---
name: combine_features
version: "1.0.0"
display_name: "Feature Combination"
summary: "Merge feature CSVs from all tools into a single combined matrix"
category: utility

inputs:
  - name: feature_dirs
    type: directory
    description: "Base directory containing tool output directories"
    required: true
  - name: clinical_csv
    type: file
    description: "Clinical data CSV with ID, Label, Month columns. Required for survival_analysis."
    required: false
  - name: output_csv
    type: file
    description: "Path for combined output CSV"
    required: true

outputs:
  - name: combined_csv
    type: file
    format: csv
    description: "Combined features with prefixed columns"

runtime:
  type: local
  python: "3.8"

steps:
  - name: combine
    command: "python ${TOOL_DIR}/combine_features.py --feature_dirs ${feature_dirs} --output_csv ${output_csv} --clinical_csv ${clinical_csv}"

depends_on: []
pipeline_hints:
  typical_predecessors: [tumor_detection, mitosis, tubules, nuclei, collagen, mil, spatil]
  typical_successors: [survival_analysis]
---

# Feature Combination

Merges feature CSVs from multiple tools into a single combined matrix. Handles ID column normalization, feature prefixing (tool_name_*), and optional clinical data integration.

**Inputs:** Directory with tool outputs + optional clinical CSV
**Outputs:** Single combined_features.csv with all features joined on slide_id

## Detailed Usage

### Recognized Tool Patterns
mil, spatil, tubule, collagen, nuclei, gigatime — each gets a prefix in the output CSV.
