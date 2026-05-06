---
name: survival_analysis
version: "1.0.0"
display_name: "Survival Analysis"
summary: "CoxNet/CoxPH survival modeling with bootstrap resampling and Kaplan-Meier plots"
category: survival

inputs:
  - name: train_csv
    type: file
    description: "Training CSV with columns: ID, Label, Month"
    required: true
  - name: holdout_csv
    type: file
    description: "Holdout CSV with same columns"
    required: true
  - name: output_dir
    type: directory
    description: "Directory to save results"
    required: true
  - name: n_iters
    type: integer
    default: "30"
  - name: var_thresh
    type: float
    default: "0.05"
  - name: corr_thresh
    type: float
    default: "0.9"
  - name: num_features
    type: integer
    default: "10"
  - name: percentile
    type: integer
    default: "50"
  - name: test_size
    type: float
    default: "0.3"

outputs:
  - name: results_dir
    type: directory
    description: "Model, KM plots, predictions, selected features"

runtime:
  type: local
  python: "3.8"

steps:
  - name: train_evaluate
    command: "python ${TOOL_DIR}/survival_analysis.py --train_csv ${train_csv} --holdout_csv ${holdout_csv} --output_dir ${output_dir} --n_iters ${n_iters} --num_features ${num_features} --var_thresh ${var_thresh} --corr_thresh ${corr_thresh} --percentile ${percentile} --test_size ${test_size}"

depends_on: [combine_features]
pipeline_hints:
  typical_predecessors: [combine_features]
  typical_successors: []
---

# Survival Analysis

CoxNet/CoxPH survival pipeline with bootstrap resampling, variance/correlation feature selection, and Kaplan-Meier plotting.

**Inputs:** Combined features CSV (from combine_features) with clinical data
**Outputs:** Trained model, Kaplan-Meier curves, survival predictions, selected features

## Detailed Usage

### Parameters
- `--train_csv`: Training data CSV (required)
- `--holdout_csv`: Holdout data CSV (required)
- `--output_dir`: Results directory (required)
- `--n_iters`: Bootstrap iterations (default: 30)
- `--var_thresh`: Variance threshold for feature filtering (default: 0.05)
- `--corr_thresh`: Correlation threshold for redundancy removal (default: 0.9)
- `--random_state`: Random seed (default: 108)
- `--num_features`: Number of features to select (default: 10)
- `--percentile`: Percentile for risk stratification (default: 50)
- `--test_size`: Test split fraction (default: 0.3)

### Note
Dependencies are installed in the shared project virtual environment.
