---
name: medivlm_ct
version: "1.0.0"
display_name: "MediVLM CT Report Generation"
summary: "Generate structured CT findings metadata and a MedGemma-based neck CT report from a CT NIfTI volume"
category: utility

inputs:
  - name: ct_path
    type: file
    description: "Path to a CT NIfTI volume such as CT_img.nii.gz"
    required: true
  - name: output_dir
    type: directory
    description: "Directory where structured findings, prompt messages, and final report will be written"
    required: false
    default: "./output"
  - name: template
    type: file
    description: "Optional CT report template file"
    required: false
    default: "${TOOL_DIR}/report_example"
  - name: max_slices
    type: integer
    description: "Maximum number of CT slices passed to the vision-language model"
    required: false
    default: "32"
  - name: window
    type: string
    description: "Windowing strategy: soft_tissue or triple"
    required: false
    default: "soft_tissue"

outputs:
  - name: output_dir
    type: directory
    format: json,txt
    description: "Directory containing structured_findings.json, messages_full.json, and medgemma_report.txt"

runtime:
  type: local
  python: "3.11"
  gpu_required: true
  estimated_runtime_minutes: 10

steps:
  - name: run
    command: "python ${TOOL_DIR}/medivlm_ct.py --ct_path ${ct_path} --output_dir ${output.output_dir} --template ${template} --max_slices ${max_slices} --window ${window}"

depends_on: []
pipeline_hints:
  typical_predecessors: []
  typical_successors: []
---

# MediVLM CT Report Generation

Wraps the MediVLM CT reporting workflow as a self-contained Tool-Orchestration plugin.

The tool:
- parses CT NIfTI metadata into structured findings
- builds the MedGemma prompt payload
- generates the final structured CT report

## Detailed Usage

### Parameters
- `--ct_path`: Path to a CT NIfTI file (required)
- `--output_dir`: Directory where generated outputs are saved
- `--template`: Optional report template file
- `--max_slices`: Maximum number of CT slices to send to the model
- `--window`: CT windowing mode (`soft_tissue` or `triple`)

### Example
```bash
python medivlm_ct.py --ct_path /data/CT_img.nii.gz --output_dir /tmp/medivlm_ct
```
