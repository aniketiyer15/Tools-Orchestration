---
name: gigatime
version: "1.0.0"
display_name: "GigaTIME Virtual mIF"
summary: "Predict 23 virtual immunofluorescence channels from H&E patches (CD3, CD8, PD-1, PD-L1, etc.)"
category: handcrafted

inputs:
  - name: input
    type: file
    description: "Path to H&E image patch"
    required: true
  - name: output_dir
    type: directory
    description: "Output directory"
    required: true
  - name: input_size
    type: integer
    description: "Resize input to this size"
    default: "512"
  - name: window_size
    type: integer
    description: "Sliding window size"
    default: "256"
  - name: threshold
    type: float
    description: "Binary threshold for predictions"
    default: "0.5"
  - name: device
    type: string
    description: "cuda or cpu"
    default: "cuda"

outputs:
  - name: predictions
    type: directory
    description: "23-channel mIF predictions (npy, png, composite)"

runtime:
  type: local
  python: "3.8"
  gpu_required: true

steps:
  - name: predict
    command: "python ${TOOL_DIR}/gigatime_inference.py --input ${input} --output_dir ${output_dir} --input_size ${input_size} --window_size ${window_size} --threshold ${threshold} --device ${device}"

depends_on: [patch_extraction]
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: [combine_features]
---

# GigaTIME Virtual mIF

Predicts 23 immunofluorescence channels from H&E patches using a deep learning model from HuggingFace. Requires HF_TOKEN environment variable.

**Inputs:** H&E patch (resized to 512x512)
**Outputs:** predicted_mif.npy, predicted_mif_binary.npy, visualization PNGs

## Detailed Usage

### Setup
```bash
export HF_TOKEN=<your_token>
```

### Parameters
- `--input` / `-i`: H&E image path (required)
- `--output_dir` / `-o`: Output directory (required)
- `--input_size`: Resize to this (default: 512)
- `--window_size`: Sliding window (default: 256)
- `--threshold`: Binary threshold (default: 0.5)
- `--device`: cuda or cpu (default: cuda)

### 23 Predicted Channels
DAPI, PD-1, CD14, CD4, T-bet, CD34, CD68, CD16, CD11c, CD138, CD20, CD3, CD8, PD-L1, CK, Ki67, Tryptase, Actin-D, Caspase3-D, PHH3-B, Transgelin
