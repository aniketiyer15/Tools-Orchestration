---
name: miphei_vit
version: "1.0.0"
display_name: "MIPHEI-ViT — Virtual Multiplex IF from H&E"
summary: "Predict 16 multiplex immunofluorescence channels from H&E slides using H-Optimus-0 foundation model"
category: foundation

inputs:
  - name: slide_path
    type: file
    description: "H&E whole-slide image (.svs, .ndpi, .tif, .ome.tiff)"
    required: true
  - name: output_dir
    type: directory
    description: "Output directory for OME-TIFF predictions"
    required: true
  - name: checkpoint_dir
    type: directory
    description: "MIPHEI-ViT checkpoint (model.safetensors + config.yaml)"
    default: "${TOOL_DIR}/models/MIPHEI-vit"
    required: false
  - name: tile_size
    type: integer
    description: "Tile size in pixels"
    default: "512"
    required: false
  - name: batch_size
    type: integer
    description: "Inference batch size (reduce for less VRAM)"
    default: "8"
    required: false
  - name: device
    type: string
    description: "Device: auto, cpu, cuda"
    default: "auto"
    required: false

outputs:
  - name: ome_tiff
    type: file
    format: ome.tiff
    description: "16-channel pyramidal OME-TIFF with predicted mIF channels"

runtime:
  type: local
  python: "3.11"
  gpu_required: true
  gpu_memory_mb: 8192
  estimated_runtime_minutes: 15

steps:
  - name: predict
    command: "python ${TOOL_DIR}/miphei_vit.py --slide_path ${slide_path} --output_dir ${output_dir} --checkpoint_dir ${checkpoint_dir} --tile_size ${tile_size} --batch_size ${batch_size} --device ${device}"

depends_on: []
pipeline_hints:
  typical_predecessors: [patch_extraction]
  typical_successors: []
---

# MIPHEI-ViT — Virtual Multiplex IF from H&E

Predicts 16 multiplex immunofluorescence (mIF) protein marker channels from standard H&E whole-slide images. Uses H-Optimus-0 (ViT-H/14, 1.1B params) as encoder with a convolutional Detail Capture decoder and LoRA adapters.

**Inputs:** H&E WSI (.svs, .ndpi, .tif)
**Outputs:** 16-channel pyramidal OME-TIFF (QuPath-compatible)

## Predicted Channels (16)
Hoechst, CD31, CD45, CD68, CD4, FOXP3, CD8a, CD45RO, CD20, PD-L1, CD3e, CD163, E-cadherin, Ki67, Pan-CK, SMA

## Detailed Usage

### Prerequisites
1. **libvips**: bundled via the `pyvips-binary` wheel (already in `requirements.txt`). No system install needed. If you see `cannot load library 'libvips.so.42'`, run `uv pip install pyvips-binary` in the project venv.
2. **HuggingFace access**: H-Optimus-0 is gated — approve at huggingface.co/bioptimus/H-optimus-0
3. **HF token**: `export HF_TOKEN=hf_...` or `huggingface-cli login`
4. **Weights**: `bash models/download_weights.sh`

### Parameters
- `--slide_path`: H&E WSI file (required)
- `--output_dir`: Output directory (required)
- `--checkpoint_dir`: MIPHEI-ViT checkpoint (default: bundled)
- `--tile_size`: Tile size, default 512
- `--batch_size`: Batch size, default 8 (reduce to 4 or 2 for <16GB VRAM)
- `--mpp_target`: Target microns per pixel, default 0.5 (20x)
- `--device`: auto, cpu, cuda

### Output
```
output_dir/
  {slide_name}.ome.tiff    # 16-channel pyramidal OME-TIFF
```

### References
- Balezo et al., "MIPHEI-ViT", Computers in Biology and Medicine, 2026
- H-Optimus-0: bioptimus/H-optimus-0 (HuggingFace)
