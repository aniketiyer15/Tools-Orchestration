#!/usr/bin/env bash
# Download MIPHEI-ViT model weights from GitHub release v1.0.0.
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/MIPHEI-vit"
mkdir -p "$OUT"

BASE="https://github.com/Sanofi-Public/MIPHEI-ViT/releases/download/v1.0.0"

if [ ! -f "$OUT/model.safetensors" ]; then
    echo "Downloading model.safetensors..."
    curl -L -o "$OUT/model.safetensors" "$BASE/model.safetensors"
else
    echo "model.safetensors already exists"
fi

if [ ! -f "$OUT/config.yaml" ]; then
    echo "Downloading config.yaml..."
    curl -L -o "$OUT/config.yaml" "$BASE/config.yaml"
else
    echo "config.yaml already exists"
fi

echo "Done. Checkpoint at: $OUT"
ls -lh "$OUT"
