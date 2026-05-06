#!/usr/bin/env bash
# Download CTransPath weights for Path2Space feature extraction.
#
# CTransPath: Wang et al., "Transformer-based Unsupervised Contrastive
# Learning for Histopathological Image Classification", Medical Image
# Analysis, 2022.
#
# Option 1 — gdown (Google Drive):
#   pip install gdown
#   gdown 1DoDx_70_TLj98gTf6YTXnu4tFhsFocDX -O ctranspath.pth
#
# Option 2 — HuggingFace Hub (if available):
#   huggingface-cli download xiyuew/ctranspath ctranspath.pth --local-dir .
#
# Place ctranspath.pth in this directory (tools/path2space/models/).

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f "ctranspath.pth" ]; then
    echo "ctranspath.pth already exists ($(du -h ctranspath.pth | cut -f1))"
    exit 0
fi

echo "Downloading CTransPath weights..."

# Try gdown first (Google Drive)
if command -v gdown &>/dev/null; then
    gdown 1DoDx_70_TLj98gTf6YTXnu4tFhsFocDX -O ctranspath.pth
    echo "Downloaded via gdown"
elif command -v huggingface-cli &>/dev/null; then
    huggingface-cli download xiyuew/ctranspath ctranspath.pth --local-dir .
    echo "Downloaded via HuggingFace Hub"
else
    echo "ERROR: Neither gdown nor huggingface-cli found."
    echo "Install one of:"
    echo "  pip install gdown"
    echo "  pip install huggingface_hub"
    echo ""
    echo "Or download manually from the CTransPath repo:"
    echo "  https://github.com/Xiyue-Wang/TransPath"
    exit 1
fi

echo "ctranspath.pth ready ($(du -h ctranspath.pth | cut -f1))"
