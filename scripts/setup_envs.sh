#!/bin/bash
# Set up the project virtual environment.
# Run from the repo root: bash scripts/setup_envs.sh
#
# On HPC clusters with limited home quotas, the script auto-detects
# scratch/work filesystems for the venv and uv cache. Override with:
#   VENV_DIR=/path/to/venv UV_CACHE_DIR=/path/to/cache bash scripts/setup_envs.sh

set -e
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# -- Initialize git submodules (e.g. GigaTIME) --
echo "Initializing git submodules..."
git -C "$REPO_ROOT" submodule update --init --recursive 2>/dev/null || true

# -- Find a large writable filesystem (scratch > work > home) --

find_scratch() {
    for dir in "$HOME/scratch" "/scratch/$USER" "$HOME/work" "/work/$USER"; do
        if [ -d "$dir" ] && [ -w "$dir" ]; then
            echo "$dir"; return
        fi
    done
    echo ""
}

SCRATCH=$(find_scratch)

# -- Venv location --

VENV="${VENV_DIR:-$REPO_ROOT/.venv}"

if [ ! -e "$VENV" ] && [ -n "$SCRATCH" ]; then
    VENV_ACTUAL="$SCRATCH/tools-venv"
    echo "HPC detected: venv will be on scratch ($VENV_ACTUAL)"
    mkdir -p "$VENV_ACTUAL"
    ln -sfn "$VENV_ACTUAL" "$VENV"
fi

# -- UV cache --

if [ -z "$UV_CACHE_DIR" ]; then
    if [ -n "$SCRATCH" ]; then
        export UV_CACHE_DIR="$SCRATCH/.cache/uv"
    else
        export UV_CACHE_DIR="$HOME/.cache/uv"
    fi
fi
mkdir -p "$UV_CACHE_DIR"
echo "UV cache: $UV_CACHE_DIR"

# -- Find Python 3.10+ --

find_python() {
    for ver in 3.13 3.12 3.11 3.10; do
        if command -v "python${ver}" &>/dev/null; then
            echo "python${ver}"; return
        fi
    done
    if command -v python3 &>/dev/null; then
        local minor=$(python3 -c "import sys; print(sys.version_info.minor)")
        if [ "$minor" -ge 10 ]; then
            echo "python3"; return
        fi
    fi
    echo ""
}

PYTHON=$(find_python)
if [ -z "$PYTHON" ]; then
    echo "Error: Python 3.10+ is required but not found."
    echo "  Mac:    brew install python@3.11"
    echo "  Ubuntu: sudo apt install python3.11 python3.11-venv"
    echo "  HPC:    module load python/3.11"
    exit 1
fi
echo "Python: $($PYTHON --version)"

# -- Create venv if needed --

VENV_REAL=$(readlink -f "$VENV" 2>/dev/null || echo "$VENV")

if [ ! -f "$VENV_REAL/bin/python" ]; then
    echo "Creating venv at $VENV_REAL ..."
    "$PYTHON" -m venv "$VENV_REAL"
fi
echo "Venv: $VENV_REAL"

# -- Upgrade pip and install uv --

echo "Setting up package installer..."
"$VENV/bin/pip" install --upgrade pip -q 2>/dev/null
"$VENV/bin/pip" install uv -q 2>/dev/null

# -- Install dependencies --

if "$VENV/bin/uv" --version &>/dev/null; then
    echo "Installing with uv..."
    "$VENV/bin/uv" pip install -r "$REPO_ROOT/requirements.txt"
else
    echo "Installing with pip..."
    "$VENV/bin/pip" install -r "$REPO_ROOT/requirements.txt"
fi

echo "Installing tool packages..."
"$VENV/bin/pip" install -e "$REPO_ROOT/tools/trident" -q 2>/dev/null
"$VENV/bin/pip" install -e "$REPO_ROOT/tools/hovernet" -q 2>/dev/null

echo ""

# -- Install libvips (needed by MIPHEI-ViT, pyvips) --

install_libvips() {
    # Skip if pyvips already works
    if "$VENV/bin/python" -c "import pyvips" 2>/dev/null; then
        echo "libvips: OK"
        return 0
    fi

    # macOS: use brew
    if [ "$(uname)" = "Darwin" ]; then
        if command -v brew &>/dev/null; then
            echo "Installing libvips via brew..."
            brew install vips 2>/dev/null || true
        fi
        return 0
    fi

    # Linux: use micromamba to install libvips + openslide from conda-forge
    local MAMBA_DIR="${SCRATCH:-$HOME}/micromamba"
    local MAMBA_BIN="$MAMBA_DIR/bin/micromamba"
    export MAMBA_ROOT_PREFIX="$MAMBA_DIR"

    # Check if already installed
    if [ -f "$MAMBA_DIR/envs/libvips/lib/libvips.so.42" ]; then
        export LD_LIBRARY_PATH="$MAMBA_DIR/envs/libvips/lib:$LD_LIBRARY_PATH"
        echo "libvips: found at $MAMBA_DIR/envs/libvips"
        return 0
    fi

    # Install micromamba if needed
    if [ ! -f "$MAMBA_BIN" ]; then
        echo "Installing micromamba..."
        mkdir -p "$MAMBA_DIR/bin"
        curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64" -o "$MAMBA_BIN"
        chmod +x "$MAMBA_BIN"
    fi

    # Create env with libvips + openslide + compatible C++ libs
    echo "Installing libvips via micromamba (conda-forge)..."
    "$MAMBA_BIN" create -n libvips -c conda-forge libvips openslide libgcc-ng libstdcxx-ng -y 2>&1 | tail -3

    export LD_LIBRARY_PATH="$MAMBA_DIR/envs/libvips/lib:$LD_LIBRARY_PATH"
    LIB="$MAMBA_DIR/envs/libvips/lib"
    echo "libvips installed at $LIB"
    echo "NOTE: Add to .bashrc for runtime:"
    echo "  export LD_LIBRARY_PATH=$LIB:\$LD_LIBRARY_PATH"
    echo "  export LD_PRELOAD=$LIB/libgcc_s.so.1"
}

install_libvips

echo "Setup complete!"
echo "  Venv:      $VENV_REAL"
echo "  UV cache:  $UV_CACHE_DIR"
echo "  Activate:  source .venv/bin/activate"
echo "  Backend:   uvicorn backend.src.main:app --port 8001"
echo "  Frontend:  cd frontend && npm install && npm run dev"
