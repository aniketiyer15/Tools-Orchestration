# Tools Orchestration

Plugin-based multi-agent framework for computational pathology. LLM-orchestrated analysis pipelines with 15 histopathology tools.

## Prerequisites

- Python 3.10+
- Node.js 18+ (frontend only)
- [Git LFS](https://git-lfs.com) — required for model weights

```bash
# Install Git LFS (one-time, before cloning)
brew install git-lfs        # Mac
sudo apt install git-lfs    # Ubuntu
module load git-lfs         # Cluster / HPC
git lfs install
```

## Quick Start

```bash
# 1. Clone
git clone git@github.com:XXXX-1/Tools-Orchestration.git
cd Tools-Orchestration

# 2. Create environment (auto-detects Python 3.10+, auto-uses scratch on HPC)
# On Cluster: module load python/3.11.9
bash scripts/setup_envs.sh

# 3. Configure
cp backend/.env.example backend/.env
# Edit backend/.env — set OPENAI_API_KEY and HF_TOKEN

# 4. Run backend
source .venv/bin/activate
uvicorn backend.src.main:app --host 0.0.0.0 --port 8001 --no-access-log

# 5. Run frontend (separate terminal, needs Node.js 18+)
cd frontend && npm install && npm run dev
```

Open `http://localhost:3000`

## HPC / shared cluster setup

`setup_envs.sh` auto-detects scratch filesystems and places the venv + uv cache there. No manual symlinks needed.

If Python 3.10+ isn't in your PATH, load it first:

```bash
module load python/3.11    # check your cluster's module system
bash scripts/setup_envs.sh
```

## Remote cluster (SSH tunnel)

```bash
# On your laptop — forward ports
ssh -L 3000:localhost:3000 -L 8001:localhost:8001 user@cluster

# Then in that session
cd Tools-Orchestration
source .venv/bin/activate
uvicorn backend.src.main:app --host 0.0.0.0 --port 8001 --no-access-log &
cd frontend && npm run dev
```

## Configuration

`backend/.env`:

```
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...
COHORT_DIRECTORIES=cohort_1:/data/cohort_1,cohort_2:/data/cohort_2
```

- `OPENAI_API_KEY` — required for the LLM orchestrator
- `HF_TOKEN` — required for MIPHEI-ViT (H-Optimus-0) and Trident (CONCH v1.5). All `.env` vars propagate to tool subprocesses automatically.
- `COHORT_DIRECTORIES` — comma-separated `name:/path/to/slides/dir` pairs

## Adding a new tool

```bash
make add-tool NAME=my_tool
# Edit tools/my_tool/SKILL.md and implement tools/my_tool/my_tool.py
# Restart backend — auto-discovered
```

## Make commands

```bash
make install       # create .venv and install all dependencies
make dev           # start backend
make validate      # validate all SKILL.md files
make add-tool NAME=x
make test
```

## Notes

- **Model weights** (`.pth`, `.h5`, `.tar`) are stored via Git LFS — install git-lfs before cloning or weights won't download
- **Gated HuggingFace models** — request access once, then set `HF_TOKEN` in `.env`:
  - [H-Optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (MIPHEI-ViT)
  - [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5) (Trident)
- **MIPHEI-ViT** — libvips is auto-installed by `setup_envs.sh`
- **SpaTIL** — requires MATLAB. On Cluster, add to PATH (do NOT `module load matlab`, it conflicts with PyTorch CUDA):
  ```bash
  export PATH=/path/to/matlab/bin:$PATH
  ```
- **Tubule segmentation** — requires TensorFlow (`pip install tensorflow>=2.9`, included in requirements.txt)
- **HPC cluster** — load Python 3.10+ via your cluster's module system before running `bash scripts/setup_envs.sh`
- All 15 tools run in a single `.venv` — no conda needed
