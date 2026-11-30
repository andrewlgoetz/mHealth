#!/bin/bash
# One-time environment setup on the CS cluster.
# Run this ONCE from a comps[0-3].cs machine, in the har_pipeline/ directory,
# before submitting any sbatch jobs.
#
#     bash slurm/setup_env.sh
#
# It creates a Python virtual environment with the project dependencies, including
# a CUDA build of PyTorch so the CNN runs on the GPU nodes.

set -e

# Use the system python3 (3.10+ recommended). Adjust if the cluster provides a module.
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Core deps
pip install numpy pandas scipy scikit-learn

# PyTorch with CUDA (cu121 wheels work with the cluster's recent NVIDIA GPUs).
# If this fails, fall back to the default index: pip install torch
pip install torch --index-url https://download.pytorch.org/whl/cu121

python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
PY

echo "Environment ready. Submit a job with: sbatch slurm/run_baselines.sbatch"
