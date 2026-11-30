#!/bin/bash
#SBATCH --job-name=har_cnn
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/cnn_%j.out
#SBATCH --error=slurm/logs/cnn_%j.err

# -----------------------------------------------------------------------------
# Train the 1D CNN baseline on a GPU node (CS gpunodes partition).
# Submit from a comps[0-3].cs machine, inside har_pipeline/:
#     mkdir -p slurm/logs
#     sbatch slurm/run_cnn.sbatch
#
# Results are appended to outputs/results.xlsx (same sheet the RF run uses).
# To also run cross-dataset, drop Andrew's uci_windows.npz into outputs/ first.
# -----------------------------------------------------------------------------
set -e
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi -L || true

source .venv/bin/activate

# Ensure Step 0 output exists.
if [ ! -f outputs/wisdm_windows.npz ]; then
    python -m src.preprocess_wisdm
fi

if [ -f outputs/uci_windows.npz ]; then
    python -m src.run_baselines --model cnn --source wisdm --target uci
else
    python -m src.run_baselines --model cnn --source wisdm
fi

echo "Done. CNN results appended to outputs/results.xlsx"
