#!/bin/bash
#SBATCH --job-name=har_baselines
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/baselines_%j.out
#SBATCH --error=slurm/logs/baselines_%j.err

# -----------------------------------------------------------------------------
# Slurm batch script for the CS Teaching/Research cluster (gpunodes partition).
#
# Submit from a comps[0-3].cs machine, from the har_pipeline/ directory:
#     mkdir -p slurm/logs
#     sbatch slurm/run_baselines.sbatch
#
# Monitor:    squeue --me        (or)   slurm_report
# Logs:       slurm/logs/baselines_<jobid>.out
#
# Notes (per CS Slurm docs):
#  - cores (-c), memory (--mem), and time (-t) MUST be set or defaults kill the job.
#  - each GPU node has a single GPU; 4 cores + 16G is plenty for this small model.
#  - to target a specific GPU type, add e.g.  --gres=gpu:rtx_a4000:1
# -----------------------------------------------------------------------------

set -e
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi -L || true

# Activate the project virtual environment (create it once, see slurm/setup_env.sh).
source .venv/bin/activate

echo "Running Step 0 (preprocessing) if outputs are missing..."
if [ ! -f outputs/wisdm_windows.npz ]; then
    python -m src.preprocess_wisdm
fi

echo "Running Step 1 (baselines: RF + CNN)..."
# If Andrew's UCI output is present, add --target uci to also run cross-dataset.
if [ -f outputs/uci_windows.npz ]; then
    python -m src.run_baselines --model both --source wisdm --target uci
else
    python -m src.run_baselines --model both --source wisdm
fi

echo "Done. Results appended to outputs/results.xlsx"
