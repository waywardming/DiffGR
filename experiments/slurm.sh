#!/usr/bin/env bash
#SBATCH --job-name=diffgr58
#SBATCH --array=0-57%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec "${PYTHON_BIN:-python}" -u experiments/run.py train --tasks "${SLURM_ARRAY_TASK_ID:?Use sbatch --array}" "$@"
