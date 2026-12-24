#!/bin/bash
# kshot-prior evaluation array on Oxford BMRC (CPU by default; for NO_ORACLE=1
# on GPU pass `NO_ORACLE=1 DEVICE=cuda TASKS_PER_JOB=500 ... sbatch --array=0
# --account=gpu_cebam.prj --partition=gpu_a100_80gb --gres=gpu:1`).
# See scripts/slurm/common/eval_kshot_prior.sh for all options.
#
#SBATCH --job-name=alcfm_kshot_prior
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=/gpfs3/well/cebam/users/%u/alcfm/logs/%x_%A_%a.out
#SBATCH --error=/gpfs3/well/cebam/users/%u/alcfm/logs/%x_%A_%a.err
set -euo pipefail
CLUSTER=bmrc
_SCRIPT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [ -n "${REPO:-}" ] && [ -d "$REPO/scripts/slurm/common" ]; then
  _SLURM_COMMON="$REPO/scripts/slurm/common"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/scripts/slurm/common" ]; then
  _SLURM_COMMON="$SLURM_SUBMIT_DIR/scripts/slurm/common"
else
  _SLURM_COMMON="$_SCRIPT_ROOT/scripts/slurm/common"
fi
source "$_SLURM_COMMON/eval_kshot_prior.sh"
