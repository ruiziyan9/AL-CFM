#!/bin/bash
# Generate pre-simulated dataset chunks on Oxford BMRC (CPU array).
# See scripts/slurm/common/generate_data.sh for options.
#
#SBATCH --job-name=alcfm_generate
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-49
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
source "$_SLURM_COMMON/generate_data.sh"
