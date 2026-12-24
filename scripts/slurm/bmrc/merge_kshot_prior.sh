#!/bin/bash
# Merge and plot kshot-prior parts on Oxford BMRC.
# See scripts/slurm/common/merge_kshot_prior.sh for options.
#
#SBATCH --job-name=alcfm_kshot_prior_merge
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs3/well/cebam/users/%u/alcfm/logs/%x_%j.out
#SBATCH --error=/gpfs3/well/cebam/users/%u/alcfm/logs/%x_%j.err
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
source "$_SLURM_COMMON/merge_kshot_prior.sh"
