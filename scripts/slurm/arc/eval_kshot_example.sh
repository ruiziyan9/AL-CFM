#!/bin/bash
# kshot-example evaluation on Oxford ARC (CPU by default; pass DEVICE=cuda
# and `--gres=gpu:1` with NO_ORACLE=1 for GPU).
# See scripts/slurm/common/eval_kshot_example.sh for all options.
#
#SBATCH --job-name=alcfm_kshot_example
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/data/stat-hd-causal/%u/alcfm/logs/%x_%j.out
#SBATCH --error=/data/stat-hd-causal/%u/alcfm/logs/%x_%j.err
set -euo pipefail
CLUSTER=arc
_SCRIPT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [ -n "${REPO:-}" ] && [ -d "$REPO/scripts/slurm/common" ]; then
  _SLURM_COMMON="$REPO/scripts/slurm/common"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/scripts/slurm/common" ]; then
  _SLURM_COMMON="$SLURM_SUBMIT_DIR/scripts/slurm/common"
else
  _SLURM_COMMON="$_SCRIPT_ROOT/scripts/slurm/common"
fi
source "$_SLURM_COMMON/eval_kshot_example.sh"
