#!/bin/bash
# Causal active learning (ABCI Figure 4 / ad-hoc) GPU array on Oxford ARC.
# Defaults to 1 task per job (`--array=0-9` covers ABCI Figure 4's 10 SCMs).
# See scripts/slurm/common/eval_active_learning.sh for all options.
#
#   CKPT=... MODEL_CFG=... DATA_CFG=... OUT_PREFIX=... \
#   EXPERIMENT_CFG=causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml \
#       sbatch scripts/slurm/arc/eval_active_learning.sh
#
#SBATCH --job-name=alcfm_active_learning
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=/data/stat-hd-causal/%u/alcfm/logs/%x_%A_%a.out
#SBATCH --error=/data/stat-hd-causal/%u/alcfm/logs/%x_%A_%a.err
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
source "$_SLURM_COMMON/eval_active_learning.sh"
