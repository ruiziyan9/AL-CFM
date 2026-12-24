#!/bin/bash
# Training run on Oxford ARC (GPU). See scripts/slurm/common/train.sh for all options.
#
#   mkdir -p /data/stat-hd-causal/$USER/alcfm/logs
#   DATA_CFG=CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml \
#   MODEL_CFG=CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml \
#   TRAIN_CFG=CITNP/experiments/configs/train/bs64_muon.yaml \
#   VAL_ORACLE=1 ALLOW_UNFILTERED_ORACLE=1 \
#       sbatch --gres=gpu:h100:1 --time=04:00:00 scripts/slurm/arc/train.sh
#
#SBATCH --job-name=alcfm_train
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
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
source "$_SLURM_COMMON/train.sh"
