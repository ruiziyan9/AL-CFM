# Shared training launcher (sourced by scripts/slurm/{arc,bmrc}/train.sh).
#
# All hyperparameters live in TRAIN_CFG (default:
# CITNP/experiments/configs/train/default.yaml). Config fingerprinting,
# resume-guard verification and one-off validation oracle baseline live in
# CITNP/experiments/mixed_train.py (--auto_resume, --val_oracle).
#
# Required env vars:
#   MODEL_CFG       model YAML (e.g. CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml)
#   DATA_CFG        prior YAML (optional when DATASET_CONFIG is set)
#
# Optional env vars:
#   TRAIN_CFG       training recipe YAML (default CITNP/experiments/configs/train/default.yaml)
#   DATASET_CONFIG  pre-simulated dataset YAML under $DATA_ROOT
#   RUN             run name (default <data>__<model>__s<SEED>, resolved in Python)
#   EPOCHS          override train_config epochs
#   SEED            override train_config seed
#   WANDB_ENABLED   1 (default) or 0 (--no_wandb)
#   SAME_NUMREGIMES_PER_BATCH=1  pass --same_numregimes_per_batch
#   VAL_ORACLE=1    compute/cache the one-off BGe oracle val_loss baseline
#                   (horizontal reference line on the validation loss curve)
#   ALLOW_UNFILTERED_ORACLE=1  with VAL_ORACLE=1, allow unfiltered BGe oracle on scm_filter configs
#   FORCE_RESUME=1  allow resuming a legacy checkpoint without run_hashes
#   EXTRA_ARGS      additional mixed_train.py flags (appended last)
#   DRY_RUN=1       print resolved command and exit (no module/conda/GPU)
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

DATA_CFG=${DATA_CFG:-}
DATASET_CONFIG=${DATASET_CONFIG:-}
if [ -z "$DATA_CFG" ] && [ -z "$DATASET_CONFIG" ]; then
  echo "ABORT: set DATA_CFG (or DATASET_CONFIG)" >&2
  exit 1
fi
MODEL_CFG=${MODEL_CFG:?set MODEL_CFG, e.g. CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml}
TRAIN_CFG=${TRAIN_CFG:-CITNP/experiments/configs/train/default.yaml}
RUN=${RUN:-}
EPOCHS=${EPOCHS:-}
SEED=${SEED:-}
WANDB_ENABLED=${WANDB_ENABLED:-1}
SAME_NUMREGIMES_PER_BATCH=${SAME_NUMREGIMES_PER_BATCH:-0}
VAL_ORACLE=${VAL_ORACLE:-0}
ALLOW_UNFILTERED_ORACLE=${ALLOW_UNFILTERED_ORACLE:-0}
FORCE_RESUME=${FORCE_RESUME:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}
DRY_RUN=${DRY_RUN:-0}

read -ra EXTRA <<< "$EXTRA_ARGS"
CMD=(python -u -m CITNP.experiments.mixed_train
  --model_config "$MODEL_CFG"
  --train_config "$TRAIN_CFG"
  --results_path "$OUT"
  --auto_resume)
if [ -n "$DATA_CFG" ]; then CMD+=(--data_config "$DATA_CFG"); fi
if [ -n "$DATASET_CONFIG" ]; then
  CMD+=(--dataset_config "$DATASET_CONFIG" --data_root "$DATA_ROOT")
fi
if [ -n "$RUN" ]; then CMD+=(--run_name "$RUN"); fi
if [ -n "$EPOCHS" ]; then CMD+=(--epochs "$EPOCHS"); fi
if [ -n "$SEED" ]; then CMD+=(--seed "$SEED"); fi
if [ "$WANDB_ENABLED" = 0 ]; then CMD+=(--no_wandb); fi
if [ "$SAME_NUMREGIMES_PER_BATCH" = 1 ]; then CMD+=(--same_numregimes_per_batch); fi
if [ "$VAL_ORACLE" = 1 ]; then CMD+=(--val_oracle); fi
if [ "$ALLOW_UNFILTERED_ORACLE" = 1 ]; then CMD+=(--allow_unfiltered_oracle); fi
if [ "$FORCE_RESUME" = 1 ]; then CMD+=(--force_resume); fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN (cluster=$CLUSTER): nothing is loaded, built or launched"
  echo "REPO=$REPO"
  echo "OUT=$OUT"
  echo "TRAIN_CFG=$TRAIN_CFG"
  print_cmd "${CMD[@]}"
  exit 0
fi

source "$COMMON_ENV"
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"
"${CMD[@]}"
