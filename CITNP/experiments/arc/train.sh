#!/bin/bash
# Parameterised training run on Oxford ARC (GPU).
#
# Options given on the sbatch command line override the #SBATCH defaults
# below, e.g. another partition, GPU type or time limit:
#   sbatch --partition=short --gres=gpu:h100:1 --time=04:00:00 CITNP/experiments/arc/train.sh
#
#   mkdir -p /data/stat-hd-causal/$USER/alcfm/logs
#   DATA_CFG=CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml \
#   MODEL_CFG=CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml \
#   SKIP_ORACLE_BANK=1 \
#   EXTRA_ARGS="--optimizer muon" \
#       sbatch --gres=gpu:h100:1 --time=04:00:00 CITNP/experiments/arc/train.sh
#
#   DATA_CFG, MODEL_CFG  required (DATA_CFG may be left unset when DATASET_CONFIG
#               is set: it is then the dataset config's `prior_config:` line)
#   DATASET_CONFIG  optional: train from pre-simulated data (a YAML in
#               CITNP/experiments/configs/datasets/, under $DATA_ROOT, default
#               $OUT/data). Resuming aborts if the train split's config.json
#               changed since the first launch.
#   RUN         run name (default <data>__<model>__s<SEED>); never reuse a
#               name for a different experiment (see the resume guard below)
#   EPOCHS      default 500 (x 400 iterations at batch_size 64)
#   SEED        default 0
#   WANDB_ENABLED  default 1 (set 0 to pass --no_wandb)
#   EXTRA_ARGS  further mixed_train arguments (appended last, overriding defaults)
#   SAME_NUMREGIMES_PER_BATCH=1  pass --same_numregimes_per_batch (default 0)
#   BANK_ARGS   further arguments of the oracle-bank build
#   SKIP_ORACLE_BANK=1  train without an oracle bank (default 0)
#   DRY_RUN=1   print the resolved variables and exact commands, then exit
#               (runs on the login node with plain `bash`, no GPU needed)
#   FORCE_RESUME=1  resume a run that has no recorded config hashes, then
#               record the current hashes. A hash mismatch is never overridden.
#   COMMON_ENV  optional path to a custom env script (default arc/common_env.sh)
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
DATASET_CONFIG=${DATASET_CONFIG:-}
if [ -z "${DATA_CFG:-}" ] && [ -n "$DATASET_CONFIG" ]; then
  DATA_CFG=$(sed -n 's/^prior_config: *\([^ #]*\).*/\1/p' "$DATASET_CONFIG")
fi
DATA_CFG=${DATA_CFG:?set DATA_CFG, e.g. CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml}
MODEL_CFG=${MODEL_CFG:?set MODEL_CFG, e.g. CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml}
EPOCHS=${EPOCHS:-500}
SEED=${SEED:-0}
WANDB_ENABLED=${WANDB_ENABLED:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
SAME_NUMREGIMES_PER_BATCH=${SAME_NUMREGIMES_PER_BATCH:-0}
BANK_ARGS=${BANK_ARGS:-}
SKIP_ORACLE_BANK=${SKIP_ORACLE_BANK:-0}
DRY_RUN=${DRY_RUN:-0}
FORCE_RESUME=${FORCE_RESUME:-0}
RUN=${RUN:-$(basename "$DATA_CFG" .yaml)__$(basename "$MODEL_CFG" .yaml)__s$SEED}

# Same defaults as arc/common_env.sh, resolved here so DRY_RUN needs no env.
USER=${USER:-$(id -un)}
W=${W:-/data/stat-hd-causal/$USER}
if [ -z "${REPO:-}" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/CITNP" ]; then
    REPO=$SLURM_SUBMIT_DIR
  elif [ -d "$PWD/CITNP" ]; then
    REPO=$PWD
  else
    REPO=$W/AL_CFM
  fi
fi
OUT=${OUT:-$W/alcfm}
DATA_ROOT=${DATA_ROOT:-$OUT/data}
if [ -d "$REPO" ]; then cd "$REPO"; fi

hash10() { sha1sum "$1" | cut -c1-10; }

config_file_chain() {
  local config_file=$1; shift
  local resolved_path file_being_resolved parent_names parent_name
  if [ ! -f "$config_file" ]; then
    echo "ABORT: config file not found: $config_file" >&2
    return 1
  fi
  resolved_path=$(realpath "$config_file") || return 1
  for file_being_resolved in "$@"; do
    if [ "$file_being_resolved" = "$resolved_path" ]; then
      echo "ABORT: 'extends' cycle: $config_file is reached again from itself" >&2
      return 1
    fi
  done
  parent_names=$(sed -n 's/^extends:\(.*\)$/\1/p' "$config_file" \
    | sed 's/#.*//' | tr "[],'\"" '     ') || return 1
  for parent_name in $parent_names; do
    case $parent_name in
      /*) ;;
      *) parent_name=$(dirname "$config_file")/$parent_name ;;
    esac
    config_file_chain "$parent_name" "$@" "$resolved_path" || return 1
  done
  printf '%s\n' "$config_file"
}

config_fingerprint() {
  local chain_listing chain_files
  chain_listing=$(config_file_chain "$1") || return 1
  mapfile -t chain_files <<< "$chain_listing"
  cat "${chain_files[@]}" | sha1sum | cut -c1-10
}

print_config_file_chain() {
  local chain_listing
  chain_listing=$(config_file_chain "$1") || return 1
  if [ "$chain_listing" != "$1" ]; then
    echo "#   built from, in merge order (the fingerprint covers all of them):"
    printf '%s\n' "$chain_listing" | sed 's/^/#     /'
  fi
}

DATA_HASH=$(config_fingerprint "$DATA_CFG")
MODEL_HASH=$(config_fingerprint "$MODEL_CFG")
BANK=$OUT/banks/$(basename "$DATA_CFG" .yaml)__$DATA_HASH.pkl
RUN_DIR=$OUT/results/$RUN
CKPT=$RUN_DIR/last_model.pt
HASHES=$OUT/run_hashes/$RUN.txt
WANT_HASHES="data=$DATA_HASH
model=$MODEL_HASH"
DATASET_ARGS=()
if [ -n "$DATASET_CONFIG" ]; then
  DATASET_NAME=$(sed -n 's/^dataset_name: *\([^ #]*\).*/\1/p' "$DATASET_CONFIG")
  TRAIN_SPLIT_CONFIG_JSON=$DATA_ROOT/$DATASET_NAME/train/config.json
  if [ -f "$TRAIN_SPLIT_CONFIG_JSON" ]; then
    TRAIN_DATA_FINGERPRINT=$(hash10 "$TRAIN_SPLIT_CONFIG_JSON")
  else
    TRAIN_DATA_FINGERPRINT=missing
  fi
  WANT_HASHES="$WANT_HASHES
presimulated_train_data=$TRAIN_DATA_FINGERPRINT"
  DATASET_ARGS=(--dataset_config "$DATASET_CONFIG" --data_root "$DATA_ROOT")
fi
if [ -n "$EXTRA_ARGS" ]; then
  EXTRA_HASH=$(printf '%s' "$EXTRA_ARGS" | sha1sum | cut -c1-10)
  WANT_HASHES="$WANT_HASHES
extra_args=$EXTRA_HASH"
fi

# Resume decision: RESUME is "" or "--resume_full <ckpt>"; abort on mismatch.
RESUME=""
RECORD_HASHES=0
if [ -f "$CKPT" ]; then
  if [ -f "$HASHES" ]; then
    if [ "$(cat "$HASHES")" != "$WANT_HASHES" ]; then
      echo "ABORT: run '$RUN' has a checkpoint recorded with different configs." >&2
      echo "  recorded ($HASHES):" >&2
      sed 's/^/    /' "$HASHES" >&2
      echo "  current:" >&2
      echo "$WANT_HASHES" | sed 's/^/    /' >&2
      echo "  Use a new RUN name, or restore the original configs." >&2
      exit 1
    fi
    RESUME="--resume_full $CKPT"
  elif [ "$FORCE_RESUME" = 1 ]; then
    RESUME="--resume_full $CKPT"
    RECORD_HASHES=1
  else
    echo "ABORT: run '$RUN' has a checkpoint but no $HASHES," >&2
    echo "  so its configs cannot be verified. Use a new RUN name, or set" >&2
    echo "  FORCE_RESUME=1 if you know the current configs are the original ones." >&2
    exit 1
  fi
else
  RECORD_HASHES=1
fi

read -ra EXTRA <<< "$EXTRA_ARGS"
if [ "$SAME_NUMREGIMES_PER_BATCH" = 1 ]; then EXTRA+=(--same_numregimes_per_batch); fi
read -ra BANK_EXTRA <<< "$BANK_ARGS"
read -ra RESUME_ARGS <<< "$RESUME"
BANK_CMD=(python -m CITNP.evaluation.oracle_bank
  --data_config "$DATA_CFG" --out "$BANK.tmp.PID" ${BANK_EXTRA[@]+"${BANK_EXTRA[@]}"})
ORACLE_ARGS=(--oracle_bank "$BANK" --oracle_every 2500)
if [ "$SKIP_ORACLE_BANK" = 1 ]; then ORACLE_ARGS=(); fi
WANDB_ARGS=()
if [ "$WANDB_ENABLED" = 0 ]; then
  WANDB_ARGS+=(--no_wandb)
fi
TRAIN_CMD=(python -u -m CITNP.experiments.mixed_train
  --data_config "$DATA_CFG"
  --model_config "$MODEL_CFG"
  ${DATASET_ARGS[@]+"${DATASET_ARGS[@]}"}
  --device cuda --dtype float32 --amp_bf16 true
  --batch_size 64 --iterations_per_epoch 400 --epochs "$EPOCHS"
  --learning_rate 3e-4 --lr_warmup_ratio 0.02 --lr_schedule cosine
  --save_checkpoint_every_n_steps 2500 --val_iterations 50 --test_iterations 50
  --num_workers 4 --log_step 500 --seed "$SEED"
  ${WANDB_ARGS[@]+"${WANDB_ARGS[@]}"}
  ${ORACLE_ARGS[@]+"${ORACLE_ARGS[@]}"}
  --run_name "$RUN" --results_path "$OUT"
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})

print_cmd() {
  local line="$1" a; shift
  for a in "$@"; do
    case $a in
      -*) printf '%s \\\n' "$line"; line="  $a" ;;
      *) line="$line $a" ;;
    esac
  done
  printf '%s\n' "$line"
}

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN: nothing is loaded, built or launched"
  echo "REPO=$REPO"
  echo "OUT=$OUT"
  echo "RUN=$RUN"
  echo "DATA_CFG=$DATA_CFG (fingerprint $DATA_HASH)"
  print_config_file_chain "$DATA_CFG"
  echo "MODEL_CFG=$MODEL_CFG (fingerprint $MODEL_HASH)"
  print_config_file_chain "$MODEL_CFG"
  if [ -n "$DATASET_CONFIG" ]; then
    echo "DATASET_CONFIG=$DATASET_CONFIG"
    echo "DATA_ROOT=$DATA_ROOT"
    echo "train split config.json fingerprint: $TRAIN_DATA_FINGERPRINT"
  fi
  if [ "$SKIP_ORACLE_BANK" = 1 ]; then
    echo "# oracle bank: skipped (SKIP_ORACLE_BANK=1)"
  else
    echo "BANK=$BANK"
    if [ -f "$BANK" ]; then echo "# bank exists: not rebuilt"; else
      echo "# bank missing: built first with ('PID' is the job's process id)"
      print_cmd "${BANK_CMD[@]}"
    fi
  fi
  if [ -n "$RESUME" ] && [ "$RECORD_HASHES" = 1 ]; then
    echo "# resume: yes, FORCE_RESUME=1 (current hashes recorded to $HASHES)"
  elif [ -n "$RESUME" ]; then echo "# resume: yes (configs match $HASHES)"
  else echo "# resume: no (fresh run; hashes written to $HASHES)"; fi
  print_cmd "${TRAIN_CMD[@]}"
  exit 0
fi

if [ -n "$DATASET_CONFIG" ] && [ "$TRAIN_DATA_FINGERPRINT" = missing ]; then
  echo "ABORT: no simulated training data at $TRAIN_SPLIT_CONFIG_JSON;" >&2
  echo "  generate it first with generate_presimulated_data.sh" >&2
  exit 1
fi

source "${COMMON_ENV:-$REPO/CITNP/experiments/arc/common_env.sh}"

nvidia-smi
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"

mkdir -p "$OUT/banks" "$OUT/run_hashes"
if [ "$SKIP_ORACLE_BANK" != 1 ] && [ ! -f "$BANK" ]; then
  python -m CITNP.evaluation.oracle_bank \
      --data_config "$DATA_CFG" --out "$BANK.tmp.$$" ${BANK_EXTRA[@]+"${BANK_EXTRA[@]}"}
  mv "$BANK.tmp.$$" "$BANK"
fi
if [ "$RECORD_HASHES" = 1 ]; then echo "$WANT_HASHES" > "$HASHES"; fi
if [ "$SKIP_ORACLE_BANK" = 1 ]; then
  echo "=== Run $RUN, oracle bank skipped (SKIP_ORACLE_BANK=1)"
else
  echo "=== Run $RUN, bank $BANK"
fi
if [ -n "$RESUME" ]; then echo "=== Resuming from $CKPT"; fi
"${TRAIN_CMD[@]}"
