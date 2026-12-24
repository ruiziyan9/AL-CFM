# Shared pre-simulated dataset chunk generator (sourced by {arc,bmrc}/generate_data.sh).
#
# Required env vars:
#   DATASET_CONFIG  e.g. CITNP/experiments/configs/datasets/oracle_d3_iw_motif__v1.yaml
#   SPLIT           train | validation | test
# Optional env vars:
#   NUM_JOBS        array size (default 50; must match --array count)
#   SAME_NUMREGIMES_PER_BATCH=1
#   DRY_RUN=1
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

DATASET_CONFIG=${DATASET_CONFIG:?set DATASET_CONFIG, e.g. CITNP/experiments/configs/datasets/oracle_d3_iw_motif__v1.yaml}
SPLIT=${SPLIT:?set SPLIT to train, validation or test}
NUM_JOBS=${NUM_JOBS:-50}
SAME_NUMREGIMES_PER_BATCH=${SAME_NUMREGIMES_PER_BATCH:-0}
DRY_RUN=${DRY_RUN:-0}
JOB_INDEX=${SLURM_ARRAY_TASK_ID:-0}

CMD=(python -u -m CITNP.datasets.create_mixed_regime_chunks
  --dataset_config "$DATASET_CONFIG" --split "$SPLIT" --data_root "$DATA_ROOT"
  --job_index "$JOB_INDEX" --num_jobs "$NUM_JOBS" --skip_existing_files)
if [ "$SAME_NUMREGIMES_PER_BATCH" = 1 ]; then CMD+=(--same_numregimes_per_batch); fi

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN (cluster=$CLUSTER): nothing is loaded or generated"
  echo "REPO=$REPO"
  echo "DATA_ROOT=$DATA_ROOT"
  echo "NUM_JOBS=$NUM_JOBS (JOB_INDEX=$JOB_INDEX)"
  echo "${CMD[*]}"
  exit 0
fi

source "$COMMON_ENV"
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] && [ "$SLURM_ARRAY_TASK_COUNT" != "$NUM_JOBS" ]; then
  echo "ABORT: the array has $SLURM_ARRAY_TASK_COUNT jobs but NUM_JOBS=$NUM_JOBS" >&2
  exit 1
fi
"${CMD[@]}"
