# Shared causal active learning (e.g. ABCI Figure 4) Slurm array launcher
# (sourced by scripts/slurm/{arc,bmrc}/eval_active_learning.sh).
#
# Each array task `a` runs `TASKS_PER_JOB` tasks starting at `a * TASKS_PER_JOB`
# (default 1 task per GPU job, so `--array=0-9` covers ABCI Figure 4's 10 SCMs).
# Merge finished parts with merge_active_learning.sh.
#
# Required env vars:
#   CKPT, MODEL_CFG, DATA_CFG, OUT_PREFIX
# Optional env vars:
#   EXPERIMENT_CFG  experiment YAML; defaults to ABCI Figure 4 panel (a):
#                   causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml
#                   Set to `abci_figure_4_treatment_not_intervenable.yaml` for panel (b),
#                   or set EXPERIMENT_CFG="" for ad-hoc runs via EXTRA_ARGS.
#   TASKS_PER_JOB   tasks per array job (default 1)
#   TASK_INDICES    explicit comma-separated task indices (overrides ARRAY_ID/TASKS_PER_JOB)
#   RESTART_INDICES optional comma-separated restart indices (e.g. 0,1,2)
#   SEED            experiment seed (default 0)
#   INFO_GAIN_OBJECTIVE  optional override (kl_divergence | entropy_reduction | mixture_entropy_reduction)
#   DEVICE          default cuda
#   EXTRA_ARGS      additional CLI overrides (e.g. "--num_fantasies 32")
#   ARRAY_ID        array index outside Slurm (default 0)
#   DRY_RUN=1       print resolved command and exit
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

CKPT=${CKPT:?set CKPT}
MODEL_CFG=${MODEL_CFG:?set MODEL_CFG}
DATA_CFG=${DATA_CFG:?set DATA_CFG}
OUT_PREFIX=${OUT_PREFIX:?set OUT_PREFIX}
if [ -z "${EXPERIMENT_CFG+x}" ]; then
  EXPERIMENT_CFG="causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml"
fi
TASKS_PER_JOB=${TASKS_PER_JOB:-1}
TASK_INDICES=${TASK_INDICES:-}
RESTART_INDICES=${RESTART_INDICES:-}
SEED=${SEED:-0}
INFO_GAIN_OBJECTIVE=${INFO_GAIN_OBJECTIVE:-}
DEVICE=${DEVICE:-cuda}
EXTRA_ARGS=${EXTRA_ARGS:-}
ARRAY_ID=${SLURM_ARRAY_TASK_ID:-${ARRAY_ID:-0}}
DRY_RUN=${DRY_RUN:-0}

if [ -n "$EXPERIMENT_CFG" ] && [ -z "$TASK_INDICES" ]; then
  start_idx=$((ARRAY_ID * TASKS_PER_JOB))
  idx_list=()
  for ((i = 0; i < TASKS_PER_JOB; i++)); do
    idx_list+=("$((start_idx + i))")
  done
  TASK_INDICES=$(IFS=,; echo "${idx_list[*]}")
fi

PART=${OUT_PREFIX}_part${ARRAY_ID}
read -ra EXTRA <<< "$EXTRA_ARGS"
CMD=(python -u -m causal_active_learning.integrations.citnp run
  --ckpt "$CKPT" --model_config "$MODEL_CFG" --data_config "$DATA_CFG"
  --seed "$SEED" --device "$DEVICE")
if [ -n "$EXPERIMENT_CFG" ]; then
  CMD+=(--experiment "$EXPERIMENT_CFG")
fi
if [ -n "$TASK_INDICES" ]; then
  CMD+=(--task_indices "$TASK_INDICES")
fi
if [ -n "$RESTART_INDICES" ]; then
  CMD+=(--restart_indices "$RESTART_INDICES")
fi
if [ -n "$INFO_GAIN_OBJECTIVE" ]; then
  CMD+=(--information_gain_objective "$INFO_GAIN_OBJECTIVE")
fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"} --out "$PART")

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN (cluster=$CLUSTER): active learning part $ARRAY_ID (task_indices=${TASK_INDICES:-all})"
  print_cmd "${CMD[@]}"
  exit 0
fi

source "$COMMON_ENV"
if [ "$DEVICE" = cuda ]; then
  nvidia-smi
fi
mkdir -p "$(dirname "$OUT_PREFIX")"
echo "=== active learning part $ARRAY_ID (task_indices=${TASK_INDICES:-all})"
start=$(date +%s)
"${CMD[@]}"
echo "=== wall time $(($(date +%s) - start)) s"
