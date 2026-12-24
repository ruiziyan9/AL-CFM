# Shared kshot-prior array evaluation (sourced by {arc,bmrc}/eval_kshot_prior.sh).
#
# Required env vars:
#   CKPT, MODEL_CFG, DATA_CFG, OUT_PREFIX
# Optional env vars:
#   TASKS_PER_JOB (50), K_LIST (0,1,3,5,10), N_MC (2000), ORACLE_BUDGET (total),
#   NO_ORACLE (0), NO_OBSERVATIONAL_POOL (0), FIXED_GRAPH_EDGES, NUM_VARIABLES,
#   DEVICE (cpu), EXTRA_ARGS, ARRAY_ID (0), DRY_RUN (0)
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

CKPT=${CKPT:?set CKPT}
MODEL_CFG=${MODEL_CFG:?set MODEL_CFG}
DATA_CFG=${DATA_CFG:?set DATA_CFG}
OUT_PREFIX=${OUT_PREFIX:?set OUT_PREFIX}
TASKS_PER_JOB=${TASKS_PER_JOB:-50}
K_LIST=${K_LIST:-0,1,3,5,10}
N_MC=${N_MC:-2000}
ORACLE_BUDGET=${ORACLE_BUDGET:-total}
NO_ORACLE=${NO_ORACLE:-0}
NO_OBSERVATIONAL_POOL=${NO_OBSERVATIONAL_POOL:-0}
FIXED_GRAPH_EDGES=${FIXED_GRAPH_EDGES:-}
NUM_VARIABLES=${NUM_VARIABLES:-}
DEVICE=${DEVICE:-cpu}
EXTRA_ARGS=${EXTRA_ARGS:-}
ARRAY_ID=${SLURM_ARRAY_TASK_ID:-${ARRAY_ID:-0}}
DRY_RUN=${DRY_RUN:-0}
OFFSET=$((ARRAY_ID * TASKS_PER_JOB))
PART=${OUT_PREFIX}_part${ARRAY_ID}

read -ra EXTRA <<< "$EXTRA_ARGS"
CMD=(python -u -m CITNP.evaluation kshot-prior
  --ckpt "$CKPT" --model_config "$MODEL_CFG" --data_config "$DATA_CFG"
  --n_tasks "$TASKS_PER_JOB" --task_offset "$OFFSET"
  --k_list "$K_LIST" --n_mc "$N_MC" --oracle_budget "$ORACLE_BUDGET"
  --device "$DEVICE")
if [ "$NO_ORACLE" = 1 ]; then CMD+=(--no_oracle); fi
if [ "$NO_OBSERVATIONAL_POOL" = 1 ]; then CMD+=(--no_observational_pool); fi
if [ -n "$FIXED_GRAPH_EDGES" ]; then CMD+=(--fixed_graph_edges "$FIXED_GRAPH_EDGES"); fi
if [ -n "$NUM_VARIABLES" ]; then CMD+=(--num_variables "$NUM_VARIABLES"); fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"} --out "$PART.csv")

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN (cluster=$CLUSTER): array index $ARRAY_ID, tasks $OFFSET..$((OFFSET + TASKS_PER_JOB - 1))"
  shown=("${CMD[@]}")
  for i in "${!shown[@]}"; do
    if [ -n "$FIXED_GRAPH_EDGES" ] && [ "${shown[$i]}" = "$FIXED_GRAPH_EDGES" ]; then
      shown[$i]="\"$FIXED_GRAPH_EDGES\""
    fi
  done
  echo "${shown[@]}"
  exit 0
fi

source "$COMMON_ENV"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} \
  MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
mkdir -p "$(dirname "$OUT_PREFIX")"
echo "=== kshot-prior part $ARRAY_ID: tasks $OFFSET..$((OFFSET + TASKS_PER_JOB - 1))"
start=$(date +%s)
"${CMD[@]}"
echo "=== wall time $(($(date +%s) - start)) s for $TASKS_PER_JOB tasks"
