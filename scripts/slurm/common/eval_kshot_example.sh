# Shared kshot-example evaluation (sourced by {arc,bmrc}/eval_kshot_example.sh).
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

CKPT=${CKPT:?set CKPT}
MODEL_CFG=${MODEL_CFG:?set MODEL_CFG}
OUT_PREFIX=${OUT_PREFIX:?set OUT_PREFIX}
TREATMENT=${TREATMENT:?set TREATMENT (0-based treatment node index)}
OUTCOME=${OUTCOME:?set OUTCOME (0-based outcome node index)}
DATA_CFG=${DATA_CFG:-}
EXAMPLE_FILE=${EXAMPLE_FILE:-}
FIXED_GRAPH_EDGES=${FIXED_GRAPH_EDGES:-}
EXAMPLE_SEED=${EXAMPLE_SEED:-9101}
REPETITIONS=${REPETITIONS:-200}
K_LIST=${K_LIST:-0,1,3,5,10}
N_MC=${N_MC:-2000}
NO_ORACLE=${NO_ORACLE:-0}
N_OBS=${N_OBS:-}
DESIGNS=${DESIGNS:-}
DEVICE=${DEVICE:-cpu}
EXTRA_ARGS=${EXTRA_ARGS:-}
DRY_RUN=${DRY_RUN:-0}

read -ra EXTRA <<< "$EXTRA_ARGS"
CMD=(python -u -m CITNP.evaluation kshot-example
  --ckpt "$CKPT" --model_config "$MODEL_CFG"
  --treatment "$TREATMENT" --outcome "$OUTCOME"
  --repetitions "$REPETITIONS" --k_list "$K_LIST" --n_mc "$N_MC"
  --device "$DEVICE")
if [ -n "$DATA_CFG" ]; then CMD+=(--data_config "$DATA_CFG"); fi
if [ -n "$EXAMPLE_FILE" ]; then
  CMD+=(--example_file "$EXAMPLE_FILE")
elif [ -n "$FIXED_GRAPH_EDGES" ]; then
  CMD+=(--fixed_graph_edges "$FIXED_GRAPH_EDGES" --example_seed "$EXAMPLE_SEED")
fi
if [ "$NO_ORACLE" = 1 ]; then CMD+=(--no_oracle); fi
if [ -n "$N_OBS" ]; then CMD+=(--n_obs "$N_OBS"); fi
if [ -n "$DESIGNS" ]; then CMD+=(--designs "$DESIGNS"); fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT_PREFIX.csv")

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN (cluster=$CLUSTER): kshot-example for X$((OUTCOME + 1)) | do(X$((TREATMENT + 1)))"
  shown=("${CMD[@]}")
  for i in "${!shown[@]}"; do
    case "${shown[$i]}" in
      *">"* | *"("*) shown[$i]="\"${shown[$i]}\"" ;;
    esac
  done
  echo "${shown[@]}"
  exit 0
fi

source "$COMMON_ENV"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} \
  MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
mkdir -p "$(dirname "$OUT_PREFIX")"
echo "=== kshot-example: X$((OUTCOME + 1)) | do(X$((TREATMENT + 1))), $REPETITIONS repetitions"
start=$(date +%s)
"${CMD[@]}"
echo "=== wall time $(($(date +%s) - start)) s"
