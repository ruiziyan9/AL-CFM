# Shared causal active learning merge (+ optional two-panel Figure 4 plot)
# (sourced by scripts/slurm/{arc,bmrc}/merge_active_learning.sh).
#
# Mode 1 — merge sharded parts of one panel:
#   OUT_PREFIX=/path/to/fig4_a sbatch --dependency=afterok:<id> scripts/slurm/arc/merge_active_learning.sh
#
# Mode 2 — draw the two-panel Figure 4 figure (can also run after merging):
#   PANEL_A_PREFIX=/path/to/fig4_a PANEL_B_PREFIX=/path/to/fig4_b PANEL_OUT=/path/to/fig4.png \
#       sbatch scripts/slurm/arc/merge_active_learning.sh
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

OUT_PREFIX=${OUT_PREFIX:-}
PANEL_A_PREFIX=${PANEL_A_PREFIX:-}
PANEL_B_PREFIX=${PANEL_B_PREFIX:-}
PANEL_A_CFG=${PANEL_A_CFG:-causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml}
PANEL_B_CFG=${PANEL_B_CFG:-causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml}
PANEL_A_TITLE=${PANEL_A_TITLE:-All nodes intervenable}
PANEL_B_TITLE=${PANEL_B_TITLE:-X3 not intervenable}
PANEL_OUT=${PANEL_OUT:-}
DRY_RUN=${DRY_RUN:-0}

if [ -z "$OUT_PREFIX" ] && [ -z "$PANEL_OUT" ]; then
  echo "ABORT: set OUT_PREFIX (to merge parts) and/or PANEL_A_PREFIX+PANEL_B_PREFIX+PANEL_OUT (to plot panels)" >&2
  exit 1
fi

MERGE_CMD=()
if [ -n "$OUT_PREFIX" ]; then
  PARTS=()
  while IFS= read -r f; do
    PARTS+=("${f%_meta.json}")
  done < <(ls -1v "${OUT_PREFIX}"_part*_meta.json 2>/dev/null || true)
  if [ ${#PARTS[@]} -eq 0 ]; then
    echo "ABORT: no ${OUT_PREFIX}_part*_meta.json found" >&2
    exit 1
  fi
  MERGE_CMD=(python -u -m causal_active_learning.integrations.citnp merge
    --inputs "${PARTS[@]}" --out "$OUT_PREFIX")
fi

PANEL_CMD=()
if [ -n "$PANEL_OUT" ]; then
  PANEL_A_PREFIX=${PANEL_A_PREFIX:?set PANEL_A_PREFIX when PANEL_OUT is set}
  PANEL_B_PREFIX=${PANEL_B_PREFIX:?set PANEL_B_PREFIX when PANEL_OUT is set}
  PANEL_CMD=(python -u -m causal_active_learning.integrations.citnp plot-panels
    --summaries "${PANEL_A_PREFIX}_summary.csv" "${PANEL_B_PREFIX}_summary.csv"
    --experiments "$PANEL_A_CFG" "$PANEL_B_CFG"
    --titles "$PANEL_A_TITLE" "$PANEL_B_TITLE"
    --out "$PANEL_OUT")
fi

if [ "$DRY_RUN" = 1 ]; then
  if [ ${#MERGE_CMD[@]} -gt 0 ]; then print_cmd "${MERGE_CMD[@]}"; fi
  if [ ${#PANEL_CMD[@]} -gt 0 ]; then print_cmd "${PANEL_CMD[@]}"; fi
  exit 0
fi

source "$COMMON_ENV"
if [ ${#MERGE_CMD[@]} -gt 0 ]; then
  echo "=== merging ${#PARTS[@]} active learning parts -> $OUT_PREFIX"
  "${MERGE_CMD[@]}"
fi
if [ ${#PANEL_CMD[@]} -gt 0 ]; then
  mkdir -p "$(dirname "$PANEL_OUT")"
  echo "=== plotting Figure 4 panels -> $PANEL_OUT"
  "${PANEL_CMD[@]}"
fi
