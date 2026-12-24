# Shared kshot-prior merge + plot job (sourced by {arc,bmrc}/merge_kshot_prior.sh).
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

OUT_PREFIX=${OUT_PREFIX:?set OUT_PREFIX}
DRY_RUN=${DRY_RUN:-0}

PARTS=()
for f in "${OUT_PREFIX}"_part*.csv; do
  case $f in *_by_t.csv) ;; *) [ -e "$f" ] && PARTS+=("$f") ;; esac
done
if [ ${#PARTS[@]} -eq 0 ]; then
  echo "ABORT: no ${OUT_PREFIX}_part*.csv found" >&2
  exit 1
fi
CMD=(python -m CITNP.evaluation plot-kshot-prior "${PARTS[@]}" --prefix "$OUT_PREFIX")

if [ "$DRY_RUN" = 1 ]; then
  echo "${CMD[@]}"
  exit 0
fi

source "$COMMON_ENV"
echo "=== merging ${#PARTS[@]} parts"
"${CMD[@]}"
