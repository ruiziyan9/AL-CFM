# Sourced helper: resolve cluster defaults (W, REPO, OUT, DATA_ROOT, ENV_SCRIPT)
# without loading modules or activating conda, so DRY_RUN=1 runs cleanly on a
# login node with plain bash.
CLUSTER=${CLUSTER:?set CLUSTER to arc or bmrc}
USER=${USER:-$(id -un)}
case "$CLUSTER" in
  arc)
    W=${W:-/data/stat-hd-causal/$USER}
    _DEFAULT_REPO=$W/AL_CFM
    ;;
  bmrc)
    W=${W:-/gpfs3/well/cebam/users/$USER}
    _DEFAULT_REPO=$W/AL-CFM
    ;;
  *)
    echo "ABORT: unknown CLUSTER=$CLUSTER (expected arc or bmrc)" >&2
    exit 1
    ;;
esac

if [ -z "${REPO:-}" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/CITNP" ]; then
    REPO=$SLURM_SUBMIT_DIR
  elif [ -d "$PWD/CITNP" ]; then
    REPO=$PWD
  else
    REPO=$_DEFAULT_REPO
  fi
fi
OUT=${OUT:-$W/alcfm}
DATA_ROOT=${DATA_ROOT:-$OUT/data}
_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../env" && pwd)
COMMON_ENV=${COMMON_ENV:-$_ENV_DIR/${CLUSTER}.sh}

print_cmd() {
  local line="$1" a disp; shift
  for a in "$@"; do
    case "$a" in
      *[[:space:]]* | *">"* | *"("*) disp="\"$a\"" ;;
      *) disp="$a" ;;
    esac
    case $a in
      -*) printf '%s \\\n' "$line"; line="  $disp" ;;
      *) line="$line $disp" ;;
    esac
  done
  printf '%s\n' "$line"
}
