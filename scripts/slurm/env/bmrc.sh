# Sourced helper (not an sbatch script): environment for Oxford BMRC.
# Every path can be overridden from the calling environment:
#
#   W          base directory               (default /gpfs3/well/cebam/users/$USER)
#   REPO       checkout of this repository  (default $SLURM_SUBMIT_DIR or $W/AL-CFM)
#   OUT        logs, banks, results         (default $W/alcfm)
#   DATA_ROOT  simulated datasets           (default $OUT/data)
#   ENV_DIR    direct conda env prefix (avoids EL8/EL9 EasyBuild conda issues;
#              auto-detected from common locations if unset)
#   CONDA_ENV, MODULE                       (defaults mace_tnp, Miniforge3/24.11.3-0)
#
# Usage:
#   source scripts/slurm/env/bmrc.sh
case $- in *u*) _had_nounset=1 ;; *) _had_nounset=0 ;; esac
set +u
USER=${USER:-$(id -un)}
W=${W:-/gpfs3/well/cebam/users/$USER}
if [ -z "${REPO:-}" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/CITNP" ]; then
    REPO=$SLURM_SUBMIT_DIR
  elif [ -d "$PWD/CITNP" ]; then
    REPO=$PWD
  else
    REPO=$W/AL-CFM
  fi
fi
OUT=${OUT:-$W/alcfm}
CONDA_ENV=${CONDA_ENV:-mace_tnp}
MODULE=${MODULE:-Miniforge3/24.11.3-0}
DATA_ROOT=${DATA_ROOT:-$OUT/data}
export W REPO OUT CONDA_ENV MODULE DATA_ROOT
export ALCFM_DATA_ROOT=$DATA_ROOT

mkdir -p "$OUT/logs"
cd "$REPO"

# Prefer direct ENV_DIR activation (avoids EasyBuild EL8/EL9 Miniforge3 conda
# wrapper mismatches across gpu_rtx8000 and gpu_a100_80gb nodes).
if [ -z "${ENV_DIR:-}" ]; then
  for _cand in \
    "$HOME/.conda/envs/$CONDA_ENV" \
    "$W/conda/envs/$CONDA_ENV" \
    "$W/envs/$CONDA_ENV" \
    "$W/miniforge3/envs/$CONDA_ENV" \
    "$W/miniconda3/envs/$CONDA_ENV"; do
    if [ -x "$_cand/bin/python" ]; then
      ENV_DIR=$_cand
      break
    fi
  done
  unset _cand
fi

if [ -n "${ENV_DIR:-}" ] && [ -x "$ENV_DIR/bin/python" ]; then
  export CONDA_PREFIX="$ENV_DIR"
  export PATH="$ENV_DIR/bin:$PATH"
  hash -r
else
  module purge
  module load "$MODULE"
  eval "$(conda shell.bash hook)"
  conda activate "$CONDA_ENV"
fi

export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# Weights & Biases configuration
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-al-cfm}"
export WANDB_ENTITY="${WANDB_ENTITY:-ruizi-yan-university-of-oxford}"
export WANDB_DIR="${WANDB_DIR:-$OUT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/wandb_cache}"
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR"

export TMPDIR="${TMPDIR:-/tmp/${USER}_${SLURM_JOB_ID:-$$}}"
mkdir -p "$TMPDIR"
ulimit -n "$(ulimit -Hn)" || true
if [ "$_had_nounset" = 1 ]; then set -u; fi
unset _had_nounset
echo "=== Job ${SLURM_JOB_ID:-interactive} on $(hostname), $(date)"
echo "=== Python: $(which python)"
echo "=== Git: $(git rev-parse --short HEAD)"
git status --short
