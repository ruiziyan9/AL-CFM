# Sourced helper (not an sbatch script): environment shared by the Oxford ARC
# launchers. Every path can be overridden from the calling environment:
#
#   W         base directory on ARC data storage (default /data/stat-hd-causal/$USER)
#   REPO      checkout of this repository        (default $SLURM_SUBMIT_DIR or $W/AL_CFM)
#   OUT       logs, banks, results               (default $W/alcfm)
#   DATA_ROOT simulated datasets, outside repo   (default $OUT/data)
#   ENV_DIR   conda/venv prefix with python      (default $W/envs/citnp)
#
# Usage, from a batch script or an interactive `srun --pty bash` shell:
#   source CITNP/experiments/arc/common_env.sh
case $- in *u*) _had_nounset=1 ;; *) _had_nounset=0 ;; esac
set +u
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
ENV_DIR=${ENV_DIR:-$W/envs/citnp}
export W REPO OUT DATA_ROOT ENV_DIR
export ALCFM_DATA_ROOT=$DATA_ROOT

mkdir -p "$OUT/logs"
cd "$REPO"

if [ ! -x "$ENV_DIR/bin/python" ]; then
  echo "ABORT: Python executable not found at $ENV_DIR/bin/python (set ENV_DIR)" >&2
  return 1 2>/dev/null || exit 1
fi
# Put ENV_DIR/bin first directly (avoids EasyBuild Miniforge3/bin shadowing
# conda-activated environments in non-interactive sbatch shells).
export CONDA_PREFIX="$ENV_DIR"
export PATH="$ENV_DIR/bin:$PATH"
hash -r
unset PYTHONPATH

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Weights & Biases configuration
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-al-cfm}"
export WANDB_ENTITY="${WANDB_ENTITY:-ruizi-yan-university-of-oxford}"

# Keep W&B files outside the repository and $HOME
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
