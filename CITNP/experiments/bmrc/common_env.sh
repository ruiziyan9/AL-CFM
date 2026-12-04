# Sourced helper (not an sbatch script): environment shared by the BMRC
# launchers. Every path can be overridden from the calling environment:
#
#   W        base directory               (default /gpfs3/well/cebam/users/$USER)
#   REPO     checkout of this repository  (default $W/AL-CFM)
#   OUT      logs, banks, results         (default $W/alcfm)
#   DATA_ROOT  simulated datasets, outside the checkout (default $OUT/data)
#   CONDA_ENV, MODULE                     (defaults mace_tnp, Miniforge3/24.11.3-0)
#
# Usage, from a batch script or an interactive `srun --pty bash` shell:
#   source CITNP/experiments/bmrc/common_env.sh
case $- in *u*) _had_nounset=1 ;; *) _had_nounset=0 ;; esac
set +u
USER=${USER:-$(id -un)}
W=${W:-/gpfs3/well/cebam/users/$USER}
REPO=${REPO:-$W/AL-CFM}
OUT=${OUT:-$W/alcfm}
CONDA_ENV=${CONDA_ENV:-mace_tnp}
MODULE=${MODULE:-Miniforge3/24.11.3-0}
DATA_ROOT=${DATA_ROOT:-$OUT/data}
export W REPO OUT CONDA_ENV MODULE DATA_ROOT
export ALCFM_DATA_ROOT=$DATA_ROOT
mkdir -p "$OUT/logs"
cd "$REPO"
module purge
module load "$MODULE"
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# Weights & Biases configuration
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-al-cfm}"
export WANDB_ENTITY="${WANDB_ENTITY:-ruizi-yan-university-of-oxford}"

# Keep W&B files outside the repository
export WANDB_DIR="${WANDB_DIR:-$OUT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$OUT/wandb_cache}"

mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR"

export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR"
ulimit -n "$(ulimit -Hn)" || true
if [ "$_had_nounset" = 1 ]; then set -u; fi
unset _had_nounset
echo "=== Job ${SLURM_JOB_ID:-interactive} on $(hostname), $(date)"
echo "=== Python: $(which python)"
echo "=== Git: $(git rev-parse --short HEAD)"
git status --short
