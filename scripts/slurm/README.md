# Slurm Launchers (Oxford ARC & BMRC)

All cluster logic is unified here:

- `env/{arc,bmrc}.sh` — cluster paths, Python environment, W&B, and `TMPDIR`.
- `common/*.sh` — shared job logic (identical across clusters; zero hyperparameter drift).
- `{arc,bmrc}/*.sh` — thin `#SBATCH` wrappers selecting cluster partition, account, and log paths.

Training hyperparameters live in `CITNP/experiments/configs/train/*.yaml` (`default.yaml`, `bs64_muon.yaml`, `smoke.yaml`). Config fingerprinting, resume verification (`--auto_resume`), and the one-off BGe validation oracle baseline (`--val_oracle`) run inside `CITNP/experiments/mixed_train.py`.

## Examples (replace `arc` with `bmrc` as needed)

### 1. Training
```bash
# Default recipe (batch_size=256, lr=5e-4, adam)
DATA_CFG=CITNP/experiments/configs/oracle_d3_iw_a15.yaml \
MODEL_CFG=CITNP/experiments/configs/oracle_d3_model_m_layerwise_stats_shared.yaml \
    sbatch scripts/slurm/bmrc/train.sh

# Smaller-batch Muon recipe on ARC (D=5, no oracle bank)
DATA_CFG=CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml \
MODEL_CFG=CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml \
TRAIN_CFG=CITNP/experiments/configs/train/bs64_muon.yaml \
VAL_ORACLE=1 ALLOW_UNFILTERED_ORACLE=1 \
    sbatch --gres=gpu:h100:1 --time=04:00:00 scripts/slurm/arc/train.sh

# Dry run on a login node (no GPU or conda needed):
DRY_RUN=1 DATA_CFG=... MODEL_CFG=... bash scripts/slurm/arc/train.sh
```

### 2. k-shot prior evaluation
```bash
# D=5 model-only on 1 GPU:
CKPT=... MODEL_CFG=... DATA_CFG=... OUT_PREFIX=$OUT/eval/kshot_d5 \
NO_ORACLE=1 DEVICE=cuda TASKS_PER_JOB=500 \
    sbatch --array=0 --gres=gpu:1 scripts/slurm/arc/eval_kshot_prior.sh

# Merge & plot after array finishes:
OUT_PREFIX=$OUT/eval/kshot_d5 \
    sbatch --dependency=afterok:<jobid> scripts/slurm/arc/merge_kshot_prior.sh
```

### 3. Active learning (ABCI Figure 4)
```bash
# Panel (a): all nodes intervenable (10 SCMs -> --array=0-9, 1 task/GPU)
CKPT=... MODEL_CFG=... DATA_CFG=... \
EXPERIMENT_CFG=causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml \
OUT_PREFIX=$OUT/eval/fig4_a \
    sbatch scripts/slurm/arc/eval_active_learning.sh

# Panel (b): X3 not intervenable
CKPT=... MODEL_CFG=... DATA_CFG=... \
EXPERIMENT_CFG=causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml \
OUT_PREFIX=$OUT/eval/fig4_b \
    sbatch scripts/slurm/arc/eval_active_learning.sh

# Merge each panel, then draw the two-panel Figure 4 PNG:
OUT_PREFIX=$OUT/eval/fig4_a \
    sbatch --dependency=afterok:<jobid_a> scripts/slurm/arc/merge_active_learning.sh
OUT_PREFIX=$OUT/eval/fig4_b \
    sbatch --dependency=afterok:<jobid_b> scripts/slurm/arc/merge_active_learning.sh
PANEL_A_PREFIX=$OUT/eval/fig4_a PANEL_B_PREFIX=$OUT/eval/fig4_b \
PANEL_OUT=$OUT/eval/fig4.png \
    sbatch --dependency=afterok:<merge_a>:<merge_b> scripts/slurm/arc/merge_active_learning.sh
```
