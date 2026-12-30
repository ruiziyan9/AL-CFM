# Multi-Regime Causal Benchmarks

End-to-end benchmark comparing a trained CITNP checkpoint against:

- **Bayes Oracle** (`CITNP.evaluation.oracle.LinGaussOracle`): exact closed-form
  IW-BGe / NIG posterior over all labelled DAGs (supports up to `D = 5`,
  29,281 DAGs, via vectorized parent-set indexing and a Rao-Blackwellized
  graph prior).
- **Known-graph NIG** (`CITNP.evaluation.oracle.known_graph_posterior_components`):
  exact conjugate posterior knowing the ground-truth DAG (irreducible
  parameter-uncertainty floor).
- **Naive observational regression**: no-intercept OLS on observational rows
  (confounding baseline).
- **ABCI-Linear-IW** (optional Step 2, runs in an external `abci` Python 3.7+
  environment on the exact same saved contexts and quadrature grids).

## Layout

| File | Role |
|---|---|
| `benchmarks/common.py` | Shared quadrature KL, MEC ambiguity metrics, naive-obs baseline, and portable `contexts.npz` + `contexts_meta.json` I/O. |
| `benchmarks/eval_multi_regime.py` | **Step 1** (`citnp` env): generates nested multi-regime tasks (`K0..K{D-1}`, `doT`), evaluates CITNP, `LinGaussOracle`, Known-graph NIG, and Naive obs, and writes `step1_citnp_oracle.csv` + portable context files. |
| `benchmarks/eval_abci.py` | **Step 2** (optional, `abci` env, Python 3.7+): evaluates ABCI-Linear-IW on the exact contexts saved by Step 1 and writes `step2_abci.csv`. |
| `benchmarks/plot_benchmark.py` | **Step 3**: merges Step 1 (+ optional Step 2), prints summary tables, and generates `bench_kl_curves.png` and `bench_breakdown.png`. |
| `benchmarks/nonlinear_scm_standalone.py` | Pure-NumPy, Python 3.7+ compatible evaluator for serialized `NonlinearSCM` JSON payloads (zero CITNP/PyTorch imports), used inside the `abci` conda env. |
| `benchmarks/run_abci_nonlinear.py` | Paired `export` (`citnp`) $\to$ `run` (`abci` env, native `ABCIDiBSGP`) $\to$ `merge` (`citnp`) active learning benchmark on `nonlinear_scm` environments (exact Rao-Blackwellized non-Gaussian quadrature KL). |
| `benchmarks/eval_native_abci_gp_envs.py` | Tier 1 reverse bridge: evaluates a trained CITNP checkpoint directly on exported native ABCI GP-ANM environments (`quadrature_grid`, `quadrature_weights`, `log_p_true`). |

## Quickstart

### Step 1: CITNP + Exact Bayes Oracle + Known-Graph NIG

```bash
python benchmarks/eval_multi_regime.py \
  --ckpt /path/to/run/best_model.pt \
  --data_config /path/to/data_config.yaml \
  --out_dir results/bench_d5 \
  --num_tasks 36 --n_obs 64 --n_reg 40 --n_mc 2000 \
  --device cuda
```

Notes:
- `--model_config` is optional when `--ckpt` is a self-describing checkpoint
  (pass it explicitly for legacy checkpoints).
- For configs with `scm_filter` (e.g. `oracle_d5_iw_a075_sc_filter.yaml`), pass
  `--allow_unfiltered_oracle` to evaluate the unfiltered conjugate IW-BGe oracle
  as a reference baseline.
- Pass `--graph_prior_cache /path/to/graph_prior_d5.pkl` to reuse the
  Rao-Blackwellized `D = 5` graph prior across runs.

### Step 2 (optional): ABCI-Linear-IW on the Exact Same Contexts

Run inside your `abci` conda environment:

```bash
python benchmarks/eval_abci.py \
  --bench_dir results/bench_d5 \
  --abci_repo /path/to/abci \
  --abci_bridge /path/to/abci_bridge \
  --num_steps 500 --num_mc 500 --workers 6
```

### Step 3: Summary Tables and Figures

Works with or without `step2_abci.csv`:

```bash
python benchmarks/plot_benchmark.py \
  --bench_dir results/bench_d5 \
  --model_label "CITNP (layerwise)"
```
