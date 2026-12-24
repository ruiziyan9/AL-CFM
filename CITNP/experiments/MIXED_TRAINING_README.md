# Mixed-context MACE-TNP training

The model predicts **p(X_Y | do(X_T = t), C)**, where the context C mixes
observational rows and rows from interventional experiments.

## Design R1: one upstream question per group, plus an intervened flag

Each training task (grouped query mode, see
[`MIXED_REGIME_README.md`](../datasets/MIXED_REGIME_README.md#grouped-query-mode))
carries G question groups. Group g has its own treatment T_g, outcome Y_g and
block of query rows. Every group is exactly **one upstream MACE-TNP question**:

1. `prepare_mixed_batch` (`CITNP/trainer/mixed_context_trainer.py`) flattens
   (task, group) into the batch dimension, duplicating the task's context for
   each group. T_g is read from the query rows; Y_g is drawn uniformly from
   the other variables (a fresh draw per training step; a fixed hash of the
   task key for validation and test). Each task is standardised with the mean
   and std of its non-intervened context cells.
2. `MixedContextMoGModel` (`CITNP/models/mixed_context_model.py`) calls
   upstream's role-based embedding unchanged, with `intervention_index = T_g`
   and `outcome_index = Y_g` per flattened element.
3. The only new component: an **intervened-flag embedding**
   (`encoder.context_intervened`), added to context cells that were set by an
   experiment (`ctx_int`). Its last layer starts at zero.

With G = 1 and no intervened cells, the model is exactly upstream MACE-TNP.

## Default method

When neither the model YAML nor the command line names an encoding, the model
is the **layer-wise** encoding (`intervention_encoding: layerwise`,
`LayerwiseMixedContextMoGModel`): R1's flag embedding plus re-injection of the
flag code before every attention block. `share_intervention_encoder` absent
means `true`: the injection reuses the embedding network
`context_intervened` (the shared flag network); `false` builds a separate
`flag_code` network (`oracle_d3_model_m_layerwise*.yaml` without `_shared`).
The key applies to the layer-wise encoding only; an explicit `true` with any
other encoding is an error.

R1 (`intervention_encoding: r1`) stays fully supported, but no experiment
config uses it any more; its two model configs live on as test fixtures
(`testing/fixtures/r1_model_{s,m}.yaml`). A layer-wise run saved before
`share_intervention_encoder` existed has a separate flag network but no entry
in its `resolved_model_config.yaml`; `load_model` then raises and asks for
`share_intervention_encoder: false` to be added to that file.

## Smoke test (D = 3, a few minutes on CPU)

```bash
python -m CITNP.experiments.smoke_mixed_d3 [--device cuda] [--num_workers 2]
```

Trains 3 epochs × 50 iterations (batch 16) on
[`configs/smoke_d3.yaml`](configs/smoke_d3.yaml) with the model in
[`configs/smoke_d3_model.yaml`](configs/smoke_d3_model.yaml) (the default
method: layer-wise encoding with the shared flag network; d_model 64, 4
layers, MHCA, 3 mixture components), then checks: no NaN/inf losses; training
loss falls; validation loss falls over the epochs. It also prints a
uses-interventions check on 200 validation tasks: the NLL with only the
observational context rows minus the NLL with the full context, per group (in
the data's original scale, since the two contexts are standardised
differently). It should be ≥ 0 on seen groups. Exit status 1 if a check fails.

## Full training

```bash
python -m CITNP.experiments.mixed_train \
    --data_config <grouped MixedRegimeConfig yaml> \
    [--model_config <yaml>] [--init_from_upstream <ckpt>] \
    --batch_size 32 --iterations_per_epoch 1000 --epochs 100 \
    --num_workers 8 --seed 0 --device cuda --dtype bfloat16
```

All upstream arguments (`CITNP/utils/default_args.py`) are accepted.
`--model_config` overrides model arguments (`d_model`, `nhead`,
`num_layers_encoder`, `sample_attn_mode`, `dim_feedforward`, `emb_depth`,
`num_mixture_components`, ...). Data:

- training: `MixedRegimeTaskDataset(split="train")`, fresh tasks every epoch
  (`SetEpochCallback` is added for non-persistent workers);
- validation / test: `split="val"` / `"test"` with `fresh_each_epoch=False`,
  `--val_iterations` / `--test_iterations` batches, identical on every pass.

The data config must use `qry_mode: grouped`. Upstream's wandb validation
plots are disabled (they expect upstream's tuple batches). The test epoch
reports losses overall and by stratum: causal direction of T → Y, seen /
unseen group, `has_obs`, K (0, 1, 2+) and G.

## Warm start from upstream

`--init_from_upstream <ckpt>` loads an upstream MACE-TNP checkpoint
(`CheckpointCallback` format, or a raw state dict) with
`load_upstream_checkpoint`. Every parameter is loaded except
`encoder.context_intervened.*`, which keeps its zero-initialised last layer,
so the warm-started model makes exactly the upstream predictions until the
flag embedding is trained. Any other missing or unexpected key raises.

## Alternative encoding: `extra_node`

`--intervention_encoding extra_node` (or `intervention_encoding: extra_node` in
the model YAML, e.g.
[`configs/oracle_d3_model_m_extra_node.yaml`](configs/oracle_d3_model_m_extra_node.yaml))
replaces R1's per-cell flag by one extra node position per row. For D
variables the transformer runs on D + 1 node positions
`[X_0, ..., X_{D-1}, META]`:

```
context cell     h_ij      = f_C,r_j(x_ij) + e_j
context metadata h_i,META  = e_INT + sum_j m_ij e_j
query cell       h_qj      = f_Q,r_j(x~_qj) + e_j
query metadata   h_q,META  = f_Q,variable(0)        (no index embedding)
```

- `f_C,r_j` / `f_Q,r_j` are upstream's six role MLPs (role r_j from the
  question's T and Y); `x~` is the query row with everything but the do-value
  masked, as upstream.
- `e_j` (`encoder.index_embedding`) are learned variable-index embeddings,
  shared by variable and metadata tokens; `e_INT`
  (`encoder.int_meta_embedding`) is a learned metadata-type embedding. Both
  start at normal(0, 0.02).
- `m_i` is the row's `context_int_mask`; `None` means observational, i.e. the
  metadata token is `e_INT`.
- The metadata position is dropped before the prediction head, so everything
  downstream is unchanged. There are no R1 or layer-wise parameters.

Flag ablation (`zero_flags=True` in `predict_mixture` / `context_states`)
sets every `m_i` to zero, so every metadata token is `e_INT`.

The extra-node parameters are not zero-initialised, so `--init_from_upstream`
loads but does not reproduce upstream at step 0, and `--init_from_r1` is
rejected. For the comparison with layerwise, train from scratch.

## Alternative encoding: `reg_axis`

`--intervention_encoding reg_axis` processes each experimental regime
separately, pools it into memory tokens and lets regimes and queries interact
through those memories; see
[`CITNP/models/regime_axis/README.md`](../models/regime_axis/README.md).

## Alternative encoding: `reg_axis_full`

`--intervention_encoding reg_axis_full` keeps the regime structure of
`reg_axis` but does not compress regimes into memory tokens: every context
cell and every query cell attends to each regime's full set of rows, one
regime at a time, and then combines the per-regime results with a second
attention over regimes; see
[`CITNP/models/regime_axis_full/README.md`](../models/regime_axis_full/README.md).
Train it with `--same_numregimes_per_batch` (below). Configs:
`smoke_d3_model_reg_axis_full.yaml`, `oracle_d3_model_m_reg_axis_full_stats.yaml`.

## Same number of regimes per batch

`--same_numregimes_per_batch` (default off) gives every task of a batch the
same number of context regimes R = has_obs + K. It applies to the training
and validation datasets, for on-the-fly and pre-simulated data; test batches
keep the per-task draw. The option is independent of the encoding and is
recorded as `same_numregimes_per_batch` in the run's
`resolved_data_options.yaml`, next to `resolved_model_config.yaml` (which
holds model keys only and can be passed back as `--model_config`).

R is drawn once per batch from its exact prior, and each task then draws its
regimes from the prior conditional on R, so the distribution of tasks is
unchanged and only the grouping of tasks into batches changes
([`MIXED_REGIME_README.md`](../datasets/MIXED_REGIME_README.md#same-number-of-regimes-per-batch)).
The batch-level loss is therefore more variable between batches: a batch now
holds only R = 1 tasks, or only R = 2 tasks, and so on.

With `--dataset_config`, generate the chunks with the same flag
(`create_mixed_regime_chunks.py --same_numregimes_per_batch`). Chunks written
without it still give one R per batch for training, with a warning (the tasks
are bucketed by R at load time). A validation split written without it
cannot be split into whole same-R batches, so `mixed_train` raises a
`ValueError` that names the directory and asks to regenerate it with the
flag.

On BMRC set `SAME_NUMREGIMES_PER_BATCH=1` for both
`generate_presimulated_data.sh` and `train.sh` (default 0).

## Scale conditioning (information parity with the oracle)

Per-task standardisation removes each variable's scale from the context, but
the exact oracle sees the raw context. `--scale_conditioning stats` (or
`scale_conditioning: stats` in the model YAML; default `none`) gives the model
the removed statistics: per variable j the pair (log std_j, mean_j / std_j),
batch key `context_scale` of shape [B·G, D, 2] (zeros when `normalise: false`).
Standardised context plus these statistics recovers the raw context:
`x_raw = x_std * exp(log std) + (mean / std) * std`.

An MLP `ScaleConditioning` (2 → `d_model`, depth `emb_depth`, last Linear layer
zero-initialised) maps the pair to an embedding added to every row (context and
target) of variable column j, right after the row embeddings are assembled and
before the transformer stack. It works with all three encodings; with
`extra_node` the INT_META column gets nothing. With `none` no parameters are
created, so existing checkpoints load strictly. Configs: `*_stats.yaml`.

## Config inheritance

A data or model config may name the file(s) it builds on with the top-level
key `extends` and state only what differs
([`configs/oracle_d5_iw_a15.yaml`](configs/oracle_d5_iw_a15.yaml)):

```yaml
extends: oracle_d3_iw_a15.yaml
num_variables: [5]
graph_degrees: {5: [2, 4, 6, 8]}
```

- `extends` is one path or a list of paths, relative to the directory of the
  file that names them.
- Parents are resolved recursively. The files are merged in the order parents
  (as listed), then the file itself; a later file wins.
- Top-level keys are replaced whole. Nothing is merged below the top level: the
  child's `graph_degrees` above fully replaces the parent's dictionary.
- A cycle (a file that reaches itself through the files it extends) is an
  error.
- The `extends` key is not part of the resolved config, and a file without
  `extends` loads exactly as before.
- **Single line.** `extends` must be written on one line, `extends: a.yaml` or
  `extends: [a.yaml, b.yaml]`, with paths free of spaces. `bmrc/train.sh` reads
  that line as text (its dry run needs no Python), so a list spread over
  several lines is rejected when the config is loaded.
- **Fingerprints cover the whole chain.** The fingerprint `bmrc/train.sh` uses
  for the oracle bank name and the resume guard is the sha1 of every file the
  config is built from, parents first, the file last. Editing a parent changes
  the fingerprint of every config that extends it: the oracle bank is rebuilt
  and an existing run of such a config is not resumed. The fingerprint of a
  file without `extends` is unchanged. `DRY_RUN=1` lists the files of a config
  that uses `extends`. The `prior_config_fingerprint` recorded in a data
  directory's `config.json` is computed the same way (`config_fingerprint`).
- **YAML only.** `extends` inside a `.json` config is an error, because
  `bmrc/train.sh` could not see it and the fingerprint would miss the parents.
- **Unique base names.** Run names and oracle bank names derive from the file
  name without its directory (`<data>__<model>__s<SEED>`,
  `banks/<data>__<fingerprint>.pkl`), so two config files must not share a base
  name, even in different directories.

All Python code reads configs through `load_config_mapping` in
`CITNP/utils/config_files.py` (`config_file_chain` lists the files a config is
built from). A run directory records what was actually used:
`resolved_model_config.yaml` and `resolved_data_config.yaml` (the data config
after inheritance, with defaults filled in). Dataset configs in
`configs/datasets/` do not support `extends`.

## Training from pre-simulated datasets

Instead of generating tasks on the fly, a run can read tasks that were
simulated once and stored as chunk files. **The model's inputs are identical to
streaming**: both paths draw the batch shape with `draw_batch_shape` and
generate each task with `generate_task_with_shape`, and the normalisation, the
variance information of `scale_conditioning: stats` (`context_scale`), the
outcome draws and the intervention encodings are computed from the loaded batch
by the same `prepare_mixed_batch` code (`testing/test_presimulated_data.py`
checks this tensor by tensor). Only the source of the tasks differs. Streaming
stays the default.

A dataset config in `CITNP/experiments/configs/datasets/` names the prior and
the split sizes (see `CITNP/datasets/dataset_config.py`). Simulated data live
outside the checkout, under `$DATA_ROOT` (default `$OUT/data`, exported to
Python as `ALCFM_DATA_ROOT`):

```bash
export DATASET_CONFIG=CITNP/experiments/configs/datasets/oracle_d3_iw_motif__v1.yaml
SPLIT=train      sbatch scripts/slurm/bmrc/generate_data.sh
SPLIT=validation sbatch scripts/slurm/bmrc/generate_data.sh
SPLIT=test       sbatch scripts/slurm/bmrc/generate_data.sh
DATASET_CONFIG=$DATASET_CONFIG MODEL_CFG=CITNP/experiments/configs/oracle_d3_model_m_extra_node_stats.yaml \
    sbatch scripts/slurm/bmrc/train.sh
```

`generate_data.sh` is a fixed-size CPU array (job `i` of `NUM_JOBS`
writes chunk files `i, i + NUM_JOBS, ...`) and skips files that already exist,
so resubmitting after a failure only fills the gaps. The writer refuses to add
files to a directory whose `config.json` has other generation settings.

`mixed_train.py --dataset_config <yaml> [--data_root DIR]` trains from the
chunks (`--data_config` must be the dataset's prior; the run aborts if the
chunks were written from another one). Training uses
`MixedRegimeChunkDataset(iterations_per_epoch=...)`, so an epoch has the same
number of batches as when streaming; each pass over the data reshuffles files
and tasks. A validation or test split that is not in the dataset config or not
generated falls back to streaming; for chunk splits `--val_iterations` and
`--test_iterations` are ignored (one pass over the split). The run directory
records the dataset config, the split directories and the fingerprints of their
`config.json` files in `presimulated_data.yaml`, and `train.sh` refuses to
resume if the training data changed. With `--resume_full` the data order is
re-seeded from the resumed epoch rather than restored exactly.

**Sizing.** The start prints the unique training tasks, the tasks the run
consumes (`epochs x iterations_per_epoch x batch_size`) and the implied number of
passes. `oracle_d3_iw_motif__v1` has 2,048,000 training tasks; the default
500 epochs x 200 iterations x 256 tasks consume 25,600,000, i.e. 12.5 passes, so
a task is seen about 12 times (streaming never repeats one). Check the bytes per
task with `du -sh` on a small split before sizing a large one.

## Resuming a run

`--resume_full <results/RUN/last_model.pt>` continues that run in its own
results directory (any other existing run directory is still refused): strict
model weights, optimiser and scheduler state, global step, epoch and best
validation loss are restored, and the data stream continues from the next
epoch. Use the same configs and `--epochs`. Only epoch-boundary checkpoints
(`last_model.pt`) can be resumed; a mid-epoch `step_N.pt` is rejected.
`bmrc/train.sh` adds this flag automatically when `last_model.pt` exists and the
recorded config hashes match. Checkpoints written before this change lack the
best validation loss, so the first validation after resuming may overwrite
`best_model.pt`.

`--fine_tune_from <ckpt>` (formerly `--resume_from`) is the other half: it starts
a NEW run from a checkpoint's model weights only (strict match, fresh optimiser,
step 0, new warmup and cosine schedule, new run directory). The two flags are
mutually exclusive.

## Training without an oracle bank

`bmrc/train.sh` normally builds an oracle bank for the data config (when it is
missing) and passes it to `mixed_train.py`, which then logs the model's gap to
the exact oracle every 2500 steps. `SKIP_ORACLE_BANK=1` trains without one: no
bank is built and `--oracle_bank` / `--oracle_every` are not passed, so that
gap is not logged; everything else, including the resume guard, is unchanged.
Use it for data configs the exact oracle does not support yet, such as the
five-variable [`configs/oracle_d5_iw_a15.yaml`](configs/oracle_d5_iw_a15.yaml):

```bash
SKIP_ORACLE_BANK=1 DATA_CFG=CITNP/experiments/configs/oracle_d5_iw_a15.yaml \
MODEL_CFG=CITNP/experiments/configs/oracle_d3_model_m_layerwise_stats_shared.yaml \
    sbatch scripts/slurm/bmrc/train.sh
```

## Evaluating on the training prior: `kshot-prior`, with or without the oracle

`python -m CITNP.evaluation kshot-prior` draws true models from the training
prior (the data config), builds nested k-shot contexts (observational rows
plus the first k rows of an interventional pool) and scores the trained model
against the closed-form truth: `kl_truth_model`, KL(truth || model) in nats
per query point, for every ordered pair (T, Y) and the designs `obs`,
`random`, `do(T)`, `do(Y)`, `do(other)`. By default it also runs the exact
Bayesian oracle on every context, which adds `kl_truth_oracle`,
`kl_oracle_model`, `excess_kl_truth` and the oracle's slope and variance
columns; this is the only evaluation in which the oracle is a true lower
bound. It writes `<out>.csv`, `<out>_by_t.csv` (one row per do-value) and
`<out>_meta.json`; `plot-kshot-prior` merges parts and draws the figures.

The exact oracle enumerates every graph, so it is limited to
`--max_oracle_nodes` variables (default 5, using vectorized parent-set
likelihood indexing and a Rao-Blackwellized graph prior for D = 5).
`--no_oracle` evaluates the model alone, at any number of variables:

```bash
python -m CITNP.evaluation kshot-prior --no_oracle \
    --ckpt RUN/best_model.pt \
    --model_config CITNP/experiments/configs/oracle_d3_model_m_layerwise_stats_shared.yaml \
    --data_config CITNP/experiments/configs/oracle_d5_iw_a15.yaml \
    --n_tasks 500 --k_list 0,1,3,5,10 --out RUN/kshot_prior.csv
python -m CITNP.evaluation plot-kshot-prior RUN/kshot_prior.csv
```

- **Same model numbers.** The truth samples have their own random generator,
  so every model-against-truth column is identical with and without the
  oracle, on the same tasks.
- **Same table layout.** Without the oracle, every oracle-derived column
  (including `log_prior_true_graph`, `true_graph_in_prior` and the oracle
  columns of `<out>_by_t.csv`) is present and empty.
- **Flag ablation.** `--flag_ablation` adds `kl_truth_model_noflag`,
  KL(truth || model with the intervention flags zeroed), in both modes, and
  `kl_oracle_model_noflag` with the oracle.
- **Extra observational rows.** By default a design `observational` is added:
  a pool of more observational rows from the same model, nested in k like the
  interventional pools and scored for every query (and by the oracle, where it
  runs). It shows how much of the gain at k rows is from simply having more
  data, as opposed to interventional data. Its pool is drawn from a separate
  generator, so every other design's rows are identical with or without it.
  `--no_observational_pool` drops it. In the figures it is a grey dashed line.
- **Figures.** Without the oracle, `<prefix>_D<D>_main.png` shows
  KL(truth || model) against k per design, and `<prefix>_D<D>_by_relation.png`
  shows it by question class (with the oracle: the excess over the oracle).
- **Merging.** `<out>_meta.json` records `with_oracle`,
  `with_observational_pool` and a fingerprint of each config that covers its
  `extends` parents; `plot-kshot-prior` refuses to merge parts that differ in
  any of them. Parts run with and without the oracle, or with and without the
  observational pool, cannot be merged (an old meta file with no
  `with_observational_pool` key counts as "without").
- **Options without effect.** `--n_mc`, `--min_graph_prob`,
  `--max_oracle_nodes`, `--graph_prior_samples` and `--oracle_budget` only
  concern the oracle.
- **The data config** must still be a linear-Gaussian family with
  `normalise: false`: the closed-form truth needs it too.

### One fixed graph

`--fixed_graph_edges` gives every task the same DAG, in a fixed variable
order, instead of a graph drawn from the training prior. Weights, noise
variances and the do-value distribution are still drawn from the data config
exactly as in training; contexts, designs, questions, scores, CSV layout and
figures are unchanged. Edges are 0-based `source->target` pairs, and node `j`
is variable `X_{j+1}`: the example below is `X1 -> X2`, `X2 -> X3`,
`X3 -> X5`, `X1 -> X4`, `X4 -> X5`, `X1 -> X3`.

```bash
python -m CITNP.evaluation kshot-prior --no_oracle \
    --ckpt RUN/best_model.pt \
    --model_config CITNP/experiments/configs/oracle_d3_model_m_layerwise_stats_shared.yaml \
    --data_config CITNP/experiments/configs/oracle_d5_iw_a15.yaml \
    --fixed_graph_edges "0->1,1->2,2->4,0->3,3->4,0->2" \
    --n_tasks 500 --k_list 0,1,3,5,10 --out RUN/kshot_fixed_graph.csv
```

- **One D.** The graph fixes D, so `--num_variables` must name one value
  (not needed when the data config has one, as `oracle_d5_iw_a15.yaml`).
  The edge list is checked before anything runs: bad syntax, a repeated
  edge, a self loop, an index outside the nodes or a cycle is an error.
- **Table.** The column `fixed_graph` holds the sorted edge list on every row
  (empty without the option), and the figure titles name the graph, so these
  results are not mistaken for training-prior ones.
- **The oracle is no longer a lower bound.** With the oracle (D <= 4) the
  tasks are not drawn from the training prior it assumes, so
  KL(truth || oracle) can exceed KL(truth || model), and the excess can be
  negative on average.
- **Merging.** `<out>_meta.json` records the graph as a sorted edge list;
  parts with different graphs, or a fixed-graph part and a prior part, cannot
  be merged. A meta file from before the option counts as "no fixed graph".
- **Tasks.** Task `i` uses new random streams, so its weights differ from
  task `i` of the prior run (no graph is drawn).

On the cluster, `bmrc/eval_kshot_prior.sh` runs the evaluation as a CPU array
(the oracle dominates the cost); `NO_ORACLE=1` passes `--no_oracle`, and a
model-only run is cheap enough for a single GPU job (see the script's header).
`FIXED_GRAPH_EDGES="0->1,1->2,2->4,0->3,3->4,0->2"` passes
`--fixed_graph_edges` (quoted; `DRY_RUN=1` shows the command), and
`NO_OBSERVATIONAL_POOL=1` passes `--no_observational_pool`.

### One fixed example: `kshot-example`

`kshot-prior` averages over many tasks and query types. `kshot-example` is the
single worked example instead: one fixed graph, fixed weights and noise, and
one query (for example `X5 | do(X3 = t)`), evaluated over repeated context
draws from that one model. It shows how the model's answer to this one query
moves as nested observational or interventional rows are added, exactly as in
`kshot-prior`. It writes `<out>.csv`, `<out>_by_t.csv`, `<out>_meta.json` (with
the example model's contents) and two figures.

```bash
python -m CITNP.evaluation kshot-example --no_oracle \
    --ckpt RUN/best_model.pt \
    --model_config CITNP/experiments/configs/oracle_d3_model_m_layerwise_stats_shared.yaml \
    --data_config CITNP/experiments/configs/oracle_d5_iw_a15.yaml \
    --fixed_graph_edges "0->1,1->2,2->4,0->3,3->4,0->2" \
    --treatment 2 --outcome 4 --repetitions 200 --out RUN/kshot_example.csv
python -m CITNP.evaluation plot-kshot-example RUN/kshot_example.csv
```

- **The model.** It comes from `--example_file`, a small YAML file that fully
  specifies one linear-Gaussian model (number of variables, edges with
  weights, noise variances, the do-value distribution of the interventional
  rows, and its provenance). When `--example_file` is not given, the model is
  drawn from `--data_config`'s prior on `--fixed_graph_edges` (with weights and
  noise drawn as in training) with `--example_seed`, saved next to `--out` as
  `<out>_example.yaml`, and its true effect for the query is printed; re-running
  with that saved file reproduces the results. `--fixed_graph_edges` uses
  0-based `source->target` edges, node `j` being `X_{j+1}`, and needs a
  single-D data config.
- **The query.** `--treatment` and `--outcome` are 0-based node indices.
- **Designs.** Each repetition draws a fresh context and fresh pools from the
  same model and builds the nested contexts as `kshot-prior` does: one pool per
  node, the random pool and the observational pool. Designs are named by what
  they add: `do(X1)` .. `do(XD)`, `random`, `observational`.
- **Columns.** For every (repetition, design, k): `kl_truth_model`
  (KL(truth || model) over the grid), `slope_model` (the model's estimated
  total effect, in the model's raw units), `slope_truth` (the true effect) and
  the oracle columns (empty with `--no_oracle`, which is needed above the
  oracle's variable limit). The do-value grid defaults to the quantile grid
  `kshot-prior` uses, from the model's do-value distribution.
- **Figures.** `<out>_kl.png` is KL(truth || model) against k (mean over
  repetitions, +/- s.e.), one line per design, the observational design grey
  and dashed. `<out>_effect.png` is the estimated effect against k (band =
  central 80% of repetitions) with a red dashed line at the true effect.
  `--designs "do(X3),random,observational"` chooses and orders the curves in
  both figures (an unknown name is refused); the evaluation always stores every
  design, so the same CSV redraws with any selection through
  `plot-kshot-example`.

On the cluster, `bmrc/eval_kshot_example.sh` runs it as a single CPU job (no
array); `NO_ORACLE=1` passes `--no_oracle`, `FIXED_GRAPH_EDGES` or
`EXAMPLE_FILE` supplies the model, and `DESIGNS="do(X3),random,observational"`
passes `--designs` (quoted; `DRY_RUN=1` shows the command).

## Joint prediction head

The default (marginal) head answers one question per forward pass:
p(X_Y | do(X_T = t), C), a univariate mixture of Gaussians read from the
outcome node's token. The **joint head** answers, per query row and in one
forward pass, the joint distribution of all non-intervened variables:

    p(X_{-T} | do(X_T = t), C) = sum_k w_k N(mu_k, F_k F_k^T + diag(v_k))

a K-component mixture of multivariate Gaussians with low-rank-plus-diagonal
covariances (F_k is D x R). The idea follows the decoder head `GMMNetwork` of
ACTIVA (Sauter et al.); it is reimplemented without ACTIVA's latent variable,
and the loss is the exact negative log-likelihood (no KL term).

**Config keys** (model YAML or command line):

| Key | Default | Meaning |
|---|---|---|
| `prediction_head` | `marginal` | `marginal` or `joint`; a selection key (command line and YAML must agree) |
| `joint_covariance_rank` | 8 | R, columns of each factor F_k |
| `joint_minimum_variance` | 1e-4 | floor of every diagonal entry v_kj (standardised scale) |
| `joint_head_node_attention_layers` | 0 | self-attention layers over each row's variables before the head |

A `joint_*` key given for a marginal model is an error, so marginal configs
are unaffected; `num_mixture_components` is K. Only joint runs record
`prediction_head` (and the three `joint_*` values) in
`resolved_model_config.yaml`, with the joint class as `model_class`.
`--init_from_upstream` and `--init_from_r1` are rejected for the joint head
(no warm starts from marginal checkpoints).

**Encodings.** Every encoding has a joint class
(`JOINT_INTERVENTION_ENCODINGS` in `CITNP/models/mixed_context_model.py`;
`intervention_encoding` and `model_class` resolve exactly as before, and
`prediction_head: joint` selects the joint counterpart, e.g.
`LayerwiseMixedContextMoGModel` becomes `JointLayerwiseMixedContextMoGModel`).
The joint head is defined against a contract, not one encoder: an encoding
supports it if (a) it returns one token per variable for every query row,
`[B, Nq, D, d_model]`; (b) query rows never exchange information with each
other; (c) variable roles come from `CausalInfEncoder.embed`, so the outcome
role can be switched off in one place. A new encoding gets the joint head by
meeting the contract and adding an outcome-free encoder
(`OutcomeFreeEmbeddingMixin` + its encoder), a joint model class
(`JointPredictionHeadMixin` + its marginal mixture class, with `encoder_cls`
set to the outcome-free encoder) and one registry entry; a test fails if the
two registries differ.

- `extra_node`: the metadata position is dropped before the head, so the head
  sees D variables. The learned variable-index embeddings mean the model as a
  whole is not node-permutation equivariant and is tied to a maximum D; the
  head itself stays equivariant.
- `reg_axis` (memory tokens): each regime is compressed per variable, so
  dependence between variables inside a regime reaches the query only through
  the variable attention that precedes the compression. Expect it to be the
  weakest encoding for joint prediction (an empirical question).
- `reg_axis` and `reg_axis_full`: every block ends with a per-variable read
  of the context, so the variable tokens reaching the head are not mixed; set
  `joint_head_node_attention_layers: 1`. In r1, layerwise and extra_node every
  block ends with attention across variables, so 0 suffices.

**What the model is.** No variable gets the outcome role: the joint model
embeds every non-intervened node with the variable-role network, in context
and query rows. The outcome networks stay in the module (unused), so encoder
parameter names match marginal checkpoints, but the computation differs from
the marginal model in the embedding as well as in the head, and the two
models' representations are not expected to agree. Each query row is scored
at its own do-value and rows never attend to each other, so the model is one
function t -> p(X_{-T} | do(X_T = t), C) per task and treatment: a
conditional density estimator. Nothing enforces consistency between the
predictions for different interventions; that is assessed empirically.
Contract: exactly one intervened variable per query group (the loss itself
accepts any intervened mask, per row).

**Initial covariance scale.** The output layers start like the marginal head's
(weights x 0.01), so at initialisation the diagonal is about
softplus(0) = 0.693 (standard deviation about 0.83 on standardised data);
`joint_minimum_variance` is only a floor. **Rank:** with one intervention at
D = 5 the density is over four variables, so R = 4 already allows any
covariance; R = 8 keeps the config usable at larger D.

**Loss.** The head outputs all D variables; the loss pads each intervened
variable into a dummy coordinate (factor row 0, diagonal 1, mean = target),
evaluates the D x D mixture with a float64 Cholesky factorisation and removes
the known constant 0.5 log(2 pi) per dummy coordinate. A failed factorisation
gives a non-finite loss, so the trainer skips that step.

**Reporting rule.** The joint loss is a density over D - 1 variables, the
marginal loss over one: **never compare the two losses directly.** Compare a
joint and a marginal model on marginals through `predict_mixture` (every
k-shot command works on a joint checkpoint: each treatment's joint is
predicted once and the requested outcome's marginal is read from it), and
report the joint metrics below separately.

**Evaluation functions** (`CITNP/evaluation/model_api.py`):
`predict_joint_mixture` (the joint on the raw data scale, `JointPrediction`),
`joint_marginal_mixture` (one variable's marginal, same meaning as
`predict_mixture`), `joint_mixture_mean_and_covariance`, `sample_joint_rows`
(one component per row, intervened column set to its do-value) and
`joint_log_density` (density of the non-intervened variables).

**Direct evaluation of the joint:** `kshot-prior-joint`. Marginal scores
cannot show whether dependence was learned (two joints with identical
marginals can have any correlation). The command reuses the `kshot-prior`
tasks, pools and nested contexts and scores, per task, treatment,
treatment-relative design (`do(T)`, `do(other)`, `random`, `observational`;
`obs` at k = 0) and k, against the exact interventional joint of the
linear-Gaussian truth (`LinearSCM.do_joint_dist`; no oracle needed):

- `kl_truth_model_joint`: KL(truth || model joint), nats per do-value, over
  the non-intervened variables;
- `kl_truth_model_product`: the same KL for the product of the model's own
  marginals;
- `kl_dependence_gain`: their difference, what modelling dependence gains (near
  zero on tasks with correlated outcomes means none was learned;
  `truth_mean_abs_correlation` says how correlated the outcomes are);
- `correlation_error`: mean |off-diagonal correlation of the model's mixture
  covariance - that of the truth|.

```bash
python -m CITNP.evaluation kshot-prior-joint --ckpt RUN/best_model.pt \
    --model_config RUN/resolved_model_config.yaml \
    --data_config CITNP/experiments/configs/oracle_d5_iw_a15.yaml \
    --n_tasks 200 --k_list 0,1,3,5 --out kshot_prior_joint.csv
```

It writes `kshot_prior_joint.csv`, `kshot_prior_joint_meta.json` and
`kshot_prior_joint_D5_joint.png` (the four scores against k), and refuses
marginal models.

Configs: `smoke_d5.yaml` (data, five variables) with
`smoke_d5_model_joint.yaml` (the default method with the joint head) for a
smoke run, and `oracle_d5_model_m_layerwise_stats_shared_joint.yaml` for the
D = 5 run on `oracle_d5_iw_a15.yaml` (train with `SKIP_ORACLE_BANK=1`).
`oracle_d5_iw_a15_sc_filter.yaml` is `oracle_d5_iw_a15_sc.yaml` with the
MEC-invariant SCM filter, which removes invisible edges and near-deterministic
nodes ([SCM filter](../datasets/MIXED_REGIME_README.md#scm-filter)), and
`oracle_d5_iw_a075_sc_filter.yaml` is the same with alpha0 0.75. Both need
`SKIP_ORACLE_BANK=1`.

Active learning with a joint checkpoint (choosing the next intervention for
one query, ABCI-style) lives in the separate top-level package
`causal_active_learning/`; see `causal_active_learning/README.md`. CITNP never
imports it.

## Information-parity grid (2 x 2)

Question: does a model that sees only the standardised context lose anything
the exact oracle uses, and does `scale_conditioning: stats` recover it?
`bmrc/submit_parity_grid.sh` submits four runs with the same seed, steps and
model size (extra-node encoding by default):

| Run | Data config | Model config |
|---|---|---|
| A | `oracle_d3_iw_motif.yaml` | `oracle_d3_model_m_extra_node.yaml` |
| B | `oracle_d3_iw_motif.yaml` | `oracle_d3_model_m_extra_node_stats.yaml` |
| C | `oracle_d3_nig_eta9_motif.yaml` | `oracle_d3_model_m_extra_node.yaml` |
| D | `oracle_d3_nig_eta9_motif.yaml` | `oracle_d3_model_m_extra_node_stats.yaml` |

The IW prior (`linear_iw`) is score-equivalent, so scale carries no information
about edge orientation; `oracle_d3_nig_eta9_motif.yaml` (`linear_nig`,
`weight_scale: 9`) is not, so orientation is partly identifiable through scale.
Each data config has its own oracle bank
(`$OUT/banks/<config>__<sha1>.pkl`, built with `LinearGaussianPrior.from_config`
and the exact `motif_graph_prior`), and each run is scored on its own prior's
bank.

**Expected results**
- **A ~ B:** under the IW prior scale carries no orientation information, so
  stats conditioning should not help. In the `nT=0` bucket, the gap to the
  oracle is larger for C than for D (the oracle uses scale, C's model cannot).
- **If B clearly beats A,** something leaks scale or graph information that the
  oracle does not use: recheck the score-equivalence test
  (`test_score_equivalence.py`) and the graph-independence guard
  (`test_motif_prior.py`).

**Metrics**
- Excess NLL over the oracle: `oracle_gap/*` in each run's `oracle_gap.csv`
  (by `nT` bucket, `K` and `has_obs`), logged every `--oracle_every` steps.
- Interval calibration: `calib/cover90` in the same file.
- Per question class, PIT histograms and the `nT=0` divergence from the
  oracle's predictive need the true graph and the full predictive. The bank does
  not store them; compute these with `predict_mixture` / `mixture_cdf`
  (`evaluation/model_api.py`) and the oracle's `predictive_components`, as
  `evaluation/oracle_calibration.py` does for the oracle.
