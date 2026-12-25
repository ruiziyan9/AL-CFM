"""
Train the mixed-context MACE-TNP model (design R1) on grouped mixed-regime data.

    python -m CITNP.experiments.mixed_train \
        --data_config CITNP/experiments/configs/smoke_d3.yaml \
        --no_wandb --device cpu --dtype float32 --epochs 3

All upstream arguments from CITNP/utils/default_args.py are accepted (model
size, optimiser, logging, --num_workers, --seed, ...). Extra arguments:

- --data_config <yaml|json>: a MixedRegimeConfig with qry_mode: grouped.
- --model_config <yaml>: optional; overrides model arguments (d_model, nhead,
  num_layers_encoder, sample_attn_mode, dim_feedforward, emb_depth,
  num_mixture_components, ...).
- --intervention_encoding {r1,layerwise,extra_node,reg_axis,reg_axis_full}: how
  intervention information enters the model (default layerwise).
  --model_class <name> is still accepted (legacy). reg_axis reads the optional
  model_config keys reg_axis_num_blocks, reg_axis_num_memory_tokens,
  reg_axis_target_flag and reg_axis_count_feature
  (CITNP/models/regime_axis/README.md). reg_axis_full reads the same keys
  except reg_axis_num_memory_tokens, which it rejects
  (CITNP/models/regime_axis_full/README.md). layerwise reads
  the optional model_config key share_intervention_encoder (default true: the
  injection reuses context_intervened; false: separate flag_code MLP).
- --prediction_head {marginal,joint}: marginal (default) predicts
  p(X_Y | do(X_T), context); joint predicts p(X_{-T} | do(X_T), context),
  all non-intervened variables, as a mixture of multivariate Gaussians with
  low-rank-plus-diagonal covariances (CITNP/models/prediction_heads.py). The
  joint head reads joint_covariance_rank, joint_minimum_variance and
  joint_head_node_attention_layers (each also a command-line option), which
  are rejected for a marginal model. Warm starts (--init_from_upstream,
  --init_from_r1) do not apply to the joint head.
- --scale_conditioning {none,stats}: stats feeds each variable's standardisation
  (log std, mean / std) to the model (information parity with the oracle;
  default none: no new parameters).
- --fine_tune_from <ckpt>: start a new run from these weights (fresh optimiser,
  step 0); not for continuing a run, see --resume_full.
- --resume_full <last_model.pt>: continue this run (model, optimiser, step, epoch)
  in its own results directory; same configs and --epochs required.
- --init_from_upstream <ckpt>: warm start from an upstream MACE-TNP
  checkpoint (only the new intervened-flag embedding starts from zero).
- --val_iterations / --test_iterations: fixed validation / test batches.
- --same_numregimes_per_batch: every training and validation batch holds tasks
  with one number of context regimes R (default off). The prior over tasks is
  unchanged (CITNP/datasets/MIXED_REGIME_README.md); recommended for the
  reg_axis_full encoding. With --dataset_config, generate the chunks with the
  same flag.
- --dataset_config <yaml> [--data_root DIR]: train from pre-simulated chunk files
  (see CITNP/datasets/dataset_config.py) instead of generating tasks on the fly.
  The model receives the same inputs; --data_config must be the dataset's prior.
  The data root defaults to the environment variable ALCFM_DATA_ROOT.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shlex
import sys
from pathlib import Path

import torch
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.dataset_config import (
    PresimulatedDatasetConfig,
    file_fingerprint,
    load_presimulated_dataset_config,
    prior_config_path,
    resolve_data_root,
    split_directory,
)
from CITNP.datasets.epoch_callback import SetEpochCallback
from CITNP.datasets.mixed_regime_generator import (
    MixedRegimeChunkDataset,
    MixedRegimeConfig,
    MixedRegimeTaskDataset,
    assert_disjoint_splits,
    config_mapping,
    with_config_defaults,
)

from CITNP.models.checkpoints import (
    load_r1_checkpoint,
    load_upstream_checkpoint,
)
from CITNP.models.encoders import REG_AXIS_CONFIG_KEYS
from CITNP.models.heads import JOINT_CONFIG_KEYS, PREDICTION_HEADS
from CITNP.models.registry import (
    INTERVENTION_ENCODINGS,
    build_model_config,
    is_layerwise_class,
    resolve_model_class,
)
from CITNP.models.scale_conditioning import SCALE_CONDITIONING_OPTIONS

from CITNP.trainer.callbacks import (
    Callback,
    CheckpointCallback,
    LRSchedulerCallback,
    ProgressBarCallback,
    WandbLoggingCallback,
)
from CITNP.trainer.mixed_context_trainer import MixedContextTrainer
from CITNP.trainer.monitor_callbacks import TrainStatsCallback, ValStatsCallback
from CITNP.utils.config_files import (
    config_file_chain,
    config_fingerprint,
    load_config_mapping,
)
from CITNP.utils.default_args import (
    _str_to_bool,
    build_default_args_parser,
    overwrite_debug_args,
)
from CITNP.utils.muon import OPTIMIZER_CHOICES, build_optimizer
from CITNP.utils.utils import (
    _generate_experiment_name,
    convert_trainerdict_to_config,
    set_seed,
)


class CosineLRCallback(Callback):
    """Linear warmup over `warmup_ratio` of training, then cosine decay from
    each param group's `initial_lr` to `min_lr_ratio * initial_lr`. Sets the LR
    before every step, preserving LR ratios across multi-group optimizers
    (e.g. Muon + AdamW)."""

    def __init__(
        self, base_lr: float, warmup_ratio: float, min_lr_ratio: float = 0.02
    ):
        self.base_lr = base_lr
        self.warmup_ratio = warmup_ratio
        self.min_lr_ratio = min_lr_ratio
        self.min_lr = min_lr_ratio * base_lr

    def on_train_begin(self, trainer):
        self.total = max(1, trainer.total_train_steps)
        self.warmup = int(self.warmup_ratio * self.total)
        for g in trainer.optimizer.param_groups:
            g.setdefault("initial_lr", float(g["lr"]))
        print(f"Cosine LR: {self.warmup} warmup steps, {self.total} total steps.")

    def on_batch_begin(self, trainer, batch_idx):
        s = trainer.global_step
        if self.warmup > 0 and s < self.warmup:
            mult = (s + 1) / self.warmup
        else:
            frac = (s - self.warmup) / max(1, self.total - self.warmup)
            mult = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
                1.0 + math.cos(math.pi * min(1.0, frac))
            )
        for g in trainer.optimizer.param_groups:
            g["lr"] = g["initial_lr"] * mult


MODEL_KEYS = (
    "d_model",
    "emb_depth",
    "dim_feedforward",
    "nhead",
    "num_layers_encoder",
    "sample_attn_mode",
    "linear_attention",
    "qk_norm",
    "mean_loss_across_samples",
    "num_mixture_components",
    "model_class",
    "intervention_encoding",
    "scale_conditioning",
    *REG_AXIS_CONFIG_KEYS,
    "share_intervention_encoder",
    "prediction_head",
    *JOINT_CONFIG_KEYS,
)

# Keys that select the method: if given both on the command line and in the
# model YAML, they must agree.
SELECTION_KEYS = (
    "model_class",
    "intervention_encoding",
    "scale_conditioning",
    "prediction_head",
)

# Keys accepted in a --train_config YAML (standard precedence: explicit CLI
# flags > --train_config YAML > parser defaults).
TRAIN_KEYS = (
    "batch_size",
    "iterations_per_epoch",
    "epochs",
    "learning_rate",
    "lr_warmup_ratio",
    "lr_schedule",
    "optimizer",
    "muon_lr",
    "muon_momentum",
    "weight_decay",
    "amp_bf16",
    "dtype",
    "device",
    "save_checkpoint_every_n_steps",
    "val_iterations",
    "test_iterations",
    "num_workers",
    "log_step",
    "seed",
    "normalise",
    "same_numregimes_per_batch",
)

# Run-level data options (how tasks are batched; not part of the prior or of
# the model), written next to resolved_model_config.yaml.
RESOLVED_DATA_OPTIONS_FILE = "resolved_data_options.yaml"
RESOLVED_TRAIN_CONFIG_FILE = "resolved_train_config.yaml"


def resolved_data_options(args: argparse.Namespace) -> dict:
    """The run's data options, as written to RESOLVED_DATA_OPTIONS_FILE."""
    return {
        "same_numregimes_per_batch": bool(args.same_numregimes_per_batch),
    }


def _parse_with_explicit(
    parser: argparse.ArgumentParser,
    argv: list[str],
    *,
    known_only: bool = False,
) -> tuple[argparse.Namespace, list[str], set[str]]:
    """Parse `argv` and return (namespace, remaining_argv, explicit_dests),
    where `explicit_dests` are the argument destinations actually given on the
    command line (even when the passed value equals the parser default)."""
    if known_only:
        ns, rest = parser.parse_known_args(argv)
    else:
        ns, rest = parser.parse_args(argv), []
    saved = [(a, a.default) for a in parser._actions]
    try:
        for a, _ in saved:
            if a.dest != "help":
                a.default = argparse.SUPPRESS
        explicit_ns = (
            parser.parse_known_args(argv)[0]
            if known_only
            else parser.parse_args(argv)
        )
        explicit = set(vars(explicit_ns))
    finally:
        for a, d in saved:
            a.default = d
    return ns, rest, explicit


def parse_args(argv=None) -> argparse.Namespace:
    """Mixed-training arguments plus every upstream default argument."""
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument(
        "--data_config",
        default=None,
        help="prior config YAML (optional when --dataset_config is given: "
        "defaults to the dataset config's prior_config)",
    )
    extra.add_argument("--model_config", default=None)
    extra.add_argument(
        "--train_config",
        default=None,
        help="training recipe YAML (batch_size, learning_rate, optimizer, "
        "amp_bf16, epochs, ...); supports `extends`; explicit CLI flags "
        "override YAML values",
    )
    extra.add_argument("--init_from_upstream", default=None)
    extra.add_argument(
        "--init_from_r1",
        default=None,
        help="R1 checkpoint to warm-start a Layerwise* model from",
    )

    extra.add_argument(
        "--model_class",
        default=None,
        help="legacy: class name in CITNP.models.mixed_context_model; "
        "prefer --intervention_encoding",
    )
    extra.add_argument(
        "--intervention_encoding",
        default=None,
        choices=sorted(INTERVENTION_ENCODINGS),
        help="how intervention information enters the model (default: layerwise)",
    )

    extra.add_argument(
        "--prediction_head",
        default=None,
        choices=list(PREDICTION_HEADS),
        help="marginal: p(X_Y | do(X_T), context); joint: all non-intervened "
        "variables (default: marginal)",
    )
    extra.add_argument(
        "--joint_covariance_rank",
        type=int,
        default=None,
        help="joint head only: rank of each component's covariance factor "
        "(default 8)",
    )
    extra.add_argument(
        "--joint_minimum_variance",
        type=float,
        default=None,
        help="joint head only: floor of the covariance diagonal on the "
        "standardised scale (default 1e-4)",
    )
    extra.add_argument(
        "--joint_head_node_attention_layers",
        type=int,
        default=None,
        help="joint head only: self-attention layers over each query row's "
        "variables before the head (default 0; 1 for reg_axis and "
        "reg_axis_full)",
    )

    extra.add_argument(
        "--scale_conditioning",
        default=None,
        choices=list(SCALE_CONDITIONING_OPTIONS),
        help="feed the standardisation (log std, mean / std) to the model "
        "(default: none)",
    )
    extra.add_argument(
        "--dataset_config",
        default=None,
        help="pre-simulated dataset config (CITNP/experiments/configs/datasets/"
        "*.yaml): train from its chunk files instead of generating on the fly",
    )
    extra.add_argument(
        "--data_root",
        default=None,
        help="directory of simulated datasets (default: environment variable "
        "ALCFM_DATA_ROOT)",
    )
    extra.add_argument(
        "--same_numregimes_per_batch",
        action="store_true",
        help="one number of context regimes per training / validation batch "
        "(default: off, drawn per task)",
    )
    extra.add_argument("--val_iterations", type=int, default=20)
    extra.add_argument("--test_iterations", type=int, default=20)
    extra.add_argument(
        "--lr_schedule", choices=["constant", "cosine"], default="constant"
    )
    extra.add_argument(
        "--optimizer",
        choices=list(OPTIMIZER_CHOICES),
        default="adam",
        help="optimiser: adam (default), adamw, or muon (Muon for hidden 2D "
        "transformer weights + AdamW for embeddings/norms/biases/heads)",
    )
    extra.add_argument(
        "--muon_lr",
        type=float,
        default=None,
        help="muon only: learning rate of the Muon 2D weight group (default: "
        "--learning_rate; the 0.2 * sqrt(max(rows, columns)) update scaling "
        "matches AdamW's update RMS, so one learning rate fits both)",
    )
    extra.add_argument(
        "--muon_momentum",
        type=float,
        default=0.95,
        help="muon only: Nesterov momentum beta (default: 0.95)",
    )
    extra.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="weight decay (default: 0.0 for adam, 0.01 for adamw / muon; "
        "1D params, biases, norms and embeddings never get weight decay in "
        "adamw / muon)",
    )
    extra.add_argument(
        "--amp_bf16",
        type=_str_to_bool,
        nargs="?",
        const=True,
        default=False,
        help="train with bfloat16 autocast (true/false; bare flag means true) "
        "while keeping FP32 master weights / optimiser states, FP32 head "
        "outputs, FP64 joint loss and FP32 evaluation; unlocks FlashAttention "
        "and BF16 Tensor Cores on Ampere/Hopper GPUs",
    )
    extra.add_argument(
        "--val_oracle",
        action="store_true",
        help="compute the one-off BGe oracle validation loss on val_ds once "
        "(cached under <results_path>/val_oracle/) and record it as a "
        "horizontal reference line on the validation loss curve",
    )
    extra.add_argument(
        "--val_oracle_file",
        default=None,
        help="path to a precomputed oracle_val.json from "
        "`python -m CITNP.evaluation val-oracle`",
    )
    extra.add_argument(
        "--val_oracle_n_mc",
        type=int,
        default=2000,
        help="MC parameter draws per task for --val_oracle (default: 2000)",
    )
    extra.add_argument(
        "--val_oracle_max_batches",
        type=int,
        default=None,
        help="optional cap on validation batches scored by --val_oracle",
    )
    extra.add_argument(
        "--allow_unfiltered_oracle",
        action="store_true",
        help="with --val_oracle: allow running the unfiltered conjugate BGe "
        "oracle as a reference baseline on scm_filter data configs",
    )
    extra.add_argument(
        "--auto_resume",
        action="store_true",
        help="if <results_path>/results/<run_name>/last_model.pt exists, "
        "verify config fingerprints in <results_path>/run_hashes/<run_name>.txt "
        "and resume automatically; abort on config mismatch",
    )
    extra.add_argument(
        "--force_resume",
        action="store_true",
        help="with --auto_resume: allow resuming a run that has no recorded "
        "run_hashes file yet (a fingerprint mismatch is never overridden)",
    )
    extra.add_argument(
        "--dry_run",
        action="store_true",
        help="print resolved configs, fingerprints, bank and resume plan, "
        "then exit without loading data or launching training",
    )
    extra.add_argument(
        "--resume_full",
        default=None,
        help="checkpoint (e.g. last_model.pt) of THIS run to continue: model, "
        "optimiser, step and epoch are restored and training goes on in the "
        "same run directory. Needs an epoch-boundary checkpoint and the same "
        "configs and --epochs",
    )
    extra.add_argument(
        "--fine_tune_from",
        default=None,
        help="start a NEW run from the weights of this checkpoint (strict; fresh "
        "optimiser, step 0, new schedule). To continue an interrupted run use "
        "--resume_full",
    )
    argv = sys.argv[1:] if argv is None else list(argv)
    mixed, rest, extra_explicit = _parse_with_explicit(
        extra, argv, known_only=True
    )
    default_parser = build_default_args_parser()
    args, _, default_explicit = _parse_with_explicit(default_parser, rest)
    for k, v in vars(mixed).items():
        setattr(args, k, v)
    args._cli_explicit = extra_explicit | default_explicit
    if args.data_config is None:
        if args.dataset_config:
            ds_cfg = load_presimulated_dataset_config(args.dataset_config)
            args.data_config = str(prior_config_path(ds_cfg))
        else:
            extra.error(
                "the following arguments are required: --data_config "
                "(or pass --dataset_config)"
            )
    return args


def apply_train_config(args: argparse.Namespace) -> None:
    """Apply --train_config YAML onto args with standard precedence:
    explicit CLI flags > YAML > parser defaults. Supports `extends`."""
    if not getattr(args, "train_config", None) or getattr(
        args, "_train_config_applied", False
    ):
        return
    cfg = load_config_mapping(args.train_config)
    cli_explicit: set[str] = set(getattr(args, "_cli_explicit", ()))
    for k, v in cfg.items():
        if k not in TRAIN_KEYS:
            raise ValueError(f"Unknown train_config key {k!r}")
        if k in cli_explicit:
            continue
        setattr(args, k, v)
    args._train_config_applied = True


def resolved_train_config(args: argparse.Namespace) -> dict:
    """The run's resolved training hyperparameters, written to
    RESOLVED_TRAIN_CONFIG_FILE."""
    return {
        k: getattr(args, k)
        for k in TRAIN_KEYS
        if getattr(args, k, None) is not None
    }


def _print_config_chain(path: str) -> None:
    chain = config_file_chain(path)
    if len(chain) > 1:
        print(
            "#   built from, in merge order (the fingerprint covers all of them):"
        )
        for item in chain:
            print(f"#     {item}")


def _compute_run_hashes(
    args: argparse.Namespace,
) -> tuple[str, str, str | None, str | None, str | None]:
    """Compute (want_hashes_text, data_hash, model_hash, train_hash,
    presimulated_train_fingerprint)."""
    data_hash = config_fingerprint(args.data_config)
    lines = [f"data={data_hash}"]
    model_hash = None
    if args.model_config:
        model_hash = config_fingerprint(args.model_config)
        lines.append(f"model={model_hash}")
    train_hash = None
    if getattr(args, "train_config", None):
        train_hash = config_fingerprint(args.train_config)
        lines.append(f"train={train_hash}")
    train_data_fp = None
    if args.dataset_config:
        ds_cfg = load_presimulated_dataset_config(args.dataset_config)
        data_root = resolve_data_root(args.data_root)
        train_json = split_directory(ds_cfg, data_root, "train") / "config.json"
        train_data_fp = (
            file_fingerprint(train_json) if train_json.is_file() else "missing"
        )
        lines.append(f"presimulated_train_data={train_data_fp}")
    # Include explicit CLI overrides of training/model keys so changing e.g.
    # EXTRA_ARGS="--optimizer muon" cannot silently resume a mismatched run.
    cli_explicit = sorted(
        k
        for k in getattr(args, "_cli_explicit", ())
        if k in (*MODEL_KEYS, *TRAIN_KEYS)
    )
    if cli_explicit:
        override_payload = json.dumps(
            {k: getattr(args, k) for k in cli_explicit},
            sort_keys=True,
            default=str,
        )
        override_hash = hashlib.sha1(override_payload.encode()).hexdigest()[:10]
        lines.append(f"cli_overrides={override_hash}")
    if getattr(args, "fine_tune_from", None):
        lines.append(f"fine_tune_from={Path(args.fine_tune_from).resolve()}")
    return "\n".join(lines), data_hash, model_hash, train_hash, train_data_fp


def prepare_managed_run(args: argparse.Namespace) -> bool:
    """Handle --auto_resume, --val_oracle and --dry_run.

    Returns True when --dry_run was requested (caller should exit without
    starting training), False otherwise.
    """
    results_path = (
        Path.cwd() if args.results_path is None else Path(args.results_path)
    )
    if args.run_name is None:
        data_stem = Path(args.data_config).stem
        model_stem = (
            Path(args.model_config).stem if args.model_config else "default"
        )
        args.run_name = f"{data_stem}__{model_stem}__s{args.seed}"

    want_hashes, data_hash, model_hash, train_hash, train_data_fp = (
        _compute_run_hashes(args)
    )
    run_dir = results_path / "results" / args.run_name
    ckpt = run_dir / "last_model.pt"
    hashes_file = results_path / "run_hashes" / f"{args.run_name}.txt"

    record_hashes = False
    if args.auto_resume and not args.resume_full:
        if ckpt.is_file():
            if hashes_file.is_file():
                recorded = hashes_file.read_text().strip()
                if recorded != want_hashes:
                    raise ValueError(
                        f"ABORT: run {args.run_name!r} has a checkpoint "
                        f"recorded with different configs.\n"
                        f"  recorded ({hashes_file}):\n"
                        + "\n".join(f"    {ln}" for ln in recorded.splitlines())
                        + "\n  current:\n"
                        + "\n".join(
                            f"    {ln}" for ln in want_hashes.splitlines()
                        )
                        + "\n  Use a new --run_name, or restore the original configs."
                    )
                args.resume_full = str(ckpt)
            elif args.force_resume:
                args.resume_full = str(ckpt)
                record_hashes = True
            else:
                raise ValueError(
                    f"ABORT: run {args.run_name!r} has a checkpoint at {ckpt} "
                    f"but no {hashes_file}, so its configs cannot be verified. "
                    "Use a new --run_name, or pass --force_resume if you know "
                    "the current configs match the original run."
                )
            # Resuming a fine-tune run that already has its own last_model.pt:
            # continue from last_model.pt instead of reloading --fine_tune_from.
            if args.fine_tune_from:
                args._fine_tune_source = args.fine_tune_from
                args.fine_tune_from = None
        else:
            record_hashes = True

    val_oracle_path: Path | None = None
    _vo_cls, _ = resolve_model_class(
        getattr(args, "intervention_encoding", None),
        getattr(args, "model_class", None),
        getattr(args, "prediction_head", None),
    )
    val_oracle_head = getattr(_vo_cls, "prediction_head", "marginal")
    if args.val_oracle and not args.val_oracle_file:
        head_tag = val_oracle_head
        mb_tag = (
            f"_mb{args.val_oracle_max_batches}"
            if args.val_oracle_max_batches is not None
            else ""
        )
        ds_tag = (
            f"__ds_{Path(args.dataset_config).stem}"
            if args.dataset_config
            else ""
        )
        norm_tag = "" if args.normalise else "_raw"
        val_oracle_path = (
            results_path
            / "val_oracle"
            / (
                f"{Path(args.data_config).stem}__{data_hash}{ds_tag}__{head_tag}"
                f"__b{args.batch_size}_v{args.val_iterations}_s{args.seed}"
                f"_mc{args.val_oracle_n_mc}{mb_tag}{norm_tag}.json"
            )
        )
        args.val_oracle_file = str(val_oracle_path)

    if args.dry_run:
        print("# DRY RUN: nothing is built or launched")
        print(f"OUT={results_path}")
        print(f"RUN={args.run_name}")
        print(f"DATA_CFG={args.data_config} (fingerprint {data_hash})")
        _print_config_chain(args.data_config)
        if args.model_config:
            print(f"MODEL_CFG={args.model_config} (fingerprint {model_hash})")
            _print_config_chain(args.model_config)
        if args.train_config:
            print(f"TRAIN_CFG={args.train_config} (fingerprint {train_hash})")
            _print_config_chain(args.train_config)
        if args.dataset_config:
            print(f"DATASET_CONFIG={args.dataset_config}")
            print(f"train split config.json fingerprint: {train_data_fp}")
        if args.val_oracle_file:
            print(f"VAL_ORACLE={args.val_oracle_file}")
            if Path(args.val_oracle_file).is_file():
                print("# val oracle exists: reused as horizontal val_loss baseline")
            elif args.val_oracle:
                print(
                    "# val oracle missing: will compute once with "
                    f"`python -m CITNP.evaluation val-oracle --data_config "
                    f"{args.data_config} --prediction_head {val_oracle_head} "
                    f"--batch_size {args.batch_size} --val_iterations {args.val_iterations} "
                    f"--seed {args.seed} --n_mc {args.val_oracle_n_mc}"
                    + (" --allow_unfiltered_oracle" if args.allow_unfiltered_oracle else "")
                    + f" --out {args.val_oracle_file}`"
                )
        else:
            print("# val oracle: skipped")
        if args.resume_full and record_hashes:
            print(
                f"# resume: yes, --force_resume (hashes written to {hashes_file})"
            )
        elif args.resume_full:
            print(f"# resume: yes (configs match {hashes_file})")
        elif args.auto_resume:
            print(f"# resume: no (fresh run; hashes written to {hashes_file})")
        print(
            "# train:"
            f" optimizer={args.optimizer}"
            f" lr={args.learning_rate}"
            f" schedule={args.lr_schedule}"
            f" batch_size={args.batch_size}"
            f" iters_per_epoch={args.iterations_per_epoch}"
            f" epochs={args.epochs}"
            f" amp_bf16={args.amp_bf16}"
            f" device={args.device}"
            f" seed={args.seed}"
        )
        return True

    if args.dataset_config and train_data_fp == "missing":
        raise FileNotFoundError(
            "ABORT: no simulated training data for "
            f"{args.dataset_config}; generate it first with generate_data.sh"
        )

    if val_oracle_path is not None and not val_oracle_path.is_file():
        from CITNP.evaluation.__main__ import main as eval_main

        val_oracle_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_vo = val_oracle_path.with_name(
            f"{val_oracle_path.name}.tmp.{os.getpid()}"
        )
        vo_argv = [
            "val-oracle",
            "--data_config",
            str(args.data_config),
            "--prediction_head",
            val_oracle_head,
            "--batch_size",
            str(args.batch_size),
            "--val_iterations",
            str(args.val_iterations),
            "--seed",
            str(args.seed),
            "--n_mc",
            str(args.val_oracle_n_mc),
            "--out",
            str(tmp_vo),
        ]
        if not args.normalise:
            vo_argv.append("--no_normalise")
        if not getattr(args, "mean_loss_across_samples", True):
            vo_argv.append("--sum_loss_across_samples")
        if args.same_numregimes_per_batch:
            vo_argv.append("--same_numregimes_per_batch")
        if args.dataset_config:
            vo_argv.extend(["--dataset_config", str(args.dataset_config)])
            if args.data_root:
                vo_argv.extend(["--data_root", str(args.data_root)])
        if args.val_oracle_max_batches is not None:
            vo_argv.extend(["--max_batches", str(args.val_oracle_max_batches)])
        if args.allow_unfiltered_oracle:
            vo_argv.append("--allow_unfiltered_oracle")
        eval_main(vo_argv)
        os.replace(tmp_vo, val_oracle_path)

    if record_hashes:
        hashes_file.parent.mkdir(parents=True, exist_ok=True)
        hashes_file.write_text(want_hashes + "\n")

    return False


def apply_model_config(args: argparse.Namespace) -> None:
    """Apply the --model_config YAML onto args with standard precedence:
    explicit CLI flags > YAML > defaults, except that a selection key given in
    both places with different values raises ValueError. The YAML is read with
    everything it inherits through `extends` (CITNP/utils/config_files.py)."""
    if not args.model_config:
        return
    cfg = load_config_mapping(args.model_config)
    cli_explicit: set[str] = set(getattr(args, "_cli_explicit", ()))
    for k, v in cfg.items():
        if k not in MODEL_KEYS:
            raise ValueError(f"Unknown model_config key {k!r}")
        current = getattr(args, k, None)
        if k in SELECTION_KEYS and current is not None and current != v:
            raise ValueError(
                f"{k}={current!r} on the command line contradicts "
                f"{k}={v!r} in {args.model_config}"
            )
        if k in cli_explicit:
            continue
        setattr(args, k, v)


def restore_full_state(trainer, path) -> None:
    """Continue a run from the checkpoint `path` (saved by CheckpointCallback):
    strict model weights, optimiser and scheduler state, global step, epoch and
    best validation loss. Only epoch-boundary checkpoints (last_model.pt) can be
    resumed: a mid-epoch step_N.pt would repeat part of an epoch."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = int(state["global_step"])
    if step % trainer.steps_per_epoch:
        raise ValueError(
            f"{path} was saved mid-epoch (step {step}, {trainer.steps_per_epoch} "
            "steps per epoch); resume from an epoch-boundary checkpoint such as "
            "last_model.pt"
        )
    trainer.model.load_state_dict(state["model_state_dict"])  # strict
    # Optimiser state is cast to the parameters' device at load time, so move
    # the model first. Preserve initial_lr across load_state_dict so older
    # checkpoints (saved before initial_lr existed) keep their base LRs.
    trainer.model.to(trainer.device)
    fallback_initial_lrs = [
        float(g.get("initial_lr", g["lr"]))
        for g in trainer.optimizer.param_groups
    ]
    trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
    for g, base in zip(trainer.optimizer.param_groups, fallback_initial_lrs):
        g.setdefault("initial_lr", base)
    if trainer.scheduler is not None and state.get("scheduler_state_dict"):
        trainer.scheduler.load_state_dict(state["scheduler_state_dict"])
    trainer.global_step = step
    trainer.current_epoch = step // trainer.steps_per_epoch
    for cb in trainer.callbacks:
        if isinstance(cb, CheckpointCallback) and "best_val_loss" in state:
            cb.best_val_loss = float(state["best_val_loss"])
    print(
        f"Resumed from {path}: step {step}, continuing at epoch {trainer.current_epoch}"
    )


def streaming_evaluation_dataset(
    args: argparse.Namespace, data_cfg: MixedRegimeConfig, split: str
) -> MixedRegimeTaskDataset:
    """Validation ("val") or test dataset generated on the fly.

    --same_numregimes_per_batch applies to validation only; test batches keep
    the prior's per-task number of regimes."""
    iterations = args.val_iterations if split == "val" else args.test_iterations
    return MixedRegimeTaskDataset(
        data_cfg,
        args.batch_size,
        base_seed=args.seed,
        split=split,
        iterations_per_epoch=iterations,
        fresh_each_epoch=False,
        same_numregimes_per_batch=(
            split == "val" and args.same_numregimes_per_batch
        ),
    )


def _json_round_trip(value):
    return json.loads(json.dumps(value))


def check_presimulated_data(
    args: argparse.Namespace,
    data_cfg: MixedRegimeConfig,
    dataset_config: PresimulatedDatasetConfig,
) -> dict[str, Path]:
    """Directories of the dataset's splits that exist on disk, keyed by split
    name ("train", "validation", "test"). Raises if the training split is
    missing, if any directory was written for another prior than `data_cfg`,
    if two directories share tasks, if the shape groups do not split into
    whole batches, or if --same_numregimes_per_batch is set but the
    validation chunks were written without it (validation needs whole batches
    and an exact length, which bucketing by R at load time cannot give)."""
    if "train" not in dataset_config.splits:
        raise ValueError(f"{args.dataset_config} has no train split")
    # --data_config and the dataset's prior must be the same prior: the loaded
    # configs are compared, so comments and formatting do not matter.
    prior = load_config(prior_config_path(dataset_config))
    if dataclasses.asdict(prior) != dataclasses.asdict(data_cfg):
        raise ValueError(
            f"--data_config {args.data_config} differs from the prior "
            f"{dataset_config.prior_config} of {args.dataset_config}"
        )
    if dataset_config.tasks_per_shape_group % args.batch_size:
        raise ValueError(
            f"tasks_per_shape_group={dataset_config.tasks_per_shape_group} is "
            f"not a multiple of --batch_size={args.batch_size}"
        )
    data_root = resolve_data_root(args.data_root)
    expected_prior = _json_round_trip(dataclasses.asdict(data_cfg))
    directories: dict[str, Path] = {}
    for split in dataset_config.splits:
        directory = split_directory(dataset_config, data_root, split)
        stored_path = directory / "config.json"
        if not stored_path.is_file():
            if split == "train":
                raise FileNotFoundError(
                    f"No simulated training data: {stored_path} is missing "
                    "(generate it with generate_presimulated_data.sh)"
                )
            continue  # evaluation split not generated: falls back to streaming
        with open(stored_path) as f:
            stored = json.load(f)
        if with_config_defaults(stored["config"]) != expected_prior:
            raise ValueError(
                f"{directory} was generated from a different prior than "
                f"--data_config {args.data_config}"
            )
        if (
            split == "validation"
            and args.same_numregimes_per_batch
            and not stored.get("same_numregimes_per_batch", False)
        ):
            raise ValueError(
                f"--same_numregimes_per_batch: the validation chunks in "
                f"{directory} were written without the flag, so they cannot "
                "be split into whole batches with one number of regimes each; "
                "regenerate that directory with --same_numregimes_per_batch "
                "(create_mixed_regime_chunks.py, or "
                "SAME_NUMREGIMES_PER_BATCH=1 generate_presimulated_data.sh)"
            )
        directories[split] = directory
    assert_disjoint_splits(*(str(d) for d in directories.values()))
    return directories


def build_chunk_datasets(
    args: argparse.Namespace,
    data_cfg: MixedRegimeConfig,
    dataset_config: PresimulatedDatasetConfig,
    directories: dict[str, Path],
):
    """(train, validation, test) datasets: chunk files where the split was
    generated, otherwise (validation / test only) the streaming dataset."""
    train_ds = MixedRegimeChunkDataset(
        str(directories["train"]),
        args.batch_size,
        shuffle=True,
        seed=args.seed,
        iterations_per_epoch=args.iterations_per_epoch,
        num_workers=args.num_workers,
        same_numregimes_per_batch=args.same_numregimes_per_batch,
    )
    unique_tasks = dataset_config.splits["train"].num_tasks
    consumed = args.epochs * args.iterations_per_epoch * args.batch_size
    print(
        f"train: chunk files in {directories['train']}, "
        f"{args.iterations_per_epoch} batches per epoch"
    )
    print(
        f"Unique training tasks: {unique_tasks}; tasks this run consumes "
        f"(epochs x iterations_per_epoch x batch_size): {consumed}; "
        f"implied passes over the data: {consumed / unique_tasks:.2f}"
    )
    evaluation = {}
    for split, generator_split in (("validation", "val"), ("test", "test")):
        if split in directories:
            ds = MixedRegimeChunkDataset(
                str(directories[split]),
                args.batch_size,
                shuffle=False,
                seed=args.seed,
                num_workers=args.num_workers,
                same_numregimes_per_batch=(
                    split == "validation" and args.same_numregimes_per_batch
                ),
            )
            print(
                f"{split}: chunk files in {directories[split]}, {len(ds)} "
                "batches (--val_iterations / --test_iterations are ignored)"
            )
        else:
            ds = streaming_evaluation_dataset(args, data_cfg, generator_split)
            print(f"{split}: generated on the fly, {len(ds)} batches")
        evaluation[split] = ds
    return train_ds, evaluation["validation"], evaluation["test"]


def record_presimulated_data(
    args: argparse.Namespace, directories: dict[str, Path], model_save_dir: Path
) -> None:
    """Write dataset_config, split directories and the fingerprints of their
    config.json files next to resolved_model_config.yaml."""
    record = {
        "dataset_config": str(args.dataset_config),
        "dataset_config_fingerprint": file_fingerprint(args.dataset_config),
        "splits": {
            split: {
                "directory": str(directory),
                "config_json_fingerprint": file_fingerprint(
                    directory / "config.json"
                ),
            }
            for split, directory in directories.items()
        },
    }
    with open(model_save_dir / "presimulated_data.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)


def build_trainer(args: argparse.Namespace, data_cfg: MixedRegimeConfig):
    """Datasets, model, configs and callbacks; returns (trainer, model_config)."""
    if data_cfg.qry_mode != "grouped":
        raise ValueError("mixed_train needs a data config with qry_mode: grouped")
    apply_train_config(args)
    apply_model_config(args)

    chunk_directories: dict[str, Path] = {}
    if args.dataset_config:
        dataset_config = load_presimulated_dataset_config(args.dataset_config)
        chunk_directories = check_presimulated_data(
            args, data_cfg, dataset_config
        )
        train_ds, val_ds, test_ds = build_chunk_datasets(
            args, data_cfg, dataset_config, chunk_directories
        )
    else:
        train_ds = MixedRegimeTaskDataset(
            data_cfg,
            args.batch_size,
            base_seed=args.seed,
            split="train",
            iterations_per_epoch=args.iterations_per_epoch,
            same_numregimes_per_batch=args.same_numregimes_per_batch,
        )
        # Validation / test repeat the same tasks on every pass.
        val_ds, test_ds = (
            streaming_evaluation_dataset(args, data_cfg, split)
            for split in ("val", "test")
        )

    # AMP requires FP32 master weights; default_args.py defaults --dtype to
    # bfloat16, so promote to float32 unless the caller explicitly passed --dtype.
    if args.amp_bf16 and "dtype" not in getattr(args, "_cli_explicit", ()):
        args.dtype = "float32"

    model_cls, encoding, model_config = build_model_config(
        vars(args),
        device=args.device,
        num_nodes=max(data_cfg.num_variables),
        dtype=args.dtype,
        validate_encoding=True,
        init_from_upstream=args.init_from_upstream,
        init_from_r1=args.init_from_r1,
    )
    is_joint = getattr(model_cls, "prediction_head", "marginal") == "joint"
    is_layerwise = is_layerwise_class(model_cls)
    model = model_cls(model_config)
    print(f"Intervention encoding: {encoding} (model class {model_cls.__name__})")
    if args.init_from_upstream:
        load_upstream_checkpoint(model, args.init_from_upstream)
    if args.init_from_r1:
        load_r1_checkpoint(model, args.init_from_r1)
        print(f"Warm-started from R1 checkpoint {args.init_from_r1}")
    if args.fine_tune_from and args.resume_full:
        raise ValueError(
            "--fine_tune_from (weights only) and --resume_full are exclusive"
        )
    if args.resume_full and not Path(args.resume_full).is_file():
        raise FileNotFoundError(args.resume_full)
    if args.fine_tune_from:
        if not Path(args.fine_tune_from).is_file():
            raise FileNotFoundError(args.fine_tune_from)
        state = torch.load(
            args.fine_tune_from, map_location="cpu", weights_only=False
        )
        model.load_state_dict(state.get("model_state_dict", state))  # strict
        print(f"Loaded weights from {args.fine_tune_from}")

    results_path = (
        Path.cwd() if args.results_path is None else Path(args.results_path)
    )
    model_save_dir = results_path / "results" / f"{args.run_name}"
    model_save_dir.parent.mkdir(parents=True, exist_ok=True)
    # Don't allow to override models; only --resume_full continues in place.
    resuming_here = bool(args.resume_full) and (
        Path(args.resume_full).resolve().parent == model_save_dir.resolve()
    )
    model_save_dir.mkdir(parents=False, exist_ok=resuming_here)

    resolved = {
        k: getattr(args, k)
        for k in MODEL_KEYS
        if k not in SELECTION_KEYS and getattr(args, k, None) is not None
    }
    resolved["model_class"] = model_cls.__name__
    resolved["scale_conditioning"] = args.scale_conditioning or "none"
    if is_layerwise:
        resolved["share_intervention_encoder"] = (
            model_config.share_intervention_encoder
        )
    if encoding in INTERVENTION_ENCODINGS:
        resolved["intervention_encoding"] = encoding
    # Only joint runs record the head, so marginal runs' files are unchanged.
    if is_joint:
        resolved["prediction_head"] = "joint"
        for k in JOINT_CONFIG_KEYS:
            resolved[k] = getattr(model_config, k)
    # Model keys only (all in MODEL_KEYS), so the file can be passed back as
    # --model_config; run-level data options go to their own file.
    with open(model_save_dir / "resolved_model_config.yaml", "w") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)

    # Save run-level data options (e.g. same_numregimes_per_batch).
    with open(model_save_dir / RESOLVED_DATA_OPTIONS_FILE, "w") as f:
        yaml.safe_dump(resolved_data_options(args), f, sort_keys=False)

    # Save the fully resolved data configuration after YAML inheritance
    # and dataclass defaults have been applied.
    with open(model_save_dir / "resolved_data_config.yaml", "w") as f:
        yaml.safe_dump(
            _json_round_trip(config_mapping(data_cfg)), f, sort_keys=False
        )

    if args.dataset_config:
        record_presimulated_data(args, chunk_directories, model_save_dir)

    if args.muon_lr is not None and args.optimizer != "muon":
        raise ValueError("--muon_lr only applies when --optimizer muon")
    if args.muon_lr is not None and not args.muon_lr > 0:
        raise ValueError(f"--muon_lr must be > 0, got {args.muon_lr}")
    if not 0.0 <= args.muon_momentum < 1.0:
        raise ValueError(
            f"--muon_momentum must be in [0, 1), got {args.muon_momentum}"
        )
    if args.weight_decay is not None and args.weight_decay < 0.0:
        raise ValueError(f"--weight_decay must be >= 0, got {args.weight_decay}")
    optimizer = build_optimizer(
        model,
        optimizer_name=args.optimizer,
        learning_rate=args.learning_rate,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        weight_decay=args.weight_decay,
    )
    resolved_optimizer = {
        "optimizer": args.optimizer,
        "learning_rate": float(args.learning_rate),
        "lr_schedule": args.lr_schedule,
        "lr_warmup_ratio": float(args.lr_warmup_ratio),
        "amp_bf16": bool(args.amp_bf16),
        "groups": [
            {
                "name": g.get("name", f"group{i}"),
                "initial_lr": float(g["initial_lr"]),
                "weight_decay": float(g.get("weight_decay", 0.0)),
                **(
                    {
                        "use_muon": bool(g["use_muon"]),
                        **(
                            {
                                "momentum": float(g["momentum"]),
                                "ns_steps": int(g["ns_steps"]),
                                "adjust_lr_fn": str(g["adjust_lr_fn"]),
                            }
                            if g["use_muon"]
                            else {}
                        ),
                    }
                    if "use_muon" in g
                    else {}
                ),
            }
            for i, g in enumerate(optimizer.param_groups)
        ],
    }
    with open(model_save_dir / "resolved_optimizer_config.yaml", "w") as f:
        yaml.safe_dump(resolved_optimizer, f, sort_keys=False)

    resolved_train = resolved_train_config(args)
    with open(model_save_dir / RESOLVED_TRAIN_CONFIG_FILE, "w") as f:
        yaml.safe_dump(resolved_train, f, sort_keys=False)

    checkpoint_metadata = {
        "model_config": resolved,
        "num_nodes": int(model_config.num_nodes),
        "data_config": _json_round_trip(config_mapping(data_cfg)),
        "data_options": resolved_data_options(args),
        "train_config": resolved_train,
        "optimizer_config": resolved_optimizer,
    }
    ft_source = args.fine_tune_from or getattr(args, "_fine_tune_source", None)
    if ft_source:
        checkpoint_metadata["fine_tune_from"] = str(ft_source)

    dataconfig, optimizerconfig, trainingconfig, loggingconfig = (
        convert_trainerdict_to_config(
            {
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "use_wandb": not args.no_wandb,
                "lr_warmup_ratio": args.lr_warmup_ratio,
                "num_workers": args.num_workers,
                "save_dir": model_save_dir,
                # Unused by the mixed trainer (batches come pre-collated).
                "cntxt_split": [0.05, 0.75],
                "sample_size": 0,
                "log_step": args.log_step,
                "save_checkpoint_every_n_steps": args.save_checkpoint_every_n_steps,
                "normalise": args.normalise,
                "train_dtype": args.dtype,
                "eval_dtype": "float32",
                "pin_memory": True,
                "learning_rate": args.learning_rate,
                "optimizer": optimizer,
                "gradient_clip_val": 1.0,
                "device": args.device,
                # Upstream's validation plots expect upstream tuple batches.
                "plot_validation_samples": False,
                "num_validation_plots": 0,
            }
        )
    )

    callbacks = [
        WandbLoggingCallback(
        entity_name=os.environ.get(
            "WANDB_ENTITY", args.entity_name
    	),
    	project_name=os.environ.get(
            "WANDB_PROJECT", "meta_causal_inference"
    	),
    	run_name=args.run_name,
    	log_config=loggingconfig,
    	optim_config=optimizerconfig,
    	data_config=dataconfig,
    	model_config=model_config,
    	train_config=trainingconfig,
    ),
        ProgressBarCallback(),
        CheckpointCallback(
            log_config=loggingconfig,
            metadata=checkpoint_metadata,
        ),
        (
            CosineLRCallback(args.learning_rate, args.lr_warmup_ratio)
            if args.lr_schedule == "cosine"
            else LRSchedulerCallback(optim_config=optimizerconfig)
        ),
        # Fresh training tasks every epoch (also with non-persistent workers).
        SetEpochCallback([train_ds]),
        TrainStatsCallback(
            every=args.log_step, clip_val=trainingconfig.gradient_clip_val
        ),
        ValStatsCallback(args.val_oracle_file),
    ]

    trainer = MixedContextTrainer(
        train_dataset=train_ds,
        validation_dataset=val_ds,
        test_dataset=test_ds,
        model=model,
        dataconfig=dataconfig,
        trainingconfig=trainingconfig,
        optimizerconfig=optimizerconfig,
        loggingconfig=loggingconfig,
        callbacks=callbacks,
        seed=args.seed,
        amp_bf16=args.amp_bf16,
    )
    if args.amp_bf16:
        print(
            "AMP: bfloat16 autocast enabled (FP32 master weights/optimiser, "
            "FP32 head outputs, FP64 joint loss, FP32 eval)"
        )
    if args.resume_full:
        restore_full_state(trainer, args.resume_full)
    return trainer, model_config


def main(args: argparse.Namespace):
    apply_train_config(args)
    apply_model_config(args)
    if args.debug:
        args = overwrite_debug_args(args)
    if args.auto_resume or args.val_oracle or args.dry_run:
        if prepare_managed_run(args):
            return None, None
    if args.run_name is None:
        args.run_name = _generate_experiment_name()
    set_seed(args.seed)
    data_cfg = load_config(args.data_config)
    trainer, _ = build_trainer(args, data_cfg)
    trainer.train()
    test_stats = trainer.test()
    print(test_stats)
    return trainer, test_stats


if __name__ == "__main__":
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.distributions.Distribution.set_default_validate_args(False)
    main(parse_args())
