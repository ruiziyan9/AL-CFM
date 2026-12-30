"""
Mixed-regime task generator.

Each task is one SCM (graph + mechanisms) and one randomly sampled design. The
context mixes an (optional) observational regime with several single-node
interventional regimes from the same SCM; query rows each carry their own
(single-node or empty) intervention and all their non-intervened cells are
prediction targets.

Pipeline for one task (`generate_task`):
    1. seed `random`, `np.random` and `torch` from the task key (`make_key`);
    2. sample D, a DAG (`sample_graph`) and a design (`sample_design`);
    3. instantiate the mechanisms of the chosen function family;
    4. stack [reference | context regimes | queries] rows into one buffer and
       generate every node in topological order with one mechanism call;
    5. randomly permute the variables, drop the reference rows and shuffle the
       context rows.

Invariant: every node's mechanism is called EXACTLY ONCE per task, on all rows
(reference, context and query) stacked together. Mechanisms in
`functions_generator.py` are not fixed functions (GPs draw a fresh joint sample,
some linear families resample weights per call), so splitting the evaluation
would break the "same SCM" guarantee.

Example:
    cfg = MixedRegimeConfig(
        function_generator="linearnonidentifiable",
        num_variables=[2, 3, 4, 5],
        graph_type=["ER"],
        graph_degrees={2: [0, 1], 3: [1, 2, 3], 4: [1, 2, 4], 5: [2, 4, 6]},
    )
    task = generate_task(cfg, seed=0)               # one unpadded Task
    batch = collate_tasks([generate_task(cfg, s) for s in range(8)])

See MIXED_REGIME_README.md for the config fields and the batch contract.
"""

import dataclasses
import glob
import json
import math
import os
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.utils.data import IterableDataset

from CITNP.datasets.causal_graph_generator import generate_synthetic_dag
from CITNP.datasets.functions_generator import (
    GPFunctionGenerator,
    LinearFixedStdFunctionGenerator,
    LinearIWFunctionGenerator,
    LinearNIGFunctionGenerator,
    LinearNIGLegacyFunctionGenerator,
    LinearNonIdentifiableFunctionGenerator,
    NeuralGPLVMFunctionGenerator,
    NeuralNetFunctionGenerator,
    NeuralSimpleGPFunctionGenerator,
    NonlinearSCMFunctionGenerator,
    ResNeuralFunctionGenerator,
    ResNeuralGPLVMFunctionGenerator,
    SimpleGPFunctionGenerator,
    SimpleGPLVMFunctionGenerator,
    SinusoidFunctionGenerator,
    UniformLinearFunctionGenerator,
)
from CITNP.datasets.motifs import MOTIF_CLASSES, motif_dags, validate_motif_probs
from CITNP.datasets.nonlinear_scm_prior import (
    NonlinearPriorConfig,
    simulate_nonlinear_scm_task,
)
from CITNP.datasets.scm_filter import SCMFilter, draw_filtered
from CITNP.datasets.linear_gaussian_prior import (
    LinearGaussianPrior,
    is_legacy_key,
    is_linear_gaussian,
)

# Same registry as BaseInterventionDatasetGenerator.__init__ (kept in sync by hand).
REGISTRY: dict[str, type[Any]] = {
    "gp": GPFunctionGenerator,
    "sinusoid": SinusoidFunctionGenerator,
    "neuralnet": NeuralNetFunctionGenerator,
    "simplegp": SimpleGPFunctionGenerator,
    "simplegplvm": SimpleGPLVMFunctionGenerator,
    "uniformlinear": UniformLinearFunctionGenerator,
    "linearfixedstd": LinearFixedStdFunctionGenerator,
    "linear_iw": LinearIWFunctionGenerator,
    "linear_nig": LinearNIGFunctionGenerator,
    "linear_nig_legacy": LinearNIGLegacyFunctionGenerator,
    # Deprecated alias of linear_nig_legacy (warns once per process).
    "linearnonidentifiable": LinearNonIdentifiableFunctionGenerator,
    "neuralgplvm": NeuralGPLVMFunctionGenerator,
    "neuralsimplegp": NeuralSimpleGPFunctionGenerator,
    "nonlinear_scm": NonlinearSCMFunctionGenerator,
    "resnet": ResNeuralFunctionGenerator,
    "resnetgplvm": ResNeuralGPLVMFunctionGenerator,
}

# Families whose mechanisms build an [N, N] kernel matrix (O(N^3) sampling).
GP_FAMILIES = {
    "gp",
    "simplegp",
    "simplegplvm",
    "neuralgplvm",
    "neuralsimplegp",
    "resnetgplvm",
}

# Families whose mechanisms never call th.cuda.is_available() (checked against
# functions_generator.py): they always run on the CPU.
CPU_ONLY_FAMILIES = {
    "resnet",
    "linearfixedstd",
    "linearnonidentifiable",
    "linear_nig_legacy",
    "linear_nig",
    "linear_iw",
    "nonlinear_scm",
    "uniformlinear",
    "sinusoid",
}

# Diagnostic counter of rejected task attempts by reason (see
# prior_diagnostics.resample); read-only, never changes the generated tasks.
RESAMPLE_COUNTS = {"nonfinite": 0, "too_large": 0}

# Query row types, in the order used by `MixedRegimeConfig.qry_type_probs`.
QRY_TYPES = ("seen", "unseen", "empty")

# --------------------------------------------------------------------------- #
# Seeding
#
# Every task is identified by a fixed-length key
#     (source, split_id, base_seed, i1, i2, i3)
# and all RNG states are derived from it with np.random.SeedSequence, which
# hashes the whole key. Different keys give unrelated streams, so splits,
# base seeds, epochs, workers and sources can never share tasks (unlike
# additive seed offsets, where base seeds 0 and 1 overlap almost entirely).
# --------------------------------------------------------------------------- #

SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
# First element of every key: where the task comes from (domain separation).
SOURCE_ADHOC, SOURCE_CHUNK, SOURCE_STREAM, SOURCE_STREAM_D = 0, 1, 2, 3


def make_key(
    source: int,
    split_id: int,
    base_seed: int,
    i1: int = 0,
    i2: int = 0,
    i3: int = 0,
) -> tuple[int, ...]:
    """Fixed-length (6) task key. All entries must be non-negative ints.

    Conventions:
        SOURCE_ADHOC:    (0, 0, base_seed, i, 0, 0)   tests, diagnostics, int seeds
        SOURCE_CHUNK:    (1, split, base_seed, global_task_index, 0, 0)
        SOURCE_STREAM:   (2, split, base_seed, epoch, worker_id, counter)
        SOURCE_STREAM_D: (3, split, base_seed, epoch, worker_id, batch_idx)
    """
    key = (source, split_id, base_seed, i1, i2, i3)
    for k in key:
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError(
                f"Seed key entries must be non-negative ints, got {key}"
            )
    return tuple(int(k) for k in key)


def _seed_all(key: tuple[int, ...]) -> None:
    """Seed python `random` (igraph), np.random (legacy global) and torch from a key."""
    words = np.random.SeedSequence(list(key)).generate_state(6, dtype=np.uint32)
    np.random.seed(words[:4])  # 128-bit legacy seed
    torch.manual_seed((int(words[4]) << 32) | int(words[5]))  # 64-bit
    random.seed(int.from_bytes(words.tobytes(), "little"))


# Config fields added after pre-simulated datasets were first written, with
# the value that reproduces the earlier behaviour. A stored config.json without
# one of these keys is read as having that value.
CONFIG_FIELD_DEFAULTS: dict[str, Any] = {
    "scm_filter": None,
    "nonlinear_prior": None,
    "heldout_treatment_prob": 0.0,
    "heldout_other_regimes": [2, 4],
    "heldout_rows_per_regime": [10, 75],
    "p_clustered_do": 0.0,
    "clustered_do_batch_size": [2, 6],
    "n_ctx_dist": "uniform",
    "p_al_rollout": 0.0,
    "al_rollout_batch_size": [3, 20],
    "al_rollout_p_boundary": 0.0,
    "al_rollout_do_bimodal": None,
}


def with_config_defaults(stored_config: dict) -> dict:
    """A config dict from a stored config.json, with fields added since it
    was written filled in with their earlier-behaviour values."""
    return {**CONFIG_FIELD_DEFAULTS, **stored_config}


HELDOUT_TREATMENT_FIELDS = (
    "heldout_treatment_prob",
    "heldout_other_regimes",
    "heldout_rows_per_regime",
)
CLUSTERED_DO_FIELDS = (
    "p_clustered_do",
    "clustered_do_batch_size",
)
AL_ROLLOUT_FIELDS = (
    "p_al_rollout",
    "al_rollout_batch_size",
    "al_rollout_p_boundary",
    "al_rollout_do_bimodal",
)


def config_mapping(cfg: "MixedRegimeConfig") -> dict:
    """`dataclasses.asdict(cfg)` for writing to a file. Optional-feature
    fields are left out when disabled (0), so a config that does not use the
    option is written exactly as before the option existed and code from before
    it can still read the file; `with_config_defaults` restores them on
    reading."""
    out = dataclasses.asdict(cfg)
    if cfg.nonlinear_prior is None:
        out.pop("nonlinear_prior")
    if not cfg.heldout_treatment_prob:
        for name in HELDOUT_TREATMENT_FIELDS:
            out.pop(name)
    if not cfg.p_clustered_do:
        for name in CLUSTERED_DO_FIELDS:
            out.pop(name)
    if cfg.n_ctx_dist == "uniform":
        out.pop("n_ctx_dist")
    if not cfg.p_al_rollout:
        for name in AL_ROLLOUT_FIELDS:
            out.pop(name)
    elif cfg.al_rollout_do_bimodal is None:
        out.pop("al_rollout_do_bimodal")
    return out


def assert_disjoint_splits(*chunk_dirs: str) -> None:
    """Raise if two chunk directories could contain the same tasks.

    Reads config.json in each directory. Two directories conflict if they have
    the same split_id AND the same base_seed (then their keys overlap).
    """
    seen: dict[tuple[int, int], str] = {}
    for d in chunk_dirs:
        path = os.path.join(d, "config.json")
        with open(path) as f:
            info = json.load(f)
        if "split_id" not in info:
            raise ValueError(
                f"{path} has no split_id: chunks predate key-based seeding "
                "and must be regenerated"
            )
        sig = (int(info["split_id"]), int(info["base_seed"]))
        if sig in seen:
            raise ValueError(
                f"{seen[sig]} and {d} share split_id={sig[0]} and "
                f"base_seed={sig[1]}, so they contain the same tasks"
            )
        seen[sig] = d


@dataclass
class MixedRegimeConfig:
    """Prior over SCMs and designs. All fields are listed in the README.

    Args:
    ----------
    function_generator : str
        Mechanism family, a key of `REGISTRY`.

    num_variables : list[int]
        D is sampled uniformly from this list for each task.

    graph_type : list[str]
        Graph types passed to `generate_synthetic_dag` ("ER", "SF", "BP", "FC").

    graph_degrees : list[int] | dict[int, list[int]]
        Expected number of EDGES (s0), either one list for all D or a dict
        keyed by D.

    normalise : bool
        Standardise every variable with statistics of the hidden reference
        rows. Set False for oracle-matched families.

    n_ref : int
        Number of hidden observational reference rows.

    p_obs, k_max, p_geom :
        P(context has an observational regime); max number of interventional
        regimes (capped at D); P(K=k) ∝ (1 - p_geom)^k.

    n_ctx_range, dirichlet_alpha_range :
        the range of how many context rows to generate, including obs and int regimes
        Total context rows ~ U{n_ctx_range}; split across regimes with a
        Dirichlet(alpha) whose alpha is log-uniform on the range.

    do_scale_range, p_wide_do, wide_do_range :
        Do-values are N(0, s^2) with s ~ U(do_scale_range), or with probability
        p_wide_do Uniform(-w, w) with w ~ U(wide_do_range).

    n_qry, qry_type_probs :
        Query rows per task and weights of the (seen, unseen, empty) types.

    max_total_rows_gp : int
        Upper bound on total rows for GP families.

    max_resample_attempts : int
        Retries when a task contains NaN/inf (or values above max_abs_value)
        before raising.

    max_abs_value : float
        Resample a task if any generated value (reference, context or query)
        exceeds this in absolute value.

    qry_mode : str
        "per_row" (default): every query row has its own target set (seen,
        unseen or empty), as before. "grouped": each task has G question
        groups; group g is a contiguous block of n_qry // G query rows that
        all intervene on the same single treatment T_g (distinct across
        groups). The "empty" type is not used in grouped mode (upstream's
        role embedding needs a treatment), so qry_type_probs[2] is ignored.

    qry_groups : list[int]
        Allowed numbers of groups G (grouped mode only). Each must divide n_qry
        and be <= min(num_variables).
    """

    function_generator: str
    num_variables: list[int]
    graph_type: list[str]
    # Expected number of EDGES passed to generate_synthetic_dag as s0 (same
    # convention as the original repo). Either a list or a dict keyed by D.
    graph_degrees: list[int] | dict[int, list[int]]
    normalise: bool = True
    n_ref: int = 256
    p_obs: float = 0.85
    # Minimum number of observational rows per task. When > 0, every task has
    # an observational regime (p_obs is ignored) with at least this many rows,
    # so per-task normalisation can always use observational statistics.
    n_obs_min: int = 10
    k_max: int = 4
    p_geom: float = 0.5
    n_ctx_range: tuple[int, int] = (64, 1024)
    dirichlet_alpha_range: tuple[float, float] = (0.3, 3.0)
    do_scale_range: tuple[float, float] = (0.5, 3.0)
    p_wide_do: float = 0.1
    wide_do_range: tuple[float, float] = (3.0, 6.0)
    n_qry: int = 128
    # Weights for the (seen, unseen, empty) query row types. Mostly
    # interventional: interventional prediction is the main target.
    qry_type_probs: tuple[float, float, float] = (0.45, 0.45, 0.10)
    max_total_rows_gp: int = 2048
    # Retries when a task is non-finite or exceeds max_abs_value.
    max_resample_attempts: int = 10
    # Keeps values far below the float32 max, so the final cast cannot overflow.
    max_abs_value: float = 1e4
    # Query layout: "per_row" (default, unchanged) or "grouped".
    qry_mode: str = "per_row"
    # Allowed numbers of question groups G (grouped mode only).
    qry_groups: list[int] = field(default_factory=lambda: [1, 2, 3])
    # Edge-weight scale eta of linearnonidentifiable: w | s2 ~ N(0, eta * s2).
    # 1.0 is the original prior; the exact oracle must use the same value.
    weight_scale: float = 1.0
    # Edge-weight mean m of linearnonidentifiable: w | s2 ~ N(sign * m, eta * s2),
    # sign = +-1 with prob 1/2 per edge. 0.0 is the original prior; the exact
    # oracle must use the same value.
    weight_mean: float = 0.0
    # IG shape of root variances for linear_iw (default 2.5) and linear_nig
    # (default 2.5); non-roots get alpha0 + |pa| / 2. Unused by the legacy keys.
    alpha0: float | None = None
    # Class probabilities of graph_type [MOTIF3] (D = 3 only): keys empty, single,
    # chain, fork, collider, complete (see datasets/motifs.py); the graph is
    # uniform within its class. Required for MOTIF3, invalid otherwise.
    motif_probs: dict[str, float] | None = None
    # P(K = 0), i.e. observation-only contexts. None keeps the truncated
    # geometric over {0..k_cap}; otherwise K >= 1 follows its shape.
    p_k0: float | None = None
    # MEC-invariant rejection filter on the SCM parameters (linear_iw /
    # linear_nig, normalise: false); keys of `scm_filter.SCMFilter`. None (the
    # default) draws the parameters once, exactly as before.
    scm_filter: dict[str, Any] | None = None
    # Hyperparameters of the heterogeneous nonlinear / non-additive /
    # non-Gaussian SCM family (`function_generator: nonlinear_scm`); keys of
    # `nonlinear_scm_prior.NonlinearPriorConfig`. None for all other families.
    nonlinear_prior: dict[str, Any] | None = None
    # Held-out-treatment tasks (grouped qry_mode only): with this probability
    # a task's context has an observational regime and K ~ U{heldout_other_
    # regimes} interventional regimes of U{heldout_rows_per_regime} rows each,
    # none on its first question group's treatment T (`_heldout_treatment_
    # design`). 0.0 (the default) makes no extra draw, so every existing
    # config generates exactly the same tasks as before.
    heldout_treatment_prob: float = 0.0
    heldout_other_regimes: tuple[int, int] = (2, 4)
    heldout_rows_per_regime: tuple[int, int] = (10, 75)
    # Clustered/repeated context do-values (to match batched AL acquisitions):
    # with this probability per task, each interventional context regime is
    # partitioned into batches of size ~ U{clustered_do_batch_size} drawn around
    # distinct batch centres with small within-batch Gaussian jitter (e.g.,
    # 5 rows around do(X1=4), 4 rows around do(X1=-5), 3 rows around do(X4=5)),
    # with 30% weight on boundary-like centres inside the task's do_dist support.
    # 0.0 (the default) makes no extra draw, preserving existing tasks verbatim.
    p_clustered_do: float = 0.0
    clustered_do_batch_size: tuple[int, int] = (2, 6)
    # Distribution over `n_ctx_range`: "uniform" (default, unchanged),
    # "log_uniform" (p(n) proportional to 1/n), or "lognormal" (mild discrete
    # log-normal centred at the log-midpoint with sigma=0.60, favouring early
    # and mid AL contexts while retaining short and long tails).
    n_ctx_dist: str = "uniform"
    # Active-learning rollout design (`_al_rollout_design`): with probability
    # `p_al_rollout` per task, sample an initial observational dataset of
    # N0 rows from a mild discrete log-normal centred at 2 * n_obs_lo
    # (sigma=0.35, or LogUniform when n_obs_min == 0; n0 = n_ctx with K = 0
    # when n_ctx <= n_obs_lo), an actionable node subset I of size M peaking at
    # min(D, k_max) - 1, an episode batch size R from a mild discrete
    # log-normal on `al_rollout_batch_size`, and a Dirichlet node-preference
    # pi ~ Dir(alpha * 1_M) reusing `dirichlet_alpha_range`. Each rollout step
    # picks i_t ~ Cat(pi) with exact R-row do-value repeats inside [-w, w]
    # (w ~ U(wide_do_range)) drawn either from a clipped symmetric bimodal
    # normal (`al_rollout_do_bimodal = (c_mu, c_sigma)` relative to w) or
    # Uniform(-w, w) with optional `al_rollout_p_boundary`, naturally
    # truncating the final batch to fit `n_ctx`. 0.0 (the default) makes no
    # extra draw.
    p_al_rollout: float = 0.0
    al_rollout_batch_size: tuple[int, int] = (3, 20)
    al_rollout_p_boundary: float = 0.0
    al_rollout_do_bimodal: tuple[float, float] | None = None

    def __post_init__(self):
        """Validate the config and normalise types after JSON/YAML loading."""
        if self.function_generator not in REGISTRY:
            raise ValueError(
                f"{self.function_generator} is not a valid function generator. "
                f"Valid options are: {', '.join(REGISTRY)}."
            )
        self.num_variables = [int(d) for d in self.num_variables]
        self.graph_type = list(self.graph_type)
        # JSON/YAML round-trips turn int dict keys into strings.
        if isinstance(self.graph_degrees, dict):
            self.graph_degrees = {
                int(k): [int(v) for v in vs]
                for k, vs in self.graph_degrees.items()
            }
        else:
            self.graph_degrees = [int(v) for v in self.graph_degrees]
        # Config files give lists; keep tuples so configs compare/hash cleanly.
        self.n_ctx_range = tuple(self.n_ctx_range)  # type: ignore[assignment]
        self.dirichlet_alpha_range = tuple(self.dirichlet_alpha_range)  # type: ignore[assignment]
        self.do_scale_range = tuple(self.do_scale_range)  # type: ignore[assignment]
        self.wide_do_range = tuple(self.wide_do_range)  # type: ignore[assignment]
        try:
            self.qry_type_probs = tuple(float(p) for p in self.qry_type_probs)  # type: ignore[assignment]
        except ValueError as e:
            # YAML reads `1/3` as the string "1/3"; write 0.3333 instead.
            raise ValueError(
                f"qry_type_probs entries must be numbers, got "
                f"{self.qry_type_probs!r} (YAML reads 1/3 as a string)"
            ) from e
        if min(self.num_variables) < 1:
            raise ValueError("num_variables must be >= 1")
        # With no interventional regimes allowed, the context can only be
        # non-empty if the observational regime can be drawn.
        if self.k_max < 1 and self.p_obs <= 0:
            raise ValueError("p_obs > 0 is required when k_max < 1")
        if self.n_ref < 2 and self.normalise:
            raise ValueError("n_ref >= 2 is required when normalise=True")
        if len(self.qry_type_probs) != 3 or sum(self.qry_type_probs) <= 0:
            raise ValueError("qry_type_probs must be 3 non-negative weights")
        if not self.max_abs_value > 0:
            raise ValueError("max_abs_value must be > 0")
        if self.n_obs_min < 0:
            raise ValueError("n_obs_min must be >= 0")
        self.weight_mean = float(self.weight_mean)
        if not self.weight_mean >= 0:
            raise ValueError("weight_mean must be >= 0")
        if self.weight_mean != 0.0 and not is_linear_gaussian(
            self.function_generator
        ):
            raise ValueError(
                "weight_mean is only supported for linear-Gaussian families"
            )
        self.weight_scale = float(self.weight_scale)
        if not self.weight_scale > 0:
            raise ValueError("weight_scale must be > 0")
        if self.weight_scale != 1.0 and not is_linear_gaussian(
            self.function_generator
        ):
            raise ValueError(
                "weight_scale is only supported for linear-Gaussian families"
            )
        if self.alpha0 is not None:
            self.alpha0 = float(self.alpha0)
            if not self.alpha0 > 0:
                raise ValueError("alpha0 must be > 0")
            if is_legacy_key(self.function_generator) or not is_linear_gaussian(
                self.function_generator
            ):
                raise ValueError(
                    "alpha0 is only supported for linear_iw and linear_nig"
                )
        if is_linear_gaussian(self.function_generator):
            # Raises for an invalid combination (e.g. linear_iw with weight_scale != 1).
            LinearGaussianPrior.from_config(self)
        if self.scm_filter is not None:
            if self.function_generator not in ("linear_iw", "linear_nig"):
                raise ValueError(
                    "scm_filter is only supported for linear_iw and linear_nig"
                )
            if self.normalise:
                raise ValueError(
                    "scm_filter needs normalise: false (the filter tests the "
                    "raw-scale SCM, which reference standardisation changes)"
                )
            # Canonical form, so equal settings compare and hash equal.
            self.scm_filter = SCMFilter.from_mapping(self.scm_filter).to_mapping()
        if self.function_generator == "nonlinear_scm":
            if self.normalise:
                raise ValueError(
                    "nonlinear_scm needs normalise: false (mechanisms calibrate "
                    "their marginal scale internally on n_ref observational rows)"
                )
            if self.n_ref < 64:
                raise ValueError(
                    f"nonlinear_scm needs n_ref >= 64 for reference calibration, "
                    f"got {self.n_ref}"
                )
            self.nonlinear_prior = NonlinearPriorConfig.from_mapping(
                self.nonlinear_prior
            ).to_mapping()
        elif self.nonlinear_prior is not None:
            raise ValueError(
                "nonlinear_prior is only supported for function_generator: nonlinear_scm"
            )
        if self.p_k0 is not None:
            self.p_k0 = float(self.p_k0)
            if not 0.0 <= self.p_k0 < 1.0:
                raise ValueError("p_k0 must be in [0, 1)")
        is_motif = "MOTIF3" in self.graph_type
        if is_motif and (
            self.graph_type != ["MOTIF3"] or self.num_variables != [3]
        ):
            raise ValueError(
                "MOTIF3 needs graph_type: [MOTIF3] and num_variables: [3]"
            )
        if is_motif != (self.motif_probs is not None):
            raise ValueError("motif_probs is required for, and only for, MOTIF3")
        if self.motif_probs is not None:
            self.motif_probs = validate_motif_probs(self.motif_probs)
        if "ER_CC" in self.graph_type:
            degs = (
                [v for vs in self.graph_degrees.values() for v in vs]
                if isinstance(self.graph_degrees, dict)
                else self.graph_degrees
            )
            if min(degs) < 2 or min(self.num_variables) < 3:
                raise ValueError(
                    "ER_CC needs >= 2 edges and D >= 3 (a common cause)"
                )
        if self.n_ctx_dist not in ("uniform", "log_uniform", "lognormal"):
            raise ValueError(
                "n_ctx_dist must be 'uniform', 'log_uniform', or 'lognormal', "
                f"got {self.n_ctx_dist!r}"
            )
        if len(self.n_ctx_range) != 2 or not (
            1 <= int(self.n_ctx_range[0]) <= int(self.n_ctx_range[1])
        ):
            raise ValueError(
                f"n_ctx_range must be (lo, hi) with 1 <= lo <= hi, got "
                f"{self.n_ctx_range!r}"
            )
        # Validate AL-rollout fields before checking n_ctx_range[0], since
        # p_al_rollout > 0 allows n_ctx_range[0] down to max(1, n_obs_min)
        # (capping K <= n_ctx - n_obs_min so n_ctx == n_obs_min yields K = 0).
        self._validate_al_rollout()
        max_regimes = min(self.k_max, max(self.num_variables)) + 1
        if self.p_al_rollout > 0.0:
            min_n_ctx = max(1, self.n_obs_min)
            if self.n_ctx_range[0] < min_n_ctx:
                raise ValueError(
                    f"n_ctx_range[0]={self.n_ctx_range[0]} must be >= "
                    f"max(1, n_obs_min) = {min_n_ctx}"
                )
        elif self.n_ctx_range[0] < max_regimes + self.n_obs_min:
            raise ValueError(
                f"n_ctx_range[0]={self.n_ctx_range[0]} must be >= "
                f"min(k_max, max(num_variables)) + 1 + n_obs_min = "
                f"{max_regimes + self.n_obs_min}"
            )

        if self.qry_mode not in ("per_row", "grouped"):
            raise ValueError(
                f"qry_mode must be 'per_row' or 'grouped', got {self.qry_mode!r}"
            )
        self.qry_groups = [int(g) for g in self.qry_groups]
        if self.qry_mode == "grouped":
            self._validate_grouped()
        self._validate_heldout_treatment()
        self._validate_clustered_do()

    def _validate_al_rollout(self) -> None:
        """Checks of the AL-rollout fields."""
        self.p_al_rollout = float(self.p_al_rollout)
        self.al_rollout_batch_size = tuple(  # type: ignore[assignment]
            int(v) for v in self.al_rollout_batch_size
        )
        self.al_rollout_p_boundary = float(self.al_rollout_p_boundary)
        if self.al_rollout_do_bimodal is not None:
            self.al_rollout_do_bimodal = tuple(  # type: ignore[assignment]
                float(v) for v in self.al_rollout_do_bimodal
            )
            if len(self.al_rollout_do_bimodal) != 2:
                raise ValueError(
                    "al_rollout_do_bimodal must be (c_mu, c_sigma) or None"
                )
            c_mu, c_sig = self.al_rollout_do_bimodal
            if not (c_mu >= 0.0 and c_sig > 0.0):
                raise ValueError(
                    "al_rollout_do_bimodal must have c_mu >= 0 and c_sigma > 0"
                )
            if self.al_rollout_p_boundary > 0.0:
                raise ValueError(
                    "al_rollout_do_bimodal cannot be combined with "
                    "al_rollout_p_boundary > 0 (clipping already produces "
                    "the +-w boundary atom)"
                )
        if not 0.0 <= self.p_al_rollout <= 1.0:
            raise ValueError("p_al_rollout must be in [0, 1]")
        if len(self.al_rollout_batch_size) != 2:
            raise ValueError("al_rollout_batch_size must be (lo, hi)")
        lo, hi = self.al_rollout_batch_size
        if not 1 <= lo <= hi:
            raise ValueError(
                "al_rollout_batch_size must be (lo, hi) with 1 <= lo <= hi"
            )
        if not 0.0 <= self.al_rollout_p_boundary <= 1.0:
            raise ValueError("al_rollout_p_boundary must be in [0, 1]")
        if self.p_al_rollout > 0.0:
            if self.k_max < 1:
                raise ValueError("p_al_rollout > 0 requires k_max >= 1")
            if self.heldout_treatment_prob > 0.0:
                raise ValueError(
                    "p_al_rollout > 0 cannot be combined with "
                    "heldout_treatment_prob > 0"
                )
            if len(self.wide_do_range) != 2 or not (
                0.0 < float(self.wide_do_range[0]) <= float(self.wide_do_range[1])
            ):
                raise ValueError(
                    "p_al_rollout > 0 requires wide_do_range=(lo, hi) with "
                    "0 < lo <= hi"
                )
            if len(self.dirichlet_alpha_range) != 2 or not (
                0.0
                < float(self.dirichlet_alpha_range[0])
                <= float(self.dirichlet_alpha_range[1])
            ):
                raise ValueError(
                    "p_al_rollout > 0 requires dirichlet_alpha_range=(lo, hi) "
                    "with 0 < lo <= hi"
                )

    def _validate_clustered_do(self) -> None:
        """Checks of the clustered-do fields."""
        self.p_clustered_do = float(self.p_clustered_do)
        self.clustered_do_batch_size = tuple(  # type: ignore[assignment]
            int(v) for v in self.clustered_do_batch_size
        )
        if not 0.0 <= self.p_clustered_do <= 1.0:
            raise ValueError("p_clustered_do must be in [0, 1]")
        if len(self.clustered_do_batch_size) != 2:
            raise ValueError("clustered_do_batch_size must be (lo, hi)")
        lo, hi = self.clustered_do_batch_size
        if not 2 <= lo <= hi:
            raise ValueError(
                "clustered_do_batch_size must be (lo, hi) with 2 <= lo <= hi"
            )

    def _validate_heldout_treatment(self) -> None:
        """Checks of the held-out-treatment fields."""
        self.heldout_treatment_prob = float(self.heldout_treatment_prob)
        self.heldout_other_regimes = tuple(  # type: ignore[assignment]
            int(k) for k in self.heldout_other_regimes
        )
        self.heldout_rows_per_regime = tuple(  # type: ignore[assignment]
            int(n) for n in self.heldout_rows_per_regime
        )
        if (
            len(self.heldout_other_regimes) != 2
            or len(self.heldout_rows_per_regime) != 2
        ):
            raise ValueError(
                "heldout_other_regimes and heldout_rows_per_regime are (lo, hi)"
            )
        if not 0.0 <= self.heldout_treatment_prob < 1.0:
            raise ValueError("heldout_treatment_prob must be in [0, 1)")
        if self.heldout_treatment_prob == 0.0:
            return
        if self.qry_mode != "grouped":
            raise ValueError("heldout_treatment_prob > 0 needs qry_mode: grouped")
        k_lo, k_hi = self.heldout_other_regimes
        n_lo, n_hi = self.heldout_rows_per_regime
        if not 1 <= k_lo <= k_hi:
            raise ValueError(
                "heldout_other_regimes must be (lo, hi), 1 <= lo <= hi"
            )
        if not 1 <= n_lo <= n_hi:
            raise ValueError(
                "heldout_rows_per_regime must be (lo, hi), 1 <= lo <= hi"
            )
        if k_lo > min(self.k_max, min(self.num_variables) - 1):
            raise ValueError(
                f"heldout_other_regimes[0]={k_lo} must be <= min(k_max, "
                f"min(num_variables) - 1): the regimes are on distinct nodes "
                "other than the treatment"
            )
        smallest = k_lo * n_lo + self.n_obs_min + 1
        if self.n_ctx_range[0] < smallest:
            raise ValueError(
                f"n_ctx_range[0]={self.n_ctx_range[0]} must be >= "
                f"heldout_other_regimes[0] * heldout_rows_per_regime[0] + "
                f"n_obs_min + 1 = {smallest}"
            )

    def _validate_grouped(self) -> None:
        """Checks that only apply in grouped query mode."""
        if min(self.num_variables) < 2:
            raise ValueError("grouped qry_mode needs min(num_variables) >= 2")
        if not self.qry_groups or min(self.qry_groups) < 1:
            raise ValueError("qry_groups must be a non-empty list of ints >= 1")
        if max(self.qry_groups) > min(self.num_variables):
            raise ValueError(
                f"max(qry_groups)={max(self.qry_groups)} must be <= "
                f"min(num_variables)={min(self.num_variables)}: the treatments "
                "of a task's groups are distinct"
            )
        bad = [g for g in self.qry_groups if self.n_qry % g != 0]
        if bad:
            raise ValueError(
                f"n_qry={self.n_qry} must be divisible by every G in qry_groups "
                f"(not by {bad})"
            )
        if sum(self.qry_type_probs[:2]) <= 0:
            raise ValueError(
                "grouped qry_mode needs qry_type_probs[0] + qry_type_probs[1] > 0"
            )


@dataclass
class Design:
    """What is measured in one task, in UNPERMUTED variable indices.

    Args:
    ----------
    num_variables : int
        D.

    regime_targets : list[tuple[int, ...]]
        One INTERVENTION target set per context regime; () is the
        observational regime.

    regime_sizes : list[int]
        Number of context rows n_r per regime (same length, all >= 1).

    do_dist : dict
        {"kind": "normal", "scale": s} or {"kind": "uniform", "width": w}.
        Every intervened cell gets its own independent draw.

    qry_targets : list[tuple[int, ...]]
        One INTERVENTION target set per query row; () is an observational
        query. The cells to predict are the remaining (non-intervened) ones.

    alpha : float | None
        Dirichlet concentration used for regime_sizes (bookkeeping only).

    n_groups, group_treatments, group_types :
        Grouped query mode only: G, the treatment of each group (unpermuted)
        and whether it is "seen" or "unseen" in the context. 0 / [] / [] in
        per-row mode.

    regime_do_values : list[float | None] | None
        Optional, one entry per context regime: every intervened cell of that
        regime takes this value instead of a draw from do_dist. None (default)
        keeps the usual random do-values.
    """

    num_variables: int
    regime_targets: list[tuple[int, ...]]
    regime_sizes: list[int]
    do_dist: dict
    qry_targets: list[tuple[int, ...]]
    # Dirichlet concentration used for regime_sizes (bookkeeping only).
    alpha: float | None = None
    n_groups: int = 0
    group_treatments: list[int] = field(default_factory=list)
    group_types: list[str] = field(default_factory=list)
    # Optional fixed do-value per context regime (None = draw from do_dist as
    # usual). Used by diagnostics such as plot_obs_vs_int; default off.
    regime_do_values: list[float | None] | None = None
    # Optional per-row do-values per context regime (one 1D float64 array of
    # length n_r per regime, or None for observational / default random draws).
    # Used by `_al_rollout_design` to place exact batched AL do-values.
    regime_row_do_values: list[np.ndarray | None] | None = None
    # Held-out-treatment design only (`_heldout_treatment_design`): the first
    # group's treatment, which no context regime intervenes on. None otherwise.
    heldout_treatment: int | None = None

    def __post_init__(self):
        """Cast to plain python ints/tuples and check sizes and target ranges."""
        self.regime_targets = [
            tuple(int(j) for j in t) for t in self.regime_targets
        ]
        self.qry_targets = [tuple(int(j) for j in t) for t in self.qry_targets]
        self.regime_sizes = [int(n) for n in self.regime_sizes]
        if len(self.regime_targets) != len(self.regime_sizes):
            raise ValueError("regime_targets and regime_sizes differ in length")
        if len(self.regime_sizes) == 0 or min(self.regime_sizes) < 1:
            raise ValueError("Context needs >= 1 regime, each with n_r >= 1")
        D = self.num_variables
        for t in self.regime_targets + self.qry_targets:
            if any(j < 0 or j >= D for j in t):
                raise ValueError(f"Target {t} out of range for D={D}")
        if self.regime_do_values is not None and len(
            self.regime_do_values
        ) != len(self.regime_targets):
            raise ValueError(
                "regime_do_values and regime_targets differ in length"
            )
        if self.regime_row_do_values is not None:
            if len(self.regime_row_do_values) != len(self.regime_targets):
                raise ValueError(
                    "regime_row_do_values and regime_targets differ in length"
                )
            for n_r, vals in zip(self.regime_sizes, self.regime_row_do_values):
                if vals is not None and len(vals) != n_r:
                    raise ValueError(
                        f"regime_row_do_values entry has len {len(vals)}, "
                        f"expected {n_r}"
                    )


@dataclass
class Task:
    """One generated task: unpadded numpy arrays, variables already permuted.

    Args:
    ----------
    ctx_x : np.ndarray [Nc, D] float32
        Context values; intervened cells hold their do-value.

    ctx_int : np.ndarray [Nc, D] bool
        True where the cell was intervened on.

    ctx_regime : np.ndarray [Nc] int64
        Index into `regime_targets` for each context row. Not passed to the
        model in the flat design; the model sees the same information through
        ctx_int.

    qry_x : np.ndarray [Nq, D] float32
        TRUE query values, including the cells to predict. Masking the targets
        is the model's job.

    qry_int : np.ndarray [Nq, D] bool
        Do-cells of each query row.

    qry_tgt : np.ndarray [Nq, D] bool
        Cells to predict (= ~qry_int).

    e.g. qry_x = [3,4,9], qry_int = [0,1,0], qry_tgt = [1,0,1]
    means the entry 0 is a target and its true value is 3,
    entry 1 is intervened on and its value is 4,
    and entry 2 is a target and its true value is 9.

    graph : np.ndarray [D, D] int8
        graph[i, j] = 1 iff i -> j. Diagnostics only, never a model input.

    regime_targets : list[tuple[int, ...]]
        INTERVENTION target set of each context regime, in permuted variable
        indices. () is the observational regime. ctx_regime[i] indexes into this
        list, so context row i was generated under do(X_t) for t in
        regime_targets[ctx_regime[i]], with a row-specific do-value per target.
        Example: regime_targets = [(), (2,)] and ctx_regime = [1, 0] means row 0
        has X_2 set by intervention and row 1 is observational.
        Prediction targets are unrelated to regimes: they are qry_tgt = ~qry_int.
        Not passed to the model in the flat design; the model sees the same
        information through ctx_int.

    meta : dict
        Family, graph type and s0, design parameters, regime sizes, query types
        and targets, seed_key, used_key, resample count, max_abs, device, and
        n_groups / group_treatments (permuted) / group_types (grouped mode;
        0 / [] / [] in per-row mode).

    qry_group : np.ndarray [Nq] int64
        Question group of each query row in grouped mode:
        repeat(arange(G), Nq // G), so groups are contiguous blocks. All -1 in
        per-row mode (and for tasks loaded from older chunks).
    """

    ctx_x: np.ndarray
    ctx_int: np.ndarray
    ctx_regime: np.ndarray
    qry_x: np.ndarray
    qry_int: np.ndarray
    qry_tgt: np.ndarray
    graph: np.ndarray
    regime_targets: list[tuple[int, ...]]
    meta: dict = field(default_factory=dict)
    qry_group: np.ndarray | None = None

    def __post_init__(self):
        # Default: per-row mode (and tasks from chunks written before groups).
        if self.qry_group is None:
            self.qry_group = np.full(self.qry_x.shape[0], -1, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #


def _sample_expected_edges(cfg: MixedRegimeConfig, D: int) -> int:
    """`sample_uniform_expected_degree` semantics: list or dict keyed by D."""
    if isinstance(cfg.graph_degrees, dict):
        if D not in cfg.graph_degrees:
            raise KeyError(f"graph_degrees has no entry for D={D}")
        possible = cfg.graph_degrees[D]
    else:
        possible = cfg.graph_degrees
    return int(np.random.choice(possible))


_MOTIF_DAGS: dict | None = None


def _motif_dags() -> dict:
    """Cached class -> labelled DAGs lists of `motifs.motif_dags`."""
    global _MOTIF_DAGS
    if _MOTIF_DAGS is None:
        _MOTIF_DAGS = motif_dags()
    return _MOTIF_DAGS


def sample_graph(cfg: MixedRegimeConfig, D: int) -> tuple[np.ndarray, dict]:
    """Sample a DAG with graph[i, j] = 1 iff i -> j.

    Uses the global numpy RNG and Python's `random` (via igraph), so call it
    after seeding. Index order is NOT guaranteed to be topological (e.g. "FC"),
    so always use `topological_order` on the result. "ER_CC" is "ER" redrawn
    until some node has >= 2 children (a common cause). With `motif_probs`
    ("MOTIF3", D = 3) the class is drawn from `motif_probs` and the graph is
    uniform within it.

    Returns:
    ----------
    (graph, info) where info = {"graph_type": str, "s0": int} records the graph
    type and the s0 actually passed to `generate_synthetic_dag` (after capping).
    """
    if cfg.motif_probs is not None:
        # MOTIF3: class from motif_probs, then a uniform labelled DAG in the class.
        probs = [cfg.motif_probs[c] for c in MOTIF_CLASSES]
        cls = MOTIF_CLASSES[int(np.random.choice(len(MOTIF_CLASSES), p=probs))]
        dags = _motif_dags()[cls]
        graph = dags[int(np.random.randint(len(dags)))]
        return graph.copy(), {"graph_type": "MOTIF3", "s0": int(graph.sum())}
    s0 = _sample_expected_edges(cfg, D)
    graph_type = str(np.random.choice(cfg.graph_type))
    if graph_type in ("ER", "ER_CC"):
        # igraph errors if m exceeds the number of possible edges.
        s0 = min(s0, D * (D - 1) // 2)
    elif graph_type == "SF" and round(s0 / D) < 1:
        # SF adds m = round(s0 / D) edges per new node, so a small s0 would
        # silently give an empty graph; use m = 1 instead.
        s0 = D
    if graph_type == "ER_CC":
        # ER conditioned on a common cause: some node has >= 2 children.
        for _ in range(1000):
            graph = generate_synthetic_dag(d=D, s0=s0, graph_type="ER")
            if (np.asarray(graph) != 0).sum(axis=1).max() >= 2:
                break
        else:
            raise RuntimeError(
                f"ER_CC: no common cause in 1000 draws (D={D}, s0={s0})"
            )
    else:
        graph = generate_synthetic_dag(d=D, s0=s0, graph_type=graph_type)
    info = {"graph_type": graph_type, "s0": int(s0)}
    return (np.asarray(graph) != 0).astype(np.int8), info


def topological_order(graph: np.ndarray) -> list[int]:
    """Kahn's algorithm (smallest index first). Raises if graph is cyclic."""
    adj = np.asarray(graph) != 0
    D = adj.shape[0]
    # In-degree = number of parents (column sums, since adj[i, j] means i -> j).
    indeg = adj.sum(axis=0).astype(int)
    ready = sorted(np.where(indeg == 0)[0].tolist())
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in np.where(adj[i])[0]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(int(j))
        # Keep the order deterministic for a given graph.
        ready.sort()
    if len(order) != D:
        raise ValueError("Graph is not a DAG")
    return order


def descendants(graph: np.ndarray, node: int) -> set[int]:
    """Strict descendants of `node` (excludes `node`); graph[i, j] = 1 iff i -> j."""
    adj = np.asarray(graph) != 0
    seen: set[int] = set()
    stack = [node]
    # Depth-first walk along outgoing edges.
    while stack:
        for j in np.where(adj[stack.pop()])[0]:
            if int(j) not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return seen


# --------------------------------------------------------------------------- #
# Designs
# --------------------------------------------------------------------------- #


def _qry_type_weights(cfg: MixedRegimeConfig, n_seen: int, n_unseen: int):
    """Probabilities of (seen, unseen, empty) query types for this design.

    Types with no available node (no context targets -> no "seen"; every node
    targeted -> no "unseen") get probability 0 and the rest is renormalised.
    """
    w = np.array(cfg.qry_type_probs, dtype=np.float64)
    if n_seen == 0:
        w[0] = 0.0
    if n_unseen == 0:
        w[1] = 0.0
    if w.sum() <= 0:
        # Only the empty type is left (or its weight was 0 too): fall back to it.
        w = np.array([0.0, 0.0, 1.0])
    return w / w.sum()


def _interventional_count_probs(cfg: MixedRegimeConfig, D: int) -> np.ndarray:
    """P(K = k) for one draw of the number of interventional regimes,
    k = 0..min(k_max, D): truncated geometric, with P(K = 0) = p_k0 if set.

    Returns:
    ----------
    np.ndarray
        [min(k_max, D) + 1] float64, sums to one.
    """
    # K ~ truncated geometric on {0, ..., min(k_max, D)}.
    k_cap = max(0, min(cfg.k_max, D))
    # larger p_geom makes K=0 more likely
    k_probs = (1.0 - cfg.p_geom) ** np.arange(k_cap + 1)
    if cfg.p_k0 is not None and k_cap > 0:
        # P(K = 0) = p_k0; K >= 1 keeps the geometric shape.
        k_probs[0] = 0.0
        k_probs = (1.0 - cfg.p_k0) * k_probs / k_probs.sum()
        k_probs[0] = cfg.p_k0
    return k_probs / k_probs.sum()


def _observational_prob(cfg: MixedRegimeConfig) -> float:
    """P(has_obs) for one draw: 1 when n_obs_min > 0, else p_obs."""
    return 1.0 if cfg.n_obs_min > 0 else float(cfg.p_obs)


def _regime_count_weights(cfg: MixedRegimeConfig, D: int) -> np.ndarray:
    """Joint prior of (has_obs, K) after the "resample until non-empty" rule.

    Returns:
    ----------
    np.ndarray
        [2, min(k_max, D) + 1] float64, entry [h, k] = P(has_obs = h, K = k);
        sums to one and [0, 0] (the empty context) is zero.
    """
    k_probs = _interventional_count_probs(cfg, D)
    p_obs = _observational_prob(cfg)
    joint = np.stack([(1.0 - p_obs) * k_probs, p_obs * k_probs])
    # Rejecting the empty context renormalises the remaining outcomes.
    joint[0, 0] = 0.0
    return joint / joint.sum()


def regime_count_probs(cfg: MixedRegimeConfig, D: int) -> np.ndarray:
    """Exact prior of the number of context regimes R = has_obs + K.

    Accounts for every rule of `sample_design`: `n_obs_min` (the observational
    regime is then always present), `p_obs`, the truncated geometric over K
    (`k_max`, `p_geom`, capped at D), `p_k0`, and resampling until the
    context is non-empty.

    Args:
    ----------
    cfg : MixedRegimeConfig
        Prior hyperparameters.

    D : int
        Number of variables (K is capped at D).

    Returns:
    ----------
    np.ndarray
        [min(k_max, D) + 2] float64, entry r = P(R = r); entry 0 is zero and
        the array sums to one.
    """
    joint = _regime_count_weights(cfg, D)
    probs = np.zeros(joint.shape[1] + 1)
    probs[:-1] += joint[0]  # no observational regime: R = K
    probs[1:] += joint[1]  # observational regime: R = K + 1
    return probs


def _draw_regime_counts(
    cfg: MixedRegimeConfig, D: int, num_regimes: int | None = None
) -> tuple[bool, int]:
    """Draw (has_obs, K): whether the context has an observational regime and
    its number of interventional regimes. Uses the global numpy RNG.

    With `num_regimes=None` this is the prior's own draw (resample until the
    context is non-empty) and consumes the RNG exactly as `sample_design`
    always did. With `num_regimes=R` the pair is drawn from the prior
    conditional on has_obs + K = R (one uniform draw), so drawing R from
    `regime_count_probs` first gives the same joint distribution.
    """
    if num_regimes is None:
        k_probs = _interventional_count_probs(cfg, D)
        # Resample until the context is non-empty (obs regime and/or K >= 1).
        while True:
            has_obs = cfg.n_obs_min > 0 or bool(np.random.rand() < cfg.p_obs)
            K = int(np.random.choice(len(k_probs), p=k_probs))
            if has_obs or K > 0:
                return has_obs, K
    R = int(num_regimes)
    joint = _regime_count_weights(cfg, D)
    k_cap = joint.shape[1] - 1
    # The two ways to have R regimes: (no obs, K = R) and (obs, K = R - 1).
    without_obs = joint[0, R] if 1 <= R <= k_cap else 0.0
    with_obs = joint[1, R - 1] if 1 <= R <= k_cap + 1 else 0.0
    total = without_obs + with_obs
    if not total > 0:
        raise ValueError(
            f"num_regimes={num_regimes} has probability zero under the prior "
            f"for D={D} (regime_count_probs: "
            f"{regime_count_probs(cfg, D).round(4).tolist()})"
        )
    has_obs = bool(np.random.rand() * total < with_obs)
    return has_obs, (R - 1 if has_obs else R)


def sample_design(
    cfg: MixedRegimeConfig,
    D: int,
    n_ctx: int | None = None,
    n_groups: int | None = None,
    num_regimes: int | None = None,
) -> Design:
    """Sample which regimes the context contains, their sizes, the do-value
    distribution and the query targets (spec section 6.1).

    Uses the global numpy RNG, so call it after seeding.

    Args:
    ----------
    cfg : MixedRegimeConfig
        Prior hyperparameters.

    D : int
        Number of variables.

    n_ctx : int | None
        Total context rows. None draws it from cfg.n_ctx_range; given, it
        replaces that draw (one fewer RNG call), still floored at R.

    n_groups : int | None
        Grouped mode only: number of question groups G. None draws it from
        cfg.qry_groups (after all context-design draws).

    num_regimes : int | None
        Total number of context regimes R = has_obs + K. None keeps the
        prior's draw and its exact RNG consumption; given, (has_obs, K) is
        drawn from the prior conditional on R (see `_draw_regime_counts`).

    Returns:
    ----------
    Design
        In unpermuted variable indices.
    """
    if cfg.heldout_treatment_prob > 0:
        # Only configs that ask for held-out-treatment tasks make this draw.
        if num_regimes is not None:
            raise ValueError(
                "heldout_treatment_prob > 0 is not supported with a fixed "
                "number of regimes per batch (same_numregimes_per_batch)"
            )
        if np.random.rand() < cfg.heldout_treatment_prob:
            return _heldout_treatment_design(cfg, D, n_ctx, n_groups)
    if cfg.p_al_rollout > 0.0:
        if num_regimes is not None:
            raise ValueError(
                "p_al_rollout > 0 is not supported with a fixed "
                "number of regimes per batch (same_numregimes_per_batch)"
            )
        if np.random.rand() < cfg.p_al_rollout:
            return _al_rollout_design(cfg, D, n_ctx, n_groups)
    has_obs, K = _draw_regime_counts(cfg, D, num_regimes)

    # K distinct single-node targets; the observational regime (if any) is first.
    targets = np.random.choice(D, size=K, replace=False).tolist() if K else []
    regime_targets: list[tuple[int, ...]] = [()] * has_obs + [
        (int(j),) for j in targets
    ]

    # Regime sizes: every regime gets 1 row, the rest is split by
    # Dirichlet-multinomial. Small alpha gives very unbalanced regimes.
    R = len(regime_targets)
    reserve = cfg.n_obs_min if has_obs else 0
    if n_ctx is None:
        n_ctx = _sample_n_ctx(cfg)
    n_ctx = int(n_ctx)
    if has_obs and cfg.n_obs_min > 0 and n_ctx < R + cfg.n_obs_min:
        # Reachable only when n_ctx_range[0] < max_regimes + n_obs_min (e.g.
        # n_ctx_range[0] == n_obs_min): cap K <= n_ctx - n_obs_min and keep
        # >= n_obs_min observational rows (so n_ctx == n_obs_min gives K = 0).
        K_cap = max(0, n_ctx - cfg.n_obs_min)
        if K > K_cap:
            K = K_cap
            targets = targets[:K]
            regime_targets = [()] + [(int(j),) for j in targets]
            R = len(regime_targets)
        reserve = cfg.n_obs_min - 1
    elif n_ctx < R:
        K_cap = max(0, n_ctx - int(has_obs))
        if K > K_cap:
            K = K_cap
            targets = targets[:K]
            regime_targets = [()] * has_obs + [(int(j),) for j in targets]
            R = len(regime_targets)
    n_ctx = max(n_ctx, R + reserve)
    a_lo, a_hi = cfg.dirichlet_alpha_range
    alpha = float(np.exp(np.random.uniform(np.log(a_lo), np.log(a_hi))))
    p = np.random.dirichlet(alpha * np.ones(R))
    # Every regime gets one row and the observational regime (first) also gets
    # its reserved rows; the rest is split by a Dirichlet-multinomial.
    regime_sizes = (1 + np.random.multinomial(n_ctx - R - reserve, p)).tolist()
    if reserve:
        regime_sizes[0] += reserve

    # One do-value distribution per task, shared by context and query rows.
    if np.random.rand() < cfg.p_wide_do:
        do_dist = {
            "kind": "uniform",
            "width": float(np.random.uniform(*cfg.wide_do_range)),
        }
    else:
        do_dist = {
            "kind": "normal",
            "scale": float(np.random.uniform(*cfg.do_scale_range)),
        }

    # Query targets: "seen" = a node intervened on in the context, "unseen" =
    # any other node, "empty" = observational query.
    seen = sorted(int(j) for j in targets)
    unseen = sorted(set(range(D)) - set(seen))
    if cfg.qry_mode == "grouped":
        return _grouped_design(
            cfg, D, n_groups, seen, unseen, regime_targets, regime_sizes,
            do_dist, alpha,
        )  # fmt: skip
    if n_groups is not None:
        raise ValueError("n_groups is only valid in grouped qry_mode")
    w = _qry_type_weights(cfg, len(seen), len(unseen))
    types = np.random.choice(3, size=cfg.n_qry, p=w)
    qry_targets: list[tuple[int, ...]] = []
    for t in types:
        if t == 0:
            qry_targets.append((int(np.random.choice(seen)),))
        elif t == 1:
            qry_targets.append((int(np.random.choice(unseen)),))
        else:
            qry_targets.append(())

    return Design(
        num_variables=D,
        regime_targets=regime_targets,
        regime_sizes=regime_sizes,
        do_dist=do_dist,
        qry_targets=qry_targets,
        alpha=alpha,
    )


def _heldout_treatment_design(
    cfg: MixedRegimeConfig,
    D: int,
    n_ctx: int | None,
    n_groups: int | None,
) -> Design:
    """A grouped-mode design whose first question group's treatment T has no
    context rows (the situation of active learning when T cannot be
    intervened on). Only used when cfg.heldout_treatment_prob > 0; it does not
    share code with the usual design, so the usual design cannot change.

    - n_ctx: as in `sample_design` (drawn from n_ctx_range when None);
    - T uniform over the D nodes;
    - K ~ U over the values of heldout_other_regimes, capped at
      min(k_max, D - 1), that fit (K * rows_lo <= n_ctx - n_obs_min - 1);
      K distinct targets uniform over the other nodes;
    - rows per regime U{heldout_rows_per_regime}, drawn one after another with
      the upper bound lowered when needed so the regimes leave at least
      n_obs_min + 1 observational rows (when n_ctx allows K regimes of the
      largest size, the sizes are independent uniforms);
    - an observational regime with the remaining rows (at least
      n_obs_min + 1), so the context has exactly n_ctx rows;
    - do-values from the same distribution as `sample_design`;
    - question groups: G from qry_groups (or n_groups), group 0 asks about T
      ("unseen"), groups 1..G-1 by the usual seen/unseen rule (qry_type_probs)
      among the remaining nodes.
    """
    if n_ctx is None:
        lo, hi = cfg.n_ctx_range
        n_ctx = int(np.random.randint(lo, hi + 1))
    n_ctx = int(n_ctx)
    budget = n_ctx - cfg.n_obs_min - 1  # rows the interventional regimes may take
    k_lo, k_hi = cfg.heldout_other_regimes
    n_lo, n_hi = cfg.heldout_rows_per_regime
    k_hi = min(k_hi, cfg.k_max, D - 1)
    ks = [k for k in range(k_lo, k_hi + 1) if k * n_lo <= budget]
    if not ks:
        raise ValueError(
            f"n_ctx={n_ctx} leaves no room for {k_lo} held-out-treatment "
            f"regimes of {n_lo} rows and {cfg.n_obs_min + 1} observational rows"
        )
    K = int(np.random.choice(ks))
    T = int(np.random.randint(D))
    others = [j for j in range(D) if j != T]
    targets = [int(j) for j in np.random.choice(others, size=K, replace=False)]
    sizes: list[int] = []
    for i in range(K):
        # leave n_lo rows for each regime still to come
        room = budget - sum(sizes) - (K - i - 1) * n_lo
        sizes.append(int(np.random.randint(n_lo, min(n_hi, room) + 1)))
    regime_targets: list[tuple[int, ...]] = [()] + [(j,) for j in targets]
    regime_sizes = [n_ctx - sum(sizes)] + sizes

    if np.random.rand() < cfg.p_wide_do:
        do_dist = {
            "kind": "uniform",
            "width": float(np.random.uniform(*cfg.wide_do_range)),
        }
    else:
        do_dist = {
            "kind": "normal",
            "scale": float(np.random.uniform(*cfg.do_scale_range)),
        }

    G = int(np.random.choice(cfg.qry_groups)) if n_groups is None else n_groups
    if G < 1 or G > D or cfg.n_qry % G != 0:
        raise ValueError(
            f"n_groups={G} must be in [1, D={D}] and divide n_qry={cfg.n_qry}"
        )
    w = np.array(cfg.qry_type_probs[:2], dtype=np.float64)
    w = w / w.sum()
    pools = {
        "seen": sorted(targets),
        "unseen": [j for j in others if j not in targets],
    }
    used = {T}
    treatments, types = [T], ["unseen"]
    for _ in range(G - 1):
        kind = ("seen", "unseen")[int(np.random.choice(2, p=w))]
        pool = [j for j in pools[kind] if j not in used]
        if not pool:
            # This type is exhausted; use the other one.
            kind = "unseen" if kind == "seen" else "seen"
            pool = [j for j in pools[kind] if j not in used]
        if not pool:
            raise ValueError(f"No treatment left for {G} groups with D={D}")
        t = int(np.random.choice(pool))
        used.add(t)
        treatments.append(t)
        types.append(kind)
    rows_per_group = cfg.n_qry // G
    return Design(
        num_variables=D,
        regime_targets=regime_targets,
        regime_sizes=regime_sizes,
        do_dist=do_dist,
        qry_targets=[(t,) for t in treatments for _ in range(rows_per_group)],
        alpha=None,
        n_groups=G,
        group_treatments=treatments,
        group_types=types,
        heldout_treatment=T,
    )


def _sample_mild_lognormal_int(
    lo: int,
    hi: int,
    sigma: float = 0.80,
    rng: np.random.Generator | None = None,
    *,
    hi_weight: float = 0.50,
) -> int:
    """Sample an integer in [lo, hi] from a mild discrete log-normal centred
    at mu = (1 - hi_weight) * log(lo) + hi_weight * log(hi)."""
    if lo == hi:
        return int(lo)
    rs = np.arange(lo, hi + 1, dtype=np.float64)
    mu = (1.0 - hi_weight) * math.log(lo) + hi_weight * math.log(hi)
    log_w = -0.5 * ((np.log(rs) - mu) / sigma) ** 2 - np.log(rs)
    w = np.exp(log_w - log_w.max())
    p = w / w.sum()
    if rng is not None:
        return int(rng.choice(rs.astype(int), p=p))
    return int(np.random.choice(rs.astype(int), p=p))


def _sample_centered_lognormal_int(
    lo: int,
    hi: int,
    center: float,
    sigma: float = 0.42,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample an integer in [lo, hi] from a discrete log-normal with location
    mu = log(center) and spread `sigma`, truncated to [lo, hi]."""
    if lo == hi:
        return int(lo)
    xs = np.arange(lo, hi + 1, dtype=np.float64)
    mu = math.log(max(center, 1.0))
    log_w = -0.5 * ((np.log(xs) - mu) / sigma) ** 2 - np.log(xs)
    w = np.exp(log_w - log_w.max())
    p = w / w.sum()
    if rng is not None:
        return int(rng.choice(xs.astype(int), p=p))
    return int(np.random.choice(xs.astype(int), p=p))


def _sample_log_uniform_int(
    lo: int,
    hi: int,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample an integer in [lo, hi] with probability proportional to 1 / n."""
    if lo == hi:
        return int(lo)
    xs = np.arange(lo, hi + 1, dtype=np.float64)
    p = 1.0 / xs
    p /= p.sum()
    if rng is not None:
        return int(rng.choice(xs.astype(int), p=p))
    return int(np.random.choice(xs.astype(int), p=p))


def _sample_n_ctx(
    cfg: MixedRegimeConfig,
    rng: np.random.Generator | None = None,
) -> int:
    """Draw a total context length from `cfg.n_ctx_range` according to
    `cfg.n_ctx_dist`. For 'uniform' this makes the exact same RNG call as
    before `n_ctx_dist` existed."""
    lo, hi = int(cfg.n_ctx_range[0]), int(cfg.n_ctx_range[1])
    if cfg.n_ctx_dist == "uniform":
        if rng is not None:
            return int(rng.integers(lo, hi + 1))
        return int(np.random.randint(lo, hi + 1))
    if cfg.n_ctx_dist == "log_uniform":
        return _sample_log_uniform_int(lo, hi, rng=rng)
    if cfg.n_ctx_dist == "lognormal":
        return _sample_mild_lognormal_int(
            lo, hi, sigma=0.60, rng=rng, hi_weight=0.50
        )
    raise ValueError(f"Unknown n_ctx_dist: {cfg.n_ctx_dist!r}")


def _sample_actionable_count(m_cap: int, decay: float = 0.5) -> int:
    """Sample the number of actionable nodes M in {1, ..., m_cap} peaking at
    m* = max(1, m_cap - 1) (favouring D - 1 and placing more mass on
    {D - 2, D} than {1, 2})."""
    if m_cap <= 1:
        return 1
    ms = np.arange(1, m_cap + 1, dtype=np.int64)
    m_star = max(1, m_cap - 1)
    w = np.array([decay ** abs(int(m) - m_star) for m in ms], dtype=np.float64)
    return int(np.random.choice(ms, p=w / w.sum()))


def _sample_al_step_do_value(
    w: float,
    p_boundary: float,
    do_bimodal: tuple[float, float] | None = None,
) -> float:
    """Draw one rollout experiment's do-value in [-w, w].

    When `do_bimodal = (c_mu, c_sigma)` is set, draws from a symmetric bimodal
    normal centred at +-c_mu * w with std c_sigma * w, clipped to [-w, w]
    (lean near 0 and automatically creating an exact +-w boundary atom).
    Otherwise draws Uniform(-w, w) with optional `p_boundary` emphasis.
    """
    if do_bimodal is not None:
        c_mu, c_sig = do_bimodal
        sign = -1.0 if np.random.rand() < 0.5 else 1.0
        raw = sign * (c_mu * w) + float(np.random.normal(0.0, c_sig * w))
        return float(np.clip(raw, -w, w))
    if p_boundary > 0.0 and np.random.rand() < p_boundary:
        sign = -1.0 if np.random.rand() < 0.5 else 1.0
        if np.random.rand() < 0.5:
            return sign * w
        return sign * float(np.random.uniform(0.8 * w, w))
    return float(np.random.uniform(-w, w))


def _al_rollout_design(
    cfg: MixedRegimeConfig,
    D: int,
    n_ctx: int | None,
    n_groups: int | None,
) -> Design:
    """Active-learning rollout design (exact fixed `n_ctx`, zero padding).

    - n_ctx: given (same_nctx_per_batch=True) or drawn via `_sample_n_ctx`;
    - do_dist: Uniform(-w, w) support with w ~ U(cfg.wide_do_range);
    - initial observational rows N0 ~ mild discrete log-normal on
      [n_obs_lo, n_ctx - 1] centred at 2 * n_obs_lo (sigma=0.35; LogUniform
      when n_obs_min == 0; or n0 = n_ctx, K = 0 when n_ctx <= n_obs_lo);
    - actionable node subset I of size M peaking at min(D, k_max) - 1;
    - episode batch size R ~ mild discrete log-normal on `al_rollout_batch_size`;
    - node preference pi ~ Dir(alpha * 1_M) reusing `cfg.dirichlet_alpha_range`,
      spanning both flat exploration and skewed EIG-like exploitation;
    - exact R-row do-value repeats per step (clipped bimodal normal when
      `al_rollout_do_bimodal` is set, else Uniform + optional `p_boundary`),
      naturally truncating the final batch to min(R, rem) so total context
      rows equal n_ctx exactly.
    """
    if n_ctx is None:
        n_ctx = _sample_n_ctx(cfg)
    n_ctx = int(n_ctx)

    w = float(np.random.uniform(*cfg.wide_do_range))
    do_dist = {"kind": "uniform", "width": w}

    max_regimes = min(cfg.k_max, max(cfg.num_variables)) + 1
    if cfg.n_obs_min <= 0:
        n_obs_lo = 1
    elif cfg.n_ctx_range[0] < max_regimes + cfg.n_obs_min:
        n_obs_lo = cfg.n_obs_min
    else:
        n_obs_lo = cfg.n_obs_min + 1

    by_node: dict[int, list[np.ndarray]] = {}
    alpha: float | None = None
    if n_ctx <= n_obs_lo:
        n0, rem = n_ctx, 0
    else:
        if cfg.n_obs_min > 0:
            n0 = _sample_centered_lognormal_int(
                n_obs_lo, n_ctx - 1, center=2.0 * n_obs_lo, sigma=0.35
            )
        else:
            n0 = _sample_log_uniform_int(n_obs_lo, n_ctx - 1)
        rem = n_ctx - n0
        m_cap = max(1, min(D, cfg.k_max))
        M = _sample_actionable_count(m_cap)
        actionable = np.random.choice(D, size=M, replace=False).tolist()
        R = _sample_mild_lognormal_int(
            cfg.al_rollout_batch_size[0],
            cfg.al_rollout_batch_size[1],
            sigma=0.48,
            hi_weight=0.45,
        )
        a_lo, a_hi = cfg.dirichlet_alpha_range
        alpha = float(np.exp(np.random.uniform(math.log(a_lo), math.log(a_hi))))
        pi = np.random.dirichlet(alpha * np.ones(M, dtype=np.float64))

        while rem > 0:
            r_t = min(R, rem)
            node = int(actionable[int(np.random.choice(M, p=pi))])
            val = _sample_al_step_do_value(
                w, cfg.al_rollout_p_boundary, cfg.al_rollout_do_bimodal
            )
            by_node.setdefault(node, []).append(
                np.full(r_t, val, dtype=np.float64)
            )
            rem -= r_t

    seen = sorted(by_node.keys())
    unseen = sorted(set(range(D)) - set(seen))
    regime_targets: list[tuple[int, ...]] = [()] + [(j,) for j in seen]
    regime_sizes = [n0] + [
        int(sum(len(c) for c in by_node[j])) for j in seen
    ]
    regime_row_do_values: list[np.ndarray | None] = [None] + [
        np.concatenate(by_node[j]) for j in seen
    ]

    if cfg.qry_mode == "grouped":
        return _grouped_design(
            cfg,
            D,
            n_groups,
            seen,
            unseen,
            regime_targets,
            regime_sizes,
            do_dist,
            alpha,
            regime_row_do_values=regime_row_do_values,
        )

    if n_groups is not None:
        raise ValueError("n_groups is only valid in grouped qry_mode")
    qw = _qry_type_weights(cfg, len(seen), len(unseen))
    types = np.random.choice(3, size=cfg.n_qry, p=qw)
    qry_targets: list[tuple[int, ...]] = []
    for t in types:
        if t == 0:
            qry_targets.append((int(np.random.choice(seen)),))
        elif t == 1:
            qry_targets.append((int(np.random.choice(unseen)),))
        else:
            qry_targets.append(())
    return Design(
        num_variables=D,
        regime_targets=regime_targets,
        regime_sizes=regime_sizes,
        do_dist=do_dist,
        qry_targets=qry_targets,
        alpha=alpha,
        regime_row_do_values=regime_row_do_values,
    )


def _grouped_design(
    cfg: MixedRegimeConfig,
    D: int,
    n_groups: int | None,
    seen: list[int],
    unseen: list[int],
    regime_targets: list[tuple[int, ...]],
    regime_sizes: list[int],
    do_dist: dict,
    alpha: float | None,
    regime_row_do_values: list[np.ndarray | None] | None = None,
) -> Design:
    """Grouped query mode: G groups with distinct single-node treatments.

    Called by sample_design after every context-design draw, so the context of
    a grouped task is drawn exactly like a per-row task with the same key.
    """
    G = int(np.random.choice(cfg.qry_groups)) if n_groups is None else n_groups
    if G < 1 or G > D or cfg.n_qry % G != 0:
        raise ValueError(
            f"n_groups={G} must be in [1, D={D}] and divide n_qry={cfg.n_qry}"
        )
    w = np.array(cfg.qry_type_probs[:2], dtype=np.float64)
    w = w / w.sum()
    pools = {"seen": seen, "unseen": unseen}
    used: set[int] = set()
    treatments: list[int] = []
    types: list[str] = []
    for _ in range(G):
        kind = ("seen", "unseen")[int(np.random.choice(2, p=w))]
        pool = [j for j in pools[kind] if j not in used]
        if not pool:
            # This type is exhausted; use the other one.
            kind = "unseen" if kind == "seen" else "seen"
            pool = [j for j in pools[kind] if j not in used]
        if not pool:
            raise ValueError(f"No treatment left for {G} groups with D={D}")
        t = int(np.random.choice(pool))
        used.add(t)
        treatments.append(t)
        types.append(kind)
    rows_per_group = cfg.n_qry // G
    # Contiguous blocks of query rows, in group order.
    qry_targets: list[tuple[int, ...]] = [
        (t,) for t in treatments for _ in range(rows_per_group)
    ]
    return Design(
        num_variables=D,
        regime_targets=regime_targets,
        regime_sizes=regime_sizes,
        do_dist=do_dist,
        qry_targets=qry_targets,
        alpha=alpha,
        n_groups=G,
        group_treatments=treatments,
        group_types=types,
        regime_row_do_values=regime_row_do_values,
    )


# for evaluation
def classify_qry_targets(
    regime_targets: list[tuple[int, ...]], qry_targets: list[tuple[int, ...]]
) -> list[str]:
    """Label each query target set as 'seen', 'unseen' or 'empty'.

    Derived from the targets rather than stored by `sample_design`, so it also
    works for hand-written designs.
    """
    ctx_nodes = {j for t in regime_targets for j in t}
    out = []
    for t in qry_targets:
        if len(t) == 0:
            out.append("empty")
        elif set(t) <= ctx_nodes:
            out.append("seen")
        else:
            out.append("unseen")
    return out


def _sample_do_values(do_dist: dict, size: int) -> np.ndarray:
    """Draw `size` iid do-values (in standardised space when normalise=True)."""
    if do_dist["kind"] == "normal":
        return np.random.normal(0.0, do_dist["scale"], size=size)
    if do_dist["kind"] == "uniform":
        w = do_dist["width"]
        return np.random.uniform(-w, w, size=size)
    raise ValueError(f"Unknown do_dist kind {do_dist['kind']}")


def _partition_into_batches(
    n_r: int, batch_range: tuple[int, int]
) -> list[int]:
    """Partition `n_r` rows into batch sizes in `[lo, hi]` (with `lo >= 2`).

    Small regimes (`n_r <= lo + 1`, e.g. 3 rows) stay as one batch; larger
    regimes (`n_r > hi`) always split into multiple repeated-value batches so
    a large regime never collapses to a single constant do-value.
    """
    lo, hi = batch_range
    if n_r <= lo:
        return [n_r]
    sizes: list[int] = []
    rem = n_r
    while rem > 0:
        if rem <= lo:
            if rem == 1 and sizes:
                sizes[-1] += 1
            else:
                sizes.append(rem)
            break
        b = int(np.random.randint(lo, min(hi, rem) + 1))
        if rem - b == 1:
            if b > lo:
                b -= 1
            else:
                b = rem
        sizes.append(b)
        rem -= b
    return sizes


def _sample_clustered_do_values(
    do_dist: dict, n_r: int, batch_size_range: tuple[int, int]
) -> np.ndarray:
    """Draw `n_r` do-values grouped into noisy batches of size in [lo, hi].

    Mimics batched active-learning acquisitions (e.g., 5 rows around do(X1=4),
    4 rows around do(X1=-5), 3 rows around do(X4=5)): small regimes form one
    cluster, while larger regimes split into multiple clusters rather than
    collapsing to a single cluster. Each row gets small Gaussian jitter around
    its batch centre (reflected at +-w for Uniform so values stay strictly
    inside support without exact duplicates). With probability 0.3 per batch,
    the centre is drawn near the boundary of `do_dist`; otherwise from `do_dist`.
    """
    sizes = _partition_into_batches(n_r, batch_size_range)
    m = len(sizes)
    centres = _sample_do_values(do_dist, m)
    near_boundary = np.random.rand(m) < 0.3
    if near_boundary.any():
        k = int(near_boundary.sum())
        signs = np.where(np.random.rand(k) < 0.5, -1.0, 1.0)
        if do_dist["kind"] == "uniform":
            w = float(do_dist["width"])
            centres[near_boundary] = signs * np.random.uniform(
                0.75 * w, w, size=k
            )
        elif do_dist["kind"] == "normal":
            s = float(do_dist["scale"])
            centres[near_boundary] = signs * np.random.uniform(
                1.5 * s, 2.5 * s, size=k
            )

    if do_dist["kind"] == "uniform":
        w = float(do_dist["width"])
        sigmas = np.random.uniform(
            min(0.05, 0.05 * w), min(0.25, 0.25 * w), size=m
        )
        vals = np.repeat(centres, sizes) + np.random.normal(
            0.0, np.repeat(sigmas, sizes)
        )
        # Reflect any overshoot back inside [-w, w] (avoids exact boundary ties).
        vals = np.where(vals > w, 2.0 * w - vals, vals)
        vals = np.where(vals < -w, -2.0 * w - vals, vals)
        vals = np.clip(vals, -w, w)
    else:
        s = float(do_dist["scale"])
        sigmas = np.random.uniform(0.02 * s, 0.10 * s, size=m)
        vals = np.repeat(centres, sizes) + np.random.normal(
            0.0, np.repeat(sigmas, sizes)
        )
    return vals.astype(np.float64)


def sample_do_values(
    do_dist: dict, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `size` iid do-values from `do_dist` with an explicit generator.

    Same distributions as the generator's own `_sample_do_values` (which uses
    the global numpy RNG and must not change); for the same state the draws
    are identical to `rng.normal` / `rng.uniform` called directly.

    Args:
    ----------
    do_dist : dict
        {"kind": "normal", "scale": s} or {"kind": "uniform", "width": w}.

    size : int
        Number of values.

    rng : np.random.Generator
        Source of randomness.
    """
    if do_dist["kind"] == "normal":
        return rng.normal(0.0, do_dist["scale"], size=size)
    if do_dist["kind"] == "uniform":
        w = do_dist["width"]
        return rng.uniform(-w, w, size=size)
    raise ValueError(f"Unknown do_dist kind {do_dist['kind']}")


def do_dist_quantile(do_dist: dict, q: np.ndarray | float) -> np.ndarray:
    """Inverse CDF of `do_dist` at probability level(s) `q` in (0, 1).

    Args:
    ----------
    do_dist : dict
        As in `sample_do_values`.

    q : array-like or float
        Probability levels.
    """
    from statistics import NormalDist

    q = np.asarray(q, dtype=float)
    if do_dist["kind"] == "normal":
        z = np.array([NormalDist().inv_cdf(float(p)) for p in q.ravel()])
        return (do_dist["scale"] * z).reshape(q.shape)
    if do_dist["kind"] == "uniform":
        w = do_dist["width"]
        return -w + 2.0 * w * q
    raise ValueError(f"Unknown do_dist kind {do_dist['kind']}")


def _standardise(
    x: np.ndarray, mean: float, std: float, eps: float = 1e-6
) -> np.ndarray:
    """(x - mean) / std, with std floored at eps (constant variables)."""
    return (x - mean) / max(float(std), eps)


# --------------------------------------------------------------------------- #
# Task generation
# --------------------------------------------------------------------------- #


def _generate_once(
    cfg: MixedRegimeConfig,
    key: tuple[int, ...],
    graph: np.ndarray | None,
    design: Design | None,
    num_variables: int | None,
    n_ctx_override: int | None = None,
    n_groups: int | None = None,
    num_regimes: int | None = None,
):
    """One generation attempt in unpermuted variable order.

    `key` is the 7-tuple make_key(...) + (attempt,). Returns the full row
    buffer (reference rows included) plus everything `generate_task` needs to
    permute, split and package it. The caller checks the buffer and retries
    with the next attempt if needed.
    """
    _seed_all(key)

    # Determine the number of variables D. We accept several ways to
    # specify D so this function is flexible for different calling contexts:
    # These sources may differ because sometimes the user wants to fix the
    # causal graph or design up-front, other times they only want to fix the
    # variable count, and in other cases generation should draw from the
    # configured prior. The priority order ensures consistency when multiple
    # specifications are available (e.g. a design must be respected over a
    # loose graph or prior).

    # - If a Design is provided, it explicitly encodes the number of
    #   variables (design.num_variables) and takes highest priority because
    #   the design also contains regime sizes, targets and do-values that
    #   must match D.
    if design is not None:
        D = design.num_variables
    # - If no Design is given but a graph adjacency matrix is provided,
    #   infer D from the graph shape. This lets callers pass a concrete
    #   structure and have generation follow that variable set.

    elif graph is not None:
        D = int(np.asarray(graph).shape[0])
    # - If neither Design nor graph are present but num_variables is
    #   supplied, use that explicit integer.
    elif num_variables is not None:
        D = int(num_variables)
    # - Otherwise sample D from the prior specified in cfg.num_variables.
    #   This is the default case when no other information is available.
    else:
        D = int(np.random.choice(cfg.num_variables))

    meta: dict[str, Any] = {}
    if graph is None:
        graph, graph_info = sample_graph(cfg, D)
    else:
        # Explicit graph: nothing was sampled.
        graph_info = {"graph_type": None, "s0": None}
    meta.update(graph_info)
    graph = (np.asarray(graph) != 0).astype(np.int8)
    if graph.shape != (D, D):
        raise ValueError(f"graph shape {graph.shape} does not match D={D}")
    topo = topological_order(graph)

    if design is None:
        design = sample_design(
            cfg,
            D,
            n_ctx=n_ctx_override,
            n_groups=n_groups,
            num_regimes=num_regimes,
        )

    # intervention_range_multiplier is unused here: do-values come from the
    # design's do_dist instead.
    is_nonlinear_scm = cfg.function_generator == "nonlinear_scm"
    prior = (
        LinearGaussianPrior.from_config(cfg)
        if is_linear_gaussian(cfg.function_generator)
        else None
    )
    fdict: dict[int, Any] = {}
    if not is_nonlinear_scm:
        if prior is not None and not is_legacy_key(cfg.function_generator):
            # New families receive the prior at construction.
            gen = REGISTRY[cfg.function_generator](
                num_variables=D, intervention_range_multiplier=1, prior=prior
            )
        else:
            gen = REGISTRY[cfg.function_generator](
                num_variables=D, intervention_range_multiplier=1
            )
        fdict = gen.generate_functions(graph)
        # Legacy keys only: patch eta / weight_mean onto the mechanisms (kept so the
        # random stream and the goldens are unchanged).
        if cfg.weight_scale != 1.0 and is_legacy_key(cfg.function_generator):
            # LinearNonIdentifiable draws w ~ N(0, eta * var1) at its call; eta is
            # read only there, so no random numbers change before that point.
            for f in fdict.values():
                f.eta = cfg.weight_scale
        if cfg.weight_mean != 0.0 and is_legacy_key(cfg.function_generator):
            # Signed-mean mixture prior: LinearNonIdentifiable adds sign * weight_mean
            # (sign = +-1 per edge) to w at its call. The sign is drawn only when
            # weight_mean != 0, so default configs keep the same random numbers.
            for f in fdict.values():
                f.weight_mean = cfg.weight_mean
        if cfg.scm_filter is not None:
            # Redraw (B, s2) for this graph until the SCM passes the MEC-invariant
            # filter, then fix them on the mechanisms; rows are simulated only for
            # the accepted draw. Off by default, so other configs keep their
            # random stream.
            drawn = draw_filtered(
                graph, prior, SCMFilter.from_mapping(cfg.scm_filter)
            )
            for j, f in fdict.items():
                pa = np.flatnonzero(graph[:, j])  # ascending, as X[:, pa] below
                f.set_parameters(
                    drawn["s2"][j], drawn["B"][pa, j], drawn["sign"][pa, j]
                )
            meta["scm_filter"] = {
                "draws": drawn["draws"],
                "capped": drawn["capped"],
            }

    # Row layout: [ref | ctx regime 0 | ... | ctx regime R-1 | qry]
    n_ref = cfg.n_ref
    n_ctx = int(sum(design.regime_sizes))
    n_qry = len(design.qry_targets)
    n_tot = n_ref + n_ctx + n_qry
    if cfg.function_generator in GP_FAMILIES and n_tot > cfg.max_total_rows_gp:
        raise ValueError(
            f"N_tot={n_tot} exceeds max_total_rows_gp={cfg.max_total_rows_gp} "
            f"for GP family {cfg.function_generator}"
        )

    # Build the intervention mask row by row: regime r's targets are set on
    # its n_r context rows, each query row gets its own targets. Reference
    # rows are never intervened on.
    X = np.zeros((n_tot, D), dtype=np.float64)
    int_mask = np.zeros((n_tot, D), dtype=bool)
    ctx_regime = np.repeat(
        np.arange(len(design.regime_sizes), dtype=np.int64), design.regime_sizes
    )
    row = n_ref
    for targets, n_r in zip(design.regime_targets, design.regime_sizes):
        for j in targets:
            int_mask[row : row + n_r, j] = True
        row += n_r
    for q, targets in enumerate(design.qry_targets):
        for j in targets:
            int_mask[n_ref + n_ctx + q, j] = True
    # Independent do-value per intervened cell.
    int_val = np.zeros((n_tot, D), dtype=np.float64)
    int_val[int_mask] = _sample_do_values(design.do_dist, int(int_mask.sum()))
    # Fixed do-values overwrite the draws (the draws still happen, so the RNG
    # stream is the same as without them).
    if design.regime_do_values is not None:
        row = n_ref
        for targets, n_r, v in zip(
            design.regime_targets, design.regime_sizes, design.regime_do_values
        ):
            if v is not None:
                for j in targets:
                    int_val[row : row + n_r, j] = v
            row += n_r
    # Per-row do-values (e.g. exact repeated batches from `_al_rollout_design`)
    # overwrite the independent draws.
    if design.regime_row_do_values is not None:
        row = n_ref
        for targets, n_r, vals in zip(
            design.regime_targets,
            design.regime_sizes,
            design.regime_row_do_values,
        ):
            if vals is not None:
                for j in targets:
                    int_val[row : row + n_r, j] = vals
            row += n_r
    # Clustered/repeated context do-values (AL-like batched regimes); skipped
    # completely when p_clustered_do == 0 or when `_al_rollout_design` already
    # supplied exact per-row do-values.
    if (
        design.regime_row_do_values is None
        and cfg.p_clustered_do > 0.0
        and np.random.rand() < cfg.p_clustered_do
    ):
        row = n_ref
        fixed_vals = design.regime_do_values or [None] * len(design.regime_targets)
        for targets, n_r, v in zip(
            design.regime_targets, design.regime_sizes, fixed_vals
        ):
            if targets and n_r > 0 and v is None:
                for j in targets:
                    int_val[row : row + n_r, j] = _sample_clustered_do_values(
                        design.do_dist, n_r, cfg.clustered_do_batch_size
                    )
            row += n_r

    # Per-node mechanism and standardisation constants, for diagnostics only
    # (returned through generate_task(..., return_debug=True)).
    mechanisms: dict[int, dict] = {}
    if is_nonlinear_scm:
        nl_cfg = NonlinearPriorConfig.from_mapping(cfg.nonlinear_prior)
        nl_rng = np.random.default_rng(
            np.random.randint(0, (1 << 31) - 1, size=4, dtype=np.int64)
        )
        nl_scm, nl_summary = simulate_nonlinear_scm_task(
            graph=graph,
            topo=topo,
            X=X,
            int_mask=int_mask,
            int_val=int_val,
            n_ref=n_ref,
            cfg=nl_cfg,
            rng=nl_rng,
        )
        for i in range(D):
            mechanisms[int(i)] = {
                "parents": nl_scm.parents[i].tolist(),
                "mechanism": nl_scm.mechanisms[i],
                "loc": 0.0,
                "scale": 1.0,
            }
        meta["_nonlinear_scm"] = nl_scm
        meta["nonlinear"] = nl_summary
    else:
        for i in topo:
            pa = np.where(graph[:, i])[0]
            # ONE call on ALL rows (see module docstring). Rows where i is
            # intervened also go through the mechanism; their outputs are
            # discarded below (for GPs this marginalises those points out).

            # evalutate the mechanism function for variable i
            # using the parent values for all rows (reference, context, query)
            out = np.asarray(fdict[i](X[:, pa]), dtype=np.float64).reshape(
                n_tot
            )
            loc, scale = 0.0, 1.0
            if cfg.normalise:
                # Statistics from the hidden observational reference rows only, so
                # the SCM does not depend on the design. Children then see
                # standardised parents, as in the original generator.
                ref = out[:n_ref]
                loc, scale = float(ref.mean()), max(float(ref.std()), 1e-6)
                out = _standardise(out, ref.mean(), ref.std())
            mechanisms[int(i)] = {
                "parents": pa.tolist(),
                "mechanism": fdict[i],
                "loc": loc,
                "scale": scale,
            }
            # Intervened cells take their do-value, so descendants see it.
            X[:, i] = np.where(int_mask[:, i], int_val[:, i], out)

    meta["_mechanisms"] = mechanisms  # popped in generate_task
    meta.update(
        {
            "family": cfg.function_generator,
            "D": D,
            "K": sum(1 for t in design.regime_targets if len(t) > 0),
            "has_obs": any(len(t) == 0 for t in design.regime_targets),
            "regime_sizes": list(design.regime_sizes),
            "do_dist": dict(design.do_dist),
            "alpha": design.alpha,
            "qry_types": classify_qry_targets(
                design.regime_targets, design.qry_targets
            ),
            "normalise": cfg.normalise,
        }
    )
    if prior is not None:
        meta["prior"] = dataclasses.asdict(prior)
        meta["is_iw_compatible"] = prior.is_iw_compatible
    return (
        X,
        int_mask,
        int_val,
        ctx_regime,
        graph,
        design,
        topo,
        n_ref,
        n_ctx,
        meta,
    )


def generate_task(
    cfg: MixedRegimeConfig,
    seed: int | tuple[int, ...],
    graph: np.ndarray | None = None,
    design: Design | None = None,
    num_variables: int | None = None,
    return_debug: bool = False,
    n_ctx: int | None = None,
    n_groups: int | None = None,
    permute: bool = True,
    num_regimes: int | None = None,
):
    """
    Generate one task. `graph` / `design` are sampled if not given;
    `num_variables` fixes D when neither is given.

    The same key (and the same explicit graph/design) always gives the same
    task on the same device type (CPU vs CUDA streams differ for GP/NN
    families). If the data are non-finite or exceed cfg.max_abs_value, the
    whole task is regenerated from key + (attempt,); an explicit graph/design
    is kept across attempts.

    Args:
    ----------
    cfg : MixedRegimeConfig
        Prior hyperparameters.

    seed : int | tuple[int, ...]
        A 6-tuple from `make_key`, or an int i, which is shorthand for
        make_key(SOURCE_ADHOC, 0, 0, i) (tests and ad hoc calls).

    graph : np.ndarray | None
        [D, D] DAG with graph[i, j] = 1 iff i -> j, in unpermuted indices.

    design : Design | None
        Design in unpermuted indices.

    num_variables : int | None
        Fixes D (e.g. one D per batch) when graph and design are not given.

    n_ctx : int | None
        Fixes the total number of context rows (e.g. one N_ctx per batch).
        Only valid when `design` is not given. None keeps the prior's draw and
        the exact RNG consumption of earlier versions.

    n_groups : int | None
        Grouped qry_mode only: fixes the number of question groups G (e.g. one
        G per batch). Only valid when `design` is not given.

    return_debug : bool
        Also return a debug dict.
        debug["mechanisms"] maps each unpermuted node index to {"parents",
        "mechanism", "loc", "scale"}: the mechanism object after its single
        call and the reference standardisation (0, 1 when normalise=False).
        Combine with debug["perm"] to map to the task's permuted indices.
        For `function_generator: nonlinear_scm`, debug["nonlinear_scm"] is
        the reusable `NonlinearSCM` already permuted to the task's variable
        indices (aligned with `task.graph`, `task.ctx_x`, `task.qry_x`).

    permute : bool
        Randomly permute the variables (default). False keeps the input
        labels, so an explicit graph/design is returned in its own indices.

    num_regimes : int | None
        Fixes the number of context regimes R = has_obs + K (e.g. one R per
        batch); (has_obs, K) is then drawn from the prior conditional on R.
        Only valid when `design` is not given. None keeps the prior's draw
        and its exact RNG consumption.

    Returns:
    ----------
    Task, or (Task, debug_dict) if return_debug=True. debug_dict holds the
    do-value buffers (after permutation / shuffling, aligned with the returned
    arrays), the variable permutation, the topological order (unpermuted) and
    the row counts.
    """
    if isinstance(seed, (int, np.integer)):
        key = make_key(SOURCE_ADHOC, 0, 0, int(seed))
    else:
        if len(seed) != 6:
            raise ValueError(
                f"seed key must be a 6-tuple from make_key, got {seed}"
            )
        key = make_key(*seed)

    if design is not None and n_ctx is not None:
        raise ValueError("Pass either an explicit design or n_ctx, not both")
    if n_groups is not None:
        if cfg.qry_mode != "grouped":
            raise ValueError("n_groups is only valid in grouped qry_mode")
        if design is not None:
            raise ValueError(
                "Pass either an explicit design or n_groups, not both"
            )
    if design is not None and num_regimes is not None:
        raise ValueError(
            "Pass either an explicit design or num_regimes, not both"
        )

    for attempt in range(cfg.max_resample_attempts + 1):
        res = _generate_once(
            cfg,
            key + (attempt,),
            graph,
            design,
            num_variables,
            n_ctx,
            n_groups,
            num_regimes,
        )
        X = res[0]
        # The bound keeps values far below the float32 max, so the cast at the
        # end cannot overflow to inf.
        finite = bool(np.isfinite(X).all())
        ok = finite and np.abs(X).max() <= cfg.max_abs_value
        if ok:
            break
        RESAMPLE_COUNTS["nonfinite" if not finite else "too_large"] += 1
    else:
        raise RuntimeError(
            f"Task with key {key} still non-finite or exceeding max_abs_value="
            f"{cfg.max_abs_value} after {cfg.max_resample_attempts} resamples"
        )
    X, int_mask, int_val, ctx_regime, g, des, topo, n_ref, n_ctx, meta = res
    mechanisms = meta.pop("_mechanisms")  # never stored in Task.meta
    nl_scm = meta.pop("_nonlinear_scm", None)
    # Computed on the rows that are returned (reference rows are dropped).
    max_abs = float(np.abs(X[n_ref:]).max())
    D = des.num_variables

    # Variable permutation, as in the original generator: new column k holds
    # old variable perm[k]; old index j moves to inv[j].
    perm = np.random.permutation(D)  # drawn even when unused: same RNG stream
    if not permute:
        perm = np.arange(D)
    inv = np.argsort(perm)
    X, int_mask, int_val = X[:, perm], int_mask[:, perm], int_val[:, perm]
    g = g[perm][:, perm]
    if "nonlinear" in meta:
        nl_meta = dict(meta["nonlinear"])
        for list_key in (
            "families",
            "modes",
            "noises",
            "r2",
            "node_scales",
            "node_redraws",
        ):
            nl_meta[list_key] = [nl_meta[list_key][int(p)] for p in perm]
        meta["nonlinear"] = nl_meta
    regime_targets = [tuple(int(inv[j]) for j in t) for t in des.regime_targets]
    qry_targets = [tuple(int(inv[j]) for j in t) for t in des.qry_targets]

    # Drop reference rows, split, shuffle context rows (one permutation for
    # all context arrays, so regimes are not contiguous). Query order is kept.
    ctx = slice(n_ref, n_ref + n_ctx)
    qry = slice(n_ref + n_ctx, None)
    shuffle = np.random.permutation(n_ctx)
    ctx_x = X[ctx][shuffle]
    ctx_int = int_mask[ctx][shuffle]
    ctx_val = int_val[ctx][shuffle]
    ctx_regime = ctx_regime[shuffle]
    qry_int = int_mask[qry]

    meta.update(
        {
            "seed_key": list(key),
            "used_key": list(key) + [attempt],
            "resample_attempts": attempt,
            "qry_targets": qry_targets,
            "n_groups": des.n_groups,
            "group_treatments": [int(inv[t]) for t in des.group_treatments],
            "group_types": list(des.group_types),
            "max_abs": max_abs,
            # GP/NN mechanisms draw from the CUDA stream when it is available.
            "device": (
                "cpu"
                if cfg.function_generator in CPU_ONLY_FAMILIES
                or not torch.cuda.is_available()
                else "cuda"
            ),
        }
    )
    if des.heldout_treatment is not None:
        # Held-out-treatment tasks only (heldout_treatment_prob > 0): the
        # permuted index of the treatment without context rows.
        meta["heldout_treatment"] = int(inv[des.heldout_treatment])
    task = Task(
        ctx_x=ctx_x.astype(np.float32),
        ctx_int=ctx_int.astype(bool),
        ctx_regime=ctx_regime.astype(np.int64),
        qry_x=X[qry].astype(np.float32),
        qry_int=qry_int.astype(bool),
        qry_tgt=~qry_int,
        graph=g.astype(np.int8),
        regime_targets=regime_targets,
        meta=meta,
        # Query rows are never shuffled, so group blocks stay contiguous.
        qry_group=(
            np.repeat(
                np.arange(des.n_groups, dtype=np.int64),
                qry_int.shape[0] // des.n_groups,
            )
            if des.n_groups > 0
            else None
        ),
    )
    if not return_debug:
        return task
    debug = {
        "ctx_int_val": ctx_val,
        "qry_int_val": int_val[qry],
        "perm": perm,
        "topo": topo,
        "n_ref": n_ref,
        "n_tot": X.shape[0],
        "mechanisms": mechanisms,  # unpermuted node index -> mechanism record
    }
    if nl_scm is not None:
        debug["nonlinear_scm"] = nl_scm.permuted(perm)
    return task, debug


# --------------------------------------------------------------------------- #
# Collation
# --------------------------------------------------------------------------- #


def task_from_dict(d: dict) -> Task:
    """Rebuild a Task from `dataclasses.asdict(task)` (the chunk format).

    Chunks written before grouped mode have no "qry_group"; Task then
    defaults it to all -1 (per-row).
    """
    return Task(**d)


def collate_tasks(tasks: list[Task], pad_D: int | None = None) -> dict[str, Any]:
    """Pad a list of tasks into a batch. Padding masks: True = padded.

    Rows are padded to the batch maxima Nc, Nq; variables to the batch max D or
    `pad_D`. Padded values are 0, padded flags are False, and `ctx_regime` is
    -1 on padded rows. `qry_tgt` is False on padded rows and variables.

    Args:
    ----------
    tasks : list[Task]
        Tasks to batch.

    pad_D : int | None
        Pad variables to this size instead of the batch max.

    Returns:
    ----------
    dict
        Tensors ctx_x, ctx_int, ctx_pad, qry_x, qry_int, qry_tgt, qry_pad,
        var_pad, graph, ctx_regime, qry_group ([B, Nq] int64, -1 in per-row
        mode and in padding) (shapes in the README) and "meta", the list of
        per-task meta dicts.
    """
    B = len(tasks)
    Ds = [t.ctx_x.shape[1] for t in tasks]
    D = max(Ds) if pad_D is None else int(pad_D)
    if D < max(Ds):
        raise ValueError(f"pad_D={pad_D} smaller than max task D={max(Ds)}")
    Nc = max(t.ctx_x.shape[0] for t in tasks)
    Nq = max(t.qry_x.shape[0] for t in tasks)

    # Start fully padded and fill in each task's valid block.
    ctx_x = np.zeros((B, Nc, D), dtype=np.float32)
    ctx_int = np.zeros((B, Nc, D), dtype=bool)
    ctx_pad = np.ones((B, Nc), dtype=bool)
    qry_x = np.zeros((B, Nq, D), dtype=np.float32)
    qry_int = np.zeros((B, Nq, D), dtype=bool)
    qry_tgt = np.zeros((B, Nq, D), dtype=bool)
    qry_pad = np.ones((B, Nq), dtype=bool)
    var_pad = np.ones((B, D), dtype=bool)
    graph = np.zeros((B, D, D), dtype=np.int8)
    ctx_regime = np.full((B, Nc), -1, dtype=np.int64)
    qry_group = np.full((B, Nq), -1, dtype=np.int64)

    for b, t in enumerate(tasks):
        nc, d = t.ctx_x.shape
        nq = t.qry_x.shape[0]
        ctx_x[b, :nc, :d] = t.ctx_x
        ctx_int[b, :nc, :d] = t.ctx_int
        ctx_pad[b, :nc] = False
        qry_x[b, :nq, :d] = t.qry_x
        qry_int[b, :nq, :d] = t.qry_int
        qry_tgt[b, :nq, :d] = t.qry_tgt
        qry_pad[b, :nq] = False
        var_pad[b, :d] = False
        graph[b, :d, :d] = t.graph
        ctx_regime[b, :nc] = t.ctx_regime
        qry_group[b, :nq] = t.qry_group

    out: dict[str, Any] = {
        k: torch.from_numpy(v)
        for k, v in {
            "ctx_x": ctx_x,
            "ctx_int": ctx_int,
            "ctx_pad": ctx_pad,
            "qry_x": qry_x,
            "qry_int": qry_int,
            "qry_tgt": qry_tgt,
            "qry_pad": qry_pad,
            "var_pad": var_pad,
            "graph": graph,
            "ctx_regime": ctx_regime,
            "qry_group": qry_group,
        }.items()
    }
    out["meta"] = [t.meta for t in tasks]
    return out


# --------------------------------------------------------------------------- #
# Batch shape
# --------------------------------------------------------------------------- #


class BatchShape(NamedTuple):
    """Shape shared by all tasks of one batch (streaming) or shape group (chunks).

    A field is None when it is left to the prior: per-task draw for
    `num_variables`, `context_size` and `num_regimes`, and per-row mode (no
    question groups) for `num_question_groups`.
    """

    num_variables: int | None
    context_size: int | None
    num_question_groups: int | None
    num_regimes: int | None = None


def draw_batch_shape(
    cfg: MixedRegimeConfig,
    rng: np.random.Generator,
    *,
    draw_num_variables: bool = True,
    draw_context_size: bool = True,
    draw_num_regimes: bool = False,
) -> BatchShape:
    """Draw the shape of one batch (or shape group) from `rng`.

    The draw order is fixed: D from cfg.num_variables, then the context size
    n_ctx from cfg.n_ctx_range according to cfg.n_ctx_dist, then (grouped
    qry_mode only) the number of question groups G from cfg.qry_groups. G is
    drawn last, so per-row batches consume the same draws as before grouped
    mode existed.

    `draw_num_variables=False` / `draw_context_size=False` skip that draw and
    leave the field None (the streaming dataset's same_variablenum_per_batch /
    same_nctx_per_batch flags). Streaming and chunk writing both call this
    function, so they sample batch shapes identically.

    `draw_num_regimes=True` (the same_numregimes_per_batch flag) also draws
    the number of context regimes R from `regime_count_probs`. R is drawn
    last, after G, so the other fields are the same with and without it. Its
    prior depends on D through min(k_max, D), so D must be known: either drawn
    here or unique in cfg.num_variables; otherwise ValueError.
    """
    num_variables = None
    context_size = None
    num_question_groups = None
    num_regimes = None
    if draw_num_variables:
        num_variables = int(rng.choice(cfg.num_variables))
    if draw_context_size:
        context_size = _sample_n_ctx(cfg, rng=rng)
    if cfg.qry_mode == "grouped":
        num_question_groups = int(rng.choice(cfg.qry_groups))
    if draw_num_regimes:
        probs = regime_count_probs(
            cfg, _num_variables_for_regime_prior(cfg, num_variables)
        )
        num_regimes = int(rng.choice(len(probs), p=probs))
    return BatchShape(
        num_variables, context_size, num_question_groups, num_regimes
    )


def _num_variables_for_regime_prior(
    cfg: MixedRegimeConfig, num_variables: int | None
) -> int:
    """D that the prior of R is computed for: the batch's D if it has one,
    else the single value of cfg.num_variables; ValueError if D varies
    within the batch."""
    if num_variables is not None:
        return num_variables
    if len(set(cfg.num_variables)) == 1:
        return cfg.num_variables[0]
    raise ValueError(
        "same_numregimes_per_batch needs one D per batch: the prior of the "
        "number of regimes depends on D through min(k_max, D), but D is "
        f"drawn per task from num_variables={cfg.num_variables}. Use "
        "same_variablenum_per_batch=True or a single num_variables value"
    )


def generate_task_with_shape(
    cfg: MixedRegimeConfig, key: tuple[int, ...], shape: BatchShape
) -> Task:
    """Generate one task of the given batch shape: the single generation call
    used by both MixedRegimeTaskDataset (streaming) and the chunk writer, so
    pre-simulated tasks come from exactly the procedure used on the fly."""
    return generate_task(
        cfg,
        key,
        num_variables=shape.num_variables,
        n_ctx=shape.context_size,
        n_groups=shape.num_question_groups,
        num_regimes=shape.num_regimes,
    )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


def _worker_info() -> tuple[int, int]:
    """(worker_id, num_workers) inside a DataLoader worker, else (0, 1)."""
    info = torch.utils.data.get_worker_info()
    return (0, 1) if info is None else (info.id, info.num_workers)


class MixedRegimeTaskDataset(IterableDataset):
    """
    On-the-fly generator yielding collated batches (use DataLoader with
    batch_size=None). Task key =
    make_key(SOURCE_STREAM, split_id, base_seed, epoch, worker_id, counter).

    By default every batch is padding-free: all its tasks share one D
    (same_variablenum_per_batch) and one context size N_ctx
    (same_nctx_per_batch), and N_qry is always cfg.n_qry. Both are drawn per
    batch from the SOURCE_STREAM_D key (D first, then N_ctx ~ U{n_ctx_range}),
    so each task's marginal prior is unchanged; only which tasks share a batch
    changes. In grouped qry_mode the number of question groups G is also drawn
    per batch from the same generator (after D and N_ctx), so every batch has
    one G.

    GP / NN mechanisms may move tensors to CUDA; with forked DataLoader workers
    use num_workers=0 for those families, or pre-generate chunks offline.

    Args:
    ----------
    cfg : MixedRegimeConfig
        Prior hyperparameters.

    batch_size : int
        Tasks per batch.

    base_seed : int
        Non-negative seed; part of every task key.

    same_variablenum_per_batch : bool
        Use one D per batch (no variable padding).

    iterations_per_epoch : int | None
        Batches per epoch, split across workers. None = infinite.

    split : str
        "train", "val" or "test" (see SPLIT_IDS). Different splits never share
        tasks, even with the same base_seed.

    fresh_each_epoch : bool
        False for validation and test, which must yield the same tasks on every
        pass.

    same_nctx_per_batch : bool
        Use one context size per batch (no context-row padding).

    same_numregimes_per_batch : bool
        Use one number of context regimes R = has_obs + K per batch. R is
        drawn per batch from `regime_count_probs` (after D, N_ctx and G, so
        those are unchanged), and each task draws (has_obs, K) from the prior
        conditional on R, so the prior over tasks is unchanged; only which
        tasks share a batch changes. Needs one D per batch
        (same_variablenum_per_batch, or a single value in cfg.num_variables).
        Default False: tasks are generated exactly as without the option.

    Fresh tasks per epoch (fresh_each_epoch=True) work in all three DataLoader setups:
    - persistent workers (what CausalInferenceTrainer uses when num_workers > 0):
      each worker's copy keeps its counters, so later epochs continue with new keys;
    - num_workers=0: a single object, counters keep growing;
    - non-persistent workers: each epoch starts from a fresh copy (counters reset),
      so set_epoch(epoch) must be called each epoch (see SetEpochCallback).
    With fresh_each_epoch=False every pass yields the same tasks (validation/test).
    """

    def __init__(
        self,
        cfg: MixedRegimeConfig,
        batch_size: int,
        base_seed: int,
        same_variablenum_per_batch: bool = True,
        iterations_per_epoch: int | None = None,
        split: str = "train",
        fresh_each_epoch: bool = True,
        same_nctx_per_batch: bool = True,
        same_numregimes_per_batch: bool = False,
    ):
        if base_seed < 0:
            raise ValueError("base_seed must be >= 0")
        if same_numregimes_per_batch and not same_variablenum_per_batch:
            _num_variables_for_regime_prior(cfg, None)  # raises if D varies
        self.cfg = cfg
        self.batch_size = batch_size
        self.base_seed = base_seed
        self.same_variablenum_per_batch = same_variablenum_per_batch
        self.same_nctx_per_batch = same_nctx_per_batch
        self.same_numregimes_per_batch = same_numregimes_per_batch
        self.iterations_per_epoch = iterations_per_epoch
        self.split_id = SPLIT_IDS[split]
        self.fresh_each_epoch = fresh_each_epoch
        self.epoch = 0
        # Key counters live on the object so that, with fresh_each_epoch, a
        # later pass over the same object (or persistent worker copy)
        # continues with new keys instead of replaying the first epoch.
        self._counter = 0
        self._batch_idx = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch; tasks differ between epochs. Call from the main process."""
        self.epoch = int(epoch)

    def __len__(self):
        if self.iterations_per_epoch is None:
            raise TypeError("Infinite dataset has no length")
        return self.iterations_per_epoch

    def __iter__(self):
        worker_id, num_workers = _worker_info()
        # Split the epoch's batches across workers (same as the original
        # InterventionDatasetGenerator); the first workers take the remainder.
        if self.iterations_per_epoch is None:
            iterations: int | None = None
        else:
            iterations = self.iterations_per_epoch // num_workers
            if worker_id < self.iterations_per_epoch % num_workers:
                iterations += 1

        # self.epoch is NOT advanced here: non-persistent DataLoader workers get
        # a fresh copy of the dataset each epoch, so an increment made in a
        # worker would be lost. The epoch comes from set_epoch.
        if not self.fresh_each_epoch:
            self._counter = self._batch_idx = 0
        done = 0  # batches yielded in this pass
        while iterations is None or done < iterations:
            shape = BatchShape(None, None, None)
            if (
                self.same_variablenum_per_batch
                or self.same_nctx_per_batch
                or self.same_numregimes_per_batch
                or self.cfg.qry_mode == "grouped"
            ):
                # Separate key source for the batch shape so it does not reuse
                # task streams.
                shape_key = make_key(
                    SOURCE_STREAM_D,
                    self.split_id,
                    self.base_seed,
                    self.epoch,
                    worker_id,
                    self._batch_idx,
                )
                shape = draw_batch_shape(
                    self.cfg,
                    np.random.default_rng(list(shape_key)),
                    draw_num_variables=self.same_variablenum_per_batch,
                    draw_context_size=self.same_nctx_per_batch,
                    draw_num_regimes=self.same_numregimes_per_batch,
                )
            tasks = []
            for _ in range(self.batch_size):
                key = make_key(
                    SOURCE_STREAM,
                    self.split_id,
                    self.base_seed,
                    self.epoch,
                    worker_id,
                    self._counter,
                )
                tasks.append(generate_task_with_shape(self.cfg, key, shape))
                self._counter += 1
            self._batch_idx += 1
            done += 1
            yield collate_tasks(tasks)


def list_chunks(chunk_dir: str) -> list[str]:
    """Sorted paths of the chunk_*.pt files in `chunk_dir`."""
    return sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.pt")))


def load_chunk(path: str) -> list[Task]:
    """Load one chunk file as a list of Tasks."""
    # Chunks hold numpy arrays + python objects, so weights_only must be False.
    # Only load chunks you generated yourself.
    return [task_from_dict(d) for d in torch.load(path, weights_only=False)]


class MixedRegimeChunkDataset(IterableDataset):
    """
    Streams chunk files written by create_mixed_regime_chunks.py and yields
    collated batches (use DataLoader with batch_size=None). Chunk files are
    sharded across DataLoader workers. With shuffle=True, chunk order is
    shuffled per epoch and tasks pass through a shuffle buffer. With
    same_variablenum_per_batch=True, batches are bucketed by the exact shape
    (D, N_ctx), so they are padding-free when the chunks were written with
    --shape_group_size (N_qry is always cfg.n_qry). With
    same_numregimes_per_batch=True the bucket also includes the task's number
    of context regimes R, so every batch has one R.

    Requirements for full, padding-free batches and an exact len():
    - chunks written with shape groups, i.e. shape_group_size > 0 with
      chunk_size and num_tasks multiples of it (the writer enforces this), so
      every group lies in one chunk file and is read by one DataLoader worker;
    - shape_group_size % batch_size == 0, so every group splits into whole
      batches.
    __init__ warns when config.json shows these do not hold, and len() then
    raises TypeError (CausalInferenceTrainer needs an exact length to run
    validation on the last batch of an epoch).

    Use shuffle=False for validation and test. CausalInferenceTrainer runs
    validation many times per epoch, and reshuffling changes the batch
    composition, and with it the mean of per-batch losses.

    Args:
    ----------
    chunk_dir : str
        Directory containing chunk_*.pt files.

    batch_size : int
        Tasks per batch.

    shuffle : bool
        Shuffle chunk order and tasks. False streams tasks in file order.

    seed : int
        Seed for the shuffling.

    same_variablenum_per_batch : bool
        Only batch tasks with the same shape (D, N_ctx) together.

    same_numregimes_per_batch : bool
        Only batch tasks with the same number of context regimes R together.
        Whole batches (and an exact len()) need chunks written with
        --same_numregimes_per_batch, where every shape group has one R. For
        other chunk directories the tasks are still bucketed by R, with one
        warning: each shape group then splits into several buckets, most of
        them partial, and len() is no longer exact without
        iterations_per_epoch. Default False.

    shuffle_buffer_size : int
        Number of tasks held in the shuffle buffer.

    drop_last : bool
        Drop incomplete batches at the end of the epoch. With False, one
        partial batch per shape (D, N_ctx) is emitted at the end of each epoch,
        so batch sizes vary; use True for training if fixed batch sizes matter.
        With shape groups that are multiples of batch_size there are no
        partial batches.

    pad_D : int | None
        Passed to `collate_tasks`. Reintroduces variable padding, so it must
        stay None for the current encoder (it cannot mask padded variables).

    num_workers : int
        The DataLoader's num_workers. Only used by len() when
        same_variablenum_per_batch=False, where partial batches are counted per
        worker.

    iterations_per_epoch : int | None
        None: one epoch is one pass over the chunk files (len() as above). An
        integer makes an epoch exactly that many batches, like
        MixedRegimeTaskDataset: len() == iterations_per_epoch, and each
        DataLoader worker yields its share (the first workers take the
        remainder) from an endless stream of passes over its files. Pass p
        reshuffles the file order and the shuffle buffer with the seed
        [seed, p, worker_id], which also changes which worker reads which
        files. Buckets are not flushed between passes, so no batch is ever
        partial. The stream lives on the object: with persistent workers and
        with num_workers=0 an epoch continues where the last one stopped. A
        fresh copy (non-persistent workers, or a run restarted with
        --resume_full) starts at pass `self.epoch` (see set_epoch): this
        re-seeds the data order rather than restoring the exact position.

    Without iterations_per_epoch the internal epoch counter advances in
    __iter__. That works with persistent workers (each worker's copy keeps
    counting) and with num_workers=0. With non-persistent workers each epoch
    gets a fresh copy, so call `set_epoch(epoch)` before each epoch (see
    SetEpochCallback). With iterations_per_epoch the pass counter is kept
    separately and set_epoch only sets where a fresh copy starts.
    """

    def __init__(
        self,
        chunk_dir: str,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        same_variablenum_per_batch: bool = True,
        shuffle_buffer_size: int = 2048,
        drop_last: bool = False,
        pad_D: int | None = None,
        num_workers: int = 0,
        iterations_per_epoch: int | None = None,
        same_numregimes_per_batch: bool = False,
    ):
        if iterations_per_epoch is not None and iterations_per_epoch <= 0:
            raise ValueError("iterations_per_epoch must be positive or None")
        self.chunk_dir = chunk_dir
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.same_variablenum_per_batch = same_variablenum_per_batch
        self.same_numregimes_per_batch = same_numregimes_per_batch
        # True if every shape group of the chunk directory holds one R.
        self._written_with_same_numregimes = False
        self.shuffle_buffer_size = shuffle_buffer_size
        self.drop_last = drop_last
        self.pad_D = pad_D
        self.num_workers = num_workers
        self.iterations_per_epoch = iterations_per_epoch
        self.epoch = 0
        # Endless stream of batches (iterations_per_epoch mode), created at the
        # first iteration and kept for later epochs; see _endless_batches.
        self._endless_stream = None
        self._endless_stream_owner: tuple[int, int] | None = None
        if not list_chunks(chunk_dir):
            raise FileNotFoundError(f"No chunk_*.pt files in {chunk_dir}")
        # Sizes from config.json (None if absent); used by __len__.
        self._num_tasks: int | None = None
        self._chunk_size: int | None = None
        self._group: int | None = None
        config_path = os.path.join(chunk_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                info = json.load(f)
            if info.get("device") == "cuda":
                warnings.warn(
                    f"Chunks in {chunk_dir} were generated with CUDA; they "
                    "are reproducible only on the same device type.",
                    stacklevel=2,
                )
            self._num_tasks = info.get("num_tasks")
            self._chunk_size = info.get("chunk_size")
            self._group = info.get("shape_group_size")
            self._written_with_same_numregimes = bool(
                info.get("same_numregimes_per_batch", False)
            )
            group = self._group or 0
            if same_variablenum_per_batch and group == 0:
                warnings.warn(
                    f"{chunk_dir}: chunks were written without shape groups; "
                    "batches will need padding, which the current encoder "
                    "cannot mask",
                    stacklevel=2,
                )
            if group > 0 and group % batch_size != 0:
                warnings.warn(
                    f"{chunk_dir}: shape_group_size={group} is not a multiple "
                    f"of batch_size={batch_size}; each group ends in a partial "
                    "batch",
                    stacklevel=2,
                )
        if same_numregimes_per_batch and not self._written_with_same_numregimes:
            warnings.warn(
                f"{chunk_dir}: chunks were not written with "
                "--same_numregimes_per_batch; tasks are still bucketed by "
                "their number of regimes, but each shape group then splits "
                "into several buckets, so many partial buckets are expected",
                stacklevel=2,
            )

    def _bucket(self, t: Task) -> tuple[int, ...]:
        """Bucket of a task: tasks are batched only within one bucket."""
        key = _bucket_key(t) if self.same_variablenum_per_batch else (0, 0)
        if self.same_numregimes_per_batch:
            key = (*key, _num_regimes(t))
        return key

    def __len__(self) -> int:
        """Number of batches per epoch (summed over DataLoader workers).

        Exact when the chunks were written with shape groups (chunk_size and
        num_tasks multiples of shape_group_size, enforced by the writer) and
        shape_group_size % batch_size == 0: every group then lies in one chunk,
        is read by one worker, and splits into whole batches. With
        same_numregimes_per_batch the chunks must also have been written with
        --same_numregimes_per_batch.

        With same_variablenum_per_batch=False (one bucket, padding allowed) the
        count is per worker (see num_workers), using this epoch's assignment of
        chunk files to workers. It is the same for every epoch when num_tasks
        is a multiple of chunk_size.

        With iterations_per_epoch set, that number.
        """
        if self.iterations_per_epoch is not None:
            return self.iterations_per_epoch
        if self._num_tasks is None or self._group is None:
            raise TypeError(
                f"len() needs num_tasks and shape_group_size from "
                f"{self.chunk_dir}/config.json; regenerate the chunks with "
                "create_mixed_regime_chunks.py"
            )
        if self.same_numregimes_per_batch and not (
            self._written_with_same_numregimes
        ):
            raise TypeError(
                f"len() is not exact for {self.chunk_dir}: with "
                "same_numregimes_per_batch the chunks must be written with "
                "--same_numregimes_per_batch (or pass iterations_per_epoch); "
                "otherwise partial batches make the count depend on the data"
            )
        if not self.same_variablenum_per_batch:
            return sum(
                -(-n // self.batch_size)
                if not self.drop_last
                else n // self.batch_size
                for n in self._tasks_per_worker()
            )
        if self._group == 0 or self._group % self.batch_size != 0:
            raise TypeError(
                f"len() is not exact for {self.chunk_dir}: shape_group_size="
                f"{self._group} must be > 0 and a multiple of batch_size="
                f"{self.batch_size}; otherwise partial batches make the count "
                "depend on the shuffle"
            )
        return self._num_tasks // self.batch_size

    def _worker_paths(
        self, worker_id: int, num_workers: int, pass_index: int | None = None
    ) -> list[str]:
        """Chunk files read by one worker in one pass (same order as __iter__).

        `pass_index` defaults to self.epoch."""
        paths = list_chunks(self.chunk_dir)
        # Chunk order must not depend on worker_id, so every worker shuffles
        # identically before taking its own slice.
        if self.shuffle:
            pass_index = self.epoch if pass_index is None else pass_index
            perm = np.random.default_rng([self.seed, pass_index]).permutation(
                len(paths)
            )
            paths = [paths[i] for i in perm]
        return paths[worker_id::num_workers]

    def _tasks_per_worker(self) -> list[int]:
        """Task count per worker from config.json sizes, without loading files.

        All chunks hold chunk_size tasks except possibly the last one.
        """
        assert self._num_tasks is not None and self._chunk_size is not None
        all_paths = list_chunks(self.chunk_dir)
        last = all_paths[-1]
        last_size = self._num_tasks - (len(all_paths) - 1) * self._chunk_size
        nw = max(1, self.num_workers)
        return [
            sum(
                last_size if p == last else self._chunk_size
                for p in self._worker_paths(w, nw)
            )
            for w in range(nw)
        ]

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to seed the next iteration's shuffle."""
        self.epoch = epoch

    def _task_stream(self, rng: np.random.Generator, paths: list[str]):
        """Yield the tasks of `paths`, through a shuffle buffer if shuffling."""
        if not self.shuffle:
            for p in paths:
                yield from load_chunk(p)
            return
        # Fill the buffer, then emit a random element for each new task;
        # the leftovers are shuffled and emitted at the end.
        buffer: list[Task] = []
        for p in paths:
            for t in load_chunk(p):
                buffer.append(t)
                if len(buffer) >= self.shuffle_buffer_size:
                    k = int(rng.integers(len(buffer)))
                    buffer[k], buffer[-1] = buffer[-1], buffer[k]
                    yield buffer.pop()
        rng.shuffle(buffer)  # type: ignore[arg-type]
        yield from buffer

    def _endless_batches(self, worker_id: int, num_workers: int, first_pass: int):
        """Batches of pass first_pass, first_pass + 1, ... without end.

        Bucket contents stay across passes, so a batch is never cut at a pass
        boundary."""
        buckets: dict[tuple[int, ...], list[Task]] = defaultdict(list)
        pass_index = first_pass
        while True:
            rng = np.random.default_rng([self.seed, pass_index, worker_id])
            paths = self._worker_paths(worker_id, num_workers, pass_index)
            yielded = 0
            for t in self._task_stream(rng, paths):
                key = self._bucket(t)
                buckets[key].append(t)
                if len(buckets[key]) == self.batch_size:
                    yielded += 1
                    yield collate_tasks(buckets.pop(key), pad_D=self.pad_D)
            if yielded == 0 and not buckets:
                raise RuntimeError(
                    f"DataLoader worker {worker_id} of {num_workers} has no "
                    f"tasks in {self.chunk_dir}: use fewer workers than chunk "
                    "files"
                )
            pass_index += 1

    def _iterate_fixed_length_epoch(self, worker_id: int, num_workers: int):
        """This worker's share of iterations_per_epoch batches."""
        assert self.iterations_per_epoch is not None
        share = self.iterations_per_epoch // num_workers
        if worker_id < self.iterations_per_epoch % num_workers:
            share += 1
        if self._endless_stream_owner != (worker_id, num_workers):
            self._endless_stream = self._endless_batches(
                worker_id, num_workers, first_pass=self.epoch
            )
            self._endless_stream_owner = (worker_id, num_workers)
        assert self._endless_stream is not None
        for _ in range(share):
            yield next(self._endless_stream)

    def __iter__(self):
        worker_id, num_workers = _worker_info()
        if self.iterations_per_epoch is not None:
            yield from self._iterate_fixed_length_epoch(worker_id, num_workers)
            return
        rng = np.random.default_rng([self.seed, self.epoch, worker_id])
        paths = self._worker_paths(worker_id, num_workers)
        self.epoch += 1

        # One bucket per exact shape (D, N_ctx), plus G in grouped mode (or a
        # single bucket), plus R with same_numregimes_per_batch; emit a batch
        # when one is full.
        buckets: dict[tuple[int, ...], list[Task]] = defaultdict(list)
        for t in self._task_stream(rng, paths):
            key = self._bucket(t)
            buckets[key].append(t)
            if len(buckets[key]) == self.batch_size:
                yield collate_tasks(buckets.pop(key), pad_D=self.pad_D)
        if not self.drop_last:
            for key in sorted(buckets):
                yield collate_tasks(buckets[key], pad_D=self.pad_D)


def _bucket_key(t: Task) -> tuple[int, ...]:
    """Exact batch shape of a task: (D, N_ctx), plus G in grouped mode."""
    n_groups = t.meta.get("n_groups", 0)
    if n_groups:
        return (t.ctx_x.shape[1], t.ctx_x.shape[0], n_groups)
    return (t.ctx_x.shape[1], t.ctx_x.shape[0])


def _num_regimes(t: Task) -> int:
    """Number of context regimes R of a task: its distinct intervention-target
    sets among the context rows (what the model's regime grouping sees)."""
    return len(np.unique(t.ctx_int, axis=0))


def num_chunks(num_tasks: int, chunk_size: int) -> int:
    """Number of chunk files needed for `num_tasks` tasks."""
    return math.ceil(num_tasks / chunk_size)
