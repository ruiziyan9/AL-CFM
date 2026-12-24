"""Evaluation loops: tasks x model x oracle -> table of scores.

In the k-shot loops the model is scored against the truth by functions that
never touch the oracle, and the oracle by separate ones on the same truth
samples; `run_kshot_prior(with_oracle=False)` evaluates the model alone.

Each `run_*` takes a loaded model (see `model_api.load_model`) and returns
plain results (pandas DataFrames or a dict); writing files, printing summaries
and plotting are left to the caller.
"""

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import torch

from CITNP.evaluation.metrics import (
    correlation_error,
    implied_slope,
    kl_mc,
    kl_truth_joint_model,
    kl_truth_product_of_marginals,
    mean_abs_correlation,
    mix_logpdf,
    mixture_moments,
    naive_slope,
    obs_cov,
    oracle_mixture_on_grid,
    oracle_moments,
    oracle_weights,
    sample_oracle,
    sample_truth,
    sample_truth_joint,
    truth_joint_logpdf,
    truth_logpdf,
    variance_ratio,
)
from CITNP.evaluation.model_api import (
    context_states,
    effective_components,
    joint_log_density,
    joint_marginal_mixture,
    joint_mixture_mean_and_covariance,
    mixture_cdf,
    mixture_logpdf,
    predict_joint_mixture,
    predict_mixture,
    probe_points,
)
from CITNP.evaluation.oracle import LinGaussOracle, dag_key
from CITNP.evaluation.probes import fit_linear_probe
from CITNP.evaluation.tasks import (
    DESIGNS,
    OBSERVATIONAL_DESIGN,
    QUERIES,
    check_context_size,
    confounder_scm,
    context_designs,
    default_n_obs,
    empirical_graph_prior,
    example_design_name,
    format_graph_edges,
    make_context,
    make_pools,
    node_pools,
    observational_pool,
    oracle_prior,
    pair_design_pools,
    prior_design_names,
    prior_scm,
    qname,
    query_type,
    random_confounder_scm,
    rao_blackwell_graph_prior,
    require_exact_oracle,
    resolve_graph_prior_samples,
    scm_suite,
    validate_fixed_graph,
)


# --------------------------------------------------------------------------- #
# Shared pieces of the k-shot loops
# --------------------------------------------------------------------------- #
def _build_contexts(obs_x, obs_m, pools, k_list, perm_seed, designs=None):
    """Nested k-shot contexts: obs rows + the first k rows of a pool, shuffled.

    Args:
    ----------
    obs_x, obs_m : np.ndarray
        Observational rows [n_obs, D] and their intervention mask.

    pools : dict
        design -> (x, mask, target node per row), as from `make_pools`.

    k_list : list[int]
        Sorted values of k; k = 0 gives one shared context labelled "obs".

    perm_seed : list[int]
        Seed prefix; context number c and size k are shuffled with
        default_rng([*perm_seed, c, k]).

    designs : list[str] | None
        Pool keys in context order (default: the keys of `pools`).

    Returns:
    ----------
    List of (design, k, x, m, intervened nodes), the "obs" context first.
    """
    designs = list(pools) if designs is None else designs
    specs = [("obs", 0)] + [(d, k) for d in designs for k in k_list if k > 0]
    out = []
    for c_i, (design, k) in enumerate(specs):
        nodes: frozenset[int]  # intervened nodes in this context
        if k == 0:
            x, m, nodes = obs_x, obs_m, frozenset()
        else:
            px, pm, _ = pools[design]
            x = np.concatenate([obs_x, px[:k]])
            m = np.concatenate([obs_m, pm[:k]])
            # Intervened nodes of the k rows, from the mask: the target node(s)
            # for an interventional pool, and none for the observational pool
            # (its mask is all False). Equal to the pool's per-row targets for
            # every interventional pool, so existing contexts are unchanged.
            nodes = frozenset(int(j) for j in np.where(pm[:k].any(axis=0))[0])
        perm = np.random.default_rng([*perm_seed, c_i, k]).permutation(len(x))
        out.append((design, k, x[perm], m[perm], nodes))
    return out


def _fit_oracle(
    x, m, data_cfg, graph_prior, D, *, allow_unfiltered: bool = False
):
    """Fit the exact Bayesian oracle on one context.

    Args:
    ----------
    x, m : np.ndarray
        Context rows [n, D] and their intervention mask.

    data_cfg : MixedRegimeConfig
        Training data config (gives the oracle's parameter prior).

    graph_prior : dict
        dag_key -> log prior of the oracle.

    D : int
        Number of variables.

    allow_unfiltered : bool
        Allow using the unfiltered conjugate prior as a reference baseline on
        configs with `scm_filter`.

    Returns:
    ----------
    The fitted `LinGaussOracle`.
    """
    return LinGaussOracle(
        D,
        log_graph_prior=graph_prior,
        prior=oracle_prior(data_cfg, allow_unfiltered=allow_unfiltered),
    ).fit(x, m)


def _predict_context(predict, x, m, Ts, Ys, grid, flag_ablation):
    """Run the model on one context: all queries in one batch.

    Args:
    ----------
    predict : callable
        (x, m, Ts, Ys, grid, zero_flags=False) -> (mu, sd, logw), each with
        a leading query axis; e.g. `functools.partial(predict_mixture,
        model, device=...)`.

    flag_ablation : bool
        Also predict with the intervention flags zeroed.

    Returns:
    ----------
    (model prediction, flag-ablated prediction or None).
    """
    mod = predict(x, m, Ts, Ys, grid)
    mod_nf = None
    if flag_ablation:
        mod_nf = predict(x, m, Ts, Ys, grid, zero_flags=True)
    return mod, mod_nf


# Last entry of the seed sequences of the two sample generators of a context.
# The truth samples and the oracle's own samples come from separate
# generators, so the truth samples, and with them every model-against-truth
# score, do not depend on whether the oracle is scored.
_TRUTH_SAMPLE_STREAM = 99
_ORACLE_SAMPLE_STREAM = 98

# The extra-observational pool is drawn from its own generator, seeded with
# the identifiers of the interventional pools ([base_seed, D, task]) and this
# distinct last entry, so that adding it changes no other pool's draws.
_OBSERVATIONAL_POOL_STREAM = 23

# Component block size of `mix_logpdf` in the query scores (bounds memory for
# large oracle mixtures; mixtures with <= this many components are unchunked).
_MIX_CHUNK = 8192

# Column order of the scores of one query: `_score_model_query` and
# `_score_oracle_query` each fill their own columns, `_join_query_scores`
# puts them in this order. A column that was not computed (the naive-slope
# and flag-ablation columns are optional) is left out.
_QUERY_SCORE_COLUMNS = [
    "kl_truth_model", "kl_truth_oracle", "kl_oracle_model",
    "kl_oracle_model_noflag", "kl_truth_model_noflag", "excess_kl_truth",
    "slope_truth", "slope_naive_obs", "slope_oracle", "slope_sd_oracle",
    "slope_model", "intercept_model", "slope_err_model_truth",
    "slope_err_oracle_truth", "slope_err_naive_truth",
    "var_ratio_model_oracle",
]  # fmt: skip
# The same for the table with one row per do-value.
_DO_VALUE_SCORE_COLUMNS = [
    "t", "kl_truth_model", "kl_truth_oracle", "kl_oracle_model",
    "mean_truth", "sd_truth", "mean_oracle", "sd_oracle", "mean_model",
    "sd_model",
]  # fmt: skip
# The columns of the two tables that `_score_oracle_query` fills; without the
# oracle they hold missing values (`_missing_oracle_scores`).
_ORACLE_QUERY_SCORE_COLUMNS = [
    "kl_truth_oracle", "kl_oracle_model", "kl_oracle_model_noflag",
    "excess_kl_truth", "slope_oracle", "slope_sd_oracle",
    "slope_err_oracle_truth", "var_ratio_model_oracle",
]  # fmt: skip
_ORACLE_DO_VALUE_SCORE_COLUMNS = [
    "kl_truth_oracle", "kl_oracle_model", "mean_oracle", "sd_oracle",
]  # fmt: skip


@dataclass
class _ModelQueryScores:
    """Scores of the model against the truth for one query of one context
    (`_score_model_query`), with what `_score_oracle_query` reuses so that
    the oracle is scored on the same truth samples.

    Attributes:
    ----------
    fields : dict
        Model-against-truth score columns, averaged over the do-value grid.

    rows_by_do_value : list[dict]
        The model-against-truth columns of each do-value on the grid.

    truth_samples : torch.Tensor
        y drawn from the true do-distribution [n_t, n_y].

    truth_log_density : torch.Tensor
        Log density of `truth_samples` under the truth [n_t, n_y].

    kl_truth_model : np.ndarray
        KL(truth || model) per do-value [n_t].

    model_mixture : tuple of Tensor
        (mu, sd, logw) of the model for this query, each [n_t, K].

    model_mixture_no_flags : tuple of Tensor | None
        The same with the intervention flags zeroed, if predicted.

    model_variance : np.ndarray
        Predictive variance of the model per do-value [n_t].
    """

    fields: dict
    rows_by_do_value: list[dict]
    truth_samples: torch.Tensor
    truth_log_density: torch.Tensor
    kl_truth_model: np.ndarray
    model_mixture: tuple
    model_mixture_no_flags: tuple | None
    model_variance: np.ndarray


def _score_model_query(
    mod, mod_nf, qi, truth, grid, g, truth_rng, *, n_y, dev, naive=None
):
    """Scores of the model against the truth for one query of one context:
    KL(truth || model), with `mod_nf` also KL(truth || model with the
    intervention flags zeroed) on the same truth samples, the model's
    implied slope and intercept, and its predictive mean and spread at each
    do-value. Never touches the oracle.

    Args:
    ----------
    mod, mod_nf : tuple of Tensor
        Batched predictions from `_predict_context`; `qi` indexes the query.

    truth : tuple[float, float]
        (slope, variance) of the true do-distribution.

    grid : np.ndarray
        Do-values [n_t].

    g : torch.Tensor
        `grid` as a float64 tensor on `dev`.

    truth_rng : np.random.Generator
        Draws the truth samples: n_y values of y per do-value.

    naive : float | None
        Naive observational slope; if given, the naive-slope columns are
        added.

    Returns:
    ----------
    `_ModelQueryScores`: the score columns (the caller adds the identifying
    columns) and the truth samples for `_score_oracle_query`.
    """
    b, v = truth
    y_true = torch.tensor(sample_truth(b, v, grid, n_y, truth_rng), device=dev)
    lp_true = truth_logpdf(b, v, g, y_true)

    m_par = tuple(p[qi] for p in mod)
    nf_par = None if mod_nf is None else tuple(p[qi] for p in mod_nf)
    kl_tm = kl_mc(lp_true, mix_logpdf(y_true, *m_par, chunk=_MIX_CHUNK))

    # moments
    mean_m, var_m = mixture_moments(*(p.cpu().numpy() for p in m_par))
    slope_m, icpt_m = implied_slope(grid, mean_m)

    fields = {"kl_truth_model": float(kl_tm.mean())}
    if nf_par is not None:
        kl_tm_nf = kl_mc(lp_true, mix_logpdf(y_true, *nf_par, chunk=_MIX_CHUNK))
        fields["kl_truth_model_noflag"] = float(kl_tm_nf.mean())
    fields["slope_truth"] = float(b)
    if naive is not None:
        fields["slope_naive_obs"] = naive
    fields.update({
        "slope_model": float(slope_m), "intercept_model": float(icpt_m),
        "slope_err_model_truth": float(slope_m - b),
    })  # fmt: skip
    if naive is not None:
        fields["slope_err_naive_truth"] = float(naive - b)
    rows_t = [
        {
            "t": float(tv),
            "kl_truth_model": float(kl_tm[ti]),
            "mean_truth": float(b * tv), "sd_truth": float(np.sqrt(v)),
            "mean_model": float(mean_m[ti]),
            "sd_model": float(np.sqrt(max(var_m[ti], 0.0))),
        }
        for ti, tv in enumerate(grid)
    ]  # fmt: skip
    return _ModelQueryScores(
        fields=fields,
        rows_by_do_value=rows_t,
        truth_samples=y_true,
        truth_log_density=lp_true,
        kl_truth_model=kl_tm,
        model_mixture=m_par,
        model_mixture_no_flags=nf_par,
        model_variance=var_m,
    )


def _score_oracle_query(
    orc, model_scores, T, Y, truth, grid, g, oracle_rng, *, n_y, n_mc,
    min_graph_prob, oracle_seed, dev, param_cache=None,
    oracle_budget="per_dag",
):  # fmt: skip
    """Scores that involve the exact oracle for one query of one context:
    KL(truth || oracle) on the truth samples of `model_scores`,
    KL(oracle || model) with and without the intervention flags, the excess
    KL(truth || model) - KL(truth || oracle), the oracle's implied slope and
    its spread, the model / oracle variance ratio, and the oracle's
    predictive mean and spread at each do-value.

    Args:
    ----------
    orc : LinGaussOracle
        Oracle fitted on the context (`_fit_oracle`).

    model_scores : _ModelQueryScores
        From `_score_model_query` for the same query.

    truth : tuple[float, float]
        (slope, variance) of the true do-distribution.

    g : torch.Tensor
        `grid` as a float64 tensor on `dev`.

    oracle_rng : np.random.Generator
        Draws the oracle's own samples: n_y values of y per do-value from
        the oracle's predictive, for KL(oracle || model).

    param_cache : dict | None
        Oracle parameter cache of this context (see
        `LinGaussOracle.predictive_components`).

    oracle_budget : str
        "per_dag" or "total" (see `LinGaussOracle.predictive_components`).

    Returns:
    ----------
    (row fields, per-do-value rows): dicts holding only the oracle's score
    columns; join them with the model's by `_join_query_scores`.
    """
    b, _ = truth
    y_true, lp_true = model_scores.truth_samples, model_scores.truth_log_density
    kl_tm = model_scores.kl_truth_model

    # exact Bayes p_B
    log_w, slope, var = orc.predictive_components(
        T,
        Y,
        n_mc=n_mc,
        min_graph_prob=min_graph_prob,
        seed=oracle_seed,
        param_cache=param_cache,
        budget=oracle_budget,
    )
    log_w, w, var = oracle_weights(log_w, var)
    y_or = torch.tensor(
        sample_oracle(w, slope, var, grid, n_y, oracle_rng), device=dev
    )
    o_par = oracle_mixture_on_grid(log_w, slope, var, g)

    mlp = partial(mix_logpdf, chunk=_MIX_CHUNK)
    lp_o_on_o = mlp(y_or, *o_par)
    kl_om = kl_mc(lp_o_on_o, mlp(y_or, *model_scores.model_mixture))
    kl_to = kl_mc(lp_true, mlp(y_true, *o_par))

    # moments
    s_bar, s_sd, mean_o, var_o = oracle_moments(w, slope, var, grid)

    fields = {
        "kl_truth_oracle": float(kl_to.mean()),
        "kl_oracle_model": float(kl_om.mean()),
    }
    if model_scores.model_mixture_no_flags is not None:
        kl_om_nf = kl_mc(
            lp_o_on_o, mlp(y_or, *model_scores.model_mixture_no_flags)
        )
        fields["kl_oracle_model_noflag"] = float(kl_om_nf.mean())
    fields.update({
        "excess_kl_truth": float((kl_tm - kl_to).mean()),
        "slope_oracle": s_bar, "slope_sd_oracle": s_sd,
        "slope_err_oracle_truth": float(s_bar - b),
        "var_ratio_model_oracle": variance_ratio(
            model_scores.model_variance, var_o
        ),
    })  # fmt: skip
    rows_t = [
        {
            "kl_truth_oracle": float(kl_to[ti]),
            "kl_oracle_model": float(kl_om[ti]),
            "mean_oracle": float(mean_o[ti]),
            "sd_oracle": float(np.sqrt(var_o[ti])),
        }
        for ti in range(len(grid))
    ]
    return fields, rows_t


def _missing_oracle_scores(n_t: int, flag_ablation: bool):
    """What `_score_oracle_query` returns, with every value missing (NaN):
    the oracle's columns of an evaluation that does not run the oracle, so
    that the tables have the same columns with and without it.

    Args:
    ----------
    n_t : int
        Number of do-values on the grid.

    flag_ablation : bool
        Include the flag-ablated KL(oracle || model) column.

    Returns:
    ----------
    (row fields, per-do-value rows), as from `_score_oracle_query`.
    """
    fields = {
        column: np.nan
        for column in _ORACLE_QUERY_SCORE_COLUMNS
        if flag_ablation or not column.endswith("noflag")
    }
    rows_t = [
        {column: np.nan for column in _ORACLE_DO_VALUE_SCORE_COLUMNS}
        for _ in range(n_t)
    ]
    return fields, rows_t


def _in_column_order(scores: dict, columns: list[str]) -> dict:
    """`scores` with its keys in the order of `columns`."""
    unknown = set(scores) - set(columns)
    if unknown:
        raise KeyError(f"score columns without a place: {sorted(unknown)}")
    return {c: scores[c] for c in columns if c in scores}


def _join_query_scores(model_scores, oracle_fields, oracle_rows):
    """Model and oracle scores of one query as one set of columns.

    Args:
    ----------
    model_scores : _ModelQueryScores
        From `_score_model_query`.

    oracle_fields, oracle_rows : dict, list[dict]
        From `_score_oracle_query` for the same query.

    Returns:
    ----------
    (row fields, per-do-value rows) in the column order of
    `_QUERY_SCORE_COLUMNS` and `_DO_VALUE_SCORE_COLUMNS`.
    """
    fields = _in_column_order(
        {**model_scores.fields, **oracle_fields}, _QUERY_SCORE_COLUMNS
    )
    rows_t = [
        _in_column_order({**model_row, **oracle_row}, _DO_VALUE_SCORE_COLUMNS)
        for model_row, oracle_row in zip(
            model_scores.rows_by_do_value, oracle_rows
        )
    ]
    return fields, rows_t


# --------------------------------------------------------------------------- #
# K-shot evaluation on the confounder SCM
# --------------------------------------------------------------------------- #
def run_kshot(
    model: torch.nn.Module,
    data_cfg,
    *,
    device: str,
    k_list: list[int] | None = None,
    n_seeds: int = 100,
    n_obs: int = 128,
    random_weights: bool = False,
    do_scale: float = 1.5,
    t_max: float = 3.0,
    n_t: int = 13,
    n_y: int = 64,
    n_mc: int = 200,
    min_graph_prob: float = 1e-4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """K-shot evaluation against the TRUTH and the EXACT BAYESIAN ORACLE on
    the confounder SCM, for all six queries X_Y | do(X_T), T != Y.

    Ground truth (`tasks.confounder_scm`), standardised to unit marginal
    variances: X1 -> X0 (0.9), X1 -> X2 (0.8), X0 -> X2 (-0.3), noise
    variances (0.2, 0.3, 0.25) on the raw scale; X0 = treatment, X1 =
    confounder, X2 = outcome. The skeleton is complete, so observational data
    orients no edge; X2 | do(X0) is confounded with a sign flip. With
    random_weights each seed draws fresh weights for the same graph.

    k = number of interventional rows added to n_obs observational rows,
    nested in k within a seed. Designs: random (each row intervenes on a
    uniformly random node), do(treatment), do(confounder), do(outcome); k = 0
    is shared by all four. For each context, query and do-value t on a grid,
    truth p*, oracle p_B (LinGaussOracle) and model p_m are compared:
        kl_truth_model    KL(p*  || p_m)   how wrong the model is about the world
        kl_truth_oracle   KL(p*  || p_B)   the best achievable from this context
        kl_oracle_model   KL(p_B || p_m)   distance from the Bayes answer
    the first and the last also with the model's intervention flags zeroed
    (kl_truth_model_noflag, kl_oracle_model_noflag),
    plus implied effects (slope of the predictive mean in t) and variance
    ratios. query_type is seen / unseen_identified / unidentified. The oracle
    is Bayes-optimal only for the prior the model was trained on
    (`linearnonidentifiable`, normalise: false).

    k_list: values of k (default 0..10). Returns (one row per seed, design, k,
    query, averaged over the t grid; one row per seed, design, k, query, t).
    """
    k_list = list(range(11)) if k_list is None else sorted(set(k_list))
    k_max = max(k_list)
    dev = device
    predict = partial(predict_mixture, model, device=dev)
    lo, hi = data_cfg.n_ctx_range
    if not (lo <= n_obs and n_obs + k_max <= hi):
        print(f"WARNING: context sizes {n_obs}..{n_obs + k_max} "
              f"outside training n_ctx_range {data_cfg.n_ctx_range}")  # fmt: skip

    prior = empirical_graph_prior(data_cfg)

    fixed = confounder_scm()
    if not random_weights:
        S = obs_cov(fixed)
        print(
            f"true SCM (standardised) B =\n{np.round(fixed.B, 3)}\ns2 = {np.round(fixed.s2, 3)}"
        )
        for T, Y in QUERIES:
            b, v = fixed.do_dist(T, Y)
            print(f"  {qname(T, Y):26s} N({b:+.3f} t, {v:.3f})   "
                  f"naive obs slope {naive_slope(S, T, Y):+.3f}")  # fmt: skip

    grid = np.linspace(-t_max, t_max, n_t)
    g = torch.tensor(grid, dtype=torch.float64, device=dev)
    Ts = np.array([T for T, _ in QUERIES])
    Ys = np.array([Y for _, Y in QUERIES])

    rows: list[dict] = []
    rows_t: list[dict] = []
    for s in range(n_seeds):
        rng = np.random.default_rng([s, 7])
        scm = random_confounder_scm(rng) if random_weights else fixed
        S = obs_cov(scm)
        truth = {q: scm.do_dist(*q) for q in QUERIES}
        naive = {(T, Y): naive_slope(S, T, Y) for T, Y in QUERIES}

        obs_x, obs_m = scm.sample(n_obs, None, None, rng)
        pools = make_pools(scm, k_max, do_scale, rng)

        contexts = _build_contexts(
            obs_x, obs_m, pools, k_list, [s], designs=DESIGNS
        )
        for c_i, (design, k, x, m, nodes) in enumerate(contexts):
            # all six queries share the context: one batch of six elements
            orc = _fit_oracle(x, m, data_cfg, prior, len(scm.s2))
            mod, mod_nf = _predict_context(predict, x, m, Ts, Ys, grid, True)
            context_seed = [s, c_i, k]
            truth_rng = np.random.default_rng(
                [*context_seed, _TRUTH_SAMPLE_STREAM]
            )
            oracle_rng = np.random.default_rng(
                [*context_seed, _ORACLE_SAMPLE_STREAM]
            )

            for qi, (T, Y) in enumerate(QUERIES):
                b = truth[(T, Y)][0]
                model_scores = _score_model_query(
                    mod, mod_nf, qi, truth[(T, Y)], grid, g, truth_rng,
                    n_y=n_y, dev=dev, naive=naive[(T, Y)],
                )  # fmt: skip
                oracle_fields, oracle_rows = _score_oracle_query(
                    orc, model_scores, T, Y, truth[(T, Y)], grid, g,
                    oracle_rng, n_y=n_y, n_mc=n_mc, min_graph_prob=min_graph_prob,
                    oracle_seed=s, dev=dev,
                )  # fmt: skip
                fields, t_rows = _join_query_scores(
                    model_scores, oracle_fields, oracle_rows
                )
                q = qname(T, Y)
                qtype = query_type(nodes, T, Y)
                rows.append({
                    "seed": s, "design": design, "k": k, "T": T, "Y": Y,
                    "query": q, "query_type": qtype,
                    "intervened_nodes": "".join(str(j) for j in sorted(nodes)),
                    "effect": "zero" if abs(b) < 1e-9 else "nonzero",
                    **fields,
                })  # fmt: skip
                for tr in t_rows:
                    rows_t.append({
                        "seed": s, "design": design, "k": k, "query": q,
                        "query_type": qtype, **tr,
                    })  # fmt: skip
        if (s + 1) % 10 == 0:
            print(f"{s + 1}/{n_seeds} seeds done")

    return pd.DataFrame(rows), pd.DataFrame(rows_t)


# --------------------------------------------------------------------------- #
# K-shot evaluation on tasks drawn from the training prior
# --------------------------------------------------------------------------- #
_PRIOR_FIELDS = [
    "kl_truth_model", "kl_truth_oracle", "kl_oracle_model",
    "kl_oracle_model_noflag", "kl_truth_model_noflag", "excess_kl_truth",
    "slope_truth", "slope_oracle", "slope_model", "var_ratio_model_oracle",
]  # fmt: skip


def _mean_dicts(ds: list[dict]) -> dict:
    """Key-wise mean of dicts with identical numeric keys."""
    return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}


def run_kshot_prior(
    predict_or_model,
    data_cfg,
    *,
    D: int,
    device: str,
    k_list: list[int],
    n_tasks: int = 500,
    task_offset: int = 0,
    base_seed: int = 9101,
    n_obs: int | None = None,
    grid_eps: float = 0.02,
    n_t: int = 13,
    n_y: int = 64,
    n_mc: int = 2000,
    min_graph_prob: float = 1e-4,
    flag_ablation: bool = False,
    max_oracle_nodes: int = 5,
    log_graph_prior: dict | None = None,
    graph_prior_samples: int | None = None,
    graph_prior_cache: str | None = None,
    allow_unfiltered_oracle: bool = False,
    oracle_budget: str = "total",
    with_oracle: bool = True,
    fixed_graph: np.ndarray | None = None,
    with_observational_pool: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """K-shot evaluation on tasks drawn from the TRAINING PRIOR: the only
    evaluation in which the exact oracle is a true lower bound (not so with
    `fixed_graph`, see below).

    The model is scored against the truth; with_oracle (the default) also
    runs the exact Bayesian oracle on every context. The model-against-truth
    columns are identical in both modes, and the model alone can be
    evaluated at any D (with_oracle=False), where the oracle is limited to
    D <= max_oracle_nodes.

    Bayes optimality holds in expectation over the prior. With a context
    protocol that does not depend on the SCM, at every (design, k):
        E[KL(truth||model)] - E[KL(truth||oracle)] = E[KL(oracle||model)] >= 0
    (KL in nats per query point, expectations over tasks). Unlike `run_kshot`
    (one fixed SCM, where the model can beat the oracle), this gives a lower
    bound and an identity check.

    Everything about the prior comes from `data_cfg` (graph, variable
    permutation, weights, noise: `generate_task`; do-value distribution of
    pools and queries: the task's own `meta["do_dist"]`; oracle graph and
    parameter priors: `empirical_graph_prior`, `LinearGaussianPrior`; default
    n_obs: `n_ctx_range`, `n_obs_min`). Task i depends only on (D, i).

    Per task: n_obs observational rows and, from rng [base_seed, D, i, 7],
    pools of k_max interventional rows (one per node, one random-target),
    drawn once. Context (pool, k) = obs rows + pool[:k], shuffled; nested in
    k; shared by all query pairs. All D (D - 1) ordered pairs (T, Y) are
    scored with pair-relative designs random / do(T) / do(Y) / do(other);
    do(other) averages over the other D - 2 nodes' pools (n_other). k = 0 is
    design "obs". The model is run, and the oracle fitted, once per context.
    KLs use a per-task do-value grid at quantiles of the task's do_dist.
    Per context, the truth samples come from rng [base_seed, D, i, context
    number, k, 99] and the oracle's own samples from a second generator
    ([..., 98]), so the model-against-truth scores do not depend on the
    oracle.

    Args:
    ----------
    predict_or_model : torch.nn.Module | callable
        A loaded model, or a predictor (x, m, Ts, Ys, grid, zero_flags=False)
        -> (mu, sd, logw) such as `functools.partial(predict_mixture, model,
        device=...)`.

    data_cfg : MixedRegimeConfig
        Training data config (linear-Gaussian, normalise: false; the
        closed-form truth needs this with or without the oracle).

    D : int
        Number of variables (one value per call).

    k_list : list[int]
        Numbers of interventional rows; k = 0 is always included.

    task_offset, n_tasks : int
        Tasks task_offset .. task_offset + n_tasks - 1.

    base_seed : int
        Task stream seed (default differs from the bank and calibrate).

    n_obs : int | None
        Observational rows (default `default_n_obs(data_cfg)`).

    grid_eps, n_t : float, int
        Do-value grid: quantiles linspace(grid_eps, 1 - grid_eps, n_t).

    n_y, n_mc : int
        Monte Carlo y samples per do-value; oracle draws per DAG.

    flag_ablation : bool
        Also score the model with intervention flags zeroed: adds
        `kl_truth_model_noflag`, KL(truth || model without flags), which
        needs no oracle, and `kl_oracle_model_noflag`, KL(oracle || model
        without flags).

    max_oracle_nodes : int
        Largest D for which exact DAG enumeration is attempted (ignored
        without the oracle).

    log_graph_prior : dict | None
        dag_key -> log prior of the oracle (default: `empirical_graph_prior`
        of `data_cfg`; tests pass a cheap one). The identity and the bound
        need the generator's graph distribution: a DAG missing here gets log
        prior -inf, so a task whose true graph is missing inflates
        KL(truth||oracle). Rows report `log_prior_true_graph` and
        `true_graph_in_prior` to make such gaps visible.

    graph_prior_samples : int | None
        Graphs sampled by the default `empirical_graph_prior` (ignored when
        `log_graph_prior` is given; default `resolve_graph_prior_samples(D)`:
        20000 for D = 3, 500000 for D >= 4).

    oracle_budget : str
        How the oracle spends its n_mc parameter draws (see
        `LinGaussOracle.predictive_components`): "total" (default; n_mc
        mixture components per query) or "per_dag" (n_mc per retained DAG).

    with_oracle : bool
        Run the exact oracle (default). If False, only the model is
        evaluated: the oracle is never constructed, no graph prior is
        estimated, and n_mc, min_graph_prob, max_oracle_nodes,
        log_graph_prior, graph_prior_samples and oracle_budget have no
        effect. Every oracle-derived column (the KLs to and from the oracle,
        the excess, the oracle's slope, the variance ratio, the oracle's
        per-do-value mean and spread, `log_prior_true_graph` and
        `true_graph_in_prior`) is then written as a missing value, so both
        modes give tables with the same columns.

    fixed_graph : np.ndarray | None
        [D, D] 0/1 adjacency (fixed_graph[i, j] = 1 meaning i -> j). If given,
        every task uses this DAG in this variable order (no variable
        permutation), while weights, noise variances and the do-value
        distribution are still drawn from `data_cfg` exactly as in training
        (see `prior_scm`); contexts, designs, questions and scores are
        unchanged. The edge list is recorded in the column `fixed_graph`
        (empty for the prior's own graphs). The oracle still runs where D
        allows it, but on a fixed graph it is NO LONGER A GUARANTEED LOWER
        BOUND: the tasks are not drawn from the training prior, so
        E[KL(truth||model)] - E[KL(truth||oracle)] can be negative, and the
        identity with E[KL(oracle||model)] no longer holds. Its graph prior
        is still the training prior's (a fixed graph that the prior gives
        probability 0 gives `true_graph_in_prior` False). Default None
        draws each task's graph from the prior.

    with_observational_pool : bool
        Also score an extra design "observational" (default): a pool of extra
        OBSERVATIONAL rows from the task's model, nested in k like the
        interventional pools and scored for every pair. It isolates the gain
        from simply having more data, as opposed to interventional data. Its
        pool is drawn from a separate generator, so turning it off (or on)
        leaves every other design's rows unchanged. The oracle, where it
        runs, scores it like any other context.

    Returns:
    ----------
    (one row per task, pair, design, k; one row per task, pair, design, k and
    grid point).
    """
    from CITNP.datasets.mixed_regime_generator import do_dist_quantile
    from CITNP.prior_diagnostics.stats import question_class

    if with_oracle and D > max_oracle_nodes:
        raise ValueError(
            f"D={D} > max_oracle_nodes={max_oracle_nodes}: exact DAG "
            "enumeration is infeasible, so the oracle cannot be run. The "
            "model can still be evaluated without the oracle: pass "
            "with_oracle=False (`--no_oracle` on the command line)"
        )
    if D not in list(data_cfg.num_variables):
        raise ValueError(f"D={D} not in data_cfg.num_variables")
    require_exact_oracle(data_cfg)
    if fixed_graph is not None:
        fixed_graph = validate_fixed_graph(fixed_graph, D, data_cfg)
    fixed_graph_edges = (
        "" if fixed_graph is None else format_graph_edges(fixed_graph)
    )
    if isinstance(predict_or_model, torch.nn.Module):
        predict = partial(predict_mixture, predict_or_model, device=device)
    else:
        predict = predict_or_model
    ks = sorted(set(k_list) | {0})
    k_pos = [k for k in ks if k > 0]
    n_obs = default_n_obs(data_cfg) if n_obs is None else n_obs
    check_context_size(data_cfg, n_obs, ks[-1])

    # without the oracle no graph prior is needed; the tasks do not depend on
    # `empirical_graph_prior` reseeding the global generators, because
    # `prior_scm` reseeds them from the task's own key
    graph_prior = log_graph_prior if with_oracle else {}
    if graph_prior is None:
        n_gp = resolve_graph_prior_samples(D, graph_prior_samples)
        if D >= 5:
            graph_prior = rao_blackwell_graph_prior(
                data_cfg, n=n_gp, num_nodes=D, cache_path=graph_prior_cache
            )
        else:
            graph_prior = empirical_graph_prior(
                data_cfg, n=n_gp, num_nodes=D
            )
    pairs = [(T, Y) for T in range(D) for Y in range(D) if T != Y]
    Ts = np.array([T for T, _ in pairs])
    Ys = np.array([Y for _, Y in pairs])
    q_levels = np.linspace(grid_eps, 1.0 - grid_eps, n_t)
    # The observational pool key is appended last, so every other context
    # keeps its position c_i and hence its truth / oracle sample seeds.
    pool_keys: list = list(range(D)) + ["random"]
    if with_observational_pool:
        pool_keys.append(OBSERVATIONAL_DESIGN)
    fields_out = [
        f for f in _PRIOR_FIELDS if flag_ablation or not f.endswith("noflag")
    ]

    rows: list[dict] = []
    rows_t: list[dict] = []
    for i in range(task_offset, task_offset + n_tasks):
        scm, graph, do_dist, attempts = prior_scm(
            data_cfg, i, base_seed, D, fixed_graph=fixed_graph
        )
        grid = do_dist_quantile(do_dist, q_levels)
        g = torch.tensor(grid, dtype=torch.float64, device=device)
        truth = [scm.do_dist(T, Y) for T, Y in pairs]
        rel = [question_class(graph, T, Y) for T, Y in pairs]
        log_prior_true, true_graph_in_prior = np.nan, np.nan
        if with_oracle:
            log_prior_true = float(graph_prior.get(dag_key(graph), -np.inf))
            true_graph_in_prior = bool(np.isfinite(log_prior_true))

        rng = np.random.default_rng([base_seed, D, i, 7])
        obs_x, obs_m = scm.sample(n_obs, None, None, rng)
        pools = node_pools(scm, ks[-1], do_dist, rng) if k_pos else {}
        if with_observational_pool and k_pos:
            obs_pool_rng = np.random.default_rng(
                [base_seed, D, i, _OBSERVATIONAL_POOL_STREAM]
            )
            pools[OBSERVATIONAL_DESIGN] = observational_pool(
                scm, ks[-1], obs_pool_rng
            )
        contexts = _build_contexts(
            obs_x, obs_m, pools, k_pos, [base_seed, D, i], designs=pool_keys
        )

        # pool key -> design, per pair
        design_of = []
        for T, Y in pairs:
            inv = {}
            pair_pools = pair_design_pools(
                T, Y, D, with_observational=with_observational_pool
            )
            for design, p in pair_pools.items():
                for j in p if isinstance(p, list) else [p]:
                    inv[j] = design
            design_of.append(inv)

        acc: dict = {}  # (pair index, design, k) -> [(fields, t rows, nodes)]
        for c_i, (key, k, x, m, nodes) in enumerate(contexts):
            orc = None
            if with_oracle:
                orc = _fit_oracle(
                    x, m, data_cfg, graph_prior, D,
                    allow_unfiltered=allow_unfiltered_oracle,
                )
            mod, mod_nf = _predict_context(
                predict, x, m, Ts, Ys, grid, flag_ablation
            )
            context_seed = [base_seed, D, i, c_i, k]
            truth_rng = np.random.default_rng(
                [*context_seed, _TRUTH_SAMPLE_STREAM]
            )
            oracle_rng = np.random.default_rng(
                [*context_seed, _ORACLE_SAMPLE_STREAM]
            )
            cache: dict = {}  # oracle draws shared by this context's pairs
            for qi, (T, Y) in enumerate(pairs):
                model_scores = _score_model_query(
                    mod, mod_nf, qi, truth[qi], grid, g, truth_rng,
                    n_y=n_y, dev=device,
                )  # fmt: skip
                if orc is None:
                    oracle_fields, oracle_rows = _missing_oracle_scores(
                        n_t, flag_ablation
                    )
                else:
                    oracle_fields, oracle_rows = _score_oracle_query(
                        orc, model_scores, T, Y, truth[qi], grid, g,
                        oracle_rng, n_y=n_y, n_mc=n_mc,
                        min_graph_prob=min_graph_prob, oracle_seed=i,
                        dev=device, param_cache=cache,
                        oracle_budget=oracle_budget,
                    )  # fmt: skip
                fields, t_rows = _join_query_scores(
                    model_scores, oracle_fields, oracle_rows
                )
                design = "obs" if key == "obs" else design_of[qi][key]
                acc.setdefault((qi, design, k), []).append(
                    (fields, t_rows, nodes)
                )

        scale = do_dist.get("scale", do_dist.get("width"))
        agg_designs = ["obs"] + prior_design_names(with_observational_pool)
        for qi, (T, Y) in enumerate(pairs):
            for design in agg_designs:
                for k in [0] if design == "obs" else k_pos:
                    items = acc.get((qi, design, k))
                    if items is None:
                        continue
                    nodes = frozenset().union(*(n for _, _, n in items))
                    ident = {
                        "D": D, "task": i, "T": T, "Y": Y,
                        "relation": rel[qi], "design": design, "k": k,
                    }  # fmt: skip
                    f = _mean_dicts([
                        {n: it[0][n] for n in fields_out} for it in items
                    ])  # fmt: skip
                    rows.append({
                        **ident,
                        "n_other": len(items) if design == "do(other)" else 0,
                        "intervened_nodes": "".join(map(str, sorted(nodes))),
                        **f,
                        "do_kind": do_dist["kind"],
                        "do_scale_or_width": scale,
                        "resample_attempts": attempts,
                        "log_prior_true_graph": log_prior_true,
                        "true_graph_in_prior": true_graph_in_prior,
                        "fixed_graph": fixed_graph_edges,
                    })  # fmt: skip
                    for ti in range(n_t):
                        tr = _mean_dicts([it[1][ti] for it in items])
                        rows_t.append({
                            **ident, "q": float(q_levels[ti]), **tr
                        })  # fmt: skip
        if (i - task_offset + 1) % 10 == 0:
            print(f"D={D}: {i - task_offset + 1}/{n_tasks} tasks done")

    return pd.DataFrame(rows), pd.DataFrame(rows_t)


# --------------------------------------------------------------------------- #
# Joint models: the interventional joint on tasks drawn from the training prior
# --------------------------------------------------------------------------- #
# Truth samples of the joint evaluation come from their own stream, distinct
# from the k-shot streams above.
_JOINT_TRUTH_SAMPLE_STREAM = 97

# Treatment-relative designs of the joint evaluation (no outcome Y): the pool
# of the treatment itself, the pools of the other D - 1 nodes (averaged), the
# random pool and, optionally, the extra-observational pool.
JOINT_PRIOR_DESIGNS = ["random", "do(T)", "do(other)"]

JOINT_PRIOR_FIELDS = [
    "kl_truth_model_joint",
    "kl_truth_model_product",
    "kl_dependence_gain",
    "correlation_error",
]


def joint_prior_design_names(with_observational: bool = False) -> list[str]:
    """The kshot-prior-joint design names (observational last if present)."""
    observational = [OBSERVATIONAL_DESIGN] if with_observational else []
    return JOINT_PRIOR_DESIGNS + observational


def _joint_design(pool_key, T: int) -> str:
    """Treatment-relative design of a pool for treatment T."""
    if pool_key in ("random", OBSERVATIONAL_DESIGN):
        return str(pool_key)
    return "do(T)" if int(pool_key) == T else "do(other)"


def _score_joint_treatment(jp, mean_cov, T, scm, grid, g, rng, n_y, device):
    """Joint scores of one treatment T in one context, averaged over the
    do-value grid: KL(truth || model joint), KL(truth || product of the
    model's marginals), their difference (what modelling dependence gains)
    and the correlation error; all over the non-intervened variables."""
    slopes, covariance = scm.do_joint_dist(T)
    rows_np = sample_truth_joint(slopes, covariance, T, grid, n_y, rng)
    rows = torch.tensor(rows_np, dtype=torch.float64, device=device)
    lp_truth = truth_joint_logpdf(slopes, covariance, T, g, rows)
    query = jp.select(torch.tensor([T], device=jp.log_weights.device))
    lp_model = joint_log_density(query, rows[None])[0]  # [n_t, n_y]
    marginals = {}
    for j in range(len(slopes)):
        if j != T:
            mu, sd, logw = joint_marginal_mixture(query, j)
            marginals[j] = (mu[0], sd[0], logw[0])
    kl_joint = kl_truth_joint_model(lp_truth, lp_model)
    kl_product = kl_truth_product_of_marginals(lp_truth, marginals, rows)
    model_covariance = mean_cov[1][T].cpu().numpy()  # [n_t, D, D]
    corr = correlation_error(model_covariance, covariance, T)
    return {
        "kl_truth_model_joint": float(np.mean(kl_joint)),
        "kl_truth_model_product": float(np.mean(kl_product)),
        "kl_dependence_gain": float(np.mean(kl_product - kl_joint)),
        "correlation_error": float(np.mean(corr)),
    }


def run_kshot_prior_joint(
    model,
    data_cfg,
    *,
    D: int,
    device: str,
    k_list: list[int],
    n_tasks: int = 500,
    task_offset: int = 0,
    base_seed: int = 9101,
    n_obs: int | None = None,
    grid_eps: float = 0.02,
    n_t: int = 13,
    n_y: int = 64,
    fixed_graph: np.ndarray | None = None,
    with_observational_pool: bool = True,
) -> pd.DataFrame:
    """Direct evaluation of a JOINT model's interventional joint
    p(X_{-T} | do(X_T = t), context) on tasks drawn from the training prior.

    Marginal k-shot scores cannot show whether dependence between variables
    was learned (two joints with identical marginals can have any
    correlation). The true task is a linear-Gaussian SCM, whose
    interventional joint is exact (`LinearSCM.do_joint_dist`), so no joint
    oracle is needed.

    Tasks, observational rows, pools and the nested k-shot contexts are those
    of `run_kshot_prior` (same seeds, so task i is the same task); the
    do-value grid is the task's quantile grid. Per context the model is run
    once for every treatment T = 0..D-1 (`predict_joint_mixture`); per
    treatment, n_y truth rows per do-value are drawn (stream
    [base_seed, D, i, context number, k, 97]) and scored, all over the D - 1
    non-intervened variables:
    - kl_truth_model_joint: KL(truth || model joint), nats per do-value;
    - kl_truth_model_product: KL(truth || product of the model's own
      marginals);
    - kl_dependence_gain: the second minus the first, what the joint head
      gains by modelling dependence (near zero on tasks with correlated
      outcomes means it learned none);
    - correlation_error: mean |off-diagonal correlation of the model's
      mixture covariance - that of the truth|.
    Each is averaged over the do-value grid. Designs are relative to the
    treatment: do(T), do(other) (the D - 1 other nodes' pools, averaged;
    n_other), random, observational (with_observational_pool) and obs
    (k = 0). `truth_mean_abs_correlation` is the mean |off-diagonal
    correlation| of the true joint (how dependent the outcomes are).

    Args as for `run_kshot_prior` (no oracle arguments: the oracle is never
    run). Raises ValueError unless `model` is a joint model.

    Returns:
    ----------
    One row per task, treatment, design and k.
    """
    from CITNP.datasets.mixed_regime_generator import do_dist_quantile

    if getattr(model, "prediction_head", "marginal") != "joint":
        raise ValueError(
            "kshot-prior-joint applies to joint models only "
            "(prediction_head: joint); use kshot-prior for marginal models"
        )
    if D not in list(data_cfg.num_variables):
        raise ValueError(f"D={D} not in data_cfg.num_variables")
    require_exact_oracle(data_cfg)  # the closed-form truth needs it
    if fixed_graph is not None:
        fixed_graph = validate_fixed_graph(fixed_graph, D, data_cfg)
    fixed_graph_edges = (
        "" if fixed_graph is None else format_graph_edges(fixed_graph)
    )
    ks = sorted(set(k_list) | {0})
    k_pos = [k for k in ks if k > 0]
    n_obs = default_n_obs(data_cfg) if n_obs is None else n_obs
    check_context_size(data_cfg, n_obs, ks[-1])
    q_levels = np.linspace(grid_eps, 1.0 - grid_eps, n_t)
    pool_keys: list = list(range(D)) + ["random"]
    if with_observational_pool:
        pool_keys.append(OBSERVATIONAL_DESIGN)
    treatments = np.arange(D)

    rows_out: list[dict] = []
    for i in range(task_offset, task_offset + n_tasks):
        scm, graph, do_dist, attempts = prior_scm(
            data_cfg, i, base_seed, D, fixed_graph=fixed_graph
        )
        grid = do_dist_quantile(do_dist, q_levels)
        g = torch.tensor(grid, dtype=torch.float64, device=device)
        rng = np.random.default_rng([base_seed, D, i, 7])
        obs_x, obs_m = scm.sample(n_obs, None, None, rng)
        pools = node_pools(scm, ks[-1], do_dist, rng) if k_pos else {}
        if with_observational_pool and k_pos:
            obs_pool_rng = np.random.default_rng(
                [base_seed, D, i, _OBSERVATIONAL_POOL_STREAM]
            )
            pools[OBSERVATIONAL_DESIGN] = observational_pool(
                scm, ks[-1], obs_pool_rng
            )
        contexts = _build_contexts(
            obs_x, obs_m, pools, k_pos, [base_seed, D, i], designs=pool_keys
        )
        acc: dict = {}  # (T, design, k) -> [(scores, intervened nodes)]
        for c_i, (key, k, x, m, nodes) in enumerate(contexts):
            jp = predict_joint_mixture(
                model, x, m, treatments, grid, device=device
            )
            mean_cov = joint_mixture_mean_and_covariance(jp)
            truth_rng = np.random.default_rng(
                [base_seed, D, i, c_i, k, _JOINT_TRUTH_SAMPLE_STREAM]
            )
            for T in range(D):
                scores = _score_joint_treatment(
                    jp, mean_cov, T, scm, grid, g, truth_rng, n_y, device
                )
                design = "obs" if key == "obs" else _joint_design(key, T)
                acc.setdefault((T, design, k), []).append((scores, nodes))

        scale = do_dist.get("scale", do_dist.get("width"))
        designs = ["obs"] + joint_prior_design_names(with_observational_pool)
        for T in range(D):
            dependence = mean_abs_correlation(scm.do_joint_dist(T)[1], T)
            for design in designs:
                for k in [0] if design == "obs" else k_pos:
                    items = acc.get((T, design, k))
                    if items is None:
                        continue
                    nodes = frozenset().union(*(n for _, n in items))
                    rows_out.append({
                        "D": D, "task": i, "T": T, "design": design, "k": k,
                        "n_other": len(items) if design == "do(other)" else 0,
                        "intervened_nodes": "".join(map(str, sorted(nodes))),
                        **_mean_dicts([sc for sc, _ in items]),
                        "truth_mean_abs_correlation": dependence,
                        "do_kind": do_dist["kind"],
                        "do_scale_or_width": scale,
                        "resample_attempts": attempts,
                        "fixed_graph": fixed_graph_edges,
                    })  # fmt: skip
        if (i - task_offset + 1) % 10 == 0:
            print(f"D={D}: {i - task_offset + 1}/{n_tasks} tasks done")
    return pd.DataFrame(rows_out)


# --------------------------------------------------------------------------- #
# One fixed example: a single model and query over repeated context draws
# --------------------------------------------------------------------------- #
def run_kshot_example(
    predict_or_model,
    scm,
    graph: np.ndarray,
    do_dist: dict,
    *,
    T: int,
    Y: int,
    device: str,
    k_list: list[int],
    n_obs: int,
    repetitions: int = 200,
    base_seed: int = 9101,
    grid: np.ndarray | None = None,
    grid_eps: float = 0.02,
    n_t: int = 13,
    n_y: int = 64,
    n_mc: int = 2000,
    min_graph_prob: float = 1e-4,
    with_oracle: bool = True,
    data_cfg=None,
    max_oracle_nodes: int = 5,
    log_graph_prior: dict | None = None,
    graph_prior_samples: int | None = None,
    graph_prior_cache: str | None = None,
    allow_unfiltered_oracle: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One worked example: a single fixed model (`scm`, `graph`, `do_dist`) and
    one query X_Y | do(X_T = t), evaluated over `repetitions` fresh context
    draws from the SAME model.

    Unlike `run_kshot_prior`, which averages over many tasks and query types,
    this isolates how the model's answer to one query changes as nested
    observational or interventional rows are added to the context. Each
    repetition draws n_obs observational rows and, from its own generator,
    pools of k_max rows (one per node, a random-target pool and an
    observational pool), then builds the nested contexts exactly as
    `run_kshot_prior` does (obs rows + the first k rows of a pool, shuffled;
    nested in k; k = 0 shared as design "obs"). Designs are named by what they
    add: "do(X{j+1})", "random", "observational" (`example_design_name`).

    For every (repetition, design, k) the model is scored against the closed-
    form truth on a per-query do-value grid (`kl_truth_model`, KL(truth ||
    model) averaged over the grid; `slope_model`, the model's implied total
    effect; `slope_truth`, the true effect), with the oracle columns too when
    `with_oracle` (missing otherwise, as in `run_kshot_prior`). Writing the
    tables, the figures and the meta file is left to the caller.

    The truth samples come from a generator seeded per context ([base_seed,
    repetition, context number, k, 99]) separate from the oracle's ([..., 98])
    and from the observational pool's ([base_seed, repetition, 23]), so the
    model's numbers do not depend on whether the oracle runs, and every result
    is reproducible from `base_seed`.

    Args:
    ----------
    predict_or_model : torch.nn.Module | callable
        A loaded model, or a predictor as in `run_kshot_prior`.

    scm : LinearSCM
        The fixed ground-truth model (e.g. from `example_model`).

    graph : np.ndarray
        [D, D] int adjacency of `scm`, recorded in the column `graph`.

    do_dist : dict
        Do-value distribution of the interventional rows and (by default) of
        the query grid's quantiles.

    T, Y : int
        0-based treatment and outcome node indices of the query (T != Y).

    k_list : list[int]
        Numbers of added rows; k = 0 is always included.

    repetitions : int
        Independent context draws from the fixed model.

    grid : np.ndarray | None
        Do-value grid (default: quantiles linspace(grid_eps, 1 - grid_eps,
        n_t) of `do_dist`).

    with_oracle : bool
        Run the exact oracle on every context (default); needs `data_cfg` and
        D <= max_oracle_nodes. False evaluates the model alone and leaves the
        oracle columns missing, with the same table layout.

    data_cfg : MixedRegimeConfig | None
        The training data config, needed only for the oracle (its parameter
        and graph priors). `log_graph_prior` / `graph_prior_samples` are as in
        `run_kshot_prior`.

    Returns:
    ----------
    (one row per repetition, design, k; one row per repetition, design, k and
    grid point).
    """
    from CITNP.datasets.mixed_regime_generator import do_dist_quantile

    D = len(scm.s2)
    if T == Y or not (0 <= T < D and 0 <= Y < D):
        raise ValueError(
            f"treatment {T} and outcome {Y} must be distinct 0-based indices "
            f"below D = {D}"
        )
    if with_oracle:
        if D > max_oracle_nodes:
            raise ValueError(
                f"D={D} > max_oracle_nodes={max_oracle_nodes}: exact DAG "
                "enumeration is infeasible, so the oracle cannot be run. Pass "
                "with_oracle=False (`--no_oracle` on the command line) to "
                "evaluate the model alone"
            )
        if data_cfg is None:
            raise ValueError(
                "the oracle needs the data config it was trained on: pass "
                "data_cfg, or with_oracle=False"
            )
        require_exact_oracle(data_cfg)

    if isinstance(predict_or_model, torch.nn.Module):
        predict = partial(predict_mixture, predict_or_model, device=device)
    else:
        predict = predict_or_model

    ks = sorted(set(k_list) | {0})
    k_pos = [k for k in ks if k > 0]
    if grid is None:
        q_levels = np.linspace(grid_eps, 1.0 - grid_eps, n_t)
        grid = do_dist_quantile(do_dist, q_levels)
    grid = np.asarray(grid, dtype=float)
    n_t = len(grid)
    g = torch.tensor(grid, dtype=torch.float64, device=device)
    Ts, Ys = np.array([T]), np.array([Y])

    graph_prior: dict = {}
    if with_oracle:
        graph_prior = log_graph_prior
        if graph_prior is None:
            n_gp = resolve_graph_prior_samples(D, graph_prior_samples)
            if D >= 5:
                graph_prior = rao_blackwell_graph_prior(
                    data_cfg,
                    n=n_gp,
                    num_nodes=D,
                    cache_path=graph_prior_cache,
                )
            else:
                graph_prior = empirical_graph_prior(
                    data_cfg, n=n_gp, num_nodes=D
                )

    truth = scm.do_dist(T, Y)
    edges = format_graph_edges(graph)
    # The observational pool key is appended last, so every other context keeps
    # its position c_i and hence its truth / oracle sample seeds.
    pool_keys: list = list(range(D)) + ["random", OBSERVATIONAL_DESIGN]

    rows: list[dict] = []
    rows_t: list[dict] = []
    for rep in range(repetitions):
        rng = np.random.default_rng([base_seed, rep, 7])
        obs_x, obs_m = scm.sample(n_obs, None, None, rng)
        pools = node_pools(scm, ks[-1], do_dist, rng) if k_pos else {}
        if k_pos:
            obs_pool_rng = np.random.default_rng(
                [base_seed, rep, _OBSERVATIONAL_POOL_STREAM]
            )
            pools[OBSERVATIONAL_DESIGN] = observational_pool(
                scm, ks[-1], obs_pool_rng
            )
        contexts = _build_contexts(
            obs_x, obs_m, pools, k_pos, [base_seed, rep], designs=pool_keys
        )
        for c_i, (key, k, x, m, nodes) in enumerate(contexts):
            orc = None
            if with_oracle:
                orc = _fit_oracle(
                    x, m, data_cfg, graph_prior, D,
                    allow_unfiltered=allow_unfiltered_oracle,
                )
            mod, mod_nf = _predict_context(predict, x, m, Ts, Ys, grid, False)
            context_seed = [base_seed, rep, c_i, k]
            truth_rng = np.random.default_rng(
                [*context_seed, _TRUTH_SAMPLE_STREAM]
            )
            oracle_rng = np.random.default_rng(
                [*context_seed, _ORACLE_SAMPLE_STREAM]
            )
            model_scores = _score_model_query(
                mod, mod_nf, 0, truth, grid, g, truth_rng, n_y=n_y, dev=device
            )
            if orc is None:
                oracle_fields, oracle_rows = _missing_oracle_scores(n_t, False)
            else:
                oracle_fields, oracle_rows = _score_oracle_query(
                    orc, model_scores, T, Y, truth, grid, g, oracle_rng,
                    n_y=n_y, n_mc=n_mc, min_graph_prob=min_graph_prob,
                    oracle_seed=rep, dev=device,
                )  # fmt: skip
            fields, t_rows = _join_query_scores(
                model_scores, oracle_fields, oracle_rows
            )
            design = "obs" if key == "obs" else example_design_name(key)
            ident = {
                "D": D, "graph": edges, "T": T, "Y": Y,
                "rep": rep, "design": design, "k": k,
            }  # fmt: skip
            rows.append({
                **ident,
                "intervened_nodes": "".join(str(j) for j in sorted(nodes)),
                **fields,
            })  # fmt: skip
            for tr in t_rows:
                rows_t.append({**ident, **tr})
        if (rep + 1) % 50 == 0:
            print(f"example: {rep + 1}/{repetitions} repetitions done")

    return pd.DataFrame(rows), pd.DataFrame(rows_t)


# --------------------------------------------------------------------------- #
# Suite of fixed SCMs x context designs
# --------------------------------------------------------------------------- #
def run_scm_suite(
    model: torch.nn.Module,
    data_cfg,
    *,
    device: str,
    n_seeds: int = 30,
    n_query: int = 256,
    do_scale: float = 1.5,
    n_mc: int = 1000,
    num_nodes: int = 3,
) -> pd.DataFrame:
    """NLL per query point (raw scale) of truth, oracle and model, with and
    without intervention flags, for every SCM in `scm_suite()` and design in
    `context_designs()`; one row per (scm, design), mean and s.e. over seeds.

    NLLs are in nats per query row on the RAW data scale. The oracle is only
    Bayes-optimal for the prior the model was trained on
    (`linearnonidentifiable`, normalise: false); for other priors the truth
    columns are still exact and the oracle columns are a reference."""
    prior = empirical_graph_prior(data_cfg, num_nodes=num_nodes)

    rows = []
    for name, scm, (T, Y), why in scm_suite():
        if len(scm.s2) != num_nodes:
            raise ValueError(
                f"SCM {name} has {len(scm.s2)} nodes, expected {num_nodes}"
            )
        slope, var = scm.do_dist(T, Y)
        print(
            f"\n=== {name}: Y=X{Y} | do(X{T}=t) ~ N({slope:.2f} t, {var:.3f})  [{why}]"
        )
        for label, regimes in context_designs(num_nodes=num_nodes):
            r: dict[str, list] = {
                k: []
                for k in (
                    "truth",
                    "oracle",
                    "model",
                    "model_noflag",
                    "p_anc",
                    "H",
                )
            }
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 * s + 7)
                x, m = make_context(scm, regimes, do_scale, rng)
                t = rng.normal(0, do_scale, n_query)
                xq, _ = scm.sample(n_query, T, t, rng)
                y = xq[:, Y]
                orc = LinGaussOracle(
                    num_nodes,
                    log_graph_prior=prior,
                    prior=oracle_prior(data_cfg),
                ).fit(x, m)
                r["truth"].append(-scm.do_logpdf(T, Y, t, y).mean())
                r["oracle"].append(
                    -orc.logpdf(T, Y, t, y, n_mc=n_mc, seed=s).mean()
                )
                for key, zf in (("model", False), ("model_noflag", True)):
                    mu, sd, logw = predict_mixture(
                        model, x, m, T, Y, t, device=device, zero_flags=zf
                    )
                    r[key].append(
                        -mixture_logpdf(mu, sd, logw, y)[0].mean().item()
                    )
                r["p_anc"].append(orc.prob_ancestor(T, Y))
                r["H"].append(orc.graph_entropy())
            row: dict = {"scm": name, "design": label}
            for k, v in r.items():
                row[k] = float(np.mean(v))
                row[k + "_se"] = float(np.std(v) / np.sqrt(len(v)))
            row["model_minus_oracle"] = row["model"] - row["oracle"]
            rows.append(row)
            print(
                f"{label:22s} truth {row['truth']:.3f} | oracle {row['oracle']:.3f} | "
                f"model {row['model']:.3f} (no-flag {row['model_noflag']:.3f}) | "
                f"gap {row['model_minus_oracle']:+.3f} | P(X{T} anc X{Y}) {row['p_anc']:.2f}"
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# One-off BGe oracle evaluation on the validation dataset (matches val_loss)
# --------------------------------------------------------------------------- #
def evaluate_val_oracle(
    val_ds,
    data_cfg,
    *,
    prediction_head: str = "joint",
    normalise: bool = True,
    mean_loss_across_samples: bool = True,
    n_mc: int = 2000,
    min_graph_prob: float = 1e-6,
    base_seed: int = 0,
    allow_unfiltered_oracle: bool = False,
    graph_prior_cache: str | None = None,
    log_graph_prior: dict | None = None,
    max_batches: int | None = None,
) -> dict:
    """Compute the one-off exact BGe / NIG oracle validation loss on `val_ds`,
    using the exact same per-task standardisation, deterministic marginal
    outcome draw (for marginal heads) and reduction as `MixedContextTrainer`.

    Returns a JSON-serialisable dict with:
    - `oracle_val_loss`: exact horizontal-line reference on the same scale as
      `val_loss` (standardised joint NLL for `prediction_head == "joint"`,
      standardised marginal NLL for `prediction_head == "marginal"`);
    - `oracle_val_loss_raw`: unnormalised raw-scale NLL;
    - metadata (`prediction_head`, `D`, `normalise`, `mean_loss_across_samples`,
      `n_batches`, `n_tasks`, `n_groups`, `n_mc`, `allow_unfiltered_oracle`,
      `seconds`).
    """
    import time

    from CITNP.trainer.mixed_context_trainer import (
        _eval_outcome_draw,
        _normalisation_stats,
    )

    if prediction_head not in ("joint", "marginal"):
        raise ValueError(
            f"prediction_head must be 'joint' or 'marginal', got {prediction_head!r}"
        )
    require_exact_oracle(data_cfg)
    lg_prior = oracle_prior(data_cfg, allow_unfiltered=allow_unfiltered_oracle)

    t0 = time.perf_counter()
    oracles: dict[int, LinGaussOracle] = {}
    batch_losses_std: list[float] = []
    batch_losses_raw: list[float] = []
    n_tasks = 0
    n_groups = 0
    dims_seen: set[int] = set()

    for b_idx, batch in enumerate(val_ds):
        if max_batches is not None and b_idx >= max_batches:
            break
        ctx_x = batch["ctx_x"]  # [B, Nc, D]
        ctx_int = batch["ctx_int"]  # [B, Nc, D]
        qry_x = batch["qry_x"]  # [B, Nq, D]
        qry_int = batch["qry_int"]  # [B, Nq, D]
        qry_group = batch["qry_group"]  # [B, Nq]
        meta = batch["meta"]

        B, _, D = ctx_x.shape
        if D > 5:
            raise ValueError(
                f"evaluate_val_oracle exact oracle supports D <= 5, got D={D}"
            )
        dims_seen.add(int(D))
        if D not in oracles:
            gp = log_graph_prior
            if gp is None:
                n_gp = resolve_graph_prior_samples(D)
                if D >= 5:
                    gp = rao_blackwell_graph_prior(
                        data_cfg, n=n_gp, num_nodes=D, cache_path=graph_prior_cache
                    )
                else:
                    gp = empirical_graph_prior(data_cfg, n=n_gp, num_nodes=D)
            oracles[D] = LinGaussOracle(D, log_graph_prior=gp, prior=lg_prior)

        orc = oracles[D]
        oracle_budget = "total" if D >= 5 else "per_dag"
        G = int(qry_group.max()) + 1
        Nq_g = qry_x.shape[1] // G
        qx = qry_x.view(B, G, Nq_g, D)
        qi = qry_int.view(B, G, Nq_g, D)
        T_mat = qi[:, :, 0].float().argmax(-1)  # [B, G]

        if normalise:
            _, std = _normalisation_stats(ctx_x, ctx_int)
            log_std = std.double().log().numpy()  # [B, D]
        else:
            log_std = np.zeros((B, D), dtype=np.float64)

        ctx_x_np = ctx_x.double().numpy()
        ctx_int_np = ctx_int.bool().numpy()
        qx_np = qx.double().numpy()

        elem_std: list[float] = []
        elem_raw: list[float] = []
        for b in range(B):
            orc.fit(ctx_x_np[b], ctx_int_np[b])
            cache: dict = {}
            task_seed = int(base_seed + n_tasks)
            for g_i in range(G):
                T = int(T_mat[b, g_i])
                t_vals = qx_np[b, g_i, :, T]
                if prediction_head == "joint":
                    lp_raw = orc.joint_logpdf(
                        T,
                        t_vals,
                        qx_np[b, g_i],
                        n_mc=n_mc,
                        min_graph_prob=min_graph_prob,
                        seed=task_seed,
                        param_cache=cache,
                        budget=oracle_budget,
                    )
                    log_jac = float(
                        sum(log_std[b, j] for j in range(D) if j != T)
                    )
                else:
                    r = _eval_outcome_draw(meta[b]["seed_key"], g_i, D - 1)
                    Y = r + (1 if r >= T else 0)
                    lp_raw = orc.logpdf(
                        T,
                        Y,
                        t_vals,
                        qx_np[b, g_i, :, Y],
                        n_mc=n_mc,
                        min_graph_prob=min_graph_prob,
                        seed=task_seed,
                        param_cache=cache,
                        budget=oracle_budget,
                    )
                    log_jac = float(log_std[b, Y])
                lp_std = lp_raw + log_jac
                if mean_loss_across_samples:
                    elem_std.append(float(-lp_std.mean()))
                    elem_raw.append(float(-lp_raw.mean()))
                else:
                    elem_std.append(float(-lp_std.sum()))
                    elem_raw.append(float(-lp_raw.sum()))
                n_groups += 1
            n_tasks += 1
        batch_losses_std.append(float(np.mean(elem_std)))
        batch_losses_raw.append(float(np.mean(elem_raw)))
        if (b_idx + 1) % 5 == 0:
            print(
                f"[val-oracle] batch {b_idx + 1}: "
                f"oracle_val_loss={np.mean(batch_losses_std):.4f} "
                f"({n_tasks} tasks, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not batch_losses_std:
        raise ValueError("val_ds yielded zero batches")
    return {
        "oracle_val_loss": float(np.mean(batch_losses_std)),
        "oracle_val_loss_raw": float(np.mean(batch_losses_raw)),
        "prediction_head": prediction_head,
        "D": sorted(dims_seen),
        "normalise": bool(normalise),
        "mean_loss_across_samples": bool(mean_loss_across_samples),
        "n_batches": len(batch_losses_std),
        "n_tasks": n_tasks,
        "n_groups": n_groups,
        "n_mc": int(n_mc),
        "allow_unfiltered_oracle": bool(allow_unfiltered_oracle),
        "seconds": float(time.perf_counter() - t0),
    }


# --------------------------------------------------------------------------- #
# Does the intervention flag survive through the encoder?
# --------------------------------------------------------------------------- #
def _distinct_contexts(bank: list[dict], max_contexts: int, seed: int):
    """One bank item per distinct context (its first question), shuffled
    with `seed`, at most `max_contexts`."""
    first: dict[bytes, dict] = {}
    for it in bank:
        key = np.ascontiguousarray(it["ctx_x"]).tobytes()
        first.setdefault(key, it)
    items = list(first.values())
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order[:max_contexts]]


def _pick_cells(ci: np.ndarray, n: int, rng) -> np.ndarray:
    """Up to n flat cell indices of ci [N, D], half intervened where possible."""
    pos, neg = np.flatnonzero(ci.ravel()), np.flatnonzero(~ci.ravel())
    n_pos = min(n // 2, len(pos))
    n_neg = min(n - n_pos, len(neg))
    return np.concatenate([
        rng.choice(pos, n_pos, replace=False),
        rng.choice(neg, n_neg, replace=False),
    ])  # fmt: skip


def _value_features(ctx_x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Baseline features per cell [N * D, 1 + D]: the value standardised by
    its column's non-intervened cells, and a one-hot of the variable."""
    x = np.asarray(ctx_x, dtype=np.float64)
    N, D = x.shape
    z = np.zeros_like(x)
    for d in range(D):
        obs = x[~ci[:, d], d]
        mu, sd = (obs.mean(), obs.std() + 1e-8) if len(obs) > 1 else (0.0, 1.0)
        z[:, d] = (x[:, d] - mu) / sd
    onehot = np.broadcast_to(np.eye(D), (N, D, D))
    return np.concatenate([z[..., None], onehot], -1).reshape(N * D, 1 + D)


def run_flag_probe(
    model: torch.nn.Module,
    bank: list[dict],
    *,
    device,
    normalise: bool = True,
    max_contexts: int = 400,
    cells_per_context: int = 64,
    n_folds: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Where in the encoder is the intervened-cell flag still present?

    For each depth of `model_api.probe_points(model)` and each distinct
    context of the bank (`tasks.build_bank` items), takes the representation
    of every context cell twice: with the flags on and with zero_flags. Then
      - probe (flags on / off): out-of-fold AUC of a linear probe predicting
        ctx_int from the representation (`probes.fit_linear_probe`, folds
        split by context). "off" measures what is decodable WITHOUT the flag
        (from values and context structure); the gap on - off is the flag's
        contribution at that depth;
      - rel_change_int / rel_change_obs: mean over contexts of
        ||h_on - h_off|| / ||h_off|| on intervened / non-intervened cells,
        i.e. how much the flag moves the residual stream at that depth.
    A row with point "value_baseline" (depth -1) probes the cell's
    standardised value plus its variable index only.

    Returns one row per (point, condition) with columns point, depth,
    condition ("flags_on", "flags_off" or "baseline"),
    auc, auc_se, bal_acc, n, n_pos, rel_change_int, rel_change_obs.
    The model must be in eval mode.
    """
    names = probe_points(model)
    rng = np.random.default_rng(seed)
    feats: dict[tuple[str, str], list[np.ndarray]] = {
        (n, f): [] for n in names for f in ("on", "off")
    }
    rel: dict[str, dict[str, list[float]]] = {
        n: {"int": [], "obs": []} for n in names
    }
    base, labels, groups = [], [], []
    for g, it in enumerate(_distinct_contexts(bank, max_contexts, seed)):
        ci = np.asarray(it["ctx_int"], dtype=bool)
        N, D = ci.shape
        pick = _pick_cells(ci, cells_per_context, rng)
        kw = dict(device=device, normalise=normalise)
        on = context_states(model, it["ctx_x"], ci, it["T"], it["Y"], **kw)
        off = context_states(
            model, it["ctx_x"], ci, it["T"], it["Y"], zero_flags=True, **kw
        )
        flat = ci.ravel()
        for n in names:
            a, b = on[n].reshape(N * D, -1), off[n].reshape(N * D, -1)
            feats[(n, "on")].append(a[pick].numpy())
            feats[(n, "off")].append(b[pick].numpy())
            r = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-8)).numpy()
            if flat.any():
                rel[n]["int"].append(float(r[flat].mean()))
            if (~flat).any():
                rel[n]["obs"].append(float(r[~flat].mean()))
        base.append(_value_features(it["ctx_x"], ci)[pick])
        labels.append(flat[pick])
        groups.append(np.full(len(pick), g))

    y, grp = np.concatenate(labels), np.concatenate(groups)
    probe = dict(n_folds=n_folds, seed=seed)
    rows = [
        dict(point="value_baseline", depth=-1, condition="baseline",
             **fit_linear_probe(np.concatenate(base), y, grp, **probe))
    ]  # fmt: skip
    for depth, n in enumerate(names):
        for f in ("on", "off"):
            row = dict(point=n, depth=depth, condition=f"flags_{f}")
            row.update(
                fit_linear_probe(np.concatenate(feats[(n, f)]), y, grp, **probe)
            )
            row["rel_change_int"] = (
                float(np.mean(rel[n]["int"]))
                if f == "on" and rel[n]["int"]
                else np.nan
            )
            row["rel_change_obs"] = (
                float(np.mean(rel[n]["obs"]))
                if f == "on" and rel[n]["obs"]
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)
