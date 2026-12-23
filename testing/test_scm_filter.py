"""Tests for the MEC-invariant SCM filter (CITNP/datasets/scm_filter.py) and
its use in the mixed-regime generator."""

import dataclasses
import itertools

import numpy as np
import pytest

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.functions_generator import LinearNIG
from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior
from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    MixedRegimeConfig,
    generate_task,
    make_key,
    topological_order,
    with_config_defaults,
)
from CITNP.datasets.scm_filter import (
    SCMFilter,
    accept,
    draw_filtered,
    evaluate,
    sample_parameters,
)
from CITNP.evaluation.tasks import oracle_prior, prior_scm
from CITNP.prior_diagnostics.linear_gaussian import population_covariance

FILTER_CFG = "CITNP/experiments/configs/oracle_d5_iw_a15_sc_filter.yaml"
BASE = dict(
    function_generator="linear_iw",
    alpha0=1.5,
    num_variables=[4],
    graph_type=["ER"],
    graph_degrees={4: [2, 3, 4]},
    normalise=False,
    n_ctx_range=(64, 128),
    n_qry=48,
    qry_mode="grouped",
    qry_groups=[1, 2, 3],
)
FLT = dict(min_abs_corr=0.2, max_vif=20, max_var=10)


def _key(i):
    return make_key(SOURCE_ADHOC, 0, 0, i)


def _stats_one(B, s2, g):
    """Reference statistics of one SCM, computed directly."""
    D = len(s2)
    A = np.linalg.inv(np.eye(D) - B.T)
    S = A @ np.diag(s2) @ A.T
    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    P = np.linalg.inv(R)
    edges = [(i, j) for i in range(D) for j in range(D) if g[i, j]]
    pc = [abs(P[i, j]) / np.sqrt(P[i, i] * P[j, j]) for i, j in edges]
    mc = [abs(R[i, j]) for i, j in edges]
    return (
        min(pc + mc) if edges else np.inf,
        np.diag(P).max(),
        np.diag(S).max(),
    )


# --------------------------------------------------------------------------- #
# Filter module
# --------------------------------------------------------------------------- #


def test_evaluate_matches_direct_computation():
    np.random.seed(0)
    g = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]])
    prior = LinearGaussianPrior.iw(1.5)
    B, s2, _ = sample_parameters(g, prior, 50)
    st = evaluate(B, s2, g)
    for n in range(50):
        edge, vif, var = _stats_one(B[n], s2[n], g)
        assert st["ok"][n]
        assert np.isclose(st["min_edge_corr"][n], edge)
        assert np.isclose(st["max_vif"][n], vif)
        assert np.isclose(st["max_var"][n], var)


def test_sample_parameters_follows_the_prior():
    """s2 ~ IG(alpha0 + |pa|/2, beta) and w | s2 ~ N(0, eta s2), per node."""
    np.random.seed(1)
    g = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    prior = LinearGaussianPrior.iw(3.0)  # finite IG variance for the check
    B, s2, sign = sample_parameters(g, prior, 200_000)
    for j, npa in enumerate(g.sum(0)):
        a = prior.node_shape(int(npa))
        assert np.isclose(s2[:, j].mean(), prior.ig_scale / (a - 1), rtol=0.02)
    z = B[:, 0, 2] / np.sqrt(prior.eta * s2[:, 2])
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    assert (B[:, g == 0] == 0).all() and (sign == 0).all()


def test_signed_weight_mean():
    np.random.seed(2)
    g = np.array([[0, 1], [0, 0]])
    prior = dataclasses.replace(LinearGaussianPrior.iw(1.5), weight_mean=2.0)
    B, s2, sign = sample_parameters(g, prior, 20_000)
    assert set(np.unique(sign[:, 0, 1])) == {-1.0, 1.0}
    resid = (B[:, 0, 1] - 2.0 * sign[:, 0, 1]) / np.sqrt(prior.eta * s2[:, 1])
    assert abs(resid.std() - 1) < 0.03


def test_draw_filtered_passes_and_counts():
    np.random.seed(3)
    g = np.triu(np.ones((5, 5), dtype=int), 1)  # complete DAG: the hardest
    flt = SCMFilter(**FLT)
    out = draw_filtered(g, LinearGaussianPrior.iw(1.5), flt)
    assert not out["capped"] and out["draws"] >= 1
    edge, vif, var = _stats_one(out["B"], out["s2"], g)
    assert edge >= 0.2 and vif <= 20 and var <= 10


def test_draw_filtered_cap_keeps_last_draw():
    np.random.seed(4)
    g = np.triu(np.ones((5, 5), dtype=int), 1)
    flt = SCMFilter(min_abs_corr=0.99, max_draws=10, batch_size=4)
    out = draw_filtered(g, LinearGaussianPrior.iw(1.5), flt)
    assert out["capped"] and out["draws"] == 10


def test_empty_graph_only_checks_variance():
    np.random.seed(5)
    g = np.zeros((3, 3), dtype=int)
    st = evaluate(*sample_parameters(g, LinearGaussianPrior.iw(1.5), 100)[:2], g)
    assert np.isinf(st["min_edge_corr"]).all()
    assert np.allclose(st["max_vif"], 1.0)


def test_markov_equivalent_graphs_have_equal_acceptance():
    """Chain, reversed chain and fork on three nodes form one MEC; under the
    IW prior P(accept | G) must be the same for all three."""
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    fork = np.array([[0, 0, 0], [1, 0, 1], [0, 0, 0]])
    flt = SCMFilter(min_abs_corr=0.3, max_vif=10, max_var=5)
    prior = LinearGaussianPrior.iw(1.5)
    n = 100_000
    rates = []
    for s, g in enumerate([chain, chain.T, fork]):
        np.random.seed(10 + s)
        B, s2, _ = sample_parameters(g, prior, n)
        rates.append(accept(evaluate(B, s2, g), flt).mean())
    se = np.sqrt(rates[0] * (1 - rates[0]) / n)
    for a, b in itertools.combinations(rates, 2):
        assert abs(a - b) < 5 * se, rates


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_config_canonical_form_and_validation():
    cfg = MixedRegimeConfig(**BASE, scm_filter={"min_abs_corr": 0.2})
    assert cfg.scm_filter == SCMFilter(min_abs_corr=0.2).to_mapping()
    inf = MixedRegimeConfig(**BASE, scm_filter={"max_vif": float("inf")})
    assert inf.scm_filter["max_vif"] is None
    with pytest.raises(ValueError, match="unknown scm_filter keys"):
        MixedRegimeConfig(**BASE, scm_filter={"min_corr": 0.2})
    with pytest.raises(ValueError, match="normalise: false"):
        MixedRegimeConfig(**{**BASE, "normalise": True}, scm_filter={})
    with pytest.raises(ValueError, match="linear_iw and linear_nig"):
        MixedRegimeConfig(
            **{**BASE, "function_generator": "linear_nig_legacy", "alpha0": None},
            scm_filter={},
        )


def test_filter_config_file_loads():
    cfg = load_config(FILTER_CFG)
    assert cfg.function_generator == "linear_iw" and cfg.alpha0 == 1.5
    assert cfg.scm_filter == SCMFilter(**FLT).to_mapping()
    assert cfg.num_variables == [5] and cfg.qry_groups == [1, 2, 3]


def test_alpha0_075_filter_config_loads():
    """Same as the alpha0 1.5 filter config except alpha0."""
    a15 = load_config(FILTER_CFG)
    a075 = load_config(
        "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml"
    )
    assert a075.alpha0 == 0.75
    assert dataclasses.replace(a075, alpha0=1.5) == a15


def test_stored_config_without_the_field_still_matches():
    """config.json files written before scm_filter existed have no such key;
    they must compare equal to an unfiltered config."""
    stored = dataclasses.asdict(MixedRegimeConfig(**BASE))
    stored.pop("scm_filter")
    assert with_config_defaults(stored) == dataclasses.asdict(
        MixedRegimeConfig(**BASE)
    )


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


def test_filter_off_keeps_the_random_stream():
    a = generate_task(MixedRegimeConfig(**BASE), _key(7))
    b = generate_task(MixedRegimeConfig(**BASE, scm_filter=None), _key(7))
    assert np.array_equal(a.ctx_x, b.ctx_x) and np.array_equal(a.qry_x, b.qry_x)
    assert "scm_filter" not in a.meta


@pytest.mark.parametrize("i", range(25))
def test_generated_scms_pass_the_filter(i):
    cfg = MixedRegimeConfig(**BASE, scm_filter=FLT)
    task, debug = generate_task(cfg, _key(i), return_debug=True)
    assert task.meta["scm_filter"]["draws"] >= 1
    assert not task.meta["scm_filter"]["capped"]
    mech = debug["mechanisms"]
    D = len(mech)
    g = np.zeros((D, D), dtype=int)
    for j, rec in mech.items():
        g[rec["parents"], j] = 1
    S = population_covariance(g, mech)
    B = np.zeros((D, D))
    s2 = np.zeros(D)
    for j, rec in mech.items():
        f = rec["mechanism"]
        s2[j] = float(np.ravel(f.var)[0])
        if rec["parents"]:
            B[rec["parents"], j] = np.ravel(f.weight)
    A = np.linalg.inv(np.eye(D) - B.T)
    assert np.allclose(S, A @ np.diag(s2) @ A.T)
    edge, vif, var = _stats_one(B, s2, g)
    assert edge >= 0.2 and vif <= 20 and var <= 10


def test_filtered_rows_follow_the_fixed_parameters():
    """The mechanisms keep the accepted parameters: many fresh observational
    rows from them have the population covariance of the filtered SCM."""
    cfg = MixedRegimeConfig(**BASE, scm_filter=FLT)
    _, debug = generate_task(cfg, _key(3), return_debug=True, permute=False)
    mech = debug["mechanisms"]
    D = len(mech)
    g = np.zeros((D, D), dtype=int)
    for j, rec in mech.items():
        g[rec["parents"], j] = 1
    S = population_covariance(g, mech)
    np.random.seed(0)
    X = np.zeros((200_000, D))
    for j in topological_order(g):
        X[:, j] = np.ravel(mech[j]["mechanism"](X[:, mech[j]["parents"]]))
    assert np.allclose(np.cov(X.T), S, rtol=0.05, atol=0.02)


def test_same_key_same_filtered_task():
    cfg = MixedRegimeConfig(**BASE, scm_filter=FLT)
    a, b = generate_task(cfg, _key(11)), generate_task(cfg, _key(11))
    assert np.array_equal(a.ctx_x, b.ctx_x) and a.meta == b.meta


def test_filter_raises_r2_tail():
    """Weak nodes (R^2 < 0.1) become rare; the unfiltered prior has many."""

    def r2s(cfg):
        out = []
        for i in range(150):
            _, dbg = generate_task(cfg, _key(1000 + i), return_debug=True)
            mech = dbg["mechanisms"]
            D = len(mech)
            g = np.zeros((D, D), dtype=int)
            for j, rec in mech.items():
                g[rec["parents"], j] = 1
            S = population_covariance(g, mech)
            for j, rec in mech.items():
                if rec["parents"]:
                    out.append(
                        1 - float(np.ravel(rec["mechanism"].var)[0]) / S[j, j]
                    )
        return np.array(out)

    plain = r2s(MixedRegimeConfig(**BASE))
    filt = r2s(MixedRegimeConfig(**BASE, scm_filter=FLT))
    # A one-parent node at the edge threshold has R^2 = 0.2^2 = 0.04, so the
    # filter thins the weak tail rather than removing it.
    assert np.mean(filt < 0.1) < np.mean(plain < 0.1) / 3
    assert (filt >= 0.2**2 - 1e-9).all()


def test_set_parameters_checks_the_parent_count():
    f = LinearNIG(2, LinearGaussianPrior.iw(1.5))
    with pytest.raises(ValueError, match="2 parents"):
        f.set_parameters(1.0, np.ones(3))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def test_oracle_refuses_a_filtered_prior():
    with pytest.raises(ValueError, match="unfiltered prior"):
        oracle_prior(MixedRegimeConfig(**BASE, scm_filter=FLT))
    oracle_prior(MixedRegimeConfig(**BASE))  # unfiltered: fine


def test_prior_scm_applies_the_filter():
    """Evaluation tasks (Figure 4, k-shot) come from the filtered prior too,
    including on a fixed graph."""
    cfg = MixedRegimeConfig(**BASE, scm_filter=FLT)
    g = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]])
    for i in range(10):
        scm, graph, _, _ = prior_scm(cfg, i, D=4, fixed_graph=g)
        edge, vif, var = _stats_one(np.asarray(scm.B), np.asarray(scm.s2), graph)
        assert edge >= 0.2 and vif <= 20 and var <= 10
