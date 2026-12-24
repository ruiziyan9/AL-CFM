"""Tests for the upgraded D<=5 LinGaussOracle, Rao-Blackwellized graph prior,
known-graph posterior helper, and deduplicated benchmarks/ scripts."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import logsumexp, multigammaln

from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior
from CITNP.datasets.mixed_regime_generator import MixedRegimeConfig
from CITNP.evaluation import tasks
from CITNP.evaluation.experiments import run_kshot_prior
from CITNP.evaluation.oracle import (
    LinearSCM,
    LinGaussOracle,
    _enumerate_dags_fast,
    all_dags,
    dag_key,
    is_acyclic,
    known_graph_posterior_components,
    mec_key,
    node_posterior,
)
from CITNP.evaluation.oracle_calibration import calibrate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cfg_iw(D: int, scm_filter=None) -> MixedRegimeConfig:
    return MixedRegimeConfig(
        function_generator="linear_iw",
        alpha0=0.75,
        num_variables=[D],
        graph_type=["ER"],
        graph_degrees={D: [min(D - 1, 2)]},
        normalise=False,
        k_max=2,
        n_ctx_range=(20, 40),
        n_qry=6,
        qry_mode="grouped",
        n_obs_min=10,
        scm_filter=scm_filter,
    )


def _bruteforce_log_post(
    dags: list[np.ndarray],
    log_prior: np.ndarray,
    x: np.ndarray,
    m: np.ndarray,
    prior: LinearGaussianPrior,
) -> np.ndarray:
    """Reference brute-force DAG marginal likelihood + posterior."""
    lml = np.zeros(len(dags), dtype=np.float64)
    for g_i, g in enumerate(dags):
        for j in range(g.shape[0]):
            pa = np.where(g[:, j])[0]
            lml[g_i] += node_posterior(x, m, j, pa, prior=prior).log_ml
    lj = log_prior + lml
    return lj - logsumexp(lj)


# --------------------------------------------------------------------------- #
# 1. DAG enumeration & caching
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("d,expected", [(1, 1), (2, 3), (3, 25), (4, 543)])
def test_fast_dag_enumerator_matches_legacy_for_small_d(d: int, expected: int):
    legacy = all_dags(d)
    fast = _enumerate_dags_fast(d)
    assert len(legacy) == expected
    assert len(fast) == expected
    assert {dag_key(g) for g in fast} == {dag_key(g) for g in legacy}


def test_all_dags_d5_count_validity_and_immutability():
    t0 = time.perf_counter()
    dags = all_dags(5)
    elapsed = time.perf_counter() - t0
    assert len(dags) == 29281
    assert elapsed < 5.0
    keys = {dag_key(g) for g in dags}
    assert len(keys) == 29281
    # Spot-check acyclicity across 200 evenly spaced DAGs
    for g in dags[::146]:
        assert is_acyclic(g)
    # Mutating a returned copy must not corrupt cached copies
    orig = dags[0].copy()
    dags[0][0, 1] = 1 - dags[0][0, 1]
    assert np.array_equal(all_dags(5)[0], orig)


# --------------------------------------------------------------------------- #
# 2. Vectorized LinGaussOracle equivalence vs brute-force reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("D,weight_mean", [(3, 0.0), (3, 0.8), (4, 0.0)])
def test_oracle_fit_matches_bruteforce_reference(D: int, weight_mean: float):
    rng = np.random.default_rng(100 + D)
    B = np.zeros((D, D))
    for i in range(D - 1):
        B[i, i + 1] = 0.8
    scm = LinearSCM(B, np.full(D, 0.4))
    x_obs, m_obs = scm.sample(25, None, None, rng)
    x_int, m_int = scm.sample(10, 0, rng.normal(0, 1.5, 10), rng)
    x, m = np.concatenate([x_obs, x_int]), np.concatenate([m_obs, m_int])

    prior = LinearGaussianPrior(
        root_shape=0.75,
        shape_per_parent=0.5,
        nonroot_shape=None,
        ig_scale=0.5,
        eta=1.0,
        weight_mean=weight_mean,
    )
    dags = all_dags(D)
    # Partial -inf graph prior to verify -inf handling
    gp = {dag_key(g): -np.log(len(dags) - 2) for g in dags[2:]}
    orc = LinGaussOracle(D, log_graph_prior=gp, prior=prior).fit(x, m)

    lp_arr = np.array([gp.get(dag_key(g), -np.inf) for g in dags])
    ref_log_post = _bruteforce_log_post(dags, lp_arr, x, m, prior)
    np.testing.assert_allclose(orc.log_post, ref_log_post, rtol=1e-12, atol=1e-12)
    assert orc.log_post[0] == -np.inf and orc.log_post[1] == -np.inf
    assert np.isclose(orc.graph_post.sum(), 1.0)
    # Array-form log_graph_prior gives identical posterior
    orc_arr = LinGaussOracle(D, log_graph_prior=lp_arr, prior=prior).fit(x, m)
    np.testing.assert_allclose(orc_arr.log_post, orc.log_post, rtol=1e-12, atol=1e-12)
    # Lazy node_post table stays drop-in compatible
    assert len(orc.node_post) == len(dags)
    assert len(orc.node_post[2]) == D
    assert np.isclose(orc.prob_dag(dags[2]), orc.graph_post[2])


# --------------------------------------------------------------------------- #
# 3. D=5 LinGaussOracle: fit, joint_components, known_graph_posterior_components
# --------------------------------------------------------------------------- #
def test_d5_oracle_fit_joint_and_marginal_consistency():
    D = 5
    rng = np.random.default_rng(7)
    B = np.zeros((D, D))
    B[0, 1] = 1.1
    B[0, 2] = -0.9
    B[1, 3] = 0.8
    B[2, 3] = 0.7
    B[3, 4] = 1.0
    scm = LinearSCM(B, np.array([0.3, 0.3, 0.3, 0.25, 0.25]))
    x_obs, m_obs = scm.sample(60, None, None, rng)
    xs, ms = [x_obs], [m_obs]
    for node in range(D):
        xi, mi = scm.sample(25, node, rng.normal(0, 2.0, 25), rng)
        xs.append(xi)
        ms.append(mi)
    x, m = np.concatenate(xs), np.concatenate(ms)

    prior = LinearGaussianPrior.from_config(_cfg_iw(D))
    t0 = time.perf_counter()
    orc = LinGaussOracle(D, log_graph_prior=None, prior=prior).fit(x, m)
    fit_sec = time.perf_counter() - t0
    assert fit_sec < 2.0
    assert np.isclose(orc.graph_post.sum(), 1.0)
    # With interventions on every node, true DAG posterior jumps thousands of
    # times above the 1/29281 uniform prior and beats obs-only posterior
    orc_obs = LinGaussOracle(D, log_graph_prior=None, prior=prior).fit(x_obs, m_obs)
    assert orc.prob_dag(scm.adj) > 0.05
    assert orc.prob_dag(scm.adj) > orc_obs.prob_dag(scm.adj)
    # Posterior over all 16 parent sets of node 3 sums to 1
    pa_sum = sum(
        orc.prob_parents(3, pa)
        for r in range(D)
        for pa in itertools.combinations([j for j in range(D) if j != 3], r)
    )
    assert pa_sum == pytest.approx(1.0, abs=1e-10)

    # joint_components matches predictive_components on every outcome Y != T
    cache: dict = {}
    T = 1
    lw_j, slopes_j, covs_j = orc.joint_components(
        T, n_mc=300, min_graph_prob=1e-5, seed=11, param_cache=cache, budget="total"
    )
    assert slopes_j.shape == (300, D)
    assert covs_j.shape == (300, D, D)
    np.testing.assert_allclose(slopes_j[:, T], 1.0)
    np.testing.assert_allclose(covs_j[:, T, :], 0.0)
    np.testing.assert_allclose(covs_j[:, :, T], 0.0)
    for Y in range(D):
        if Y == T:
            continue
        lw_m, sl_m, var_m = orc.predictive_components(
            T, Y, n_mc=300, min_graph_prob=1e-5, seed=11, param_cache=cache, budget="total"
        )
        np.testing.assert_allclose(lw_m, lw_j)
        np.testing.assert_allclose(sl_m, slopes_j[:, Y], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(var_m, covs_j[:, Y, Y], rtol=1e-12, atol=1e-12)

    # per_dag budget joint vs marginal
    lw_jp, sl_jp, cv_jp = orc.joint_components(
        T, n_mc=20, min_graph_prob=1e-2, seed=13, budget="per_dag"
    )
    lw_mp, sl_mp, vr_mp = orc.predictive_components(
        T, 4, n_mc=20, min_graph_prob=1e-2, seed=13, budget="per_dag"
    )
    np.testing.assert_allclose(lw_mp, lw_jp)
    np.testing.assert_allclose(sl_mp, sl_jp[:, 4], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vr_mp, cv_jp[:, 4, 4], rtol=1e-12, atol=1e-12)

    # known_graph_posterior_components matches point-mass LinGaussOracle
    point_prior = {dag_key(scm.adj): 0.0}
    orc_point = LinGaussOracle(D, log_graph_prior=point_prior, prior=prior).fit(x, m)
    lw_o, sl_o, vr_o = orc_point.predictive_components(
        T, 4, n_mc=100, min_graph_prob=1e-6, seed=19, budget="per_dag"
    )
    lw_k, sl_k, vr_k = known_graph_posterior_components(
        x, m, scm.adj, T, 4, prior=prior, n_mc=100, seed=19
    )
    np.testing.assert_allclose(lw_k, lw_o)
    np.testing.assert_allclose(sl_k, sl_o, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vr_k, vr_o, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# 4. Rao-Blackwellized graph prior & scm_filter opt-in
# --------------------------------------------------------------------------- #
def test_rao_blackwell_graph_prior_symmetry_and_cache(tmp_path):
    cfg = _cfg_iw(4)
    cache_file = tmp_path / "rb_d4.pkl"
    lp = tasks.rao_blackwell_graph_prior(
        cfg, n=300, seed=0, num_nodes=4, cache_path=cache_file
    )
    assert cache_file.exists()
    assert np.isclose(np.exp(list(lp.values())).sum(), 1.0, atol=1e-10)
    # Exact permutation invariance across all 4! = 24 permutations
    sample_key = next(iter(lp))
    g = np.array(sample_key, dtype=int).reshape(4, 4)
    for p in itertools.permutations(range(4)):
        gp = g[np.ix_(p, p)]
        assert lp[dag_key(gp)] == pytest.approx(lp[sample_key], abs=1e-12)
    # Reload from cache matches identically
    lp_cached = tasks.rao_blackwell_graph_prior(
        cfg, n=300, seed=0, num_nodes=4, cache_path=cache_file
    )
    assert lp_cached == lp


def test_oracle_prior_scm_filter_default_and_opt_in():
    cfg_filt = _cfg_iw(5, scm_filter={"max_var": 25.0})
    with pytest.raises(ValueError, match="scm_filter"):
        tasks.oracle_prior(cfg_filt)
    prior = tasks.oracle_prior(cfg_filt, allow_unfiltered=True)
    assert prior.root_shape == pytest.approx(0.75)


def test_kshot_prior_d5_oracle_and_d6_guard():
    def normal_predictor(x, m, Ts, Ys, grid, zero_flags=False):
        shape = (len(Ts), len(grid), 1)
        z = torch.zeros(shape, dtype=torch.float64)
        return z, torch.ones(shape, dtype=torch.float64), z.clone()

    # D=5 works out-of-the-box with default max_oracle_nodes=5
    cfg5 = _cfg_iw(5)
    dags5 = all_dags(5)
    unif5 = {dag_key(g): -np.log(len(dags5)) for g in dags5}
    df, _ = run_kshot_prior(
        normal_predictor,
        cfg5,
        D=5,
        device="cpu",
        k_list=[0, 2],
        n_tasks=1,
        n_t=3,
        n_y=8,
        n_mc=40,
        log_graph_prior=unif5,
        with_observational_pool=False,
    )
    assert set(df["D"]) == {5}
    assert df["kl_truth_oracle"].notna().all()
    assert df["kl_oracle_model"].notna().all()

    # D=6 is rejected under default max_oracle_nodes=5
    cfg6 = _cfg_iw(6)
    with pytest.raises(ValueError, match="with_oracle=False"):
        run_kshot_prior(
            normal_predictor,
            cfg6,
            D=6,
            device="cpu",
            k_list=[0, 1],
            n_tasks=1,
        )


# --------------------------------------------------------------------------- #
# 5. Benchmarks helpers & plotting smoke tests
# --------------------------------------------------------------------------- #
def test_benchmarks_common_and_plotting_smoke(tmp_path):
    sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.common import (
        components_to_mixture,
        enumerate_mec,
        mix_log_density_on_grid,
        naive_obs_regression_mixture,
        project_cov_to_dag,
        quadrature_grid,
        save_benchmark_contexts,
        trapezoid_kl,
    )

    # 3-node chain 0->1->2 has MEC of size 3: 0->1->2, 0<-1<-2, 0<-1->2
    adj = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    mec = enumerate_mec(adj)
    assert len(mec) == 3

    B = np.array([[0.0, 0.9, 0.0], [0.0, 0.0, -0.7], [0.0, 0.0, 0.0]])
    s2 = np.array([0.5, 0.4, 0.3])
    A = np.linalg.inv(np.eye(3) - B.T)
    Sigma = A @ np.diag(s2) @ A.T
    for g_m in mec:
        Bp, s2p = project_cov_to_dag(Sigma, g_m)
        Ap = np.linalg.inv(np.eye(3) - Bp.T)
        np.testing.assert_allclose(Ap @ np.diag(s2p) @ Ap.T, Sigma, atol=1e-10)

    # Exact KL(p || p) == 0 via trapezoid_kl
    psi = np.linspace(-2.0, 2.0, 5)
    mean = 0.8 * psi
    sd = np.full_like(psi, 0.6)
    grid = quadrature_grid(mean, sd, 201, 6.0)
    mix = components_to_mixture(
        np.array([0.0]), np.array([0.8]), np.array([0.36]), torch.as_tensor(psi)
    )
    kl = trapezoid_kl(mean, sd, grid, mix_log_density_on_grid(mix, grid))
    np.testing.assert_allclose(kl, 0.0, atol=1e-5)

    # Naive obs regression runs cleanly
    rng = np.random.default_rng(0)
    x, m = LinearSCM(B, s2).sample(40, None, None, rng)
    nmix = naive_obs_regression_mixture(x, m, 0, 2, psi)
    assert nmix.mean.shape == (5, 1)

    # Portable context save/load round-trip
    npz_p, meta_p = save_benchmark_contexts(
        tmp_path,
        D=3,
        alpha0=0.75,
        ig_scale=0.5,
        eta=1.0,
        psi=psi,
        contexts=[
            dict(
                row_id=0,
                task=0,
                condition="K0",
                ctx_x=x,
                ctx_int=m,
                T=0,
                Y=2,
                adj=adj,
                grid=grid,
                mean_true=mean,
                sd_true=sd,
            )
        ],
    )
    meta = json.loads(meta_p.read_text())
    npz = np.load(npz_p)
    assert meta["D"] == 3 and len(meta["items"]) == 1
    assert npz["ctx_x_0"].shape == x.shape

    # Plotting script works both without and with step2_abci.csv
    rows = []
    rid = 0
    for task in range(4):
        for cond in ["K0", "K1", "K2", "doT"]:
            rows.append(
                dict(
                    row_id=rid,
                    task=task,
                    condition=cond,
                    K_non_T=int(cond[1:]) if cond.startswith("K") else 0,
                    n_rows=64,
                    graph_type="ER" if task % 2 == 0 else "SF",
                    T=0,
                    Y=2,
                    question_class="causal",
                    is_differ=True,
                    mec_size=3,
                    n_wrong_rivals=1,
                    w2_obs_vs_do_sd=0.4,
                    max_rival_w2_sd=0.5 if task < 2 else 0.05,
                    is_mec_material=task < 2,
                    outside_support=False,
                    true_slope=0.8,
                    true_sd=0.6,
                    kl_citnp=0.2,
                    kl_oracle=0.1,
                    kl_known_graph=0.05,
                    kl_naive_obs=0.5,
                    citnp_slope=0.75,
                    citnp_sd=0.62,
                    oracle_slope=0.79,
                    oracle_sd=0.61,
                    oracle_p_true_dag=0.4,
                    oracle_p_true_pa_T=0.6,
                    oracle_graph_entropy=1.2,
                )
            )
            rid += 1
    pd.DataFrame(rows).to_csv(tmp_path / "step1_citnp_oracle.csv", index=False)

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "plot_benchmark.py"), "--bench_dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (tmp_path / "bench_kl_curves.png").exists()
    assert (tmp_path / "bench_breakdown.png").exists()
    assert "ALL TASKS" in res.stdout

    # Now add step2_abci.csv and re-run
    abci_rows = [
        dict(
            row_id=r["row_id"],
            task=r["task"],
            condition=r["condition"],
            kl_abci=0.3,
            abci_slope=0.7,
            abci_sd=0.65,
            abci_cyclic_mass=0.02,
            abci_p_true_dag=0.25,
            abci_p_true_pa_T=0.45,
            abci_svgd_steps=500,
            abci_seconds=1.0,
        )
        for r in rows
    ]
    pd.DataFrame(abci_rows).to_csv(tmp_path / "step2_abci.csv", index=False)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "plot_benchmark.py"), "--bench_dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (tmp_path / "merged_benchmark.csv").exists()

    # Empty MEC-ambiguous subset must also plot cleanly without crashing
    df_no_mec = pd.DataFrame(rows)
    df_no_mec["is_mec_material"] = False
    empty_dir = tmp_path / "no_mec"
    empty_dir.mkdir()
    df_no_mec.to_csv(empty_dir / "step1_citnp_oracle.csv", index=False)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "plot_benchmark.py"), "--bench_dir", str(empty_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (empty_dir / "bench_kl_curves.png").exists()
    assert (empty_dir / "bench_breakdown.png").exists()


# --------------------------------------------------------------------------- #
# 6. Exact BGe (Geiger & Heckerman 2002 / Kuipers et al. 2014) verification
# --------------------------------------------------------------------------- #
def _bge_subset_log_ml(X_sub: np.ndarray, alpha0: float, ig_scale: float) -> float:
    """Exact closed-form zero-mean BGe marginal log-likelihood of subset S:
        X_S | Sigma_SS ~ N(0, Sigma_SS),   Sigma_SS ~ IW(nu_S, 2*beta*I_k)
        nu_S = 2*alpha0 + k - 1,  k = |S|,  beta = ig_scale.
    """
    n, k = X_sub.shape
    if k == 0:
        return 0.0
    nu = 2.0 * alpha0 + k - 1.0
    T0 = 2.0 * ig_scale * np.eye(k, dtype=np.float64)
    R = T0 + X_sub.T @ X_sub
    _, logdet_T0 = np.linalg.slogdet(T0)
    _, logdet_R = np.linalg.slogdet(R)
    return float(
        -0.5 * n * k * np.log(np.pi)
        + multigammaln(0.5 * (nu + n), k)
        - multigammaln(0.5 * nu, k)
        + 0.5 * nu * logdet_T0
        - 0.5 * (nu + n) * logdet_R
    )


@pytest.mark.parametrize("alpha0,ig_scale", [(0.75, 0.5), (1.5, 0.5), (2.0, 0.25)])
def test_exact_bge_local_score_identity_d5(alpha0: float, ig_scale: float):
    """Every (node, parent_set) local marginal log-likelihood on D=5 matches
    the closed-form Geiger-Heckerman / Kuipers BGe ratio to machine precision,
    on both purely observational data and interventional data."""
    D = 5
    rng = np.random.default_rng(2026)
    A = rng.normal(size=(D, D))
    x = rng.normal(size=(45, D)) @ A.T
    mask = np.zeros((45, D), dtype=bool)
    mask[30:38, 0] = True
    mask[38:45, 2] = True

    prior = LinearGaussianPrior.iw(alpha0=alpha0, ig_scale=ig_scale)
    for j in range(D):
        others = [u for u in range(D) if u != j]
        keep = ~mask[:, j]
        x_keep = x[keep]
        for r in range(D):
            for pa in itertools.combinations(others, r):
                pa_list = list(pa)
                fam = pa_list + [j]
                bge_local = _bge_subset_log_ml(
                    x_keep[:, fam], alpha0, ig_scale
                ) - _bge_subset_log_ml(x_keep[:, pa_list], alpha0, ig_scale)
                got = node_posterior(
                    x, mask, j, np.array(pa_list, dtype=int), prior=prior
                ).log_ml
                assert got == pytest.approx(bge_local, rel=1e-11, abs=1e-11)


def test_bge_score_equivalence_all_29281_d5_dags_and_interventional_breaking():
    """Across ALL 29,281 DAGs on D=5:
    1) On observational data, every MEC has identical BGe log marginal likelihood.
    2) Intervening on node 0 breaks equivalence for 0->1 vs 1->0 while preserving
       equivalence for un-intervened reversible edges 2->3 vs 3->2."""
    D = 5
    rng = np.random.default_rng(314)
    A = rng.normal(size=(D, D))
    x = rng.normal(size=(50, D)) @ A.T
    m_obs = np.zeros((50, D), dtype=bool)
    prior = LinearGaussianPrior.iw(alpha0=0.75, ig_scale=0.5)

    orc = LinGaussOracle(D, log_graph_prior=None, prior=prior).fit(x, m_obs)
    # Uniform graph prior => log_post differs from log_ml by a single constant
    by_mec: dict[tuple, list[int]] = defaultdict(list)
    for i, g in enumerate(orc.dags):
        by_mec[mec_key(g)].append(i)
    assert len(by_mec) == 8782  # exact number of MECs on 5 labelled nodes
    for idxs in by_mec.values():
        if len(idxs) > 1:
            vals = orc.log_post[idxs]
            assert float(vals.max() - vals.min()) < 1e-10

    # Add hard intervention on node 0
    m_int = m_obs.copy()
    m_int[-15:, 0] = True
    orc_int = LinGaussOracle(D, log_graph_prior=None, prior=prior).fit(x, m_int)

    # Single-edge DAGs: 0->1 vs 1->0 must DIFFER under do(0); 2->3 vs 3->2 must MATCH
    def _single_edge(u: int, v: int) -> np.ndarray:
        g = np.zeros((D, D), dtype=int)
        g[u, v] = 1
        return g

    p_01 = orc_int.prob_dag(_single_edge(0, 1))
    p_10 = orc_int.prob_dag(_single_edge(1, 0))
    p_23 = orc_int.prob_dag(_single_edge(2, 3))
    p_32 = orc_int.prob_dag(_single_edge(3, 2))
    assert abs(p_01 - p_10) > 1e-6 * max(p_01, p_10)
    assert p_23 == pytest.approx(p_32, rel=1e-11, abs=1e-14)


def test_bge_posterior_matches_analytical_inverse_wishart_on_complete_dag():
    """On a complete D=5 DAG with observational data, LinGaussOracle's NIG
    posterior draws over (B, s2) must induce the exact conjugate Inverse-Wishart
    posterior Sigma | X ~ IW(nu + n, 2*beta*I + X^T X)."""
    D = 5
    alpha0, beta = 1.5, 0.5
    rng = np.random.default_rng(55)
    A = rng.normal(scale=0.6, size=(D, D)) + np.eye(D)
    x = rng.normal(size=(80, D)) @ A.T
    m = np.zeros((80, D), dtype=bool)
    prior = LinearGaussianPrior.iw(alpha0=alpha0, ig_scale=beta)

    complete_adj = np.triu(np.ones((D, D), dtype=int), k=1)
    orc = LinGaussOracle(
        D, log_graph_prior={dag_key(complete_adj): 0.0}, prior=prior
    ).fit(x, m)
    g_idx = orc._dag_keys.index(dag_key(complete_adj))
    B, s2 = orc._sample_params(g_idx, n_mc=8000, rng=np.random.default_rng(9))
    inv_I_minus_BT = np.linalg.inv(np.eye(D)[None] - np.transpose(B, (0, 2, 1)))
    Sigma_draws = np.einsum(
        "mik,mk,mjk->mij", inv_I_minus_BT, s2, inv_I_minus_BT
    )
    emp_mean = Sigma_draws.mean(axis=0)

    nu_post = (2.0 * alpha0 + D - 1.0) + len(x)
    scale_post = 2.0 * beta * np.eye(D) + x.T @ x
    exact_iw_mean = scale_post / (nu_post - D - 1.0)
    np.testing.assert_allclose(emp_mean, exact_iw_mean, rtol=0.05, atol=0.03)


def test_d5_bge_oracle_calibration_and_edge_cases(tmp_path):
    # 1. Empty / unsupported graph prior raises instead of silent NaNs
    with pytest.raises(ValueError, match="finite probability"):
        LinGaussOracle(5, log_graph_prior={})

    # 2. High min_graph_prob fallback works in per_dag, total, joint, and logpdf
    D = 5
    rng = np.random.default_rng(12)
    x = rng.normal(size=(12, D))
    m = np.zeros((12, D), dtype=bool)
    orc = LinGaussOracle(D, prior=LinearGaussianPrior.iw(0.75)).fit(x, m)
    assert orc.graph_post.max() < 0.99
    for budget in ("per_dag", "total"):
        lw, sl, vr = orc.predictive_components(
            0, 1, n_mc=20, min_graph_prob=0.99, seed=0, budget=budget
        )
        assert len(lw) == len(sl) == len(vr) == 20
        lwj, slj, cvj = orc.joint_components(
            0, n_mc=20, min_graph_prob=0.99, seed=0, budget=budget
        )
        assert slj.shape == (20, D) and cvj.shape == (20, D, D)
    lp = orc.logpdf(
        0, 1, np.array([0.0, 1.0]), np.array([0.1, -0.2]),
        n_mc=20, min_graph_prob=0.99, budget="per_dag",
    )
    assert np.isfinite(lp).all()

    # 3. Rao-Blackwell graph prior cache invalidates when graph_spec changes
    cache_path = tmp_path / "shared_gp.pkl"
    cfg_er = _cfg_iw(4)
    cfg_sf = MixedRegimeConfig(
        function_generator="linear_iw",
        alpha0=0.75,
        num_variables=[4],
        graph_type=["SF"],
        graph_degrees={4: [2]},
        normalise=False,
        k_max=2,
        n_ctx_range=(20, 40),
        n_qry=6,
        qry_mode="grouped",
        n_obs_min=10,
    )
    lp_er = tasks.rao_blackwell_graph_prior(
        cfg_er, n=200, seed=0, num_nodes=4, cache_path=cache_path
    )
    lp_sf = tasks.rao_blackwell_graph_prior(
        cfg_sf, n=200, seed=0, num_nodes=4, cache_path=cache_path
    )
    assert lp_er != lp_sf

    # 4. D=5 oracle SBC calibration runs cleanly
    cfg5 = _cfg_iw(5)
    gp5 = tasks.rao_blackwell_graph_prior(cfg5, n=500, seed=0, num_nodes=5)
    df_cal, mec_cal, info_cal = calibrate(
        cfg5, n_tasks=3, n_mc=100, D=5, log_graph_prior=gp5
    )
    assert len(df_cal) > 0
    assert df_cal["pit"].between(0.0, 1.0).all()
    assert mec_cal.groupby("task")["p"].sum().round(6).eq(1).all()


@pytest.mark.parametrize("prediction_head", ["marginal", "joint"])
def test_eval_multi_regime_end_to_end_marginal_and_joint(tmp_path, prediction_head):
    """benchmarks/eval_multi_regime.py runs end-to-end on both marginal and
    joint checkpoints and writes valid step1_citnp_oracle.csv + contexts.npz."""
    import yaml
    from CITNP.models.registry import build_model_from_settings

    D = 3
    model_cfg = dict(
        intervention_encoding="layerwise",
        prediction_head=prediction_head,
        d_model=32,
        emb_depth=2,
        nhead=4,
        num_layers_encoder=2,
        dim_feedforward=64,
        sample_attn_mode="MHCA",
        num_mixture_components=4,
        scale_conditioning="stats",
        qk_norm=True,
    )
    model = build_model_from_settings(model_cfg, device="cpu", num_nodes=D)
    ckpt_path = tmp_path / f"ckpt_{prediction_head}.pt"
    torch.save(
        {
            "schema_version": 2,
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "num_nodes": D,
            "epoch": 1,
        },
        ckpt_path,
    )
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(
        yaml.safe_dump(
            dict(
                function_generator="linear_iw",
                alpha0=0.75,
                num_variables=[D],
                graph_type=["ER"],
                graph_degrees={D: [2]},
                normalise=False,
                k_max=2,
                n_ctx_range=[20, 60],
                n_qry=6,
                qry_mode="grouped",
                n_obs_min=10,
            )
        )
    )
    out_dir = tmp_path / f"bench_{prediction_head}"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "eval_multi_regime.py"),
            "--ckpt", str(ckpt_path),
            "--data_config", str(data_cfg_path),
            "--out_dir", str(out_dir),
            "--num_tasks", "2",
            "--n_obs", "16",
            "--n_reg", "8",
            "--n_mc", "50",
            "--n_psi", "5",
            "--quad_points", "61",
            "--graph_prior_samples", "200",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    df = pd.read_csv(out_dir / "step1_citnp_oracle.csv")
    assert len(df) == 2 * (D + 1)
    assert np.isfinite(df[["kl_citnp", "kl_oracle", "kl_known_graph", "kl_naive_obs"]]).all().all()
    assert (out_dir / "contexts.npz").exists()
    meta = json.loads((out_dir / "contexts_meta.json").read_text())
    assert meta["is_iw_compatible"] is True
    assert len(meta["items"]) == len(df)


# --------------------------------------------------------------------------- #
# 7. Exact val-oracle vs JointMixtureGaussianLoss scale/Jacobian identity
# --------------------------------------------------------------------------- #
def test_joint_logpdf_matches_joint_mixture_gaussian_loss_on_standardized_scale():
    """LinGaussOracle.joint_logpdf(T, t, x_raw) + sum_{j!=T} log(std_j) must
    equal -JointMixtureGaussianLoss on standardised x_std = (x_raw - mean) / std
    to machine precision, proving oracle_val_loss sits on the exact val_loss scale."""
    from CITNP.utils.loss import JointMixtureGaussianLoss
    from CITNP.utils.outputs import JointModelOutput

    D = 5
    T = 2
    rng = np.random.default_rng(77)
    B = np.zeros((D, D))
    B[0, 1], B[1, 2], B[2, 3], B[2, 4], B[3, 4] = 0.8, -0.6, 1.1, -0.5, 0.7
    scm = LinearSCM(B, np.array([0.4, 0.5, 0.3, 0.4, 0.35]))
    x_ctx, m_ctx = scm.sample(40, None, None, rng)
    t_vals = rng.normal(0.0, 1.5, size=8)
    x_qry, _ = scm.sample(8, T, t_vals, rng)

    prior = LinearGaussianPrior.iw(0.75)
    orc = LinGaussOracle(D, prior=prior).fit(x_ctx, m_ctx)

    # 1. Oracle joint_logpdf + Jacobian shift
    mean = np.array([0.3, -0.4, 0.1, 0.7, -0.2], dtype=np.float64)
    std = np.array([1.2, 0.8, 1.5, 0.9, 1.3], dtype=np.float64)
    lp_raw = orc.joint_logpdf(
        T, t_vals, x_qry, n_mc=30, min_graph_prob=1e-4, seed=5, budget="total"
    )
    log_jac = float(sum(np.log(std[j]) for j in range(D) if j != T))
    oracle_std_nll = float(-(lp_raw + log_jac).mean())

    # 2. Same mixture converted to standardised scale & scored by JointMixtureGaussianLoss
    lw, slopes, covs = orc.joint_components(
        T, n_mc=30, min_graph_prob=1e-4, seed=5, budget="total"
    )
    lw = lw - logsumexp(lw)
    M = len(lw)
    Nq = len(t_vals)
    # Standardised component means: (slopes[m] * t_n - mean) / std
    mu_std = (
        slopes[None, :, :] * t_vals[:, None, None] - mean[None, None, :]
    ) / std[None, None, :]  # [Nq, M, D]
    # Standardised covariance: diag(1/std) @ covs[m] @ diag(1/std)
    inv_s = 1.0 / std
    cov_std = covs * (inv_s[None, :, None] * inv_s[None, None, :])  # [M, D, D]
    # Represent exact PSD submatrix via Cholesky factor F (with diag=0 on non-T)
    other = [j for j in range(D) if j != T]
    factor = np.zeros((M, D, D), dtype=np.float64)
    diag = np.zeros((M, D), dtype=np.float64)
    cov_sub = cov_std[:, other, :][:, :, other].copy()
    L_sub = np.linalg.cholesky(cov_sub)
    for ii, oi in enumerate(other):
        for jj, oj in enumerate(other):
            factor[:, oi, jj] = L_sub[:, ii, jj]
    diag[:, T] = 1.0  # dummy; padded out by intervened_mask

    mask_t = torch.zeros((1, D), dtype=torch.bool)
    mask_t[0, T] = True
    out = JointModelOutput(
        component_mean=torch.as_tensor(mu_std, dtype=torch.float64)[None],
        covariance_factor=torch.as_tensor(factor, dtype=torch.float64)[None, None].expand(1, Nq, M, D, D),
        covariance_diagonal=torch.as_tensor(diag, dtype=torch.float64)[None, None].expand(1, Nq, M, D),
        mixture_logits=torch.as_tensor(lw, dtype=torch.float64)[None, None].expand(1, Nq, M),
        intervened_mask=mask_t,
    )
    x_qry_std = torch.as_tensor((x_qry - mean[None, :]) / std[None, :], dtype=torch.float64)[None]
    loss_fn = JointMixtureGaussianLoss(mean_loss_across_samples=True, reduce="mean")
    loss_val = float(loss_fn.calculate_loss(out, x_qry_std).item())

    assert oracle_std_nll == pytest.approx(loss_val, rel=1e-10, abs=1e-10)


def test_val_oracle_cli_d5_filtered_and_mixed_train_horizontal_line(tmp_path):
    """End-to-end check:
    1) `python -m CITNP.evaluation val-oracle` on oracle_d5_iw_a075_sc_filter.yaml
       with --allow_unfiltered_oracle produces finite joint oracle_val_loss.
    2) `mixed_train --val_oracle` writes val_stats.csv + oracle_val.json and
       `plot-monitoring` renders monitoring.png with the horizontal reference line."""
    from CITNP.evaluation.__main__ import main as eval_main
    from CITNP.experiments.mixed_train import main as train_main, parse_args

    # 1. One-off D=5 filtered joint val-oracle CLI
    d5_json = tmp_path / "d5_oracle_val.json"
    eval_main([
        "val-oracle",
        "--data_config", str(REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml"),
        "--prediction_head", "joint",
        "--batch_size", "2",
        "--val_iterations", "1",
        "--seed", "0",
        "--n_mc", "50",
        "--allow_unfiltered_oracle",
        "--out", str(d5_json),
    ])
    d5_res = json.loads(d5_json.read_text())
    assert d5_res["prediction_head"] == "joint"
    assert d5_res["D"] == [5]
    assert d5_res["n_tasks"] == 2
    assert np.isfinite(d5_res["oracle_val_loss"])

    # 2. Training run with --val_oracle writes val_stats.csv + oracle_val.json
    configs = REPO_ROOT / "CITNP/experiments/configs"
    args = parse_args([
        "--data_config", str(REPO_ROOT / "testing/fixtures/oracle_d3.yaml"),
        "--model_config", str(configs / "smoke_d3_model.yaml"),
        "--train_config", str(configs / "train/smoke.yaml"),
        "--no_wandb",
        "--results_path", str(tmp_path),
        "--run_name", "val_oracle_smoke",
        "--val_oracle",
        "--val_oracle_n_mc", "30",
    ])
    train_main(args)
    run_dir = tmp_path / "results" / "val_oracle_smoke"
    ov_data = json.loads((run_dir / "oracle_val.json").read_text())
    assert np.isfinite(ov_data["oracle_val_loss"])
    vdf = pd.read_csv(run_dir / "val_stats.csv")
    assert {"step", "epoch", "val_loss"} <= set(vdf.columns)
    assert len(vdf) >= 1 and np.isfinite(vdf["val_loss"]).all()

    out_png = tmp_path / "monitoring.png"
    eval_main(["plot-monitoring", str(run_dir), "--out", str(out_png)])
    assert out_png.stat().st_size > 0


