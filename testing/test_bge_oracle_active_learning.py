"""Unit and integration tests for `BGeOraclePredictiveModel` and `run-oracle`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from causal_active_learning.acquisitions import Acquisition, InterventionalQuery
from causal_active_learning.config import ActiveLearningConfig
from causal_active_learning.context import ExperimentalContext
from causal_active_learning.distributions import (
    UnivariateGaussianMixture,
    kl_divergence_quadrature,
)
from causal_active_learning.fantasies import draw_fantasy_noise
from causal_active_learning.information_gain import (
    estimate_expected_information_gain,
)
from causal_active_learning.integrations.citnp.environment import (
    LinearSCMEnvironment,
)
from causal_active_learning.integrations.citnp.oracle_model import (
    BGeOraclePredictiveModel,
)
from causal_active_learning.loop import (
    ActiveLearningGenerators,
    run_active_learning,
)
from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior
from CITNP.evaluation.oracle import LinearSCM, LinGaussOracle


def _iw_prior(alpha0: float = 0.75) -> LinearGaussianPrior:
    return LinearGaussianPrior(
        root_shape=alpha0,
        nonroot_shape=None,
        shape_per_parent=0.5,
        ig_scale=0.5,
        eta=1.0,
        weight_mean=0.0,
    )


def _sample_mixed_context(D: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    B = np.zeros((D, D))
    for i in range(D - 1):
        B[i, i + 1] = 0.7 * (-1.0 if i % 2 else 1.0)
    if D >= 3:
        B[0, D - 1] = 0.5
    s2 = np.full(D, 0.4)
    scm = LinearSCM(B, s2)
    x0, m0 = scm.sample(40, None, None, rng)
    x1, m1 = scm.sample(15, 0, rng.uniform(-3, 3, 15), rng)
    x2, m2 = scm.sample(15, D - 1, rng.uniform(-3, 3, 15), rng)
    return np.concatenate([x0, x1, x2]), np.concatenate([m0, m1, m2])


@pytest.mark.parametrize("D", [3, 5])
def test_batched_fit_matches_lingauss_oracle(D: int):
    prior = _iw_prior(0.75)
    x1, m1 = _sample_mixed_context(D, seed=10 + D)
    x2, m2 = _sample_mixed_context(D, seed=20 + D)

    ref = LinGaussOracle(D, prior=prior)
    model = BGeOraclePredictiveModel(D, prior=prior, device="cpu")

    xs = torch.as_tensor(np.stack([x1, x2]), dtype=torch.float64)
    ms = torch.as_tensor(np.stack([m1, m2]), dtype=torch.bool)
    fitted = model._fit_batch(xs, ms)

    for idx, (x_i, m_i) in enumerate([(x1, m1), (x2, m2)]):
        ref.fit(x_i, m_i)
        lp = fitted.log_post[idx].cpu().numpy()
        assert np.allclose(lp, ref.log_post, atol=1e-11, rtol=1e-11)


def test_predict_query_matches_lingauss_oracle():
    D = 3
    prior = _iw_prior(0.75)
    x, m = _sample_mixed_context(D, seed=7)
    ctx = ExperimentalContext(
        torch.as_tensor(x, dtype=torch.float64),
        torch.as_tensor(m, dtype=torch.bool),
    )
    psi = torch.linspace(-2.0, 2.0, 5, dtype=torch.float64)

    ref = LinGaussOracle(D, prior=prior).fit(x, m)
    lw, sl, vr = ref.predictive_components(0, 2, n_mc=4000, budget="total", seed=0)
    ref_mix = UnivariateGaussianMixture(
        torch.as_tensor(psi.numpy()[:, None] * sl[None, :], dtype=torch.float64),
        torch.as_tensor(np.sqrt(np.maximum(vr, 1e-12)), dtype=torch.float64)[None]
        .expand(len(psi), len(sl))
        .clone(),
        torch.as_tensor(lw, dtype=torch.float64)[None]
        .expand(len(psi), len(sl))
        .clone(),
    )

    model = BGeOraclePredictiveModel(
        D,
        prior=prior,
        device="cpu",
        eval_num_mc_samples=4000,
        num_mixture_components=32,
    )
    pred = model.predict_query([ctx], 0, 2, psi)[0]
    kl = float(kl_divergence_quadrature(ref_mix, pred, 256).mean())
    assert kl < 5e-3


def test_fantasies_exact_intervention_determinism_and_chain_rule():
    D = 3
    prior = _iw_prior(0.75)
    x, m = _sample_mixed_context(D, seed=11)
    ctx = ExperimentalContext(
        torch.as_tensor(x, dtype=torch.float64),
        torch.as_tensor(m, dtype=torch.bool),
    )
    model = BGeOraclePredictiveModel(D, prior=prior, device="cpu")
    acqs = [
        Acquisition.intervention(1, 2.5, 3),
        Acquisition.observational(3),
    ]
    g1 = torch.Generator().manual_seed(123)
    n1 = [model.draw_fantasy_noise(D, 16, 3, g1) for _ in acqs]
    f1 = model.sample_fantasies([ctx, ctx], acqs, n1)
    assert f1.shape == (2, 16, 3, D)
    assert torch.all(f1[0, :, :, 1] == 2.5)
    assert torch.isfinite(f1).all()

    # Exact determinism with identical noise (CRN)
    f2 = model.sample_fantasies([ctx, ctx], acqs, n1)
    assert torch.equal(f1, f2)

    # Exact Bayesian chain rule: rows of a fantasy share (G_s, B_s, s2_s),
    # so under small context, row 0 and row 1 of Y | do(X0 = 3) are positively
    # correlated across fantasies (whereas independent sampling has 0 corr).
    small_x = np.zeros((4, D))
    small_m = np.zeros((4, D), dtype=bool)
    small_ctx = ExperimentalContext(
        torch.as_tensor(small_x, dtype=torch.float64),
        torch.as_tensor(small_m, dtype=torch.bool),
    )
    g_corr = torch.Generator().manual_seed(42)
    n_corr = [model.draw_fantasy_noise(D, 2000, 2, g_corr)]
    f_corr = model.sample_fantasies(
        [small_ctx], [Acquisition.intervention(0, 4.0, 2)], n_corr
    )[0]  # [2000, 2, D]
    r0, r1 = f_corr[:, 0, 2].numpy(), f_corr[:, 1, 2].numpy()
    corr = float(np.corrcoef(r0, r1)[0, 1])
    assert corr > 0.3, f"expected strong cross-row chain-rule correlation, got {corr}"


def test_bge_oracle_bayesian_coherence_in_eig():
    D = 3
    prior = _iw_prior(0.75)
    x, m = _sample_mixed_context(D, seed=19)
    ctx = ExperimentalContext(
        torch.as_tensor(x, dtype=torch.float64),
        torch.as_tensor(m, dtype=torch.bool),
    )
    model = BGeOraclePredictiveModel(
        D,
        prior=prior,
        device="cpu",
        num_mc_samples=256,
        eval_num_mc_samples=512,
        num_mixture_components=32,
    )
    cfg = ActiveLearningConfig(
        acquisition_budget=1,
        num_fantasies=64,
        final_num_fantasies=64,
        quadrature_points=128,
    )
    cands = [Acquisition.intervention(1, 2.0, 3), Acquisition.observational(3)]
    gen = torch.Generator().manual_seed(7)
    noise = draw_fantasy_noise(model, [1, None], 64, D, 3, gen)
    psi = torch.linspace(1.0, 3.0, 4, dtype=torch.float64)
    ests = estimate_expected_information_gain(
        model,
        ctx,
        0,
        2,
        psi,
        cands,
        noise,
        cfg,
        compute_coherence_gap=True,
    )
    for est in ests:
        assert est.expected_information_gain >= 0.0
        # Exact Bayesian oracle must have very small coherence gap and drift
        assert est.coherence_gap < 0.02
        assert abs(est.drift) < 0.02


def test_bge_oracle_active_learning_loop_smoke():
    D = 3
    prior = _iw_prior(0.75)
    B = np.array([[0.0, 0.8, 0.3], [0.0, 0.0, -0.7], [0.0, 0.0, 0.0]])
    s2 = np.array([0.4, 0.4, 0.4])
    scm = LinearSCM(B, s2)
    env = LinearSCMEnvironment(scm)
    init_rng = np.random.default_rng(0)
    x0 = env.sample_observational(32, init_rng)
    init_ctx = ExperimentalContext(x0, torch.zeros_like(x0, dtype=torch.bool))
    query = InterventionalQuery(0, 2, torch.linspace(1.0, 3.0, 4, dtype=torch.float64))

    model = BGeOraclePredictiveModel(
        D,
        prior=prior,
        device="cpu",
        num_mc_samples=128,
        eval_num_mc_samples=256,
        num_mixture_components=16,
    )
    for strat in ("expected_information_gain", "random", "observational"):
        cfg = ActiveLearningConfig(
            acquisition_budget=2,
            rows_per_acquisition=3,
            strategy=strat,
            num_fantasies=16,
            final_num_fantasies=32,
            quadrature_points=128,
            bayesian_optimisation_initial_points=2,
            bayesian_optimisation_iterations=1,
            value_domain="fixed_range",
            value_domain_fixed_range=(-4.0, 4.0),
            random_value_range=(-4.0, 4.0),
        )
        gens = ActiveLearningGenerators.from_seed(0)
        steps = run_active_learning(model, env, init_ctx, query, cfg, gens)
        assert len(steps) == 3
        assert all(s.observational_candidate_available for s in steps)
        assert all(np.isfinite(s.query_kl_to_truth) for s in steps)
