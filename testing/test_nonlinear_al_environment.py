"""Tests for nonlinear active learning environments, exact Rao-Blackwellized
non-Gaussian KL, experiment dispatch, and ABCI export compatibility."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from nonlinear_scm_standalone import StandaloneNonlinearSCM
from causal_active_learning import (
    ActiveLearningConfig,
    ActiveLearningGenerators,
    ExperimentalContext,
    InterventionalQuery,
    run_active_learning,
)
from causal_active_learning.distributions import (
    EvaluatedUnivariateDensity,
    UnivariateGaussianMixture,
    kl_divergence_density_to_mixture,
    kl_divergence_quadrature,
)
from causal_active_learning.integrations.citnp.environment import (
    LinearSCMEnvironment,
    NonlinearSCMEnvironment,
)
from causal_active_learning.integrations.citnp.experiment import (
    build_tasks,
    load_experiment,
)
from causal_active_learning.integrations.citnp.model import CITNPPredictiveModel
from causal_active_learning.strategies import query_kl
from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.nonlinear_scm_prior import (
    CalibratedNodeMechanism,
    GaussianNoise,
    LinearMechanism,
    NonlinearPriorConfig,
    NonlinearSCM,
    NOISE_FAMILIES,
    TaskCorrelatedContext,
    build_calibrated_node,
)
from CITNP.evaluation.oracle import LinearSCM
from CITNP.models import build_model_from_settings
from CITNP.utils.config_files import load_config_mapping

REPO = Path(__file__).resolve().parents[1]
MIX_CFG_PATH = (
    REPO / "CITNP" / "experiments" / "configs" / "nonlinear_d5_scm_mix_al_rollout.yaml"
)
FIG4_B = (
    REPO
    / "causal_active_learning"
    / "integrations"
    / "citnp"
    / "configs"
    / "abci_figure_4_treatment_not_intervenable.yaml"
)
MODEL_K16_PATH = (
    REPO
    / "CITNP"
    / "experiments"
    / "configs"
    / "nonlinear_d5_model_l_layerwise_stats_shared_joint_k16.yaml"
)


def test_linear_gaussian_nonlinear_env_matches_analytic_linear_env():
    """On a 3-node linear-Gaussian chain, NonlinearSCMEnvironment's
    Rao-Blackwellized density KL matches LinearSCMEnvironment's exact Gaussian KL."""
    graph = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int8)
    # X0 ~ N(0, 1), X1 = 0.8 X0 + sqrt(0.36) e1, X2 = -0.6 X1 + sqrt(0.64) e2
    m0 = CalibratedNodeMechanism(
        num_parents=0,
        mode="root",
        family="root",
        noise=GaussianNoise(),
        node_scale=1.0,
        node_loc=0.0,
    )
    m1 = CalibratedNodeMechanism(
        num_parents=1,
        mode="additive",
        family="linear",
        noise=GaussianNoise(),
        node_scale=1.0,
        node_loc=0.0,
        r2=0.64,
        raw_mech=LinearMechanism(np.array([1.0])),
        loc_f=0.0,
        scale_f=1.0,
    )
    m2 = CalibratedNodeMechanism(
        num_parents=1,
        mode="additive",
        family="linear",
        noise=GaussianNoise(),
        node_scale=1.0,
        node_loc=0.0,
        r2=0.36,
        raw_mech=LinearMechanism(np.array([-1.0])),
        loc_f=0.0,
        scale_f=1.0,
    )
    nl_env = NonlinearSCMEnvironment(
        NonlinearSCM(graph, [m0, m1, m2]),
        num_mc=4096,
        quadrature_points=1024,
        truth_seed=7,
    )
    B = np.array([[0.0, 0.8, 0.0], [0.0, 0.0, -0.6], [0.0, 0.0, 0.0]])
    s2 = np.array([1.0, 0.36, 0.64])
    lin_env = LinearSCMEnvironment(LinearSCM(B, s2))

    psi = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    truth_nl = nl_env.true_query_distribution(0, 2, psi)
    truth_lin = lin_env.true_query_distribution(0, 2, psi)
    assert isinstance(truth_nl, EvaluatedUnivariateDensity)

    # Arbitrary mismatched Gaussian mixture q
    q = UnivariateGaussianMixture(
        mean=torch.tensor([[0.5, -0.2], [0.1, 0.3], [-1.0, -1.8]], dtype=torch.float64),
        standard_deviation=torch.full((3, 2), 1.1, dtype=torch.float64),
        log_weights=torch.full((3, 2), -np.log(2.0), dtype=torch.float64),
    )
    kl_nl = query_kl(truth_nl, q, 1024)
    kl_lin = query_kl(truth_lin, q, 1024)
    assert abs(kl_nl - kl_lin) < 5e-3, f"kl_nl={kl_nl}, kl_lin={kl_lin}"


@pytest.mark.parametrize("noise_kind", NOISE_FAMILIES)
@pytest.mark.parametrize("mech_family", ["rff_gp", "non_additive"])
def test_rao_blackwell_kl_matches_monte_carlo_on_nongaussian_chain(
    noise_kind, mech_family
):
    """Verify quadrature KL(p_true || q) matches Monte Carlo KL on a 3-node
    nonlinear / non-additive + non-Gaussian chain."""
    graph = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int8)
    cfg = NonlinearPriorConfig(
        mechanism_weights={mech_family: 1.0},
        noise_weights={noise_kind: 1.0},
    )
    rng = np.random.default_rng(321)
    ctx = TaskCorrelatedContext(rng)
    x_ref = np.zeros((256, 3), dtype=np.float64)
    mechs = []
    for j in range(3):
        pa = np.flatnonzero(graph[:, j])
        node = build_calibrated_node(
            num_parents=len(pa),
            pa_ref=x_ref[:, pa],
            cfg=cfg,
            ctx=ctx,
            zero_loc=False,
        )
        x_ref[:, j] = node.sample(x_ref[:, pa], rng)
        mechs.append(node)
    scm = NonlinearSCM(graph, mechs)
    env = NonlinearSCMEnvironment(scm, num_mc=2048, quadrature_points=1024, truth_seed=5)

    psi = torch.tensor([-1.5, 2.0], dtype=torch.float64)
    truth = env.true_query_distribution(0, 2, psi)
    q = UnivariateGaussianMixture.gaussian(
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([2.5, 2.5], dtype=torch.float64),
    )
    kl_quad = kl_divergence_density_to_mixture(truth, q).numpy()

    # Cross-check against direct Monte Carlo expectation of (log p_true(y) - log q(y)).
    mc_rng = np.random.default_rng(555)
    for q_idx, v in enumerate(psi.numpy()):
        x_s, _ = scm.sample(10_000, 0, float(v), mc_rng)
        y_s = x_s[:, 2]
        # Interpolate log_p_true on the quadrature grid (only for interior samples)
        pts = truth.points[q_idx].numpy()
        lp_grid = truth.log_density[q_idx].numpy()
        in_grid = (y_s >= pts[0]) & (y_s <= pts[-1])
        assert in_grid.mean() > 0.99
        lp_mc = np.interp(y_s[in_grid], pts, lp_grid)
        lq_mc = (
            -0.5 * (y_s[in_grid] / 2.5) ** 2
            - np.log(2.5)
            - 0.5 * np.log(2.0 * np.pi)
        )
        diffs = lp_mc - lq_mc
        kl_mc = float(np.mean(diffs))
        se_mc = float(np.std(diffs) / np.sqrt(len(diffs)))
        tol = max(0.04, 4.0 * se_mc)
        assert abs(float(kl_quad[q_idx]) - kl_mc) < tol, (
            f"{mech_family}/{noise_kind} q={q_idx}: quad={kl_quad[q_idx]:.4f} "
            f"vs mc={kl_mc:.4f} (se={se_mc:.4f}, tol={tol:.4f})"
        )


def test_build_tasks_and_active_learning_loop_with_k16_joint_model():
    """End-to-end smoke test: Fig. 4 experiment + nonlinear_scm config + tiny K=16
    joint CITNP model across EIG, random, and exhaustive_true_gain."""
    spec = load_experiment(str(FIG4_B))
    data_cfg = load_config(MIX_CFG_PATH)
    tasks = build_tasks(spec, data_cfg, seed=0, task_indices=[0])
    assert len(tasks) == 1
    assert isinstance(tasks[0].environment, NonlinearSCMEnvironment)

    # Check K=16 model config loads cleanly (build a tiny K=16 variant for fast CPU smoke)
    k16_settings = load_config_mapping(MODEL_K16_PATH)
    assert k16_settings["num_mixture_components"] == 16
    tiny_settings = {
        **k16_settings,
        "d_model": 32,
        "nhead": 4,
        "num_layers_encoder": 2,
        "dim_feedforward": 64,
        "emb_depth": 2,
    }
    model = build_model_from_settings(tiny_settings, device="cpu", num_nodes=5)
    adapter = CITNPPredictiveModel(model, device="cpu", inference_batch_size=16)

    env = tasks[0].environment
    rng_init = np.random.default_rng(0)
    init_vals = env.sample_observational(36, rng_init)
    init_ctx = ExperimentalContext(
        init_vals, torch.zeros(init_vals.shape, dtype=torch.bool)
    )
    query = InterventionalQuery(2, 4, torch.tensor([2.5, 4.5], dtype=torch.float64))

    for strategy in ("expected_information_gain", "random", "exhaustive_true_gain"):
        cfg = ActiveLearningConfig(
            strategy=strategy,
            acquisition_budget=2,
            rows_per_acquisition=3,
            intervenable_nodes=(0, 1, 3, 4),
            value_search="grid",
            acquisition_grid_points=3,
            num_fantasies=8,
            final_num_fantasies=8,
            true_gain_draws=2,
        )
        steps = run_active_learning(
            adapter,
            env,
            init_ctx,
            query,
            cfg,
            ActiveLearningGenerators.from_seed(7),
        )
        assert len(steps) == 3
        for s in steps:
            assert s.query_kl_to_truth is not None
            assert np.isfinite(s.query_kl_to_truth)
            assert s.query_kl_to_truth >= -1e-3


def test_abci_nonlinear_export_roundtrip(tmp_path):
    """Verify `benchmarks/run_abci_nonlinear.py export` writes valid task files
    consumable by `StandaloneNonlinearSCM`."""
    # Tiny 1-task, 1-restart experiment YAML
    exp_yaml = tmp_path / "exp.yaml"
    exp_yaml.write_text(
        f"extends: {FIG4_B}\n"
        "task_source:\n"
        "  kind: fixed_graph\n"
        "  num_variables: 5\n"
        "  edges: [[0,1],[0,2],[0,3],[1,2],[1,3],[2,4],[3,4]]\n"
        "  num_tasks: 1\n"
        "  restarts_per_task: 1\n"
    )
    out_dir = tmp_path / "bench"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO / "benchmarks" / "run_abci_nonlinear.py"),
            "export",
            "--experiment",
            str(exp_yaml),
            "--data_config",
            str(MIX_CFG_PATH),
            "--out_dir",
            str(out_dir),
            "--seed",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exported 1 nonlinear task files" in res.stdout
    npz = np.load(out_dir / "tasks" / "t0_r0.npz", allow_pickle=False)
    scm = StandaloneNonlinearSCM.from_json(str(npz["scm_json"]))
    x, _ = scm.sample(10, 1, 2.5, np.random.default_rng(0))
    assert x.shape == (10, 5)
    assert np.isfinite(x).all()
    # Quadrature truth integrates to 1 and treatment_range is exported.
    masses = (npz["quadrature_weights"] * np.exp(npz["log_p_true"])).sum(-1)
    np.testing.assert_allclose(masses, np.ones_like(masses), atol=1e-4)
    np.testing.assert_allclose(npz["treatment_range"], np.array([2.0, 5.0]))

    # Verify `merge` subcommand computes exact KL from saved log_q arrays
    runs_dir = out_dir / "runs"
    runs_dir.mkdir()
    log_p = npz["log_p_true"]
    # Perfect match (log_q == log_p) -> KL == 0
    np.savez_compressed(
        runs_dir / "t0_r0_u_cr.npz",
        setting=npz["setting"],
        task=0,
        restart=0,
        strategy="abci_gp_u_cr",
        log_q=np.stack([log_p, log_p]).astype(np.float32),
        chosen_node=np.array([-1, 1]),
        chosen_value=np.array([np.nan, 2.5]),
        abci_query_kld=np.array([0.0, 0.0]),
        eshd=np.array([1.0, 0.5]),
        cyclic_mass=np.array([0.0, 0.0]),
        total_seconds=1.0,
    )
    res_m = subprocess.run(
        [
            sys.executable,
            str(REPO / "benchmarks" / "run_abci_nonlinear.py"),
            "merge",
            "--out_dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Merged 2 rows" in res_m.stdout
    import pandas as pd

    steps_df = pd.read_csv(out_dir / "al_steps.csv")
    assert len(steps_df) == 2
    np.testing.assert_allclose(steps_df["query_kl_to_truth"].to_numpy(), 0.0, atol=1e-5)
