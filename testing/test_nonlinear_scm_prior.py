"""Unit tests for the `nonlinear_scm` prior, generator integration,
exact conditional densities, active-edge filter, and standalone parity."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from nonlinear_scm_standalone import StandaloneNonlinearSCM
from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import (
    CPU_ONLY_FAMILIES,
    MixedRegimeConfig,
    config_mapping,
    generate_task,
)
from CITNP.datasets.nonlinear_scm_prior import (
    MECHANISM_FAMILIES,
    NOISE_FAMILIES,
    BimodalMoGNoise,
    CalibratedNodeMechanism,
    GaussianNoise,
    LaplaceNoise,
    LinearMechanism,
    NonlinearPriorConfig,
    NonlinearSCM,
    SHASHWarp,
    SignedPowerWarp,
    SkewNormalNoise,
    StudentTNoise,
    TaskCorrelatedContext,
    _parent_sensitivities,
    build_calibrated_node,
)
from CITNP.prior_diagnostics.nonlinear import varsortability

REPO = Path(__file__).resolve().parents[1]
MIX_CFG_PATH = (
    REPO / "CITNP" / "experiments" / "configs" / "nonlinear_d5_scm_mix_al_rollout.yaml"
)
RFF_CFG_PATH = (
    REPO / "CITNP" / "experiments" / "configs" / "nonlinear_d5_rff_gp_al_rollout.yaml"
)


# ---------------------------------------------------------------- noise tests


@pytest.mark.parametrize(
    "noise",
    [
        GaussianNoise(),
        LaplaceNoise(),
        StudentTNoise(df=4.5),
        StudentTNoise(df=9.0),
        SkewNormalNoise(alpha=5.0),
        SkewNormalNoise(alpha=-6.5),
        BimodalMoGNoise(pi=0.35, sep=3.5, std_ratio=1.2),
        BimodalMoGNoise(pi=0.50, sep=4.0, std_ratio=0.8),
    ],
)
def test_noise_families_unit_variance_zero_mean_and_exact_pdf(noise):
    lo, hi = noise.tail_bounds()
    z = np.linspace(lo, hi, 8192)
    dz = (hi - lo) / (len(z) - 1)
    w = np.ones_like(z)
    w[0] = w[-1] = 0.5
    pdf = np.exp(noise.log_pdf(z))
    mass = float((w * dz * pdf).sum())
    mean = float((w * dz * z * pdf).sum())
    var = float((w * dz * (z - mean) ** 2 * pdf).sum())

    assert abs(mass - 1.0) < 2e-3, f"{noise.kind}: mass={mass}"
    assert abs(mean) < 2e-3, f"{noise.kind}: mean={mean}"
    assert abs(var - 1.0) < 5e-3, f"{noise.kind}: var={var}"

    # Monte Carlo moments match pdf moments.
    rng = np.random.default_rng(42)
    samples = noise.sample(100_000, rng)
    assert abs(float(samples.mean())) < 0.03
    assert abs(float(samples.var()) - 1.0) < 0.05

    # Serialization round-trip
    rebuilt = noise.from_dict(noise.to_dict())
    np.testing.assert_allclose(rebuilt.log_pdf(z), noise.log_pdf(z), atol=1e-12)


# --------------------------------------------------------- warp & density tests


@pytest.mark.parametrize(
    "warp",
    [
        SHASHWarp(beta=0.75, kappa=0.8),
        SHASHWarp(beta=1.25, kappa=-0.9),
        SignedPowerWarp(gamma=0.6, alpha=1.2),
        SignedPowerWarp(gamma=1.35, alpha=0.8),
    ],
)
def test_invertible_warps_exact_inverse_and_jacobian(warp):
    u = np.linspace(-5.0, 5.0, 500)
    z = warp.forward(u)
    u_rec, log_det = warp.inverse_and_log_abs_det(z)
    np.testing.assert_allclose(u_rec, u, rtol=1e-10, atol=1e-10)
    # Finite-difference check on d phi^-1(z) / dz
    eps = 1e-6
    u_plus, _ = warp.inverse_and_log_abs_det(z + eps)
    u_minus, _ = warp.inverse_and_log_abs_det(z - eps)
    fd = np.log(np.abs((u_plus - u_minus) / (2.0 * eps)))
    np.testing.assert_allclose(log_det, fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mode_family", ["rff_gp", "mlp", "tree_plateau", "poly_product", "non_additive", "linear"])
@pytest.mark.parametrize("noise_kind", NOISE_FAMILIES)
def test_calibrated_node_conditional_log_pdf_integrates_to_one(
    mode_family, noise_kind
):
    cfg = NonlinearPriorConfig(
        mechanism_weights={mode_family: 1.0},
        noise_weights={noise_kind: 1.0},
    )
    rng = np.random.default_rng(1234)
    pa_ref = rng.standard_normal((256, 2))
    ctx = TaskCorrelatedContext(rng)
    node = build_calibrated_node(
        num_parents=2, pa_ref=pa_ref, cfg=cfg, ctx=ctx, zero_loc=False
    )
    pa_test = np.array([[0.5, -1.0], [-2.5, 1.5]])
    lo, hi = node.conditional_support_bounds(pa_test)
    y = np.linspace(lo, hi, 4096)
    dy = (hi - lo) / (len(y) - 1)
    w = np.ones_like(y)
    w[0] = w[-1] = 0.5
    lp = node.conditional_log_pdf(y, pa_test)  # [2, G]
    masses = (w[None, :] * dy * np.exp(lp)).sum(axis=-1)
    np.testing.assert_allclose(masses, np.ones(2), atol=5e-3)


# ---------------------------------------------------------- active-edge filter


def test_active_edge_filter_detects_dead_parent():
    rng = np.random.default_rng(0)
    pa = rng.standard_normal((256, 2))
    dead = LinearMechanism(np.array([1.0, 0.0]))
    _, sens = _parent_sensitivities(dead, pa, rng)
    assert sens[0] > 0.8
    assert sens[1] == 0.0

    active = LinearMechanism(np.array([0.7, -0.7]))
    _, sens_act = _parent_sensitivities(active, pa, rng)
    assert sens_act[0] > 0.3 and sens_act[1] > 0.3


# ----------------------------------------------------- config & generator tests


def test_config_validation_and_backward_compat():
    assert "nonlinear_scm" in CPU_ONLY_FAMILIES
    cfg = load_config(MIX_CFG_PATH)
    assert cfg.function_generator == "nonlinear_scm"
    assert cfg.normalise is False
    assert cfg.n_obs_min == 36
    assert cfg.n_ctx_range == (36, 360)
    assert cfg.wide_do_range == (4.0, 6.0)
    assert cfg.nonlinear_prior is not None
    assert set(cfg.nonlinear_prior["mechanism_weights"]) == set(MECHANISM_FAMILIES)
    assert set(cfg.nonlinear_prior["noise_weights"]) == set(NOISE_FAMILIES)

    # Pure RFF-GP ablation config loads cleanly
    rff_cfg = load_config(RFF_CFG_PATH)
    assert rff_cfg.nonlinear_prior["mechanism_weights"]["rff_gp"] == 1.0
    assert rff_cfg.nonlinear_prior["mechanism_weights"]["mlp"] == 0.0
    assert rff_cfg.nonlinear_prior["noise_weights"]["gaussian"] == 1.0
    assert rff_cfg.nonlinear_prior["noise_weights"]["laplace"] == 0.0

    # Linear configs omit `nonlinear_prior` in config_mapping for backward compat
    lg = MixedRegimeConfig(
        function_generator="linear_iw",
        num_variables=[3],
        graph_type=["ER"],
        graph_degrees=[2],
        normalise=False,
    )
    assert "nonlinear_prior" not in config_mapping(lg)

    # Reject normalise=True with nonlinear_scm
    with pytest.raises(ValueError, match="normalise: false"):
        MixedRegimeConfig(
            function_generator="nonlinear_scm",
            num_variables=[5],
            graph_type=["ER"],
            graph_degrees=[5],
            normalise=True,
        )


def test_determinism_permutation_and_standalone_parity():
    cfg = load_config(MIX_CFG_PATH)
    t1, d1 = generate_task(cfg, seed=17, return_debug=True)
    t2, d2 = generate_task(cfg, seed=17, return_debug=True)
    np.testing.assert_array_equal(t1.ctx_x, t2.ctx_x)
    np.testing.assert_array_equal(t1.qry_x, t2.qry_x)
    np.testing.assert_array_equal(t1.graph, t2.graph)
    assert t1.meta["device"] == "cpu"

    scm: NonlinearSCM = d1["nonlinear_scm"]
    np.testing.assert_array_equal(scm.graph, t1.graph)

    # Serialization round-trip via both NonlinearSCM and StandaloneNonlinearSCM
    payload = json.dumps(scm.to_dict())
    scm_round = NonlinearSCM.from_dict(json.loads(payload))
    scm_standalone = StandaloneNonlinearSCM.from_json(payload)

    for do_node, do_val in [(None, None), (0, 3.5), (2, -4.5)]:
        x_orig, m_orig = scm.sample(
            64, do_node, do_val, np.random.default_rng(999)
        )
        x_round, m_round = scm_round.sample(
            64, do_node, do_val, np.random.default_rng(999)
        )
        x_stand, m_stand = scm_standalone.sample(
            64, do_node, do_val, np.random.default_rng(999)
        )
        np.testing.assert_array_equal(m_orig, m_round)
        np.testing.assert_array_equal(m_orig, m_stand)
        np.testing.assert_allclose(x_orig, x_round, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(x_orig, x_stand, rtol=1e-12, atol=1e-12)


def test_kumo_uniform_marginals_and_zero_varsortability():
    cfg = load_config(MIX_CFG_PATH)
    mech_counts = {k: 0 for k in MECHANISM_FAMILIES}
    noise_counts = {k: 0 for k in NOISE_FAMILIES}
    vsort = []
    pure_mech = 0
    mixed_mech = 0
    n_tasks = 250
    for i in range(n_tasks):
        task = generate_task(cfg, seed=1000 + i)
        nl = task.meta["nonlinear"]
        fams = [f for f in nl["families"] if f != "root"]
        for f in fams:
            mech_counts[f] += 1
        for nf in nl["noises"]:
            noise_counts[nf] += 1
        if len(set(fams)) == 1:
            pure_mech += 1
        elif len(set(fams)) >= 3:
            mixed_mech += 1
        obs = ~task.ctx_int.any(axis=1)
        vs = varsortability(task.ctx_x[obs], task.graph)
        if np.isfinite(vs):
            vsort.append(vs)

    # Every mechanism and noise class is well represented (~16.7% and ~20%).
    tot_m = sum(mech_counts.values())
    tot_n = sum(noise_counts.values())
    for k, c in mech_counts.items():
        share = c / tot_m
        assert 0.08 < share < 0.28, f"mech {k} share={share:.3f}"
    for k, c in noise_counts.items():
        share = c / tot_n
        assert 0.10 < share < 0.32, f"noise {k} share={share:.3f}"

    # Per-task hierarchical Dirichlet yields both pure-family and mixed DAGs.
    assert pure_mech >= 25
    assert mixed_mech >= 30

    # Depth-independent marginal scale keeps varsortability near 0.50.
    mean_vs = float(np.mean(vsort))
    assert 0.42 <= mean_vs <= 0.58, f"varsortability={mean_vs:.3f}"


def test_exact_permutation_and_standalone_parity_all_subkinds():
    """Verify `NonlinearSCM.permuted` and `StandaloneNonlinearSCM` preserve
    mean_function, conditional_log_pdf, and samples across every mechanism
    family and subkind when parent indices are scrambled."""
    from CITNP.datasets.nonlinear_scm_prior import (
        PolyProductMechanism,
        RFFGPMechanism,
        TreePlateauMechanism,
        sample_raw_mechanism,
    )

    graph = np.zeros((4, 4), dtype=np.int8)
    graph[0, 3] = graph[1, 3] = graph[2, 3] = 1
    perm = np.array([2, 0, 3, 1])
    inv = np.argsort(perm)
    rng = np.random.default_rng(42)
    pa_test = rng.standard_normal((40, 3))
    ctx = TaskCorrelatedContext(np.random.default_rng(7))

    raws = [
        ("linear", LinearMechanism(np.array([0.8, -0.5, 0.3]))),
        (
            "rff_joint",
            RFFGPMechanism(
                omega=rng.standard_normal((32, 3)),
                phase=rng.uniform(0, 6.28, 32),
                alpha=rng.standard_normal(32),
                structure="joint",
                kernel="rbf",
                linear_weights=np.array([0.4, -0.2, 0.9]),
                linear_mix=0.35,
            ),
        ),
        (
            "rff_add",
            RFFGPMechanism(
                omega=rng.standard_normal((3, 32)),
                phase=rng.uniform(0, 6.28, (3, 32)),
                alpha=rng.standard_normal((3, 32)),
                structure="additive",
                kernel="matern52",
                linear_weights=np.array([-0.5, 0.3, 0.7]),
                linear_mix=0.4,
            ),
        ),
        ("mlp", sample_raw_mechanism("mlp", 3, NonlinearPriorConfig(), ctx)),
        (
            "oblivious_tree",
            TreePlateauMechanism(
                "oblivious_tree",
                tree_features=np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]]),
                tree_thresholds=rng.uniform(-1, 1, (3, 3)),
                tree_leaf_values=rng.standard_normal((3, 8)),
            ),
        ),
        (
            "em_plateau",
            TreePlateauMechanism(
                "em_plateau",
                centers=rng.standard_normal((4, 3)),
                inv_temp=0.7,
                cluster_values=rng.standard_normal(4),
                parent_scale=np.array([0.8, 1.5, 2.1]),
            ),
        ),
        (
            "soft_quad_cross",
            PolyProductMechanism(
                "soft_quad",
                lin_w=np.array([0.5, -0.4, 0.6]),
                quad_w=np.array([-0.3, 0.8, -0.2]),
                cross_w=np.array(
                    [[0.0, 0.7, -0.5], [0.0, 0.0, 0.9], [0.0, 0.0, 0.0]]
                ),
                cap_c=5.0,
            ),
        ),
        (
            "product",
            PolyProductMechanism(
                "product",
                lin_w=np.array([0.5, -0.3, 0.8]),
                prod_u=rng.standard_normal((3, 3)),
                prod_v=rng.standard_normal((3, 3)),
                prod_mix=0.7,
            ),
        ),
    ]
    cases = [
        (
            name,
            CalibratedNodeMechanism(
                num_parents=3,
                mode="additive",
                family=raw.family,
                noise=SkewNormalNoise(alpha=4.5),
                node_scale=1.3,
                node_loc=-0.4,
                r2=0.7,
                raw_mech=raw,
                loc_f=0.1,
                scale_f=1.2,
            ),
        )
        for name, raw in raws
    ]
    cases.extend(
        [
            (
                "heteroscedastic",
                CalibratedNodeMechanism(
                    num_parents=3,
                    mode="heteroscedastic",
                    family="non_additive",
                    noise=LaplaceNoise(),
                    node_scale=1.4,
                    node_loc=0.2,
                    r2=0.65,
                    raw_mech=raws[6][1],
                    loc_f=0.1,
                    scale_f=1.2,
                    scale_mech=raws[4][1],
                    loc_h=-0.1,
                    scale_h=0.9,
                    hetero_gamma=0.8,
                    hetero_norm=1.1,
                ),
            ),
            (
                "pnl_shash",
                CalibratedNodeMechanism(
                    num_parents=3,
                    mode="pnl",
                    family="non_additive",
                    noise=StudentTNoise(df=5.0),
                    node_scale=1.5,
                    node_loc=-0.3,
                    r2=0.7,
                    raw_mech=raws[1][1],
                    loc_f=0.0,
                    scale_f=1.0,
                    warp=SHASHWarp(beta=1.2, kappa=-0.7),
                    warp_loc=0.2,
                    warp_scale=1.4,
                ),
            ),
            (
                "pnl_signed_power",
                CalibratedNodeMechanism(
                    num_parents=3,
                    mode="pnl",
                    family="non_additive",
                    noise=BimodalMoGNoise(pi=0.4, sep=3.2, std_ratio=1.1),
                    node_scale=1.2,
                    node_loc=0.5,
                    r2=0.6,
                    raw_mech=raws[7][1],
                    loc_f=0.0,
                    scale_f=1.0,
                    warp=SignedPowerWarp(gamma=1.3, alpha=0.9),
                    warp_loc=-0.1,
                    warp_scale=1.3,
                ),
            ),
        ]
    )

    roots = [
        CalibratedNodeMechanism(
            num_parents=0,
            mode="root",
            family="root",
            noise=GaussianNoise(),
            node_scale=1.0,
            node_loc=0.0,
        )
        for _ in range(3)
    ]
    y_grid = np.linspace(-5.0, 5.0, 64)
    new_y = int(inv[3])
    X_old = np.zeros((40, 4))
    X_old[:, :3] = pa_test
    X_new = X_old[:, perm]

    for name, m3 in cases:
        scm = NonlinearSCM(graph, roots + [m3])
        scm_p = scm.permuted(perm)
        pa_new = X_new[:, scm_p.parents[new_y]]

        np.testing.assert_allclose(
            scm.mechanisms[3].mean_function(pa_test),
            scm_p.mechanisms[new_y].mean_function(pa_new),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"mean_function mismatch for {name}",
        )
        np.testing.assert_allclose(
            scm.mechanisms[3].conditional_log_pdf(y_grid, pa_test),
            scm_p.mechanisms[new_y].conditional_log_pdf(y_grid, pa_new),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"conditional_log_pdf mismatch for {name}",
        )
        st = StandaloneNonlinearSCM.from_json(json.dumps(scm_p.to_dict()))
        x1, m1 = scm_p.sample(64, int(inv[0]), 2.5, np.random.default_rng(123))
        x2, m2 = st.sample(64, int(inv[0]), 2.5, np.random.default_rng(123))
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_allclose(x1, x2, rtol=1e-12, atol=1e-12)


def test_edge_cases_root_log_pdf_shape_and_config_instance():
    root = CalibratedNodeMechanism(
        num_parents=0,
        mode="root",
        family="root",
        noise=GaussianNoise(),
        node_scale=1.5,
        node_loc=-0.3,
    )
    lp = root.conditional_log_pdf(np.linspace(-2.0, 2.0, 12), np.zeros((5, 0)))
    assert lp.shape == (5, 12)
    np.testing.assert_allclose(lp[0], lp[4], atol=1e-14)

    cfg = NonlinearPriorConfig()
    assert NonlinearPriorConfig.from_mapping(cfg) is cfg

    scm = NonlinearSCM(np.zeros((2, 2), dtype=np.int8), [root, root])
    with pytest.raises(ValueError, match="do_values"):
        scm.sample(4, 0, None, np.random.default_rng(0))
    st = StandaloneNonlinearSCM.from_json(json.dumps(scm.to_dict()))
    with pytest.raises(ValueError, match="do_values"):
        st.sample(4, 0, None, np.random.default_rng(0))
