"""Active-learning rollout prior (`p_al_rollout`, `al_rollout_batch_size`,
`al_rollout_p_boundary`, `al_rollout_do_bimodal`, `n_ctx_dist` in
CITNP/datasets/mixed_regime_generator.py)."""

import math
from pathlib import Path

import numpy as np
import pytest

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    MixedRegimeConfig,
    MixedRegimeTaskDataset,
    _sample_actionable_count,
    _sample_mild_lognormal_int,
    _sample_n_ctx,
    config_mapping,
    generate_task,
    make_key,
    with_config_defaults,
)


def make_cfg(**kw) -> MixedRegimeConfig:
    base: dict = dict(
        function_generator="linear_iw",
        num_variables=[5],
        graph_type=["ER"],
        graph_degrees={5: [5, 7]},
        normalise=False,
        k_max=5,
        p_geom=0.0,
        p_k0=0.30,
        n_obs_min=48,
        n_ctx_range=[64, 240],
        n_qry=60,
        qry_mode="grouped",
        qry_groups=[1],
        qry_type_probs=(0.10, 0.90, 0.0),
        alpha0=0.75,
        p_wide_do=1.0,
        wide_do_range=[4.0, 6.0],
    )
    base.update(kw)
    return MixedRegimeConfig(**base)


def test_default_makes_no_extra_draw_and_omits_mapping_keys():
    """p_al_rollout=0 and n_ctx_dist='uniform' leave RNG streams and
    config_mapping unchanged."""
    a, b = make_cfg(), make_cfg(p_al_rollout=0.0, n_ctx_dist="uniform")
    m = config_mapping(a)
    for k in (
        "n_ctx_dist",
        "p_al_rollout",
        "al_rollout_batch_size",
        "al_rollout_p_boundary",
        "al_rollout_do_bimodal",
    ):
        assert k not in m
    restored = with_config_defaults(m)
    assert restored["n_ctx_dist"] == "uniform"
    assert restored["p_al_rollout"] == 0.0
    assert restored["al_rollout_batch_size"] == [3, 20]
    assert restored["al_rollout_p_boundary"] == 0.0
    assert restored["al_rollout_do_bimodal"] is None

    for i in range(15):
        ta = generate_task(a, make_key(SOURCE_ADHOC, 0, 5, i))
        tb = generate_task(b, make_key(SOURCE_ADHOC, 0, 5, i))
        for name in ("ctx_x", "ctx_int", "ctx_regime", "qry_x", "qry_int", "graph"):
            np.testing.assert_array_equal(getattr(ta, name), getattr(tb, name))


def test_mild_lognormal_batch_size_and_actionable_count():
    np.random.seed(0)
    draws = np.array(
        [
            _sample_mild_lognormal_int(2, 10, sigma=0.48, hi_weight=0.45)
            for _ in range(20000)
        ]
    )
    assert draws.min() == 2 and draws.max() == 10
    p = {r: float((draws == r).mean()) for r in range(2, 11)}
    # Exact ordering: 3 highest (~23%), then 4, 5 (~60% total), then 2 (~14%), then 6-10 decaying.
    assert p[3] > p[4] > p[5] > p[2] > p[6] > p[7] > p[8] > p[9] > p[10]
    assert 0.21 <= p[3] <= 0.26
    assert 0.57 <= (p[3] + p[4] + p[5]) <= 0.64
    assert 0.12 <= p[2] <= 0.16
    assert 0.23 <= sum(p[r] for r in range(6, 11)) <= 0.29
    assert _sample_mild_lognormal_int(4, 4, sigma=0.48, hi_weight=0.45) == 4

    # Actionable count M peaks at D - 1 = 4, with {3, 5} > {1, 2}.
    ms = np.array([_sample_actionable_count(5) for _ in range(10000)])
    shares = {m: float((ms == m).mean()) for m in range(1, 6)}
    assert shares[4] > shares[3] > shares[2] > shares[1]
    assert shares[4] > shares[5] > shares[2]
    assert abs(shares[3] - shares[5]) < 0.03
    assert _sample_actionable_count(1) == 1


def test_n_ctx_dist_shapes():
    rng = np.random.default_rng(0)
    cfg_lu = make_cfg(
        p_al_rollout=0.5,
        n_obs_min=36,
        n_ctx_range=[36, 360],
        n_ctx_dist="log_uniform",
    )
    cfg_ln = make_cfg(
        p_al_rollout=0.5,
        n_obs_min=36,
        n_ctx_range=[36, 360],
        n_ctx_dist="lognormal",
    )
    lu = np.array([_sample_n_ctx(cfg_lu, rng=rng) for _ in range(10000)])
    ln = np.array([_sample_n_ctx(cfg_ln, rng=rng) for _ in range(10000)])
    assert lu.min() == 36 and lu.max() == 360
    assert ln.min() == 36 and ln.max() == 360
    # Both favour early/mid AL (median ~114); lognormal puts ~15% on <64, ~10% on >230.
    assert 105 <= np.median(lu) <= 125
    assert 105 <= np.median(ln) <= 125
    assert 0.12 <= (ln < 64).mean() <= 0.18
    assert 0.07 <= (ln >= 231).mean() <= 0.13
    # Mild log-normal concentrates more mass on core benchmark AL [64, 140].
    assert ((ln >= 64) & (ln <= 140)).mean() > ((lu >= 64) & (lu <= 140)).mean()
    assert config_mapping(cfg_ln)["n_ctx_dist"] == "lognormal"


def test_rollout_exact_repeats_truncation_and_support():
    cfg = make_cfg(
        p_al_rollout=1.0,
        al_rollout_batch_size=(3, 10),
        al_rollout_p_boundary=0.25,
    )
    m = config_mapping(cfg)
    assert m["p_al_rollout"] == 1.0
    assert m["al_rollout_batch_size"] == (3, 10)
    assert m["al_rollout_p_boundary"] == 0.25
    assert "al_rollout_do_bimodal" not in m

    exact_dup_rows = 0
    total_int_rows = 0
    boundary_rows = 0
    for i in range(100):
        t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 19, i), n_ctx=120)
        assert t.ctx_x.shape == (120, 5)
        n_obs = int((~t.ctx_int.any(axis=1)).sum())
        assert n_obs >= cfg.n_obs_min + 1
        assert t.meta["do_dist"]["kind"] == "uniform"
        w = float(t.meta["do_dist"]["width"])
        assert 4.0 <= w <= 6.0
        int_vals = t.ctx_x[t.ctx_int]
        assert np.all(np.abs(int_vals) <= w + 1e-5)
        boundary_rows += int((np.abs(int_vals) >= 0.80 * w - 1e-4).sum())
        total_int_rows += len(int_vals)
        for r_idx, targets in enumerate(t.regime_targets):
            if not targets:
                continue
            rows = t.ctx_regime == r_idx
            vals = t.ctx_x[rows, targets[0]]
            _, cnts = np.unique(np.round(vals, 5), return_counts=True)
            exact_dup_rows += int(cnts[cnts >= 2].sum())
    assert exact_dup_rows / total_int_rows > 0.94
    assert boundary_rows / total_int_rows > 0.30


def test_rollout_bimodal_do_values_and_dirichlet_skew():
    cfg = make_cfg(
        p_al_rollout=1.0,
        n_obs_min=36,
        n_ctx_range=[36, 360],
        n_ctx_dist="lognormal",
        al_rollout_batch_size=(3, 10),
        al_rollout_p_boundary=0.0,
        al_rollout_do_bimodal=(0.85, 0.30),
        dirichlet_alpha_range=(0.3, 5.0),
    )
    m = config_mapping(cfg)
    assert m["al_rollout_do_bimodal"] == (0.85, 0.30)

    abs_v = []
    wall_hits = 0
    total_int = 0
    max_mins = []
    for i in range(150):
        t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 55, i), n_ctx=140)
        w = float(t.meta["do_dist"]["width"])
        vals = t.ctx_x[t.ctx_int]
        assert np.all(np.abs(vals) <= w + 1e-5)
        abs_v.append(np.abs(vals))
        wall_hits += int((np.abs(vals) >= w - 1e-4).sum())
        total_int += len(vals)
        reg_counts = [
            int(t.ctx_int[:, j].sum()) for j in range(5) if t.ctx_int[:, j].any()
        ]
        if len(reg_counts) >= 2:
            max_mins.append(max(reg_counts) / min(reg_counts))

    all_v = np.concatenate(abs_v)
    # Lean near zero (< 12% at |v| <= 2 in pure rollout branch), strong wall atom (~25-35%).
    assert (all_v <= 2.0).mean() < 0.12
    assert 0.20 <= wall_hits / total_int <= 0.42
    # Dirichlet transitions produce meaningful skew (median max/min > 2.5x).
    assert np.median(max_mins) > 2.5


def test_n_ctx_equals_n_obs_min_forces_k0_and_caps_k_cleanly():
    """n_ctx_range[0] == n_obs_min == 36 must work cleanly in BOTH static and
    rollout branches: n_ctx=36 forces K=0 (36 obs rows), n_ctx=37..41 caps
    K <= n_ctx - 36, and streaming batches stay padding-free."""
    from causal_active_learning.integrations.citnp.support import (
        training_support_from_data_config,
    )

    cfg = make_cfg(
        p_al_rollout=0.5,
        n_obs_min=36,
        n_ctx_range=[36, 360],
        n_ctx_dist="lognormal",
        al_rollout_batch_size=(3, 10),
        al_rollout_do_bimodal=(0.85, 0.30),
    )
    sup = training_support_from_data_config(cfg)
    assert sup.minimum_observational_rows == 36
    assert sup.context_size_range == (36, 360)

    # At n_ctx == 36, EVERY task (both rollout and static branches) has K = 0
    # and exactly 36 observational rows.
    for i in range(40):
        t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 36, i), n_ctx=36)
        assert t.ctx_x.shape == (36, 5)
        assert not t.ctx_int.any()
        assert t.regime_targets == [()]

    # At n_ctx in 37..41, K is cleanly capped at n_ctx - 36 with >= 36 obs rows.
    for n_ctx in range(37, 42):
        for i in range(20):
            t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, n_ctx, i), n_ctx=n_ctx)
            assert t.ctx_x.shape == (n_ctx, 5)
            n_obs = int((~t.ctx_int.any(axis=1)).sum())
            K = len([rt for rt in t.regime_targets if rt])
            assert n_obs >= 36
            assert K <= n_ctx - 36


def test_streaming_same_nctx_per_batch_mixed_v2():
    cfg = make_cfg(
        p_al_rollout=0.5,
        n_obs_min=36,
        n_ctx_range=[36, 360],
        n_ctx_dist="lognormal",
        al_rollout_batch_size=(3, 10),
        al_rollout_do_bimodal=(0.85, 0.30),
    )
    ds = MixedRegimeTaskDataset(
        cfg,
        batch_size=16,
        base_seed=11,
        iterations_per_epoch=8,
        same_nctx_per_batch=True,
    )
    batches = list(ds)
    assert len(batches) == 8
    for b in batches:
        # Zero context padding within each batch even when n_ctx is near 36!
        assert not b["ctx_pad"].any()
        assert b["ctx_x"].shape[0] == 16
        assert 36 <= b["ctx_x"].shape[1] <= 360


def test_yaml_configs_load_cleanly():
    cfg_dir = Path(__file__).resolve().parent.parent / "CITNP/experiments/configs"

    # v1 YAML still loads and generates cleanly.
    cfg_v1 = load_config(cfg_dir / "oracle_d5_iw_a075_sc_filter_al_rollout.yaml")
    assert math.isclose(cfg_v1.p_al_rollout, 0.5)
    assert cfg_v1.al_rollout_batch_size == (3, 20)
    assert math.isclose(cfg_v1.al_rollout_p_boundary, 0.25)
    assert cfg_v1.al_rollout_do_bimodal is None
    assert cfg_v1.n_ctx_dist == "uniform"
    t1 = generate_task(cfg_v1, make_key(SOURCE_ADHOC, 0, 0, 0))
    assert t1.ctx_x.shape[1] == 5

    # v2 YAML loads with all expected fields and generates cleanly.
    cfg_v2 = load_config(cfg_dir / "oracle_d5_iw_a075_sc_filter_al_rollout_v2.yaml")
    assert cfg_v2.n_ctx_range == (36, 360)
    assert cfg_v2.n_ctx_dist == "lognormal"
    assert cfg_v2.n_obs_min == 36
    assert cfg_v2.dirichlet_alpha_range == (1.5, 10.0)
    assert math.isclose(cfg_v2.p_k0, 0.28)
    assert math.isclose(cfg_v2.p_clustered_do, 0.0)
    assert math.isclose(cfg_v2.p_al_rollout, 0.5)
    assert cfg_v2.al_rollout_batch_size == (2, 10)
    assert math.isclose(cfg_v2.al_rollout_p_boundary, 0.0)
    assert cfg_v2.al_rollout_do_bimodal == (0.85, 0.30)
    t2 = generate_task(cfg_v2, make_key(SOURCE_ADHOC, 0, 0, 0))
    assert t2.ctx_x.shape[1] == 5


def test_causal_faithfulness_permutation_and_normalise():
    """Intervened values, descendants, regime_targets, and ctx_regime stay
    aligned after variable permutation and context row shuffling."""
    from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug

    cfg = make_cfg(
        p_al_rollout=1.0,
        n_obs_min=36,
        n_ctx_range=[36, 240],
        n_ctx_dist="lognormal",
        al_rollout_batch_size=(3, 10),
        al_rollout_do_bimodal=(0.85, 0.30),
    )
    z_all = []
    for i in range(25):
        t, dbg = generate_task(
            cfg, make_key(SOURCE_ADHOC, 0, 91, i), n_ctx=100, return_debug=True
        )
        for row in range(t.ctx_x.shape[0]):
            r = int(t.ctx_regime[row])
            expected = set(t.regime_targets[r])
            actual = set(np.where(t.ctx_int[row])[0].tolist())
            assert actual == expected
        np.testing.assert_allclose(
            t.ctx_x[t.ctx_int], dbg["ctx_int_val"][t.ctx_int], rtol=0, atol=1e-5
        )
        lg = scm_from_debug(dbg)
        resid = (
            t.ctx_x.astype(np.float64) - t.ctx_x.astype(np.float64) @ lg.B
        ) / np.sqrt(lg.omega)[None, :]
        z_all.append(resid[~t.ctx_int])
    z = np.concatenate(z_all)
    assert abs(float(z.mean())) < 0.08
    assert 0.90 < float(z.std()) < 1.10

    cfg_norm = make_cfg(
        p_al_rollout=1.0,
        normalise=True,
        n_ref=64,
        n_obs_min=36,
        n_ctx_range=[36, 200],
        al_rollout_batch_size=(3, 10),
        al_rollout_do_bimodal=(0.85, 0.30),
    )
    tn = generate_task(cfg_norm, make_key(SOURCE_ADHOC, 0, 92, 0), n_ctx=90)
    assert tn.ctx_x.shape == (90, 5)
    assert np.isfinite(tn.ctx_x).all() and np.isfinite(tn.qry_x).all()


def test_per_row_mode_n_obs_min_zero_and_training_support():
    from causal_active_learning.integrations.citnp.support import (
        training_support_from_data_config,
    )

    cfg = make_cfg(
        p_al_rollout=1.0,
        al_rollout_batch_size=(3, 10),
        al_rollout_do_bimodal=(0.85, 0.30),
        n_obs_min=0,
        qry_mode="per_row",
        qry_type_probs=(0.2, 0.7, 0.1),
    )
    sup = training_support_from_data_config(cfg)
    assert sup.do_value_range == (-6.0, 6.0)
    assert sup.minimum_observational_rows == 0

    cfg_pw0 = make_cfg(p_al_rollout=1.0, p_wide_do=0.0, wide_do_range=[4.0, 7.0])
    assert training_support_from_data_config(cfg_pw0).do_value_range == (-7.0, 7.0)

    for i in range(25):
        t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 77, i), n_ctx=80)
        assert t.ctx_x.shape == (80, 5)
        n_obs = int((~t.ctx_int.any(axis=1)).sum())
        assert n_obs >= 1
        assert np.all(np.abs(t.ctx_x[t.ctx_int]) <= 6.0 + 1e-5)


def test_validation():
    from CITNP.datasets.mixed_regime_generator import Design

    with pytest.raises(ValueError, match="n_ctx_dist"):
        make_cfg(n_ctx_dist="exponential")
    with pytest.raises(ValueError, match="n_ctx_range"):
        make_cfg(p_al_rollout=0.5, n_obs_min=36, n_ctx_range=[35, 360])
    with pytest.raises(ValueError, match="p_al_rollout"):
        make_cfg(p_al_rollout=-0.1)
    with pytest.raises(ValueError, match="p_al_rollout"):
        make_cfg(p_al_rollout=1.1)
    with pytest.raises(ValueError, match="al_rollout_batch_size"):
        make_cfg(p_al_rollout=0.5, al_rollout_batch_size=(0, 10))
    with pytest.raises(ValueError, match="al_rollout_batch_size"):
        make_cfg(p_al_rollout=0.5, al_rollout_batch_size=(10, 3))
    with pytest.raises(ValueError, match="al_rollout_p_boundary"):
        make_cfg(p_al_rollout=0.5, al_rollout_p_boundary=1.5)
    with pytest.raises(ValueError, match="al_rollout_do_bimodal"):
        make_cfg(p_al_rollout=0.5, al_rollout_do_bimodal=(0.85, 0.0))
    with pytest.raises(ValueError, match="al_rollout_do_bimodal"):
        make_cfg(
            p_al_rollout=0.5,
            al_rollout_p_boundary=0.25,
            al_rollout_do_bimodal=(0.85, 0.30),
        )
    with pytest.raises(ValueError, match="heldout_treatment_prob"):
        make_cfg(
            p_al_rollout=0.5,
            heldout_treatment_prob=0.2,
            n_ctx_range=[96, 240],
        )
    with pytest.raises(ValueError, match="wide_do_range"):
        make_cfg(p_al_rollout=0.5, wide_do_range=(6.0, 4.0))
    with pytest.raises(ValueError, match="same_numregimes_per_batch"):
        cfg = make_cfg(p_al_rollout=0.5)
        generate_task(cfg, make_key(SOURCE_ADHOC, 0, 1, 0), num_regimes=3)
    with pytest.raises(ValueError, match="regime_row_do_values"):
        Design(
            num_variables=3,
            regime_targets=[(), (0,)],
            regime_sizes=[10, 5],
            do_dist={"kind": "uniform", "width": 5.0},
            qry_targets=[(1,)],
            regime_row_do_values=[None, np.zeros(4)],
        )
