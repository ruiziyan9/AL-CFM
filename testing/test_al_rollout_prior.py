"""Random active-learning rollout prior (`p_al_rollout`, `al_rollout_batch_size`,
`al_rollout_p_boundary` in CITNP/datasets/mixed_regime_generator.py)."""

import math
from pathlib import Path

import numpy as np
import pytest

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    MixedRegimeConfig,
    MixedRegimeTaskDataset,
    _sample_mild_lognormal_int,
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
    """p_al_rollout=0 (default) leaves RNG streams and config_mapping unchanged."""
    a, b = make_cfg(), make_cfg(p_al_rollout=0.0)
    m = config_mapping(a)
    for k in ("p_al_rollout", "al_rollout_batch_size", "al_rollout_p_boundary"):
        assert k not in m
    restored = with_config_defaults(m)
    assert restored["p_al_rollout"] == 0.0
    assert restored["al_rollout_batch_size"] == [3, 20]
    assert restored["al_rollout_p_boundary"] == 0.0

    for i in range(15):
        ta = generate_task(a, make_key(SOURCE_ADHOC, 0, 5, i))
        tb = generate_task(b, make_key(SOURCE_ADHOC, 0, 5, i))
        for name in ("ctx_x", "ctx_int", "ctx_regime", "qry_x", "qry_int", "graph"):
            np.testing.assert_array_equal(getattr(ta, name), getattr(tb, name))


def test_mild_lognormal_batch_size_distribution():
    np.random.seed(0)
    draws = np.array([_sample_mild_lognormal_int(3, 20) for _ in range(10000)])
    assert draws.min() == 3 and draws.max() == 20
    # Mean ~8.54, gently favouring small batches without starving large ones.
    assert 8.0 <= draws.mean() <= 9.1
    assert 0.25 <= (draws <= 5).mean() <= 0.38
    assert 0.06 <= (draws >= 16).mean() <= 0.14
    assert _sample_mild_lognormal_int(4, 4) == 4


def test_rollout_exact_repeats_truncation_and_support():
    cfg = make_cfg(
        p_al_rollout=1.0,
        al_rollout_batch_size=(3, 20),
        al_rollout_p_boundary=0.25,
    )
    m = config_mapping(cfg)
    assert m["p_al_rollout"] == 1.0
    assert m["al_rollout_batch_size"] == (3, 20)
    assert m["al_rollout_p_boundary"] == 0.25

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
    # Nearly all interventional rows belong to exact-duplicate batches (only a
    # truncated 1-row final batch on a fresh node is singleton).
    assert exact_dup_rows / total_int_rows > 0.95
    # With p_boundary=0.25 + 20% natural tail of Uniform(-w, w), ~40% >= 0.8w.
    assert boundary_rows / total_int_rows > 0.30


def test_streaming_same_nctx_per_batch_mixed():
    cfg = make_cfg(
        p_al_rollout=0.5,
        al_rollout_batch_size=(3, 20),
        al_rollout_p_boundary=0.25,
    )
    ds = MixedRegimeTaskDataset(
        cfg,
        batch_size=16,
        base_seed=11,
        iterations_per_epoch=5,
        same_nctx_per_batch=True,
    )
    batches = list(ds)
    assert len(batches) == 5
    for b in batches:
        # Zero context padding within each batch!
        assert not b["ctx_pad"].any()
        assert b["ctx_x"].shape[0] == 16
        assert 64 <= b["ctx_x"].shape[1] <= 240


def test_yaml_config_loads_cleanly():
    cfg_path = (
        Path(__file__).resolve().parent.parent
        / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_al_rollout.yaml"
    )
    cfg = load_config(cfg_path)
    assert math.isclose(cfg.p_al_rollout, 0.5)
    assert cfg.al_rollout_batch_size == (3, 20)
    assert math.isclose(cfg.al_rollout_p_boundary, 0.25)
    assert math.isclose(cfg.p_clustered_do, 0.0)
    assert math.isclose(cfg.p_k0, 0.30)
    assert cfg.qry_type_probs == (0.10, 0.90, 0.0)
    t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 0, 0))
    assert t.ctx_x.shape[1] == 5


def test_causal_faithfulness_permutation_and_normalise():
    """Intervened values, descendants, regime_targets, and ctx_regime stay
    aligned after variable permutation and context row shuffling."""
    from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug

    cfg = make_cfg(
        p_al_rollout=1.0,
        al_rollout_batch_size=(3, 12),
        al_rollout_p_boundary=0.25,
    )
    z_all = []
    for i in range(25):
        t, dbg = generate_task(
            cfg, make_key(SOURCE_ADHOC, 0, 91, i), n_ctx=100, return_debug=True
        )
        # 1. ctx_regime matches ctx_int and regime_targets on every single row
        for row in range(t.ctx_x.shape[0]):
            r = int(t.ctx_regime[row])
            expected = set(t.regime_targets[r])
            actual = set(np.where(t.ctx_int[row])[0].tolist())
            assert actual == expected
        # 2. Intervened cells match debug ctx_int_val exactly
        np.testing.assert_allclose(
            t.ctx_x[t.ctx_int], dbg["ctx_int_val"][t.ctx_int], rtol=0, atol=1e-5
        )
        # 3. Non-intervened cells obey the exact permuted linear-Gaussian SCM
        lg = scm_from_debug(dbg)
        resid = (t.ctx_x.astype(np.float64) - t.ctx_x.astype(np.float64) @ lg.B) / np.sqrt(lg.omega)[None, :]
        z_all.append(resid[~t.ctx_int])
    z = np.concatenate(z_all)
    assert abs(float(z.mean())) < 0.08
    assert 0.90 < float(z.std()) < 1.10

    # Also verify normalise=True runs cleanly without errors
    cfg_norm = make_cfg(
        p_al_rollout=1.0,
        normalise=True,
        n_ref=64,
        al_rollout_batch_size=(3, 10),
        al_rollout_p_boundary=0.25,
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
        al_rollout_p_boundary=0.25,
        n_obs_min=0,
        qry_mode="per_row",
        qry_type_probs=(0.2, 0.7, 0.1),
    )
    sup = training_support_from_data_config(cfg)
    assert sup.do_value_range == (-6.0, 6.0)
    assert sup.minimum_observational_rows == 0

    # Support check also respects wide_do_range when p_wide_do=0 and p_al_rollout=1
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
