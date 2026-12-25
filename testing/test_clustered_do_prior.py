"""Clustered/noisy-batch context do-values (`p_clustered_do`,
CITNP/datasets/mixed_regime_generator.py): with probability `p_clustered_do`
per task, each interventional context regime is partitioned into batches of
size in `clustered_do_batch_size` (default 2..6) drawn with small Gaussian
jitter around distinct batch centres."""

import numpy as np
import pytest

from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    MixedRegimeConfig,
    _partition_into_batches,
    _sample_clustered_do_values,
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
        p_k0=0.0,
        n_obs_min=48,
        n_ctx_range=[96, 200],
        n_qry=60,
        qry_mode="grouped",
        qry_groups=[1],
        alpha0=0.75,
        p_wide_do=1.0,
        wide_do_range=[4.0, 6.0],
    )
    base.update(kw)
    return MixedRegimeConfig(**base)


def test_default_makes_no_extra_draw_and_omits_mapping_keys():
    """p_clustered_do=0 (default) leaves RNG streams and config_mapping unchanged."""
    a, b = make_cfg(), make_cfg(p_clustered_do=0.0)
    m = config_mapping(a)
    assert "p_clustered_do" not in m
    assert "clustered_do_batch_size" not in m
    restored = with_config_defaults(m)
    assert restored["p_clustered_do"] == 0.0
    assert restored["clustered_do_batch_size"] == [2, 6]

    for i in range(15):
        ta = generate_task(a, make_key(SOURCE_ADHOC, 0, 5, i))
        tb = generate_task(b, make_key(SOURCE_ADHOC, 0, 5, i))
        for name in ("ctx_x", "ctx_int", "ctx_regime", "qry_x", "qry_int", "graph"):
            np.testing.assert_array_equal(getattr(ta, name), getattr(tb, name))


def test_partition_into_batches_invariants():
    np.random.seed(0)
    assert _partition_into_batches(1, (2, 6)) == [1]
    assert _partition_into_batches(2, (2, 6)) == [2]
    assert _partition_into_batches(3, (2, 6)) == [3]
    for n_r in [4, 5, 6, 7, 9, 15, 30, 50]:
        for _ in range(50):
            parts = _partition_into_batches(n_r, (2, 6))
            assert sum(parts) == n_r
            assert all(2 <= p <= 6 for p in parts)
            if n_r > 6:
                assert len(parts) >= 2


def test_noisy_clusters_are_distinct_tight_and_in_support():
    np.random.seed(123)
    do_dist = {"kind": "uniform", "width": 6.0}
    nn_clustered, nn_iid = [], []
    for _ in range(200):
        vc = _sample_clustered_do_values(do_dist, 12, (2, 6))
        # No exact duplicate values (noisy around centres), and strictly in [-6, 6].
        assert len(np.unique(vc)) == 12
        assert np.all(np.abs(vc) <= 6.0)
        sc = np.sort(vc)
        nn_clustered.append(np.median(np.minimum(
            np.r_[np.inf, np.diff(sc)], np.r_[np.diff(sc), np.inf]
        )))
        vi = np.sort(np.random.uniform(-6.0, 6.0, size=12))
        nn_iid.append(np.median(np.minimum(
            np.r_[np.inf, np.diff(vi)], np.r_[np.diff(vi), np.inf]
        )))
    # Median nearest-neighbor spacing is much smaller under noisy clustering than iid.
    assert np.mean(nn_clustered) < 0.35 * np.mean(nn_iid)


def test_end_to_end_generate_task_noisy_clusters_and_support():
    cfg_iid = make_cfg(p_clustered_do=0.0)
    cfg_cl = make_cfg(p_clustered_do=1.0, clustered_do_batch_size=(2, 6))
    assert config_mapping(make_cfg(p_clustered_do=0.3))["p_clustered_do"] == 0.3

    nn_iid, nn_cl = [], []
    for i in range(80):
        ti = generate_task(cfg_iid, make_key(SOURCE_ADHOC, 0, 17, i))
        tc = generate_task(cfg_cl, make_key(SOURCE_ADHOC, 0, 17, i))
        assert np.all(np.abs(tc.ctx_x[tc.ctx_int]) <= 6.0 + 1e-5)
        for t, bucket in ((ti, nn_iid), (tc, nn_cl)):
            for r_idx, targets in enumerate(t.regime_targets):
                if not targets:
                    continue
                rows = t.ctx_regime == r_idx
                n_r = int(rows.sum())
                if n_r < 8:
                    continue
                vals = np.sort(t.ctx_x[rows, targets[0]])
                # Values are jittered (distinct), never collapsed to a single constant.
                assert len(np.unique(vals)) == n_r
                nn = np.minimum(np.r_[np.inf, np.diff(vals)], np.r_[np.diff(vals), np.inf])
                bucket.append(float(np.median(nn)))
    assert np.mean(nn_cl) < 0.45 * np.mean(nn_iid)


def test_validation():
    with pytest.raises(ValueError, match="p_clustered_do"):
        make_cfg(p_clustered_do=-0.1)
    with pytest.raises(ValueError, match="p_clustered_do"):
        make_cfg(p_clustered_do=1.2)
    with pytest.raises(ValueError, match="clustered_do_batch_size"):
        make_cfg(p_clustered_do=0.3, clustered_do_batch_size=(1, 6))
    with pytest.raises(ValueError, match="clustered_do_batch_size"):
        make_cfg(p_clustered_do=0.3, clustered_do_batch_size=(6, 2))
    with pytest.raises(ValueError, match="clustered_do_batch_size"):
        make_cfg(p_clustered_do=0.3, clustered_do_batch_size=(2, 4, 6))
