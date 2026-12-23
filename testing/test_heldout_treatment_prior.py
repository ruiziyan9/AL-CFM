"""Held-out-treatment tasks (`heldout_treatment_prob`,
CITNP/datasets/mixed_regime_generator.py): a share of grouped-mode tasks whose
context has no rows of the first question group's treatment and 2-4 other
interventional regimes."""

from collections import Counter

import numpy as np
import pytest

from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    MixedRegimeConfig,
    generate_task,
    make_key,
    sample_design,
    with_config_defaults,
)


def make_cfg(**kw) -> MixedRegimeConfig:
    base: dict = dict(
        function_generator="linear_iw",
        num_variables=[5],
        graph_type=["ER"],
        graph_degrees={5: [3, 5]},
        normalise=False,
        k_max=5,
        p_geom=0.3,
        p_k0=0.25,
        n_obs_min=32,
        n_ctx_range=[64, 360],
        n_qry=60,
        qry_mode="grouped",
        qry_groups=[1, 2, 3],
        alpha0=0.75,
    )
    base.update(kw)
    return MixedRegimeConfig(**base)


def _context_regimes(task):
    """{target node or None: rows} of a generated task (permuted indices)."""
    sizes = np.bincount(task.ctx_regime, minlength=len(task.regime_targets))
    return {
        (t[0] if t else None): int(n) for t, n in zip(task.regime_targets, sizes)
    }


def test_default_makes_no_extra_draw():
    """prob 0 (default) and an explicit 0 give bit-identical tasks."""
    a, b = make_cfg(), make_cfg(heldout_treatment_prob=0.0)
    for i in range(20):
        ta = generate_task(a, make_key(SOURCE_ADHOC, 0, 3, i))
        tb = generate_task(b, make_key(SOURCE_ADHOC, 0, 3, i))
        for name in (
            "ctx_x",
            "ctx_int",
            "ctx_regime",
            "qry_x",
            "qry_int",
            "graph",
        ):
            np.testing.assert_array_equal(getattr(ta, name), getattr(tb, name))
        assert ta.meta == tb.meta and "heldout_treatment" not in ta.meta


def test_heldout_tasks_follow_the_spec():
    cfg = make_cfg(heldout_treatment_prob=0.4)
    n_heldout, ks, rows = 0, Counter(), []
    N = 400
    for i in range(N):
        t = generate_task(cfg, make_key(SOURCE_ADHOC, 0, 11, i))
        T = t.meta.get("heldout_treatment")
        regimes = _context_regimes(t)
        if T is None:
            continue
        n_heldout += 1
        assert t.meta["group_treatments"][0] == T
        assert t.meta["group_types"][0] == "unseen"
        assert not t.ctx_int[:, T].any()  # no context row intervenes on T
        other = {j: n for j, n in regimes.items() if j is not None}
        assert T not in other
        assert 2 <= len(other) <= 4
        ks[len(other)] += 1
        rows += list(other.values())
        assert all(10 <= n <= 75 for n in other.values())
        assert regimes[None] >= cfg.n_obs_min + 1
        assert cfg.n_ctx_range[0] <= t.ctx_x.shape[0] <= cfg.n_ctx_range[1]
        # the first group's query rows intervene on T only
        first = t.qry_group == 0
        assert t.qry_int[first][:, T].all()
        assert t.qry_int[first].sum(1).max() == 1
    share = n_heldout / N
    assert 0.3 < share < 0.5
    assert set(ks) == {2, 3, 4}
    assert min(rows) <= 15 and max(rows) >= 70


@pytest.mark.parametrize("n_ctx", [64, 70, 100, 200, 360])
def test_heldout_design_fills_a_fixed_context_size(n_ctx):
    """With n_ctx given (same_nctx_per_batch), the design has exactly n_ctx
    rows, including at the smallest size where only K = 2 fits."""
    cfg = make_cfg(heldout_treatment_prob=0.99)
    np.random.seed(n_ctx)
    for _ in range(200):
        d = sample_design(cfg, 5, n_ctx=n_ctx)
        assert sum(d.regime_sizes) == n_ctx
        if d.heldout_treatment is None:
            continue
        assert d.regime_targets[0] == ()
        assert d.regime_sizes[0] >= cfg.n_obs_min + 1
        assert all(n >= 10 for n in d.regime_sizes[1:])
        assert (d.heldout_treatment,) not in d.regime_targets


def test_validation():
    with pytest.raises(ValueError, match="grouped"):
        make_cfg(heldout_treatment_prob=0.4, qry_mode="per_row")
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        make_cfg(heldout_treatment_prob=1.0)
    with pytest.raises(ValueError, match="n_ctx_range"):
        make_cfg(heldout_treatment_prob=0.4, heldout_rows_per_regime=[20, 75])
    with pytest.raises(ValueError, match="k_max"):
        make_cfg(heldout_treatment_prob=0.4, heldout_other_regimes=[5, 5])
    with pytest.raises(ValueError, match="same_numregimes_per_batch"):
        sample_design(make_cfg(heldout_treatment_prob=0.4), 5, num_regimes=3)


def test_stored_configs_without_the_fields_load():
    cfg = make_cfg()
    stored = {k: v for k, v in vars(cfg).items() if not k.startswith("heldout")}
    again = MixedRegimeConfig(**with_config_defaults(stored))
    assert again.heldout_treatment_prob == 0.0


def test_config_mapping_writes_unused_option_as_before():
    """Configs without the option are written without the new keys (as
    before the option existed); reading fills them back in."""
    from CITNP.datasets.mixed_regime_generator import (
        HELDOUT_TREATMENT_FIELDS,
        config_mapping,
    )

    off = make_cfg()
    written = config_mapping(off)
    assert not set(HELDOUT_TREATMENT_FIELDS) & set(written)
    assert MixedRegimeConfig(**with_config_defaults(written)) == off
    on = make_cfg(heldout_treatment_prob=0.4)
    written = config_mapping(on)
    assert set(HELDOUT_TREATMENT_FIELDS) <= set(written)
    assert MixedRegimeConfig(**with_config_defaults(written)) == on
