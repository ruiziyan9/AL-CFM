"""Quantitative analysis of:
  1. How typical our fixed DAG benchmarks (M2, M3, M5, Fig. 4) are under the
     current training prior (`oracle_d5_iw_a075_sc_filter.yaml`).
  2. Six concrete training-prior proposals (P0..P5) verified by simulating tasks
     and measuring the exact fraction of tasks / query groups / (T, Y) pairs
     that have:
       - unseen treatment T + multiple non-T interventional regimes (K_other >= 2, >= 3, == 4)
       - sufficient rows per non-T regime (min_rows >= 15)
       - non-noisy target query (sd(Y | do(T)) <= 1.5 / 1.2)
       - material MEC ambiguity (W2 / sd >= 0.2, where non-T regimes actually matter)
       - strong interventional SNR (|slope| / sd >= 0.3 on causal pairs)

Outputs to `--out_dir`:
  - `benchmark_typicality_summary.csv`
  - `benchmark_typicality_under_current_prior.png`
  - `prior_proposals_summary.csv`
  - `training_prior_proposals_comparison.png`
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common import mec_ambiguity_stats  # noqa: E402
from causal_active_learning.integrations.citnp.experiment import (  # noqa: E402
    build_tasks,
    load_experiment,
)
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    SOURCE_ADHOC,
    MixedRegimeConfig,
    generate_task,
    make_key,
)
from CITNP.datasets.scm_filter import FILTER_COUNTS  # noqa: E402
from CITNP.evaluation.oracle import LinearSCM  # noqa: E402
from CITNP.evaluation.tasks import rao_blackwell_graph_prior, resolve_graph_prior_samples  # noqa: E402
from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug  # noqa: E402

CURRENT_CFG_PATH = (
    _REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml"
)
HELDOUT_CFG_PATH = (
    _REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_heldout.yaml"
)

BENCHMARK_YAMLS = [
    ("M2 (Mediation)", _REPO_ROOT / "causal_active_learning/integrations/citnp/configs/benchmark_m2_mediation_non_t.yaml"),
    ("M3 (Fork)", _REPO_ROOT / "causal_active_learning/integrations/citnp/configs/benchmark_m3_fork_non_t.yaml"),
    ("M5 (Triangle)", _REPO_ROOT / "causal_active_learning/integrations/citnp/configs/benchmark_m5_tri_med_non_t.yaml"),
    ("Fig. 4 (ABCI)", _REPO_ROOT / "causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml"),
]


def build_proposals() -> list[tuple[str, str, MixedRegimeConfig]]:
    p0 = load_config(CURRENT_CFG_PATH)
    p1 = load_config(HELDOUT_CFG_PATH)

    # P2: Design-only upgrade (100% posterior-preserving -> ideal for fine-tuning!)
    p2 = dataclasses.replace(
        p0,
        heldout_treatment_prob=0.65,
        heldout_other_regimes=(2, 4),
        heldout_rows_per_regime=(15, 75),
        n_ctx_range=(128, 384),
        p_k0=0.10,
        p_geom=0.15,
        qry_type_probs=(0.25, 0.70, 0.05),
        p_wide_do=0.40,
        wide_do_range=(3.0, 6.5),
        do_scale_range=(1.0, 3.5),
    )

    # P3: P2 + Balanced medium-density graph prior (fills 6-edge hole, cuts 8-10 edge mass)
    p3 = dataclasses.replace(
        p2,
        graph_type=["ER", "ER", "ER", "ER", "SF", "FC"],
        graph_degrees={5: [4, 5, 6, 7, 8]},
    )

    # P4: P3 + Tighter MEC-invariant SNR filter (lower query noise, stronger edges, still IW a0=0.75)
    p4 = dataclasses.replace(
        p3,
        scm_filter=dict(
            min_abs_corr=0.28,
            max_vif=15.0,
            max_var=5.0,
            max_draws=20000,
            batch_size=256,
        ),
    )

    # P5: P3 + Moderate alpha0=1.0 + tighter MEC-invariant filter (cleaner variance tail & fast draws)
    p5 = dataclasses.replace(
        p3,
        alpha0=1.0,
        scm_filter=dict(
            min_abs_corr=0.25,
            max_vif=15.0,
            max_var=5.0,
            max_draws=20000,
            batch_size=256,
        ),
    )

    return [
        ("P0: Current\n(baseline)", "P0: Current (oracle_d5_iw_a075_sc_filter)", p0),
        ("P1: Existing\nHeldout 40%", "P1: Existing Heldout (40% heldout, n_ctx 64-360)", p1),
        ("P2: Design-only\n(FT-ready)", "P2: Multi-non-T Design Only (posterior-preserving)", p2),
        ("P3: Design +\nGraph Prior", "P3: Multi-non-T Design + Balanced Graph Prior (4-8e)", p3),
        ("P4: P3 + Tight\nFilter (a0=0.75)", "P4: P3 + Tight MEC Filter (corr>=0.28, var<=5, a0=0.75)", p4),
        ("P5: P3 + Tight\nFilter (a0=1.0)", "P5: P3 + Tight MEC Filter (corr>=0.25, var<=5, a0=1.0)", p5),
    ]


def evaluate_prior(
    cfg: MixedRegimeConfig,
    n_tasks: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Simulate `n_tasks` from `cfg` and record per-task, per-group, and per-(T,Y) stats."""
    FILTER_COUNTS["tasks"] = 0
    FILTER_COUNTS["draws"] = 0
    FILTER_COUNTS["capped"] = 0

    t0 = time.time()
    task_rows = []
    pair_rows = []
    for i in range(n_tasks):
        key = make_key(SOURCE_ADHOC, 0, base_seed, i)
        task, debug = generate_task(cfg, key, num_variables=5, return_debug=True)
        lg_scm = scm_from_debug(debug)
        scm = LinearSCM(lg_scm.B.copy(), lg_scm.omega.copy())
        adj = task.graph.astype(int)
        n_edges = int(adj.sum())
        D = adj.shape[0]

        # Context regime structure (in permuted task indices)
        ctx_int = task.ctx_int  # [Nc, D]
        is_obs = ~ctx_int.any(axis=1)
        n_obs = int(is_obs.sum())
        int_counts = {j: int(ctx_int[:, j].sum()) for j in range(D)}
        seen_nodes = {j for j, c in int_counts.items() if c > 0}
        do_dist = task.meta["do_dist"]
        do_std = (
            float(do_dist["scale"])
            if do_dist["kind"] == "normal"
            else float(do_dist["width"]) / np.sqrt(3.0)
        )

        # Extract distinct query treatments (grouped mode)
        qry_int = task.qry_int
        qry_treatments = []
        seen_t = set()
        for r in range(qry_int.shape[0]):
            idx = np.where(qry_int[r])[0]
            if len(idx) == 1:
                t = int(idx[0])
                if t not in seen_t:
                    seen_t.add(t)
                    qry_treatments.append(t)

        task_rows.append(
            dict(
                task=i,
                n_edges=n_edges,
                n_ctx=int(ctx_int.shape[0]),
                n_obs=n_obs,
                k_total=len(seen_nodes),
                n_groups=len(qry_treatments),
                do_std=do_std,
                has_unseen_multi2=any(
                    (t not in seen_nodes) and (len(seen_nodes - {t}) >= 2)
                    for t in qry_treatments
                ),
                has_unseen_multi3=any(
                    (t not in seen_nodes) and (len(seen_nodes - {t}) >= 3)
                    for t in qry_treatments
                ),
            )
        )

        for g_idx, T in enumerate(qry_treatments):
            unseen_T = T not in seen_nodes
            other_seen = [j for j in seen_nodes if j != T]
            k_other = len(other_seen)
            other_sizes = [int_counts[j] for j in other_seen]
            min_other_rows = min(other_sizes) if other_sizes else 0
            med_other_rows = float(np.median(other_sizes)) if other_sizes else 0.0
            tot_other_rows = sum(other_sizes)

            for Y in range(D):
                if Y == T:
                    continue
                ms = mec_ambiguity_stats(lg_scm, scm, adj, T, Y)
                true_slope = float(ms["true_slope"])
                true_sd = float(ms["true_sd"])
                w2_over_sd = float(ms["max_rival_w2_sd"])
                w2_obs_vs_do = float(ms["w2_obs_vs_do_sd"])
                is_mec_mat = bool(ms["is_mec_material"])
                snr_effect = abs(true_slope) / max(true_sd, 1e-8)
                pair_rows.append(
                    dict(
                        task=i,
                        group=g_idx,
                        n_edges=n_edges,
                        T=T,
                        Y=Y,
                        unseen_T=unseen_T,
                        k_other=k_other,
                        min_other_rows=min_other_rows,
                        med_other_rows=med_other_rows,
                        tot_other_rows=tot_other_rows,
                        true_slope=true_slope,
                        true_sd=true_sd,
                        w2_over_sd=w2_over_sd,
                        w2_obs_vs_do=w2_obs_vs_do,
                        is_mec_material=is_mec_mat,
                        snr_effect=snr_effect,
                        has_effect=abs(true_slope) > 1e-6,
                        mec_size=int(ms["mec_size"]),
                    )
                )

    elapsed = time.time() - t0
    meta = dict(
        seconds=elapsed,
        mean_draws=FILTER_COUNTS["draws"] / max(FILTER_COUNTS["tasks"], 1),
        capped_frac=FILTER_COUNTS["capped"] / max(FILTER_COUNTS["tasks"], 1),
    )
    return pd.DataFrame(task_rows), pd.DataFrame(pair_rows), meta


def analyze_fixed_benchmarks(
    data_cfg: MixedRegimeConfig,
    graph_prior: dict,
    n_draws: int = 100,
) -> pd.DataFrame:
    """Evaluate graph-prior probability & query SNR/noise for M2, M3, M5, Fig. 4."""
    # Graph prior distribution statistics across all supported DAGs
    all_logp = np.array(list(graph_prior.values()), dtype=float)
    all_p = np.exp(all_logp)
    all_p = all_p / all_p.sum()
    sorted_logp = np.sort(all_logp)

    # Helper to compute DAG key matching rao_blackwell_graph_prior
    sample_key = next(iter(graph_prior.keys()))
    key_is_int = isinstance(sample_key, (int, np.integer))

    def adj_to_key(adj: np.ndarray):
        bits = adj.astype(int).reshape(-1)
        if key_is_int:
            v = 0
            for idx, b in enumerate(bits):
                if b:
                    v |= 1 << idx
            return v
        return tuple(int(b) for b in bits)

    rows = []
    for name, ypath in BENCHMARK_YAMLS:
        spec = load_experiment(str(ypath))
        adj = spec.adjacency()
        assert adj is not None
        T, Y = int(spec.treatment), int(spec.outcome)
        gkey = adj_to_key(adj)
        logp = graph_prior.get(gkey, -np.inf)
        p_dag = float(np.exp(logp)) if np.isfinite(logp) else 0.0
        pct = float(np.searchsorted(sorted_logp, logp) / len(sorted_logp) * 100.0) if np.isfinite(logp) else 0.0
        # Compare against 10-edge complete DAG
        max_p = float(np.exp(sorted_logp[-1]))

        tasks = build_tasks(spec, data_cfg, seed=0, task_indices=list(range(n_draws)))
        sds, snrs, w2s, mec_mats, mec_sizes = [], [], [], [], []
        for task in tasks:
            scm = task.environment.scm
            from CITNP.prior_diagnostics.linear_gaussian import LinearGaussianSCM

            lg_scm = LinearGaussianSCM(B=scm.B.copy(), omega=scm.s2.copy(), c=np.zeros(scm.B.shape[0]))
            ms = mec_ambiguity_stats(lg_scm, scm, adj, T, Y)
            sds.append(float(ms["true_sd"]))
            snrs.append(abs(float(ms["true_slope"])) / max(float(ms["true_sd"]), 1e-8))
            w2s.append(float(ms["max_rival_w2_sd"]))
            mec_mats.append(bool(ms["is_mec_material"]))
            mec_sizes.append(int(ms["mec_size"]))

        rows.append(
            dict(
                benchmark=name,
                n_edges=int(adj.sum()),
                mec_size=int(np.median(mec_sizes)),
                in_prior_support=bool(np.isfinite(logp)),
                prior_prob=p_dag,
                ratio_vs_complete=p_dag / max_p if max_p > 0 else 0.0,
                logp_percentile=pct,
                sd_median=float(np.median(sds)),
                sd_p90=float(np.quantile(sds, 0.90)),
                frac_sd_le_1_5=float(np.mean(np.array(sds) <= 1.5)),
                snr_median=float(np.median(snrs)),
                w2_sd_median=float(np.median(w2s)),
                frac_mec_material=float(np.mean(mec_mats)),
                sds=sds,
                w2s=w2s,
                snrs=snrs,
            )
        )
    return pd.DataFrame(rows)


def plot_typicality(
    p0_tasks: pd.DataFrame,
    p0_pairs: pd.DataFrame,
    bench_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]

    # Panel A: Edge count distribution under current prior P0
    ax = axes[0, 0]
    counts = p0_tasks["n_edges"].value_counts(normalize=True).reindex(range(11), fill_value=0.0)
    bar_colors = ["#cccccc" if e in (0, 1, 2, 6) else ("#ff9896" if e >= 8 else "#6baed6") for e in range(11)]
    ax.bar(range(11), counts.values * 100.0, color=bar_colors, edgecolor="#333333", lw=0.8)
    ax.annotate("0% mass\n(hole at 6e!)", xy=(6, 0.5), xytext=(5.5, 16), ha="center",
                arrowprops=dict(arrowstyle="->", color="#b00000"), fontsize=8.5, color="#b00000", fontweight="bold")
    ax.annotate("50% of prior is\ndense 8-10 edges\n(25% complete!)", xy=(9.5, 24), xytext=(7.2, 26),
                ha="center", fontsize=8.5, color="#8b0000", fontweight="bold")
    for idx, row in bench_df.iterrows():
        x_off = -0.25 + 0.25 * (idx % 3) if row["n_edges"] == 5 else 0.0
        ax.axvline(row["n_edges"] + x_off * 0.3, color=colors[idx], ls="--", lw=1.6, label=f"{row['benchmark']} ({row['n_edges']}e)")
    ax.set_xticks(range(11))
    ax.set_xlabel("Number of edges in 5-node DAG")
    ax.set_ylabel("Share of current training prior (%)")
    ax.set_title("A. Edge Count Distribution in Current Prior (P0)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Query noise sd(Y | do(T)) distribution (P0 vs M2/M3/M5/Fig4)
    ax = axes[0, 1]
    bins = np.linspace(0.0, 3.2, 33)
    ax.hist(np.clip(p0_pairs["true_sd"], 0, 3.2), bins=bins, density=True, color="#aec7e8",
            edgecolor="#1f77b4", alpha=0.65, label=f"P0 random (T,Y) (med={p0_pairs['true_sd'].median():.2f})")
    for idx, row in bench_df.iterrows():
        ax.axvline(row["sd_median"], color=colors[idx], ls="-", lw=2.0,
                   label=f"{row['benchmark']} med={row['sd_median']:.2f}")
    ax.axvline(1.5, color="#444444", ls=":", lw=1.3, label="sd = 1.5 threshold")
    ax.set_xlabel("Query outcome noise sd(Y | do(T))")
    ax.set_ylabel("Density")
    ax.set_title("B. Target Query Noise: Current Prior vs. Benchmarks")
    ax.legend(fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # Panel C: MEC ambiguity W2 / sd distribution
    ax = axes[1, 0]
    p0_w2 = p0_pairs["w2_over_sd"].to_numpy()
    cats = ["P0 all\n(T,Y)", "P0 dense\n(8-10e)", "P0 med\n(4-7e)"] + [r["benchmark"].replace(" ", "\n") for _, r in bench_df.iterrows()]
    vals = [
        float(np.mean(p0_w2 >= 0.2)) * 100.0,
        float(np.mean(p0_pairs.loc[p0_pairs["n_edges"] >= 8, "w2_over_sd"] >= 0.2)) * 100.0,
        float(np.mean(p0_pairs.loc[p0_pairs["n_edges"].between(4, 7), "w2_over_sd"] >= 0.2)) * 100.0,
    ] + [float(r["frac_mec_material"]) * 100.0 for _, r in bench_df.iterrows()]
    c_bars = ["#888888", "#d6616b", "#6baed6"] + colors
    bars = ax.bar(range(len(cats)), vals, color=c_bars, edgecolor="#333333", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Materially MEC-ambiguous pairs (W2/sd ≥ 0.2) (%)")
    ax.set_title("C. How Often Does Observational Data Fail to Identify (T, Y)?")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Query noise by edge count in P0
    ax = axes[1, 1]
    e_vals = sorted(p0_pairs["n_edges"].unique())
    med_sd = [p0_pairs.loc[p0_pairs["n_edges"] == e, "true_sd"].median() for e in e_vals]
    p90_sd = [p0_pairs.loc[p0_pairs["n_edges"] == e, "true_sd"].quantile(0.90) for e in e_vals]
    frac_clean = [float((p0_pairs.loc[p0_pairs["n_edges"] == e, "true_sd"] <= 1.5).mean()) * 100.0 for e in e_vals]
    ax2 = ax.twinx()
    ax.plot(e_vals, med_sd, "o-", color="#1f77b4", lw=2.0, label="Median sd(Y|do(T))")
    ax.plot(e_vals, p90_sd, "s--", color="#ff7f0e", lw=1.8, label="90th pct sd(Y|do(T))")
    ax2.bar(e_vals, frac_clean, width=0.45, alpha=0.22, color="#2ca02c", label="% pairs with sd ≤ 1.5")
    ax.set_xlabel("DAG edge count")
    ax.set_ylabel("Query noise sd(Y | do(T))", color="#1f77b4")
    ax2.set_ylabel("Pairs with sd ≤ 1.5 (%)", color="#2ca02c")
    ax2.set_ylim(0, 105)
    ax.set_title("D. Target Query Noise vs. DAG Edge Count (P0)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Are M2, M3, M5 & Fig. 4 Typical Under Current Training Prior (oracle_d5_iw_a075_sc_filter)?",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_proposals(summary_df: pd.DataFrame, all_pairs: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=160)
    short_names = summary_df["short_name"].tolist()
    x = np.arange(len(short_names))

    # Panel A: Fraction of query groups with unseen T & multiple non-T regimes
    ax = axes[0, 0]
    w = 0.25
    metrics_a = [
        ("grp_unseen_k2", "Unseen T & K_other ≥ 2", "#1f77b4"),
        ("grp_unseen_k3", "Unseen T & K_other ≥ 3", "#ff7f0e"),
        ("grp_unseen_k2_r15", "Unseen T, K_other ≥ 2 & ≥15 rows/reg", "#2ca02c"),
    ]
    for i, (col, lbl, c) in enumerate(metrics_a):
        vals = summary_df[col].to_numpy() * 100.0
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=c, alpha=0.90, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Share of all training query groups (%)")
    ax.set_title("A. Multi-Non-T Regime Coverage (Query Groups)")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: GOLDEN FRACTION — Multiple non-T regimes AND target query NOT too noisy!
    ax = axes[0, 1]
    w = 0.25
    metrics_b = [
        ("pair_multi2_clean15", "Unseen T, K≥2 & sd≤1.5 (all pairs)", "#1f77b4"),
        ("pair_multi3_clean15", "Unseen T, K≥3 & sd≤1.5 (all pairs)", "#ff7f0e"),
        ("pair_multi2_clean15_mec", "Unseen T, K≥2, sd≤1.5 & MEC-ambig", "#2ca02c"),
    ]
    for i, (col, lbl, c) in enumerate(metrics_b):
        vals = summary_df[col].to_numpy() * 100.0
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=c, alpha=0.90, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylim(0, 75)
    ax.set_ylabel("Share of all training (T, Y) query pairs (%)")
    ax.set_title("B. Golden Fraction: Multi-Non-T Regimes + Low-Noise Query (sd ≤ 1.5)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Target query noise & rejection-sampling efficiency
    ax = axes[1, 0]
    w = 0.32
    clean15 = summary_df["pair_sd_le_15"].to_numpy() * 100.0
    clean12 = summary_df["pair_sd_le_12"].to_numpy() * 100.0
    b1 = ax.bar(x - w / 2, clean15, width=w * 0.92, color="#6baed6", label="% pairs with sd(Y|do(T)) ≤ 1.5")
    b2 = ax.bar(x + w / 2, clean12, width=w * 0.92, color="#2171b5", label="% pairs with sd(Y|do(T)) ≤ 1.2")
    for b, v in zip(b1, clean15):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, clean12):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax2 = ax.twinx()
    ax2.plot(x, summary_df["mean_draws"].to_numpy(), "D--", color="#d62728", lw=1.8, ms=6, label="Filter draws / SCM")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Low-noise query pairs (%)")
    ax2.set_ylabel("Mean rejection draws / SCM", color="#d62728")
    ax.set_title("C. Target Query Noise Cleanliness vs. Filter Cost")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="lower left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Stacked K_other distribution for unseen-T query groups
    ax = axes[1, 1]
    k_colors = {0: "#cccccc", 1: "#fdd0a2", 2: "#9ecae1", 3: "#4292c6", 4: "#08519c"}
    bottom = np.zeros(len(short_names))
    for k in range(5):
        vals = []
        for sn in short_names:
            dfp = all_pairs[sn]
            g = dfp.drop_duplicates(subset=["task", "group"])
            u = g[g["unseen_T"]]
            vals.append(float((u["k_other"] == k).mean()) * 100.0 if len(u) else 0.0)
        vals = np.array(vals)
        ax.bar(x, vals, bottom=bottom, width=0.58, color=k_colors[k], edgecolor="white", lw=0.6, label=f"K_other = {k}")
        for xi, v, bt in zip(x, vals, bottom):
            if v >= 7.0:
                ax.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if k >= 3 else "#222222", fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Share of unseen-T query groups (%)")
    ax.set_title("D. Number of Non-T Interventional Regimes (Given Unseen T)")
    ax.legend(fontsize=8.0, loc="upper right", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    fig.suptitle(
        "Training Prior Proposals: Multi-Non-T Regime Coverage & Query Signal Cleanliness (D=5, N=1500 tasks/prior)",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out_dir",
        default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis",
    )
    p.add_argument(
        "--graph_prior_cache",
        default="/home/ruyan/Documents/al_diagnostics/outputs/bge_oracle_iw075/graph_prior_d5.pkl",
    )
    p.add_argument("--n_tasks", type=int, default=1500)
    p.add_argument("--seed", type=int, default=20261224)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proposals = build_proposals()
    p0_cfg = proposals[0][2]

    print("Loading D=5 Rao-Blackwellized graph prior for current P0...", flush=True)
    gp = rao_blackwell_graph_prior(
        p0_cfg,
        n=resolve_graph_prior_samples(5, None),
        seed=0,
        num_nodes=5,
        cache_path=args.graph_prior_cache,
    )

    print("Analyzing fixed benchmarks (M2, M3, M5, Fig. 4) under P0...", flush=True)
    bench_df = analyze_fixed_benchmarks(p0_cfg, gp, n_draws=100)
    bench_save = bench_df.drop(columns=["sds", "w2s", "snrs"])
    bench_save.to_csv(out_dir / "benchmark_typicality_summary.csv", index=False)
    print("\n=== Fixed Benchmark Typicality Under Current Prior (P0) ===")
    print(bench_save.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary_rows = []
    all_pairs: dict[str, pd.DataFrame] = {}
    p0_tasks = None
    p0_pairs = None

    for idx, (short_name, full_name, cfg) in enumerate(proposals):
        print(f"\nSimulating {full_name} (n={args.n_tasks})...", flush=True)
        df_t, df_p, meta = evaluate_prior(cfg, args.n_tasks, args.seed + idx * 100000)
        all_pairs[short_name] = df_p
        if idx == 0:
            p0_tasks, p0_pairs = df_t, df_p

        grp = df_p.drop_duplicates(subset=["task", "group"])
        row = dict(
            short_name=short_name,
            proposal=full_name,
            mean_edges=float(df_t["n_edges"].mean()),
            frac_edges_4_7=float(df_t["n_edges"].between(4, 7).mean()),
            frac_edges_8_10=float((df_t["n_edges"] >= 8).mean()),
            task_multi2=float(df_t["has_unseen_multi2"].mean()),
            task_multi3=float(df_t["has_unseen_multi3"].mean()),
            grp_unseen=float(grp["unseen_T"].mean()),
            grp_unseen_k2=float((grp["unseen_T"] & (grp["k_other"] >= 2)).mean()),
            grp_unseen_k3=float((grp["unseen_T"] & (grp["k_other"] >= 3)).mean()),
            grp_unseen_k4=float((grp["unseen_T"] & (grp["k_other"] == 4)).mean()),
            grp_unseen_k2_r15=float(
                (grp["unseen_T"] & (grp["k_other"] >= 2) & (grp["min_other_rows"] >= 15)).mean()
            ),
            med_rows_per_reg_k2=float(
                grp.loc[grp["unseen_T"] & (grp["k_other"] >= 2), "med_other_rows"].median()
            ),
            pair_sd_median=float(df_p["true_sd"].median()),
            pair_sd_p90=float(df_p["true_sd"].quantile(0.90)),
            pair_sd_le_15=float((df_p["true_sd"] <= 1.5).mean()),
            pair_sd_le_12=float((df_p["true_sd"] <= 1.2).mean()),
            pair_mec_mat=float(df_p["is_mec_material"].mean()),
            pair_multi2_clean15=float(
                (df_p["unseen_T"] & (df_p["k_other"] >= 2) & (df_p["true_sd"] <= 1.5)).mean()
            ),
            pair_multi3_clean15=float(
                (df_p["unseen_T"] & (df_p["k_other"] >= 3) & (df_p["true_sd"] <= 1.5)).mean()
            ),
            pair_multi2_clean15_r15=float(
                (
                    df_p["unseen_T"]
                    & (df_p["k_other"] >= 2)
                    & (df_p["min_other_rows"] >= 15)
                    & (df_p["true_sd"] <= 1.5)
                ).mean()
            ),
            pair_multi2_clean15_mec=float(
                (
                    df_p["unseen_T"]
                    & (df_p["k_other"] >= 2)
                    & (df_p["true_sd"] <= 1.5)
                    & df_p["is_mec_material"]
                ).mean()
            ),
            pair_multi3_clean15_mec=float(
                (
                    df_p["unseen_T"]
                    & (df_p["k_other"] >= 3)
                    & (df_p["true_sd"] <= 1.5)
                    & df_p["is_mec_material"]
                ).mean()
            ),
            mean_do_std=float(df_t["do_std"].mean()),
            mean_draws=meta["mean_draws"],
            capped_frac=meta["capped_frac"],
            sim_seconds=meta["seconds"],
        )
        summary_rows.append(row)
        print(
            f"  done in {meta['seconds']:.1f}s | grp(unseen,K>=2)={row['grp_unseen_k2']*100:.1f}% "
            f"| pair(K>=2,sd<=1.5)={row['pair_multi2_clean15']*100:.1f}% "
            f"| pair(K>=2,sd<=1.5,MEC)={row['pair_multi2_clean15_mec']*100:.1f}% "
            f"| draws/SCM={row['mean_draws']:.0f} (capped {row['capped_frac']*100:.2f}%)",
            flush=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "prior_proposals_summary.csv", index=False)
    print("\n=== Prior Proposals Verification Summary ===")
    show_cols = [
        "proposal",
        "mean_edges",
        "grp_unseen_k2",
        "grp_unseen_k3",
        "grp_unseen_k2_r15",
        "pair_sd_le_15",
        "pair_multi2_clean15",
        "pair_multi2_clean15_mec",
        "mean_draws",
        "capped_frac",
    ]
    print(summary_df[show_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    assert p0_tasks is not None and p0_pairs is not None
    plot_typicality(
        p0_tasks, p0_pairs, bench_df, out_dir / "benchmark_typicality_under_current_prior.png"
    )
    plot_proposals(summary_df, all_pairs, out_dir / "training_prior_proposals_comparison.png")


if __name__ == "__main__":
    main()
