"""Two-stage systematic grid search & verification for a broad, diverse,
simple D=5 training prior tailored to active learning:

  Stage A (Graph Prior Grid, N=1,500 SCMs per candidate):
    Optimises (graph_type, graph_degrees) to:
      - lower unconfounded nulls from ~19% toward ~10%
      - lower obs-identifiable queries (raise materially MEC-ambiguous %)
      - keep every edge count in support well-balanced (zero holes, no 25% FC spike)
      - keep M2/M3/M5 (5e) and Fig. 4 (7e) strongly supported and filter draws fast.

  Stage B (Context & Query Design Grid, N=10,000 designs per candidate):
    Optimises (k_max, p_k0, p_geom, qry_groups, qry_type_probs,
               n_ctx_range, n_obs_min, dirichlet_alpha_range) to:
      - make all 6 query-group buckets (unseen K=0,1,2,3,4 and seen T) nearly uniform (~16.7% each)
      - even out interventional rows/regime across K=1..5 (curbing bloated K=1,2 regimes
        while keeping AL 3-50 rows and n_obs ~ 64 well-covered).

  Stage C (End-to-End Verification, N=2,500 tasks):
    Runs full 5-part diagnostic on the winning config and renders the 9-panel
    dashboard + side-by-side comparison vs previous broad prior & P0.
"""

from __future__ import annotations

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

from benchmarks.check_finetune_prior import cached_mec  # noqa: E402
from benchmarks.common import project_cov_to_dag  # noqa: E402
from benchmarks.diagnose_broad_prior import (  # noqa: E402
    plot_dashboard,
    run_full_diagnostic,
    summarise_one,
)
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    sample_design,
    sample_graph,
)
from CITNP.datasets.scm_filter import FILTER_COUNTS, SCMFilter, draw_filtered  # noqa: E402
from CITNP.evaluation.oracle import LinearSCM  # noqa: E402
from CITNP.prior_diagnostics.linear_gaussian import LinearGaussianSCM  # noqa: E402


# --------------------------------------------------------------------------- #
# STAGE A: GRAPH PRIOR GRID SEARCH
# --------------------------------------------------------------------------- #
def stage_a_graph_grid(base_cfg, n_scms: int = 1200) -> pd.DataFrame:
    prior = LinearGaussianPrior.from_config(base_cfg)
    flt = SCMFilter.from_mapping(base_cfg.scm_filter)

    candidates = [
        ("G0: Current broad (6ER+SF+FC, 3-9)", ["ER"]*6 + ["SF", "FC"], [3, 4, 5, 6, 7, 8, 9]),
        ("G1: Drop 3e (6ER+SF+FC, 4-9)", ["ER"]*6 + ["SF", "FC"], [4, 5, 6, 7, 8, 9]),
        ("G2: 5-9e + SF + FC (6ER+SF+FC, 5-9)", ["ER"]*6 + ["SF", "FC"], [5, 6, 7, 8, 9]),
        ("G3: 5-9e + FC (7ER+FC, 5-9)", ["ER"]*7 + ["FC"], [5, 6, 7, 8, 9]),
        ("G4: 5-9e + SF7 + FC (5ER+SF+FC, 5-9)", ["ER"]*5 + ["SF", "FC"], [5, 6, 7, 8, 9]),
        ("G5: 4-9e ER+ER_CC (3ER+3ER_CC+SF+FC, 4-9)", ["ER"]*3 + ["ER_CC"]*3 + ["SF", "FC"], [4, 5, 6, 7, 8, 9]),
        ("G6: 5-9e ER+ER_CC (4ER+3ER_CC+FC, 5-9)", ["ER"]*4 + ["ER_CC"]*3 + ["FC"], [5, 6, 7, 8, 9]),
        ("G7: 4-9e weighted 5-8 (ER[4,5,5,6,6,7,7,8,9]+SF+FC)", ["ER"]*6 + ["SF", "FC"], [4, 5, 5, 6, 6, 7, 7, 8, 9]),
        ("G8: 5-9e weighted 5-8 (ER[5,5,6,6,7,7,8,9]+SF+FC)", ["ER"]*6 + ["SF", "FC"], [5, 5, 6, 6, 7, 7, 8, 9]),
        ("G9: 4-9e pure ER+FC (7ER+FC, 4-9)", ["ER"]*7 + ["FC"], [4, 5, 6, 7, 8, 9]),
    ]

    rows = []
    for idx, (name, gtypes, degs) in enumerate(candidates):
        cfg = dataclasses.replace(base_cfg, graph_type=gtypes, graph_degrees={5: degs})
        np.random.seed(1000 + idx)
        FILTER_COUNTS["tasks"] = 0
        FILTER_COUNTS["draws"] = 0
        FILTER_COUNTS["capped"] = 0

        unconf_null = 0
        weak_causal = 0
        strong_causal = 0
        conf_null = 0
        obs_ident = 0
        mec_mat_02 = 0
        mec_mat_05 = 0
        total_pairs = 0
        edge_counts = []
        mec_sizes = []

        for _ in range(n_scms):
            adj, _ = sample_graph(cfg, 5)
            adj = adj.astype(int)
            edge_counts.append(int(adj.sum()))
            drawn = draw_filtered(adj, prior, flt)
            B, s2 = drawn["B"], drawn["s2"]
            scm = LinearSCM(B, s2)
            lg = LinearGaussianSCM(B=B, omega=s2, c=np.zeros(5))
            _, Sigma = lg.moments()
            sd_obs = np.sqrt(np.diag(Sigma))

            mec_dags = cached_mec(adj)
            mec_sizes.append(len(mec_dags))
            rivals = []
            for gm in mec_dags:
                if np.array_equal(gm, adj):
                    continue
                Bp, s2p = project_cov_to_dag(Sigma, gm)
                rivals.append(LinearSCM(Bp, s2p))

            # Sample 1 random treatment T and evaluate all 4 outcomes Y != T
            T = int(np.random.randint(5))
            for Y in range(5):
                if Y == T:
                    continue
                total_pairs += 1
                sl, vr = scm.do_dist(T, Y)
                sd = float(np.sqrt(max(vr, 1e-12)))
                _, c_sl, c_vr = lg.conditional_line(T, Y)
                w2_obs = float(
                    np.sqrt((sl - c_sl) ** 2 * Sigma[T, T] + (sd - np.sqrt(max(c_vr, 1e-12))) ** 2)
                    / sd_obs[Y]
                )
                max_w2 = 0.0
                n_wrong = 0
                for rscm in rivals:
                    slp, vrp = rscm.do_dist(T, Y)
                    w2p = float(
                        np.sqrt((sl - slp) ** 2 * Sigma[T, T] + (sd - np.sqrt(max(vrp, 1e-12))) ** 2)
                        / sd_obs[Y]
                    )
                    if w2p > 1e-6:
                        n_wrong += 1
                    if w2p > max_w2:
                        max_w2 = w2p

                if n_wrong == 0:
                    obs_ident += 1
                if max_w2 >= 0.2:
                    mec_mat_02 += 1
                if max_w2 >= 0.5:
                    mec_mat_05 += 1

                if abs(sl) > 1e-6:
                    if abs(3.0 * sl) / sd >= 1.0:
                        strong_causal += 1
                    else:
                        weak_causal += 1
                else:
                    if w2_obs >= 0.2:
                        conf_null += 1
                    else:
                        unconf_null += 1

        ec = np.array(edge_counts)
        rows.append(
            dict(
                name=name,
                mean_e=float(ec.mean()),
                e4=float((ec == 4).mean()),
                e5=float((ec == 5).mean()),
                e6=float((ec == 6).mean()),
                e7=float((ec == 7).mean()),
                e10=float((ec == 10).mean()),
                unconf_null=unconf_null / total_pairs,
                weak_causal=weak_causal / total_pairs,
                strong_causal=strong_causal / total_pairs,
                conf_null=conf_null / total_pairs,
                obs_ident=obs_ident / total_pairs,
                mec_mat_02=mec_mat_02 / total_pairs,
                mec_mat_05=mec_mat_05 / total_pairs,
                draws=FILTER_COUNTS["draws"] / max(FILTER_COUNTS["tasks"], 1),
            )
        )
    df = pd.DataFrame(rows)
    return df


# --------------------------------------------------------------------------- #
# STAGE B: CONTEXT & QUERY DESIGN GRID SEARCH
# --------------------------------------------------------------------------- #
def stage_b_design_grid(base_cfg, n_draws: int = 8000) -> pd.DataFrame:
    # 1. Sweep (k_max, p_k0, p_geom, qry_groups, qry_type_probs) for uniform 6-bucket mix
    # 2. Sweep (n_ctx_range, n_obs_min, dirichlet_alpha_range) for even K1..K5 row counts
    rows = []
    design_grid = [
        # (label, k_max, p_k0, p_geom, qry_groups, qry_type_probs, n_ctx_range, n_obs_min, dir_alpha)
        ("D0: Prev k5 (G12, 15/85, ctx64-360)", 5, 0.10, 0.0, [1, 2], (0.15, 0.85, 0.0), (64, 360), 48, (0.3, 5.0)),
        ("D1: G1, 5/95, p_k0=0.16, ctx64-240", 5, 0.16, 0.0, [1], (0.05, 0.95, 0.0), (64, 240), 48, (0.3, 5.0)),
        ("D2: G1, 5/95, p_k0=0.16, ctx64-220", 5, 0.16, 0.0, [1], (0.05, 0.95, 0.0), (64, 220), 48, (0.4, 5.0)),
        ("D3: G1, 5/95, p_k0=0.15, p_geom=0.05, ctx64-240", 5, 0.15, 0.05, [1], (0.05, 0.95, 0.0), (64, 240), 48, (0.3, 5.0)),
        ("D4: G1, 3/97, p_k0=0.16, p_geom=0.0, ctx64-240", 5, 0.16, 0.0, [1], (0.03, 0.97, 0.0), (64, 240), 48, (0.3, 5.0)),
        ("D5: G1, 5/95, p_k0=0.16, ctx64-200, nobs48", 5, 0.16, 0.0, [1], (0.05, 0.95, 0.0), (64, 200), 48, (0.3, 5.0)),
        ("D6: G12, 5/95, p_k0=0.15, p_geom=-0.10, ctx64-240", 5, 0.15, -0.10, [1, 2], (0.05, 0.95, 0.0), (64, 240), 48, (0.3, 5.0)),
        ("D7: G1, 2/98, p_k0=0.17, p_geom=0.0, ctx80-240, nobs56", 5, 0.17, 0.0, [1], (0.02, 0.98, 0.0), (80, 240), 56, (0.3, 5.0)),
        ("D8: G1, 5/95, p_k0=0.15, p_geom=-0.08, ctx64-240, nobs56", 5, 0.15, -0.08, [1], (0.05, 0.95, 0.0), (64, 240), 56, (0.3, 5.0)),
        ("D9: G1, 0/100, p_k0=0.17, p_geom=0.0, ctx64-240, nobs56", 5, 0.17, 0.0, [1], (0.0, 1.0, 0.0), (64, 240), 56, (0.3, 5.0)),
    ]

    for idx, (lbl, kmax, pk0, pg, qg, qtp, nctx, nobs_m, da) in enumerate(design_grid):
        cfg = dataclasses.replace(
            base_cfg,
            k_max=kmax,
            p_k0=pk0,
            p_geom=pg,
            qry_groups=qg,
            qry_type_probs=qtp,
            n_ctx_range=nctx,
            n_obs_min=nobs_m,
            dirichlet_alpha_range=da,
            p_wide_do=1.0,
            wide_do_range=(4.0, 6.0),
            heldout_treatment_prob=0.0,
        )
        np.random.seed(2000 + idx)
        cats = {f"unseen_K{k}": 0 for k in range(5)}
        cats["seen_T"] = 0
        seen_by_k = {k: 0 for k in range(1, 6)}
        int_by_k: dict[int, list[int]] = {k: [] for k in range(1, 6)}
        nobs_list = []

        for _ in range(n_draws):
            d = sample_design(cfg, 5)
            nobs_list.append(d.regime_sizes[0])
            seen_nodes = {t[0] for t in d.regime_targets if t}
            K = len(seen_nodes)
            for rs in d.regime_sizes[1:]:
                int_by_k[K].append(rs)
            for gt, t in zip(d.group_types, d.group_treatments):
                if gt == "seen":
                    cats["seen_T"] += 1
                    seen_by_k[K] += 1
                else:
                    ko = len(seen_nodes - {t})
                    cats[f"unseen_K{ko}"] += 1

        tot = sum(cats.values())
        probs = np.array([cats[k] / tot for k in ("unseen_K0", "unseen_K1", "unseen_K2", "unseen_K3", "unseen_K4", "seen_T")])
        unif_l1 = float(np.abs(probs - 1.0 / 6.0).sum())
        max_dev = float(np.abs(probs - 1.0 / 6.0).max())
        meds = {k: float(np.median(int_by_k[k])) for k in range(1, 6)}
        q90_k1 = float(np.quantile(int_by_k[1], 0.90))
        q50_ratio = meds[1] / max(meds[4], 1.0)
        rows.append(
            dict(
                name=lbl,
                K0=probs[0],
                K1=probs[1],
                K2=probs[2],
                K3=probs[3],
                K4=probs[4],
                seen=probs[5],
                seen_k1_4=sum(seen_by_k[k] for k in range(1, 5)) / tot,
                unif_L1=unif_l1,
                max_dev=max_dev,
                med_nobs=float(np.median(nobs_list)),
                med_K1=meds[1],
                med_K2=meds[2],
                med_K3=meds[3],
                med_K4=meds[4],
                med_K5=meds[5],
                q90_K1=q90_k1,
                K1_K4_ratio=q50_ratio,
            )
        )
    return pd.DataFrame(rows)


def stage_c_verify_and_plot(base, out_dir: Path, n_tasks: int = 2500) -> None:
    opt_cfg = dataclasses.replace(
        base,
        graph_type=["ER", "ER", "ER", "ER", "ER", "SF", "FC"],
        graph_degrees={5: [5, 6, 7, 8, 9]},
        k_max=5,
        p_k0=0.16,
        p_geom=0.0,
        n_ctx_range=(64, 240),
        n_obs_min=48,
        dirichlet_alpha_range=(0.3, 5.0),
        p_wide_do=1.0,
        wide_do_range=(4.0, 6.0),
        qry_groups=[1],
        qry_type_probs=(0.05, 0.95, 0.0),
        heldout_treatment_prob=0.0,
    )

    res = run_full_diagnostic(opt_cfg, n_tasks, seed=20261229)
    s = summarise_one("Optimized Broad (G4+D1)", res)
    pd.DataFrame([s]).to_csv(out_dir / "optimized_broad_prior_summary.csv", index=False)
    print("=== Optimized Broad Prior Full Diagnostic (N=2,500 tasks) ===")
    for k, v in s.items():
        print(f"  {k:30s}: {v:.4f}" if isinstance(v, float) else f"  {k:30s}: {v}")

    print("\n=== Context Row-Count Quantiles by K ===")
    for k in range(0, 6):
        obs_arr = np.array(res["obs_sizes_by_k"][k])
        oq = np.quantile(obs_arr, [0.1, 0.25, 0.5, 0.75, 0.9])
        if k == 0:
            print(f"  K={k}: n_obs q10/25/50/75/90 = {oq[0]:.0f}/{oq[1]:.0f}/{oq[2]:.0f}/{oq[3]:.0f}/{oq[4]:.0f}")
        else:
            int_arr = np.array(res["int_sizes_by_k"][k])
            iq = np.quantile(int_arr, [0.1, 0.25, 0.5, 0.75, 0.9])
            print(f"  K={k}: n_obs med={oq[2]:.0f} (q10-90: {oq[0]:.0f}-{oq[4]:.0f}) | int_rows q10/25/50/75/90 = {iq[0]:.0f}/{iq[1]:.0f}/{iq[2]:.0f}/{iq[3]:.0f}/{iq[4]:.0f}")

    t, g, pr = res["tasks"], res["groups"], res["pairs"]
    fig, axes = plt.subplots(3, 3, figsize=(18.0, 14.0), dpi=160)

    # 1. Edge count distribution
    ax = axes[0, 0]
    e_grid = np.arange(3, 11)
    ec = np.array([(t["n_edges"] == e).mean() * 100.0 for e in e_grid])
    bars = ax.bar(e_grid, ec, color="#4292c6", edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, ec):
        if v > 0.5:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(e_grid)
    ax.set_ylim(0, max(ec) * 1.22)
    ax.set_xlabel("Number of edges in D=5 DAG")
    ax.set_ylabel("Share of tasks (%)")
    ax.set_title("1. Graph Prior Edge Counts (5ER+SF+FC, 5-9e -> 4..10e)")
    ax.grid(True, axis="y", alpha=0.25)

    # 2. Target Query Signal Composition
    ax = axes[0, 1]
    sig_cats = [
        ("Causal\n(SNR@psi=3 >= 1)", float((pr["has_effect"] & (pr["snr_psi3"] >= 1.0)).mean()) * 100, "#1f77b4"),
        ("Causal\n(weak < 1)", float((pr["has_effect"] & (pr["snr_psi3"] < 1.0)).mean()) * 100, "#9ecae1"),
        ("Confounded\nnull (W2>=0.2)", float((~pr["has_effect"] & (pr["w2_obs_do"] >= 0.2)).mean()) * 100, "#ff7f0e"),
        ("Unconf.\nnull", float((~pr["has_effect"] & (pr["w2_obs_do"] < 0.2)).mean()) * 100, "#cccccc"),
    ]
    bars = ax.bar(range(len(sig_cats)), [c[1] for c in sig_cats], color=[c[2] for c in sig_cats], edgecolor="#222222", lw=0.8)
    for b, (_, v, _) in zip(bars, sig_cats):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(sig_cats)))
    ax.set_xticklabels([c[0] for c in sig_cats], fontsize=8.2)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Share of all (T, Y) query pairs (%)")
    ax.set_title("2. Target Query Signal (Unconf. Null Reduced to ~10%)")
    ax.grid(True, axis="y", alpha=0.25)

    # 3. Obs-Unidentifiable Queries
    ax = axes[0, 2]
    w2_bins = np.linspace(0, 2.0, 26)
    ax.hist(np.clip(pr["max_w2"], 0, 2.0), bins=w2_bins, density=True, color="#2ca02c", alpha=0.65, edgecolor="#1b5e20")
    p_mat02 = pr["is_mec_mat"].mean() * 100.0
    p_mat05 = (pr["max_w2"] >= 0.5).mean() * 100.0
    p_ident = (~pr["is_mec_ambig"]).mean() * 100.0
    p_ambig = pr["is_mec_ambig"].mean() * 100.0
    ax.axvline(0.2, color="#d62728", ls="--", lw=1.6, label=f"Materially MEC-ambig (W2/sd >= 0.2): {p_mat02:.1f}%")
    ax.axvline(0.5, color="#9467bd", ls=":", lw=1.6, label=f"Large MEC gap (W2/sd >= 0.5): {p_mat05:.1f}%")
    ax.annotate(f"Obs-identifiable\n(W2=0): {p_ident:.1f}%", xy=(0.04, 2.8), xytext=(0.45, 3.1),
                arrowprops=dict(arrowstyle="->", color="#222222"), fontsize=8.2, fontweight="bold")
    ax.set_xlabel("Max MEC-rival discrepancy W2 / sd(Y)")
    ax.set_ylabel("Density")
    ax.set_title(f"3. Obs-Unidentifiable Queries (MEC-ambig: {p_ambig:.1f}%)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, alpha=0.25)

    # 4. Query-Group Mix (Uniform 6 buckets!)
    ax = axes[1, 0]
    g_order = [
        ("unseen_K0", "Unseen\nK=0 (obs)", "#d62728"),
        ("unseen_K1", "Unseen\nK=1", "#ff9896"),
        ("unseen_K2", "Unseen\nK=2", "#9ecae1"),
        ("unseen_K3", "Unseen\nK=3", "#4292c6"),
        ("unseen_K4", "Unseen\nK=4", "#08519c"),
        ("seen_T", "Seen T\n(do(T))", "#7f7f7f"),
    ]
    g_vals = [float((g["gcat"] == k).mean()) * 100.0 for k, _, _ in g_order]
    bars = ax.bar(range(6), g_vals, color=[c for _, _, c in g_order], edgecolor="#222222", lw=0.8)
    ax.axhline(100.0 / 6.0, color="#111111", ls="--", lw=1.3, label="Exact uniform (16.7%)")
    for b, v in zip(bars, g_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(6))
    ax.set_xticklabels([lbl for _, lbl, _ in g_order], fontsize=8.0)
    ax.set_ylim(0, 27)
    ax.set_ylabel("Share of ALL query groups (%)")
    ax.set_title("4. Nearly Uniform 6-Bucket Query-Group Mix")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # 5. Interventional Regime Sizes by K
    ax = axes[1, 1]
    ks = [1, 2, 3, 4, 5]
    bp = ax.boxplot([res["int_sizes_by_k"][k] for k in ks], positions=ks, widths=0.55, showfliers=False,
                    patch_artist=True, medianprops=dict(color="#111111", lw=1.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#6baed6")
        patch.set_alpha(0.78)
    ax.axhspan(3, 15, color="#ff7f0e", alpha=0.14, label="Early AL (3-15 rows)")
    ax.axhline(40, color="#d62728", ls="--", lw=1.4, label="17-regime eval (40 rows)")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlabel("Number of interventional regimes K in context")
    ax.set_ylabel("Rows per interventional regime")
    ax.set_title("5. Interventional Regime Sizes by K (n_ctx in [64, 240])")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # 6. Observational Rows by K
    ax = axes[1, 2]
    ks_o = [0, 1, 2, 3, 4, 5]
    bp2 = ax.boxplot([res["obs_sizes_by_k"][k] for k in ks_o], positions=ks_o, widths=0.55, showfliers=False,
                     patch_artist=True, medianprops=dict(color="#111111", lw=1.8))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#a1d99b")
        patch.set_alpha(0.78)
    ax.axhline(64, color="#d62728", ls="--", lw=1.5, label="AL initial n_obs = 64")
    ax.set_xticks(ks_o)
    ax.set_xticklabels([f"K={k}" for k in ks_o])
    ax.set_xlabel("Number of interventional regimes K in context")
    ax.set_ylabel("Observational rows (n_obs)")
    ax.set_title("6. Observational Rows by K (n_obs_min = 48)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # 7. Non-T Structural Identification Rate vs K_other
    ax = axes[2, 0]
    u_mat = pr[pr["unseen_T"] & pr["is_mec_mat"]]
    ks_u = [0, 1, 2, 3, 4]
    st_specs = [
        ("strong_E_ge3", "Resolved by non-T (E >= 3 nats)", "#2ca02c"),
        ("weak_E_0_3", "Weak non-T signal (0 < E < 3)", "#ff7f0e"),
        ("unident_E0", "Still unidentifiable (E = 0)", "#d62728"),
        ("no_int_regimes", "No int. regimes (K=0)", "#999999"),
    ]
    btm = np.zeros(len(ks_u))
    for sk, slbl, scol in st_specs:
        vals = np.array([
            float((u_mat[u_mat["k_other"] == k]["orient_status"] == sk).mean()) * 100.0
            if len(u_mat[u_mat["k_other"] == k]) else 0.0
            for k in ks_u
        ])
        ax.bar(ks_u, vals, bottom=btm, width=0.58, color=scol, edgecolor="white", lw=0.7, label=slbl)
        for xi, v, bt in zip(ks_u, vals, btm):
            if v >= 8.0:
                ax.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
        btm += vals
    ax.set_xticks(ks_u)
    ax.set_xticklabels([f"K_other={k}" for k in ks_u], fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of unseen-T MEC-ambiguous pairs (%)")
    ax.set_title("7. Non-T Structural Identification Rate vs K_other")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # 8. Outcome Noise sd(Y|do(T))
    ax = axes[2, 1]
    bins_sd = np.linspace(0, 3.0, 31)
    ax.hist(np.clip(pr["true_sd"], 0, 3.0), bins=bins_sd, density=True, color="#6baed6", edgecolor="#1f77b4", alpha=0.7)
    sd_med = pr["true_sd"].median()
    sd_le15 = (pr["true_sd"] <= 1.5).mean() * 100.0
    ax.axvline(sd_med, color="#1f77b4", lw=1.8, label=f"Median sd = {sd_med:.2f}")
    ax.axvline(1.5, color="#d62728", ls="--", lw=1.5, label=f"sd <= 1.5: {sd_le15:.1f}%")
    ax.set_xlabel("Outcome noise sd(Y | do(T))")
    ax.set_ylabel("Density")
    ax.set_title("8. Target Query Noise Distribution (IW a0=0.75 Filtered)")
    ax.legend(fontsize=8.2)
    ax.grid(True, alpha=0.25)

    # 9. Pure Uniform Intervention Magnitude
    ax = axes[2, 2]
    bins_do = np.linspace(0, 6.5, 27)
    p_le1 = (res["do_abs"] <= 1.0).mean() * 100.0
    p_ge3 = (res["do_abs"] >= 3.0).mean() * 100.0
    ax.hist(res["do_abs"], bins=bins_do, density=True, color="#9467bd", alpha=0.65, edgecolor="#4a1486",
            label=f"Uniform U[-w, w], w in [4, 6]\n(|do|<=1: {p_le1:.1f}%, |do|>=3: {p_ge3:.1f}%)")
    ax.plot([0, 6, 6, 6.5], [1 / 6, 1 / 6, 0, 0], "k--", lw=1.6, label="Eval / AL U[-6, 6]")
    ax.axvspan(2.0, 5.0, color="#2ca02c", alpha=0.10, label="Query range psi in [2, 5]")
    ax.set_xlabel("Intervention magnitude |do(X_j)|")
    ax.set_ylabel("Density")
    ax.set_title("9. Pure Uniform Intervention Scale (No Pile-Up Near 0)")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Optimized Broad Training Prior (5ER+SF+FC [5..9e], Uniform K in {0..5}, G=1, n_ctx [64,240], U[-w,w] w in [4,6], N=2,500)",
        fontsize=12.0,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = out_dir / "optimized_broad_prior_diagnostics.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path("/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_broad.yaml")

    if not args.verify_only:
        print("=== STAGE A: Graph Prior Grid Search (N=1,200 SCMs each) ===", flush=True)
        t0 = time.time()
        gdf = stage_a_graph_grid(base, n_scms=1200)
        gdf.to_csv(out_dir / "grid_stage_a_graphs.csv", index=False)
        print(gdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"(Stage A done in {time.time() - t0:.1f}s)\n", flush=True)

        print("=== STAGE B: Context & Query Design Grid Search (N=8,000 draws each) ===", flush=True)
        t1 = time.time()
        ddf = stage_b_design_grid(base, n_draws=8000)
        ddf.to_csv(out_dir / "grid_stage_b_designs.csv", index=False)
        print(ddf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"(Stage B done in {time.time() - t1:.1f}s)\n", flush=True)

    stage_c_verify_and_plot(base, out_dir, n_tasks=2500)


if __name__ == "__main__":
    main()
