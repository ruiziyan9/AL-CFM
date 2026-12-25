"""Comprehensive diagnostic suite for `oracle_d5_iw_a075_sc_filter_broad.yaml`
(plus side-by-side comparison of k_max=4 vs k_max=5 with qry_type_probs=[0.15,0.85,0.0]).

Reports and visualises:
  1. Meaningful-signal target queries (sd(Y|do(T)), causal SNR |slope|/sd,
     question classes, non-zero vs confounded-null vs trivial-null).
  2. Observationally unidentifiable (MEC-ambiguous) target queries (W2/sd
     distribution, n_wrong_rivals, MEC size).
  3. Mixed-context distributions: K (number of interventional regimes),
     n_obs by K, interventional rows per regime by K (boxplots + quantiles),
     and |do(X_j)| magnitude.
  4. Tasks needing non-T interventions to resolve structure: unseen-T &
     MEC-ambiguous pairs broken down by K_other and exact population
     orientation evidence E(M* vs M') (E=0 unidentifiable vs 0<E<3 noisy vs
     E>=3 nats strongly resolved!).
  5. Graph prior diversity (edge counts 3..10, zero holes, MEC sizes, and
     typicality of M2/M3/M5/Fig.4 vs old P0 prior) + filter draws/SCM.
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

from benchmarks.check_finetune_prior import (  # noqa: E402
    _orientation_evidence_vs_rival,
    cached_mec,
)
from benchmarks.common import project_cov_to_dag  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    SOURCE_ADHOC,
    MixedRegimeConfig,
    generate_task,
    make_key,
)
from CITNP.datasets.scm_filter import FILTER_COUNTS  # noqa: E402
from CITNP.evaluation.oracle import LinearSCM  # noqa: E402
from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug  # noqa: E402
from CITNP.prior_diagnostics.stats import DIFFER_CLASSES, question_class  # noqa: E402


def run_full_diagnostic(cfg: MixedRegimeConfig, n_tasks: int, seed: int) -> dict:
    FILTER_COUNTS["tasks"] = 0
    FILTER_COUNTS["draws"] = 0
    FILTER_COUNTS["capped"] = 0

    t0 = time.time()
    task_rows = []
    group_rows = []
    pair_rows = []
    int_sizes_by_k: dict[int, list[int]] = {k: [] for k in range(1, 6)}
    obs_sizes_by_k: dict[int, list[int]] = {k: [] for k in range(0, 6)}
    all_do_abs = []

    for i in range(n_tasks):
        key = make_key(SOURCE_ADHOC, 0, seed, i)
        task, debug = generate_task(cfg, key, num_variables=5, return_debug=True)
        lg_scm = scm_from_debug(debug)
        scm = LinearSCM(lg_scm.B.copy(), lg_scm.omega.copy())
        adj = task.graph.astype(int)
        D = adj.shape[0]
        n_edges = int(adj.sum())
        _, Sigma = lg_scm.moments()
        sd_obs = np.sqrt(np.diag(Sigma))

        mec_dags = cached_mec(adj)
        mec_size = len(mec_dags)
        rival_scms = []
        for g_m in mec_dags:
            if np.array_equal(g_m, adj):
                continue
            Bp, s2p = project_cov_to_dag(Sigma, g_m)
            rival_scms.append(LinearSCM(Bp, s2p))

        ctx_x, ctx_int = task.ctx_x, task.ctx_int
        is_obs = ~ctx_int.any(axis=1)
        n_obs = int(is_obs.sum())
        int_counts = {j: int(ctx_int[:, j].sum()) for j in range(D)}
        seen_nodes = {j for j, c in int_counts.items() if c > 0}
        K = len(seen_nodes)
        obs_sizes_by_k[K].append(n_obs)
        for j in seen_nodes:
            int_sizes_by_k[K].append(int_counts[j])
        if ctx_int.any():
            all_do_abs.append(np.abs(ctx_x[ctx_int]).astype(np.float32))

        qry_int = task.qry_int
        qry_treatments = []
        seen_t = set()
        for r in range(qry_int.shape[0]):
            idx = np.where(qry_int[r])[0]
            if len(idx) == 1 and int(idx[0]) not in seen_t:
                seen_t.add(int(idx[0]))
                qry_treatments.append(int(idx[0]))

        task_rows.append(
            dict(
                task=i,
                graph_type=str(task.meta.get("graph_type", "")),
                n_edges=n_edges,
                mec_size=mec_size,
                n_ctx=int(ctx_x.shape[0]),
                n_obs=n_obs,
                K=K,
                n_groups=len(qry_treatments),
            )
        )

        for g_idx, T in enumerate(qry_treatments):
            unseen_T = T not in seen_nodes
            other_seen = [j for j in seen_nodes if j != T]
            k_other = len(other_seen)
            gcat = "seen_T" if not unseen_T else f"unseen_K{k_other}"

            rival_E = (
                [
                    _orientation_evidence_vs_rival(scm, rscm, ctx_x, ctx_int, T)
                    for rscm in rival_scms
                ]
                if (unseen_T and k_other >= 1 and rival_scms)
                else [0.0] * len(rival_scms)
            )

            group_rows.append(
                dict(
                    task=i,
                    group=g_idx,
                    K=K,
                    unseen_T=unseen_T,
                    k_other=k_other,
                    gcat=gcat,
                    n_obs=n_obs,
                )
            )

            for Y in range(D):
                if Y == T:
                    continue
                t_slope, t_var = scm.do_dist(T, Y)
                t_sd = float(np.sqrt(max(t_var, 1e-12)))
                _, c_slope, c_var = lg_scm.conditional_line(T, Y)
                w2_obs_do = float(
                    np.sqrt(
                        (t_slope - c_slope) ** 2 * Sigma[T, T]
                        + (t_sd - np.sqrt(max(c_var, 1e-12))) ** 2
                    )
                    / sd_obs[Y]
                )
                qcls = question_class(adj, T, Y)
                is_differ = qcls in DIFFER_CLASSES

                max_w2 = 0.0
                n_wrong_rivals = 0
                worst_mat_E = np.inf
                has_mat_rival = False
                for rscm, E_val in zip(rival_scms, rival_E):
                    sl_p, var_p = rscm.do_dist(T, Y)
                    w2p = float(
                        np.sqrt(
                            (t_slope - sl_p) ** 2 * Sigma[T, T]
                            + (t_sd - np.sqrt(max(var_p, 1e-12))) ** 2
                        )
                        / sd_obs[Y]
                    )
                    if w2p > 1e-6:
                        n_wrong_rivals += 1
                    if w2p > max_w2:
                        max_w2 = w2p
                    if w2p >= 0.2:
                        has_mat_rival = True
                        if E_val < worst_mat_E:
                            worst_mat_E = E_val

                if not has_mat_rival:
                    worst_mat_E = np.nan

                # Classification of query signal
                has_effect = abs(t_slope) > 1e-6
                snr_unit = abs(t_slope) / max(t_sd, 1e-8)
                snr_psi3 = abs(3.0 * t_slope) / max(t_sd, 1e-8)
                # Orientation status for unseen-T materially MEC-ambiguous pairs
                if not has_mat_rival:
                    orient_status = "obs_identifiable"
                elif not unseen_T:
                    orient_status = "direct_do_T"
                elif k_other == 0:
                    orient_status = "no_int_regimes"
                elif worst_mat_E <= 1e-6:
                    orient_status = "unident_E0"
                elif worst_mat_E < 3.0:
                    orient_status = "weak_E_0_3"
                else:
                    orient_status = "strong_E_ge3"

                pair_rows.append(
                    dict(
                        task=i,
                        group=g_idx,
                        n_edges=n_edges,
                        mec_size=mec_size,
                        K=K,
                        unseen_T=unseen_T,
                        k_other=k_other,
                        qcls=qcls,
                        is_differ=is_differ,
                        has_effect=has_effect,
                        true_slope=float(t_slope),
                        true_sd=t_sd,
                        snr_unit=snr_unit,
                        snr_psi3=snr_psi3,
                        w2_obs_do=w2_obs_do,
                        n_wrong_rivals=n_wrong_rivals,
                        max_w2=max_w2,
                        is_mec_ambig=n_wrong_rivals > 0,
                        is_mec_mat=has_mat_rival,
                        worst_mat_E=worst_mat_E,
                        orient_status=orient_status,
                    )
                )

    elapsed = time.time() - t0
    return dict(
        tasks=pd.DataFrame(task_rows),
        groups=pd.DataFrame(group_rows),
        pairs=pd.DataFrame(pair_rows),
        int_sizes_by_k=int_sizes_by_k,
        obs_sizes_by_k=obs_sizes_by_k,
        do_abs=np.concatenate(all_do_abs) if all_do_abs else np.array([]),
        draws_per_scm=FILTER_COUNTS["draws"] / max(FILTER_COUNTS["tasks"], 1),
        capped_frac=FILTER_COUNTS["capped"] / max(FILTER_COUNTS["tasks"], 1),
        seconds=elapsed,
    )


def summarise_one(name: str, res: dict) -> dict:
    t, g, pr = res["tasks"], res["groups"], res["pairs"]
    eff = pr[pr["has_effect"]]
    u_mec = pr[pr["unseen_T"] & pr["is_mec_mat"]]
    u_mec_k1p = pr[pr["unseen_T"] & pr["is_mec_mat"] & (pr["k_other"] >= 1)]
    u_mec_k2p = pr[pr["unseen_T"] & pr["is_mec_mat"] & (pr["k_other"] >= 2)]
    return dict(
        prior=name,
        mean_edges=float(t["n_edges"].mean()),
        med_mec_size=float(t["mec_size"].median()),
        draws_per_scm=res["draws_per_scm"],
        # 1. Meaningful signal queries
        pair_sd_med=float(pr["true_sd"].median()),
        pair_sd_le_15=float((pr["true_sd"] <= 1.5).mean()),
        pair_has_effect=float(pr["has_effect"].mean()),
        pair_confounded_null=float((~pr["has_effect"] & (pr["w2_obs_do"] >= 0.2)).mean()),
        pair_meaningful_signal=float(((pr["has_effect"] & (pr["snr_psi3"] >= 0.5)) | (~pr["has_effect"] & (pr["w2_obs_do"] >= 0.2))).mean()),
        eff_snr_unit_med=float(eff["snr_unit"].median()),
        eff_snr_psi3_med=float(eff["snr_psi3"].median()),
        # 2. Observationally unidentifiable (AL useful)
        pair_mec_any=float(pr["is_mec_ambig"].mean()),
        pair_mec_mat_02=float(pr["is_mec_mat"].mean()),
        pair_mec_mat_05=float((pr["max_w2"] >= 0.5).mean()),
        pair_obs_differs_do=float((pr["w2_obs_do"] >= 0.2).mean()),
        # 3. Context & query group mix
        task_K0=float((t["K"] == 0).mean()),
        task_K1=float((t["K"] == 1).mean()),
        task_K2=float((t["K"] == 2).mean()),
        task_K3=float((t["K"] == 3).mean()),
        task_K4=float((t["K"] == 4).mean()),
        task_K5=float((t["K"] == 5).mean()),
        grp_seen=float((~g["unseen_T"]).mean()),
        grp_unseen_K0=float((g["gcat"] == "unseen_K0").mean()),
        grp_unseen_K1=float((g["gcat"] == "unseen_K1").mean()),
        grp_unseen_K2p=float((g["unseen_T"] & (g["k_other"] >= 2)).mean()),
        grp_unseen_K3p=float((g["unseen_T"] & (g["k_other"] >= 3)).mean()),
        grp_unseen_K4=float((g["gcat"] == "unseen_K4").mean()),
        # 4. Non-T structural identification
        pair_need_nonT_all=float((pr["unseen_T"] & pr["is_mec_mat"]).mean()),
        pair_need_nonT_resolved_E3=float((pr["unseen_T"] & pr["is_mec_mat"] & (pr["worst_mat_E"] >= 3.0)).mean()),
        cond_u_mec_resolved_E3=float((u_mec["worst_mat_E"] >= 3.0).mean()) if len(u_mec) else np.nan,
        cond_u_mec_k1p_resolved_E3=float((u_mec_k1p["worst_mat_E"] >= 3.0).mean()) if len(u_mec_k1p) else np.nan,
        cond_u_mec_k2p_resolved_E3=float((u_mec_k2p["worst_mat_E"] >= 3.0).mean()) if len(u_mec_k2p) else np.nan,
        # Do values
        do_abs_le_1=float((res["do_abs"] <= 1.0).mean()),
        do_abs_ge_3=float((res["do_abs"] >= 3.0).mean()),
    )


def plot_dashboard(res_k4: dict, res_k5: dict, out_path: Path) -> None:
    """3x3 comprehensive diagnostic dashboard for the broad prior (showing k_max=5
    primary & k_max=4 comparison where helpful)."""
    t, g, pr = res_k5["tasks"], res_k5["groups"], res_k5["pairs"]

    fig, axes = plt.subplots(3, 3, figsize=(18.0, 14.0), dpi=160)

    # 1. Edge count distribution (Graph prior diversity)
    ax = axes[0, 0]
    e_grid = np.arange(2, 11)
    ec = np.array([(t["n_edges"] == e).mean() * 100.0 for e in e_grid])
    bars = ax.bar(e_grid, ec, color="#4292c6", edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, ec):
        if v > 0.5:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(e_grid)
    ax.set_ylim(0, max(ec) * 1.22)
    ax.set_xlabel("Number of edges in D=5 DAG")
    ax.set_ylabel("Share of tasks (%)")
    ax.set_title("1. Graph Prior Edge-Count Distribution (Zero Holes)")
    ax.grid(True, axis="y", alpha=0.25)

    # 2. Target Query Signal Breakdown (Item 1)
    ax = axes[0, 1]
    sig_cats = [
        ("Causal\n(SNR@ψ=3 ≥ 1)", float((pr["has_effect"] & (pr["snr_psi3"] >= 1.0)).mean()) * 100, "#1f77b4"),
        ("Causal\n(weak < 1)", float((pr["has_effect"] & (pr["snr_psi3"] < 1.0)).mean()) * 100, "#9ecae1"),
        ("Confounded\nnull (W2≥0.2)", float((~pr["has_effect"] & (pr["w2_obs_do"] >= 0.2)).mean()) * 100, "#ff7f0e"),
        ("Unconf.\nnull", float((~pr["has_effect"] & (pr["w2_obs_do"] < 0.2)).mean()) * 100, "#cccccc"),
    ]
    bars = ax.bar(range(len(sig_cats)), [c[1] for c in sig_cats], color=[c[2] for c in sig_cats], edgecolor="#222222", lw=0.8)
    for b, (_, v, _) in zip(bars, sig_cats):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(range(len(sig_cats)))
    ax.set_xticklabels([c[0] for c in sig_cats], fontsize=8.0)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Share of all (T, Y) query pairs (%)")
    ax.set_title("2. Target Query Signal Composition (Meaningful vs. Null)")
    ax.grid(True, axis="y", alpha=0.25)

    # 3. Observational Unidentifiability / MEC Ambiguity (Item 2)
    ax = axes[0, 2]
    w2_bins = np.linspace(0, 2.0, 26)
    ax.hist(np.clip(pr["max_w2"], 0, 2.0), bins=w2_bins, density=True, color="#2ca02c", alpha=0.65, edgecolor="#1b5e20")
    ax.axvline(0.2, color="#d62728", ls="--", lw=1.6, label=f"W2/sd ≥ 0.2: {pr['is_mec_mat'].mean()*100:.1f}%")
    ax.axvline(0.5, color="#9467bd", ls=":", lw=1.6, label=f"W2/sd ≥ 0.5: {(pr['max_w2']>=0.5).mean()*100:.1f}%")
    ax.set_xlabel("Max MEC-rival query discrepancy W2 / sd(Y)")
    ax.set_ylabel("Density")
    ax.set_title(f"3. Obs-Unidentifiable Queries (Any MEC ambig: {pr['is_mec_ambig'].mean()*100:.1f}%)")
    ax.legend(fontsize=8.2)
    ax.grid(True, alpha=0.25)

    # 4. Context Regime Count K & Query Group Mix (k_max=4 vs k_max=5)
    ax = axes[1, 0]
    cats = [
        ("unseen_K0", "Unseen K=0 (obs)", "#d62728"),
        ("unseen_K1", "Unseen K=1", "#ff9896"),
        ("unseen_K2", "Unseen K=2", "#9ecae1"),
        ("unseen_K3", "Unseen K=3", "#4292c6"),
        ("unseen_K4", "Unseen K=4", "#08519c"),
        ("seen_T", "Seen T (do(T), incl K=5)", "#bdbdbd"),
    ]
    labels_cmp = ["k_max=4\n(25/75 seen/unseen)", "k_max=5\n(15/85 seen/unseen)"]
    for x_i, r in enumerate((res_k4, res_k5)):
        btm = 0.0
        for ck, lbl, col in cats:
            v = float((r["groups"]["gcat"] == ck).mean()) * 100.0
            ax.bar(x_i, v, bottom=btm, width=0.52, color=col, edgecolor="white", lw=0.8, label=lbl if x_i == 0 else None)
            if v >= 5.5:
                ax.text(x_i, btm + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8.2,
                        color="white" if ck in ("unseen_K3", "unseen_K4", "unseen_K0") else "#222222", fontweight="bold")
            btm += v
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels_cmp, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Share of ALL query groups (%)")
    ax.set_title("4. Query-Group Mix: k_max=4 vs. k_max=5")
    ax.legend(fontsize=7.4, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # 5. Rows per Interventional Regime by K (Item 3)
    ax = axes[1, 1]
    ks = [k for k in range(1, 6) if res_k5["int_sizes_by_k"][k]]
    data_int = [res_k5["int_sizes_by_k"][k] for k in ks]
    bp = ax.boxplot(data_int, positions=ks, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color="#111111", lw=1.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#6baed6")
        patch.set_alpha(0.75)
    ax.axhspan(3, 15, color="#ff7f0e", alpha=0.12, label="Early AL (3-15 rows)")
    ax.axhline(40, color="#d62728", ls="--", lw=1.4, label="17-regime eval (40)")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlabel("Number of interventional regimes K in context")
    ax.set_ylabel("Rows per interventional regime")
    ax.set_title("5. Interventional Regime Sizes by K (alpha ∈ [0.3, 5.0])")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # 6. Observational Rows n_obs by K (Item 3)
    ax = axes[1, 2]
    ks_obs = [k for k in range(0, 6) if res_k5["obs_sizes_by_k"][k]]
    data_obs = [res_k5["obs_sizes_by_k"][k] for k in ks_obs]
    bp2 = ax.boxplot(data_obs, positions=ks_obs, widths=0.55, showfliers=False, patch_artist=True,
                     medianprops=dict(color="#111111", lw=1.8))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#a1d99b")
        patch.set_alpha(0.75)
    ax.axhline(64, color="#d62728", ls="--", lw=1.5, label="AL initial n_obs = 64")
    ax.set_xticks(ks_obs)
    ax.set_xticklabels([f"K={k}" for k in ks_obs])
    ax.set_xlabel("Number of interventional regimes K in context")
    ax.set_ylabel("Observational rows (n_obs)")
    ax.set_title("6. Observational Rows by K (n_obs_min = 48)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # 7. Non-T Structural Identification Breakdown (Item 4)
    ax = axes[2, 0]
    u_mat = pr[pr["unseen_T"] & pr["is_mec_mat"]]
    ks_u = [0, 1, 2, 3, 4]
    st_specs = [
        ("strong_E_ge3", "Resolved by non-T (E ≥ 3 nats)", "#2ca02c"),
        ("weak_E_0_3", "Weak non-T signal (0 < E < 3)", "#ff7f0e"),
        ("unident_E0", "Still unidentifiable (E = 0)", "#d62728"),
        ("no_int_regimes", "No int. regimes (K=0)", "#999999"),
    ]
    btm = np.zeros(len(ks_u))
    for sk, slbl, scol in st_specs:
        vals = []
        for k in ks_u:
            subk = u_mat[u_mat["k_other"] == k]
            vals.append(float((subk["orient_status"] == sk).mean()) * 100.0 if len(subk) else 0.0)
        vals = np.array(vals)
        ax.bar(ks_u, vals, bottom=btm, width=0.58, color=scol, edgecolor="white", lw=0.7, label=slbl)
        for xi, v, bt in zip(ks_u, vals, btm):
            if v >= 8.0:
                ax.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
        btm += vals
    ax.set_xticks(ks_u)
    ax.set_xticklabels([f"K_other={k}" for k in ks_u], fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of unseen-T MEC-ambiguous pairs (%)")
    ax.set_title("7. Non-T Structural Identification Rate vs. K_other")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # 8. Target Query Noise sd(Y|do(T)) & Causal SNR (Item 1 & 5)
    ax = axes[2, 1]
    bins_sd = np.linspace(0, 3.0, 31)
    ax.hist(np.clip(pr["true_sd"], 0, 3.0), bins=bins_sd, density=True, color="#6baed6", edgecolor="#1f77b4", alpha=0.7)
    ax.axvline(pr["true_sd"].median(), color="#1f77b4", lw=1.8, label=f"Median sd = {pr['true_sd'].median():.2f}")
    ax.axvline(1.5, color="#d62728", ls="--", lw=1.5, label=f"sd ≤ 1.5: {(pr['true_sd']<=1.5).mean()*100:.1f}%")
    ax.set_xlabel("Outcome noise sd(Y | do(T))")
    ax.set_ylabel("Density")
    ax.set_title("8. Target Query Noise Distribution (IW α₀=0.75 Filtered)")
    ax.legend(fontsize=8.2)
    ax.grid(True, alpha=0.25)

    # 9. Context Intervention Magnitude |do(X_j)| (Item 5)
    ax = axes[2, 2]
    bins_do = np.linspace(0, 6.5, 27)
    ax.hist(res_k5["do_abs"], bins=bins_do, density=True, color="#9467bd", alpha=0.65, edgecolor="#4a1486",
            label=f"Uniform U[-w, w], w∈[4,6]\n(|do|≤1: {(res_k5['do_abs']<=1).mean()*100:.1f}%, |do|≥3: {(res_k5['do_abs']>=3).mean()*100:.1f}%)")
    ax.plot([0, 6, 6, 6.5], [1 / 6, 1 / 6, 0, 0], "k--", lw=1.6, label="Eval / AL U[-6, 6]")
    ax.axvspan(2.0, 5.0, color="#2ca02c", alpha=0.10, label="Query range ψ ∈ [2, 5]")
    ax.set_xlabel("Intervention magnitude |do(X_j)|")
    ax.set_ylabel("Density")
    ax.set_title("9. Pure Uniform Intervention Scale (No Pile-Up Near 0)")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Broad Training Prior Full Diagnostic (k_max=5, Uniform K∈{1..5}, Balanced 3-10e, Uniform do w∈[4,6], N=2,500 tasks)",
        fontsize=12.5,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


def main() -> None:
    out_dir = Path("/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_tasks = 2500

    cfg_k4 = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_broad.yaml")
    cfg_k5 = dataclasses.replace(
        cfg_k4,
        k_max=5,
        qry_type_probs=(0.15, 0.85, 0.0),
    )

    print(f"Running full diagnostic on k_max=4 (N={n_tasks})...", flush=True)
    res_k4 = run_full_diagnostic(cfg_k4, n_tasks, seed=20261227)
    print(f"  done in {res_k4['seconds']:.1f}s (draws/SCM={res_k4['draws_per_scm']:.0f})", flush=True)

    print(f"Running full diagnostic on k_max=5 + qry_type [0.15, 0.85, 0] (N={n_tasks})...", flush=True)
    res_k5 = run_full_diagnostic(cfg_k5, n_tasks, seed=20261327)
    print(f"  done in {res_k5['seconds']:.1f}s (draws/SCM={res_k5['draws_per_scm']:.0f})", flush=True)

    sdf = pd.DataFrame([
        summarise_one("Broad k_max=4 (25/75)", res_k4),
        summarise_one("Broad k_max=5 (15/85)", res_k5),
    ])
    sdf.to_csv(out_dir / "broad_prior_diagnostics_summary.csv", index=False)
    print("\n=== Broad Prior Full Diagnostics: k_max=4 vs k_max=5 ===")
    print(sdf.T.to_string(float_format=lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)))

    # Print per-K row count quantiles for k_max=5
    print("\n=== Context Row-Count Quantiles by K (k_max=5) ===")
    for k in range(0, 6):
        obs_arr = np.array(res_k5["obs_sizes_by_k"][k])
        oq = np.quantile(obs_arr, [0.1, 0.25, 0.5, 0.75, 0.9])
        if k == 0:
            print(f"  K={k}: n_obs q10/25/50/75/90 = {oq[0]:.0f}/{oq[1]:.0f}/{oq[2]:.0f}/{oq[3]:.0f}/{oq[4]:.0f}")
        else:
            int_arr = np.array(res_k5["int_sizes_by_k"][k])
            iq = np.quantile(int_arr, [0.1, 0.25, 0.5, 0.75, 0.9])
            print(f"  K={k}: n_obs med={oq[2]:.0f} (q10-90: {oq[0]:.0f}-{oq[4]:.0f}) | int_rows q10/25/50/75/90 = {iq[0]:.0f}/{iq[1]:.0f}/{iq[2]:.0f}/{iq[3]:.0f}/{iq[4]:.0f}")

    # Print question-class breakdown for k_max=5
    print("\n=== Question-Class Breakdown (k_max=5) ===")
    qc = res_k5["pairs"]["qcls"].value_counts(normalize=True) * 100.0
    print(qc.round(1).to_string())

    # Print non-T structural identification breakdown by K_other
    print("\n=== Unseen-T Materially MEC-Ambiguous Pairs by K_other (k_max=5) ===")
    u_mat = res_k5["pairs"][res_k5["pairs"]["unseen_T"] & res_k5["pairs"]["is_mec_mat"]]
    tab = pd.crosstab(u_mat["k_other"], u_mat["orient_status"], normalize="index") * 100.0
    print(tab.round(1).to_string())

    plot_dashboard(res_k4, res_k5, out_dir / "broad_prior_diagnostics.png")


if __name__ == "__main__":
    main()
