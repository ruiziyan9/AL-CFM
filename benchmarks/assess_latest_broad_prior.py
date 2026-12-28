"""Complete broadness & diversity assessment of the latest broad training prior:
  CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_broad.yaml

Simulates N=3,000 full tasks and evaluates:
  1. Graph topology diversity (edge counts, unique skeletons/MECs, MEC sizes,
     and exact typicality/support of M2, M3, M5, Fig. 4 vs old P0).
  2. True 5-class causal query diversity (unconfounded effect, back-door
     confounded effect, pure confounding, reverse, unrelated) + special
     motifs (pure mediation, front-door, colliders).
  3. Adjustment-set diversity (|pa(T)| = 0..4, non-ancestor/descendant
     distractors that must NOT be adjusted for).
  4. Observational unidentifiability (W2/sd = 0 vs >= 0.2 vs >= 0.5).
  5. Uniform 6-bucket query-group balance (unseen K=0..4 & seen T).
  6. Per-K interventional & observational row-count distributions vs AL & eval.
  7. Non-T structural identification rate (E >= 3 nats vs K_other = 0..4).
  8. Target query noise & causal SNR distributions + filter efficiency.
  9. Pure Uniform intervention magnitude |do(X_j)| coverage vs AL [-6, 6].
"""

from __future__ import annotations

import argparse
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
from causal_active_learning.integrations.citnp.experiment import load_experiment  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    SOURCE_ADHOC,
    descendants,
    generate_task,
    make_key,
)
from CITNP.datasets.scm_filter import FILTER_COUNTS  # noqa: E402
from CITNP.evaluation.oracle import LinearSCM, mec_key, skeleton  # noqa: E402
from CITNP.evaluation.tasks import rao_blackwell_graph_prior  # noqa: E402
from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug  # noqa: E402
from CITNP.prior_diagnostics.stats import question_class  # noqa: E402

BENCH_YAMLS = [
    ("M2 (Mediation, 5e)", "causal_active_learning/integrations/citnp/configs/benchmark_m2_mediation_non_t.yaml"),
    ("M3 (Fork, 5e)", "causal_active_learning/integrations/citnp/configs/benchmark_m3_fork_non_t.yaml"),
    ("M5 (Triangle, 5e)", "causal_active_learning/integrations/citnp/configs/benchmark_m5_tri_med_non_t.yaml"),
    ("Fig. 4 (ABCI, 7e)", "causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Complete 9-panel broadness & diversity assessment for a D=5 prior YAML.")
    p.add_argument(
        "--config",
        type=str,
        default="CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_broad.yaml",
        help="Path to data config YAML (relative to repo root or absolute).",
    )
    p.add_argument(
        "--out_png",
        type=str,
        default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis/latest_broad_prior_assessment.png",
        help="Output path for 9-panel PNG.",
    )
    p.add_argument(
        "--graph_prior_cache",
        type=str,
        default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis/graph_prior_d5_broad.pkl",
        help="Cache path for Rao-Blackwellized D=5 graph prior of --config.",
    )
    p.add_argument(
        "--bench_csv",
        type=str,
        default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis/latest_broad_benchmark_support.csv",
        help="Optional CSV path for benchmark support comparison (empty string to skip writing).",
    )
    p.add_argument("--n_tasks", type=int, default=3000, help="Number of simulated tasks.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_tasks = int(args.n_tasks)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _REPO_ROOT / cfg_path
    cfg_name = cfg_path.name
    cfg = load_config(cfg_path)
    p0_cfg = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml")

    # 1. Exact Rao-Blackwellized graph prior check for M2/M3/M5/Fig4 (target vs old P0)
    print(f"Building/loading Rao-Blackwellized D=5 graph prior for {cfg_name}...", flush=True)
    gp_new = rao_blackwell_graph_prior(
        cfg, n=50000, seed=0, num_nodes=5, cache_path=str(args.graph_prior_cache)
    )
    gp_old = rao_blackwell_graph_prior(
        p0_cfg,
        n=50000,
        seed=0,
        num_nodes=5,
        cache_path="/home/ruyan/Documents/al_diagnostics/outputs/bge_oracle_iw075/graph_prior_d5.pkl",
    )

    sample_k = next(iter(gp_new.keys()))
    key_is_int = isinstance(sample_k, (int, np.integer))

    def adj_to_key(adj):
        bits = adj.astype(int).reshape(-1)
        if key_is_int:
            v = 0
            for idx, b in enumerate(bits):
                if b:
                    v |= 1 << idx
            return v
        return tuple(int(b) for b in bits)

    max_p_new = float(np.exp(max(gp_new.values())))
    max_p_old = float(np.exp(max(gp_old.values())))
    sorted_new = np.sort(np.array(list(gp_new.values())))
    bench_rows = []
    for bname, ypath in BENCH_YAMLS:
        spec = load_experiment(str(_REPO_ROOT / ypath))
        adj = spec.adjacency()
        gk = adj_to_key(adj)
        lp_new = gp_new.get(gk, -np.inf)
        lp_old = gp_old.get(gk, -np.inf)
        p_new = float(np.exp(lp_new)) if np.isfinite(lp_new) else 0.0
        p_old = float(np.exp(lp_old)) if np.isfinite(lp_old) else 0.0
        pct_new = float(np.searchsorted(sorted_new, lp_new) / len(sorted_new) * 100.0) if np.isfinite(lp_new) else 0.0
        bench_rows.append(
            dict(
                benchmark=bname,
                edges=int(adj.sum()),
                ratio_vs_FC_old=p_old / max_p_old,
                ratio_vs_FC_new=p_new / max_p_new,
                gain_vs_old=p_new / max(p_old, 1e-18),
                percentile_new=pct_new,
            )
        )
    bdf = pd.DataFrame(bench_rows)
    if args.bench_csv:
        Path(args.bench_csv).parent.mkdir(parents=True, exist_ok=True)
        bdf.to_csv(args.bench_csv, index=False)
    print(f"\n=== Benchmark Support Under {cfg_name} vs Old P0 ===")
    print(f"  Supported D=5 DAGs: old P0 = {len(gp_old)} / 29281  |  {cfg_name} = {len(gp_new)} / 29281")
    print(bdf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. Simulate N full tasks
    print(f"\nSimulating N={n_tasks} tasks from {cfg_name}...", flush=True)
    FILTER_COUNTS["tasks"] = 0
    FILTER_COUNTS["draws"] = 0
    FILTER_COUNTS["capped"] = 0

    t0 = time.time()
    task_rows, group_rows, pair_rows = [], [], []
    int_by_k = {k: [] for k in range(1, 6)}
    obs_by_k = {k: [] for k in range(0, 6)}
    all_do_abs = []
    uniq_skels, uniq_mecs = set(), set()

    for i in range(n_tasks):
        key = make_key(SOURCE_ADHOC, 0, 20261231, i)
        task, debug = generate_task(cfg, key, num_variables=5, return_debug=True)
        lg_scm = scm_from_debug(debug)
        scm = LinearSCM(lg_scm.B.copy(), lg_scm.omega.copy())
        adj = task.graph.astype(int)
        D = adj.shape[0]
        n_edges = int(adj.sum())
        _, Sigma = lg_scm.moments()
        sd_obs = np.sqrt(np.diag(Sigma))

        uniq_skels.add(tuple(skeleton(adj).reshape(-1).tolist()))
        uniq_mecs.add(mec_key(adj))

        mec_dags = cached_mec(adj)
        mec_size = len(mec_dags)
        rival_scms = []
        for gm in mec_dags:
            if np.array_equal(gm, adj):
                continue
            Bp, s2p = project_cov_to_dag(Sigma, gm)
            rival_scms.append(LinearSCM(Bp, s2p))

        # CPDAG undirected nodes
        if mec_size > 1:
            st = np.stack(mec_dags, axis=0)
            undir = (st.sum(axis=0) > 0) & (st.sum(axis=0).T > 0)
            undir_nodes = set(np.where(undir.any(axis=1))[0].tolist())
        else:
            undir_nodes = set()

        ctx_x, ctx_int = task.ctx_x, task.ctx_int
        n_obs = int((~ctx_int.any(axis=1)).sum())
        int_counts = {j: int(ctx_int[:, j].sum()) for j in range(D)}
        seen_nodes = {j for j, c in int_counts.items() if c > 0}
        K = len(seen_nodes)
        obs_by_k[K].append(n_obs)
        for j in seen_nodes:
            int_by_k[K].append(int_counts[j])
        if ctx_int.any():
            all_do_abs.append(np.abs(ctx_x[ctx_int]).astype(np.float32))

        # Extract query treatment(s)
        qry_int = task.qry_int
        qry_treatments = []
        seen_t = set()
        for r in range(qry_int.shape[0]):
            idx = np.where(qry_int[r])[0]
            if len(idx) == 1 and int(idx[0]) not in seen_t:
                seen_t.add(int(idx[0]))
                qry_treatments.append(int(idx[0]))

        has_collider = bool((adj.sum(axis=0) >= 2).any())
        task_rows.append(
            dict(
                task=i,
                graph_type=str(task.meta.get("graph_type", "")),
                n_edges=n_edges,
                mec_size=mec_size,
                has_collider=has_collider,
                n_ctx=int(ctx_x.shape[0]),
                n_obs=n_obs,
                K=K,
            )
        )

        for g_idx, T in enumerate(qry_treatments):
            unseen_T = T not in seen_nodes
            other_seen = [j for j in seen_nodes if j != T]
            k_other = len(other_seen)
            gcat = "seen_T" if not unseen_T else f"unseen_K{k_other}"
            n_pa_T = int(adj[:, T].sum())
            desc_T = descendants(adj, T)
            n_desc_T = len(desc_T)
            t_in_undir = T in undir_nodes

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
                    n_pa_T=n_pa_T,
                    n_desc_T=n_desc_T,
                    t_in_undir=t_in_undir,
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
                is_mediated = bool((Y in desc_T) and (adj[T, Y] == 0))
                is_frontdoor = bool(is_mediated and (qcls == "confounded effect"))

                max_w2 = 0.0
                n_wrong = 0
                worst_mat_E = np.inf
                has_mat = False
                for rscm, E_val in zip(rival_scms, rival_E):
                    slp, vrp = rscm.do_dist(T, Y)
                    w2p = float(
                        np.sqrt(
                            (t_slope - slp) ** 2 * Sigma[T, T]
                            + (t_sd - np.sqrt(max(vrp, 1e-12))) ** 2
                        )
                        / sd_obs[Y]
                    )
                    if w2p > 1e-6:
                        n_wrong += 1
                    if w2p > max_w2:
                        max_w2 = w2p
                    if w2p >= 0.2:
                        has_mat = True
                        if E_val < worst_mat_E:
                            worst_mat_E = E_val
                if not has_mat:
                    worst_mat_E = np.nan

                if not has_mat:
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
                        unseen_T=unseen_T,
                        k_other=k_other,
                        qcls=qcls,
                        is_mediated=is_mediated,
                        is_frontdoor=is_frontdoor,
                        has_effect=abs(t_slope) > 1e-6,
                        true_sd=t_sd,
                        snr_unit=abs(t_slope) / max(t_sd, 1e-8),
                        snr_psi3=abs(3.0 * t_slope) / max(t_sd, 1e-8),
                        w2_obs_do=w2_obs_do,
                        max_w2=max_w2,
                        is_mec_ambig=n_wrong > 0,
                        is_mec_mat=has_mat,
                        worst_mat_E=worst_mat_E,
                        orient_status=orient_status,
                    )
                )

    elapsed = time.time() - t0
    t = pd.DataFrame(task_rows)
    g = pd.DataFrame(group_rows)
    pr = pd.DataFrame(pair_rows)
    do_abs = np.concatenate(all_do_abs)
    draws_per_scm = FILTER_COUNTS["draws"] / max(FILTER_COUNTS["tasks"], 1)
    capped_frac = FILTER_COUNTS["capped"] / max(FILTER_COUNTS["tasks"], 1)

    print(f"\n=== Complete Broadness & Diversity Report (N={n_tasks} tasks, {elapsed:.1f}s) ===")
    print(f"1. GRAPH DIVERSITY:")
    print(f"   Supported DAGs: {len(gp_new)}/29281 | Unique skeletons in 3k draws: {len(uniq_skels)} | Unique MECs: {len(uniq_mecs)}")
    print(f"   Mean edges: {t['n_edges'].mean():.2f} | Median MEC size: {t['mec_size'].median():.0f} (p90={t['mec_size'].quantile(0.9):.0f}) | Has collider: {t['has_collider'].mean()*100:.1f}%")
    print(f"   Filter cost: {draws_per_scm:.1f} draws/SCM (capped: {capped_frac*100:.2f}%)")
    print(f"2. CAUSAL QUESTION CLASSES & MOTIFS ({len(pr)} (T, Y) pairs):")
    for qc in ("unconfounded effect", "confounded effect", "pure confounding", "reverse", "unrelated"):
        print(f"   {qc:22s}: {(pr['qcls']==qc).mean()*100:5.1f}%")
    print(f"   Pure mediation (no direct T->Y): {pr['is_mediated'].mean()*100:.2f}% | Front-door: {pr['is_frontdoor'].mean()*100:.2f}%")
    print(f"   |pa(T)| distribution (0/1/2/3/4): " + " / ".join(f"{(g['n_pa_T']==k).mean()*100:.1f}%" for k in range(5)))
    print(f"   Proper partial adjustment set (1 <= |pa(T)| <= 2): {g['n_pa_T'].between(1, 2).mean()*100:.1f}%")
    print(f"   T touches undirected CPDAG edge: {g['t_in_undir'].mean()*100:.1f}%")
    print(f"3. SIGNAL & UNIDENTIFIABILITY:")
    eff = pr[pr["has_effect"]]
    print(f"   Outcome noise sd(Y|do(T)): med={pr['true_sd'].median():.2f}, sd<=1.5: {(pr['true_sd']<=1.5).mean()*100:.1f}%")
    print(f"   Causal pairs SNR: unit med={eff['snr_unit'].median():.2f}, psi=3 med={eff['snr_psi3'].median():.2f} (>=1.0: {(eff['snr_psi3']>=1.0).mean()*100:.1f}%)")
    print(f"   Obs-identifiable (W2=0): {(~pr['is_mec_ambig']).mean()*100:.1f}% | MEC-ambig (W2>=0.2): {pr['is_mec_mat'].mean()*100:.1f}% | Large gap (W2>=0.5): {(pr['max_w2']>=0.5).mean()*100:.1f}%")
    print(f"4. MIXED-CONTEXT & QUERY-GROUP BALANCE:")
    for ck in ("unseen_K0", "unseen_K1", "unseen_K2", "unseen_K3", "unseen_K4", "seen_T"):
        print(f"   {ck:10s}: {(g['gcat']==ck).mean()*100:5.1f}%")
    print(f"   Unseen K>=2: {(g['unseen_T'] & (g['k_other']>=2)).mean()*100:.1f}% | Unseen K>=3: {(g['unseen_T'] & (g['k_other']>=3)).mean()*100:.1f}%")
    for k in range(0, 6):
        if len(obs_by_k[k]) == 0:
            print(f"   K={k}: n_tasks=0")
            continue
        oq = np.quantile(obs_by_k[k], [0.1, 0.25, 0.5, 0.75, 0.9])
        if k == 0:
            print(f"   K={k} (n={len(obs_by_k[k])}): n_obs med={oq[2]:.0f} (q10-90: {oq[0]:.0f}-{oq[4]:.0f})")
        else:
            iq = np.quantile(int_by_k[k], [0.1, 0.25, 0.5, 0.75, 0.9])
            print(f"   K={k} (n={len(obs_by_k[k])}): n_obs med={oq[2]:.0f} | int_rows q10/25/50/75/90 = {iq[0]:.0f}/{iq[1]:.0f}/{iq[2]:.0f}/{iq[3]:.0f}/{iq[4]:.0f}")
    print(f"5. NON-T STRUCTURAL IDENTIFICATION:")
    u_mat = pr[pr["unseen_T"] & pr["is_mec_mat"]]
    print(f"   All pairs unseen-T & MEC-ambig: {len(u_mat)/len(pr)*100:.1f}% | Strongly resolved (E>=3): {(pr['orient_status']=='strong_E_ge3').mean()*100:.1f}%")
    tab = pd.crosstab(u_mat["k_other"], u_mat["orient_status"], normalize="index") * 100.0
    print(tab.round(1).to_string())
    print(f"6. INTERVENTION SCALE:")
    print(f"   |do| <= 1: {(do_abs<=1).mean()*100:.1f}% | |do| in [2, 5]: {((do_abs>=2)&(do_abs<=5)).mean()*100:.1f}% | |do| >= 3: {(do_abs>=3).mean()*100:.1f}% | |do| > 6: {(do_abs>6).mean()*100:.1f}%")

    # ------------------------------------------------------------------ #
    # 9-Panel Assessment Dashboard (clean plain text, true 5-class bar!)
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(3, 3, figsize=(18.5, 14.5), dpi=160)

    # Panel 1: Edge-count distribution
    ax = axes[0, 0]
    min_e = min(3, int(t["n_edges"].min()))
    e_grid = np.arange(min_e, 11)
    ec = np.array([(t["n_edges"] == e).mean() * 100.0 for e in e_grid])
    bars = ax.bar(e_grid, ec, color="#4292c6", edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, ec):
        if v > 0.3:
            ax.text(b.get_x() + b.get_width() / 2, v + max(ec) * 0.02, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(e_grid)
    ax.set_ylim(0, max(ec) * 1.25)
    ax.set_xlabel("Number of edges in D=5 DAG")
    ax.set_ylabel("Share of tasks (%)")
    nonzero_e = [int(e) for e, v in zip(e_grid, ec) if v > 0.0]
    holes = [e for e in range(min(nonzero_e), max(nonzero_e) + 1) if e not in nonzero_e]
    hole_str = "Zero Holes" if not holes else f"Missing {holes}"
    ax.set_title(f"1. Graph Edge Counts ({hole_str}; {len(gp_new)} DAGs)")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 2: True 5-Class Causal Query Diversity (SEPARATE bars!)
    ax = axes[0, 1]
    qc_order = [
        ("unconfounded effect", "Unconf.\neffect", "#1f77b4"),
        ("confounded effect", "Back-door\nconf. effect", "#2ca02c"),
        ("pure confounding", "Pure\nconfound.", "#ff7f0e"),
        ("reverse", "Reverse\n(Y -> T)", "#9467bd"),
        ("unrelated", "Unrelated\n(indep.)", "#bdbdbd"),
    ]
    qc_vals = [float((pr["qcls"] == k).mean()) * 100.0 for k, _, _ in qc_order]
    bars = ax.bar(range(5), qc_vals, color=[c for _, _, c in qc_order], edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, qc_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.text(
        0.97, 0.94,
        f"Pure mediation: {pr['is_mediated'].mean()*100:.1f}%\nFront-door: {pr['is_frontdoor'].mean()*100:.1f}%\nColliders: {t['has_collider'].mean()*100:.0f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#888888"),
    )
    ax.set_xticks(range(5))
    ax.set_xticklabels([l for _, l, _ in qc_order], fontsize=8.0)
    ax.set_ylim(0, max(50.0, max(qc_vals) * 1.28))
    ax.set_ylabel("Share of all (T, Y) pairs (%)")
    ax.set_title("2. True 5-Class Causal Query Spread & Motifs")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 3: Adjustment-Set Size |pa(T)| Diversity
    ax = axes[0, 2]
    pa_grid = np.arange(5)
    pa_vals = [float((g["n_pa_T"] == k).mean()) * 100.0 for k in pa_grid]
    pa_cols = ["#9ecae1", "#2ca02c", "#2ca02c", "#ff9896", "#d62728"]
    bars = ax.bar(pa_grid, pa_vals, color=pa_cols, edgecolor="#222222", lw=0.8)
    for b, v in zip(bars, pa_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.text(
        0.97, 0.94,
        f"Proper partial adj.\n(1 <= |pa(T)| <= 2): {g['n_pa_T'].between(1,2).mean()*100:.1f}%\nT undir. in CPDAG: {g['t_in_undir'].mean()*100:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#888888"),
    )
    ax.set_xticks(pa_grid)
    ax.set_xticklabels([f"|pa(T)|={k}" for k in pa_grid], fontsize=8.2)
    ax.set_ylim(0, max(42.0, max(pa_vals) * 1.28))
    ax.set_ylabel("Share of query treatments T (%)")
    ax.set_title("3. Adjustment-Set Size Diversity (Not All Nodes in Adj. Set)")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 4: Observational Unidentifiability (MEC Ambiguity)
    ax = axes[1, 0]
    w2_bins = np.linspace(0, 2.0, 26)
    counts_w2, _, _ = ax.hist(np.clip(pr["max_w2"], 0, 2.0), bins=w2_bins, density=True, color="#2ca02c", alpha=0.65, edgecolor="#1b5e20")
    p_ident = (~pr["is_mec_ambig"]).mean() * 100.0
    p_mat02 = pr["is_mec_mat"].mean() * 100.0
    p_mat05 = (pr["max_w2"] >= 0.5).mean() * 100.0
    ax.axvline(0.2, color="#d62728", ls="--", lw=1.6, label=f"MEC-ambig (W2/sd >= 0.2): {p_mat02:.1f}%")
    ax.axvline(0.5, color="#9467bd", ls=":", lw=1.6, label=f"Large gap (W2/sd >= 0.5): {p_mat05:.1f}%")
    h0 = float(counts_w2[0]) if len(counts_w2) else 2.8
    ax.annotate(f"Obs-identifiable\n(W2=0): {p_ident:.1f}%", xy=(0.05, h0 * 0.62), xytext=(0.45, h0 * 0.56),
                arrowprops=dict(arrowstyle="->", color="#222222"), fontsize=8.2, fontweight="bold")
    ax.set_xlabel("Max MEC-rival discrepancy W2 / sd(Y)")
    ax.set_ylabel("Density")
    ax.set_title(f"4. Obs-Unidentifiable Queries (Any MEC-ambig: {pr['is_mec_ambig'].mean()*100:.1f}%)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel 5: 6-Bucket Query-Group Mix
    ax = axes[1, 1]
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
    y_top5 = max(26.0, max(g_vals) * 1.24)
    for b, v in zip(bars, g_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + y_top5 * 0.02, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(range(6))
    ax.set_xticklabels([l for _, l, _ in g_order], fontsize=8.0)
    ax.set_ylim(0, y_top5)
    ax.set_ylabel("Share of ALL query groups (%)")
    ax.set_title("5. 6-Bucket Query-Group Balance")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 6: Per-K Interventional & Observational Row Counts
    ax = axes[1, 2]
    ks = [k for k in [1, 2, 3, 4, 5] if len(int_by_k[k]) > 0]
    bp = ax.boxplot([int_by_k[k] for k in ks], positions=np.array(ks) - 0.17, widths=0.30,
                    showfliers=False, patch_artist=True, medianprops=dict(color="#111111", lw=1.6))
    for patch in bp["boxes"]:
        patch.set_facecolor("#6baed6")
        patch.set_alpha(0.82)
    bp2 = ax.boxplot([obs_by_k[k] for k in ks], positions=np.array(ks) + 0.17, widths=0.30,
                     showfliers=False, patch_artist=True, medianprops=dict(color="#111111", lw=1.6))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#a1d99b")
        patch.set_alpha(0.82)
    ax.axhspan(3, 15, color="#ff7f0e", alpha=0.12, label="Early AL (3-15 rows)")
    ax.axhline(40, color="#1f77b4", ls=":", lw=1.3, label="17-regime n_reg = 40")
    ax.axhline(64, color="#2ca02c", ls="--", lw=1.3, label="AL initial n_obs = 64")
    ax.plot([], [], color="#6baed6", lw=6, label="Int. rows / regime")
    ax.plot([], [], color="#a1d99b", lw=6, label="Obs. rows (n_obs)")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}\n(n={len(obs_by_k[k])})" for k in ks], fontsize=8.0)
    ax.set_xlabel("Number of interventional regimes K")
    ax.set_ylabel("Row count")
    n_ctx_lo, n_ctx_hi = getattr(cfg, "n_ctx_range", (64, 360))
    ax.set_title(f"6. Row-Count Distributions by K (n_ctx in [{n_ctx_lo}, {n_ctx_hi}])")
    ax.legend(fontsize=7.3, loc="upper right", ncol=2)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 7: Non-T Structural Identification vs K_other
    ax = axes[2, 0]
    ks_u = [0, 1, 2, 3, 4]
    st_specs = [
        ("strong_E_ge3", "Resolved by non-T (E >= 3 nats)", "#2ca02c"),
        ("weak_E_0_3", "Weak signal (0 < E < 3)", "#ff7f0e"),
        ("unident_E0", "Still unidentifiable (E = 0)", "#d62728"),
        ("no_int_regimes", "No int. regimes (K=0)", "#999999"),
    ]
    btm = np.zeros(len(ks_u))
    counts_ku = [len(u_mat[u_mat["k_other"] == k]) for k in ks_u]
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
    ax.set_xticklabels([f"K_other={k}\n(n={c})" for k, c in zip(ks_u, counts_ku)], fontsize=7.8)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Share of unseen-T MEC-ambig. pairs (%)")
    ax.set_title("7. Non-T Structural Identification Rate vs K_other")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # Panel 8: Outcome Noise & Causal SNR
    ax = axes[2, 1]
    bins_sd = np.linspace(0, 3.0, 31)
    ax.hist(np.clip(pr["true_sd"], 0, 3.0), bins=bins_sd, density=True, color="#6baed6", edgecolor="#1f77b4", alpha=0.7)
    ax.axvline(pr["true_sd"].median(), color="#1f77b4", lw=1.8, label=f"Median sd = {pr['true_sd'].median():.2f}")
    ax.axvline(1.5, color="#d62728", ls="--", lw=1.5, label=f"sd <= 1.5: {(pr['true_sd']<=1.5).mean()*100:.1f}%")
    ax.text(
        0.97, 0.72,
        f"Causal pairs:\nmed SNR(psi=1) = {eff['snr_unit'].median():.2f}\nmed SNR(psi=3) = {eff['snr_psi3'].median():.2f}\nSNR(psi=3) >= 1: {(eff['snr_psi3']>=1.0).mean()*100:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#888888"),
    )
    ax.set_xlabel("Outcome noise sd(Y | do(T))")
    ax.set_ylabel("Density")
    ax.set_title("8. Target Query Noise & Causal Signal Strength")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel 9: Intervention Magnitude
    ax = axes[2, 2]
    bins_do = np.linspace(0, 6.5, 27)
    p_wide = float(getattr(cfg, "p_wide_do", 0.0))
    w_rng = getattr(cfg, "wide_do_range", (4.0, 6.0))
    p_cl = float(getattr(cfg, "p_clustered_do", 0.0))
    p_al = float(getattr(cfg, "p_al_rollout", 0.0))
    if p_wide >= 0.999:
        tags = []
        if p_al > 0:
            pb = float(getattr(cfg, "al_rollout_p_boundary", 0.0))
            bm = getattr(cfg, "al_rollout_do_bimodal", None)
            if bm is not None:
                sub = f" (bimodal={bm[0]:g}w,{bm[1]:g}w)"
            elif pb > 0:
                sub = f" (pb={pb:g})"
            else:
                sub = ""
            tags.append(f"{p_al*100:.0f}% AL-rollout{sub}")
        if p_cl > 0:
            tags.append(f"{p_cl*100:.0f}% noisy-batch")
        cl_str = (", " + ", ".join(tags)) if tags else ""
        do_lbl = f"Uniform U[-w, w], w in [{w_rng[0]:g}, {w_rng[1]:g}]{cl_str}\n(|do|<=1: {(do_abs<=1).mean()*100:.1f}%, |do|>=3: {(do_abs>=3).mean()*100:.1f}%)"
        if p_al > 0:
            p9_title = "9. Context |do(X_j)| Scale (Uniform + AL Rollout)"
        elif p_cl > 0:
            p9_title = "9. Context |do(X_j)| Scale (Uniform + Noisy Batches)"
        else:
            p9_title = "9. Pure Uniform Intervention Scale (Flat, No Pile-Up)"
    else:
        do_lbl = f"Gaussian + {p_wide*100:.0f}% Wide U (clipped at 6.5)\n(|do|<=1: {(do_abs<=1).mean()*100:.1f}%, |do|>=3: {(do_abs>=3).mean()*100:.1f}%)"
        p9_title = "9. Intervention Magnitude |do(X_j)| Distribution"
    ax.hist(np.clip(do_abs, 0, 6.5), bins=bins_do, density=True, color="#9467bd", alpha=0.65, edgecolor="#4a1486", label=do_lbl)
    ax.plot([0, 6, 6, 6.5], [1 / 6, 1 / 6, 0, 0], "k--", lw=1.6, label="Eval / AL U[-6, 6]")
    ax.axvspan(2.0, 5.0, color="#2ca02c", alpha=0.10, label="Query range psi in [2, 5]")
    ax.set_xlabel("Intervention magnitude |do(X_j)|")
    ax.set_ylabel("Density")
    ax.set_title(p9_title)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"Complete Broadness & Diversity Assessment: {cfg_name} (N={n_tasks:,} tasks)",
        fontsize=12.5,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
