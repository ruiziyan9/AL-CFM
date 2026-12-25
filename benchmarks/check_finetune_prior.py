"""Focused fine-tune prior diagnostic comparing:
  - P0: Current pretraining prior (`oracle_d5_iw_a075_sc_filter.yaml`)
  - P2: Earlier 0.65 heldout (`oracle_d5_iw_a075_sc_filter_multireg.yaml`)
  - FT_cand: User's proposed 0.90 heldout + qry_groups=[1,2] + rows=[5,75]

Simulates N=2,000 tasks per prior (fast cached MEC enumeration) and checks:
  1. Multi-non-T regime coverage (tasks, query groups, (T, Y) pairs)
  2. Signal-query & MEC-ambiguous coverage (sd <= 1.5, W2/sd >= 0.2, |slope|/sd)
  3. Full 100% query-group composition (checking catastrophic-forgetting anchors:
     K=0 obs-only, K=1 single non-T, seen do(T))
  4. Rows per non-T regime & observational row count distributions (vs AL steps
     3..75 and 17-regime n_reg=40, n_obs=64)
  5. Intervention scale (|do_value| / do_std) vs U[-6, 6] and query psi in [2, 5]
  6. Exact population orientation evidence E(M* vs M') on unseen-T multi-regime
     tasks (proving the non-T rows actually separate MEC rivals!).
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

from benchmarks.common import enumerate_mec, project_cov_to_dag  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    SOURCE_ADHOC,
    MixedRegimeConfig,
    generate_task,
    make_key,
)
from CITNP.evaluation.oracle import LinearSCM, mec_key  # noqa: E402
from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug  # noqa: E402

_MEC_CACHE: dict[tuple, list[np.ndarray]] = {}


def cached_mec(adj: np.ndarray) -> list[np.ndarray]:
    k = mec_key(adj)
    if k not in _MEC_CACHE:
        _MEC_CACHE[k] = enumerate_mec(adj)
    return _MEC_CACHE[k]


def _kl_mvn_zero_mean_shift(mu1, S1, mu2, S2) -> float:
    """KL(N(mu1, S1) || N(mu2, S2))."""
    d = len(mu1)
    diff = mu2 - mu1
    sign1, ld1 = np.linalg.slogdet(S1)
    sign2, ld2 = np.linalg.slogdet(S2)
    if sign1 <= 0 or sign2 <= 0:
        return np.nan
    S2_inv = np.linalg.inv(S2)
    tr = float(np.trace(S2_inv @ S1))
    quad = float(diff @ S2_inv @ diff)
    return 0.5 * (ld2 - ld1 - d + tr + quad)


def _orientation_evidence_vs_rival(
    scm_true: LinearSCM,
    scm_rival: LinearSCM,
    ctx_x: np.ndarray,
    ctx_int: np.ndarray,
    T: int,
) -> float:
    """Exact population orientation evidence E(M* vs M') in nats from all
    non-T interventional rows in context."""
    D = ctx_x.shape[1]
    total = 0.0
    for j in range(D):
        if j == T:
            continue
        rows = ctx_int[:, j]
        if not rows.any():
            continue
        vals = ctx_x[rows, j].astype(np.float64)
        n_j = len(vals)
        keep = [i for i in range(D) if i != j]
        sl1, cov1 = scm_true.do_joint_dist(j)
        sl2, cov2 = scm_rival.do_joint_dist(j)
        sl1, sl2 = sl1[keep], sl2[keep]
        S1 = cov1[np.ix_(keep, keep)]
        S2 = cov2[np.ix_(keep, keep)]
        # Sum over n_j rows: E[KL] = n_j * 0.5*(ld2 - ld1 - (D-1) + tr(S2^-1 S1))
        #                          + 0.5 * sum(v^2) * (sl2 - sl1)^T S2^-1 (sl2 - sl1)
        d = len(keep)
        sign1, ld1 = np.linalg.slogdet(S1)
        sign2, ld2 = np.linalg.slogdet(S2)
        if sign1 <= 0 or sign2 <= 0:
            continue
        S2_inv = np.linalg.inv(S2)
        base = 0.5 * (ld2 - ld1 - d + float(np.trace(S2_inv @ S1)))
        dsl = sl2 - sl1
        quad_coef = 0.5 * float(dsl @ S2_inv @ dsl)
        total += n_j * base + float(np.sum(vals * vals)) * quad_coef
    return max(total, 0.0)


def simulate_prior(cfg: MixedRegimeConfig, n_tasks: int, seed: int) -> dict:
    t0 = time.time()
    task_rows = []
    group_rows = []
    pair_rows = []
    all_int_sizes = []
    all_do_abs = []
    rival_evidences = []  # (w2_sd, E_nats, k_other) for unseen-T pairs

    for i in range(n_tasks):
        key = make_key(SOURCE_ADHOC, 0, seed, i)
        task, debug = generate_task(cfg, key, num_variables=5, return_debug=True)
        lg_scm = scm_from_debug(debug)
        scm = LinearSCM(lg_scm.B.copy(), lg_scm.omega.copy())
        adj = task.graph.astype(int)
        D = adj.shape[0]
        _, Sigma = lg_scm.moments()
        sd_obs = np.sqrt(np.diag(Sigma))

        # Precompute MEC projections ONCE per task!
        mec_dags = cached_mec(adj)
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

        do_dist = task.meta["do_dist"]
        do_std = (
            float(do_dist["scale"])
            if do_dist["kind"] == "normal"
            else float(do_dist["width"]) / np.sqrt(3.0)
        )

        # Task-level flags
        has_unseen_k2 = any(
            (t not in seen_nodes) and (len(seen_nodes - {t}) >= 2)
            for t in qry_treatments
        )
        has_unseen_k3 = any(
            (t not in seen_nodes) and (len(seen_nodes - {t}) >= 3)
            for t in qry_treatments
        )
        task_rows.append(
            dict(
                task=i,
                n_ctx=int(ctx_x.shape[0]),
                n_obs=n_obs,
                k_total=len(seen_nodes),
                n_groups=len(qry_treatments),
                do_std=do_std,
                is_wide=do_dist["kind"] == "uniform",
                has_unseen_k2=has_unseen_k2,
                has_unseen_k3=has_unseen_k3,
            )
        )

        for g_idx, T in enumerate(qry_treatments):
            unseen_T = T not in seen_nodes
            other_seen = [j for j in seen_nodes if j != T]
            k_other = len(other_seen)
            other_sizes = [int_counts[j] for j in other_seen]
            if unseen_T:
                all_int_sizes.extend(other_sizes)

            # Orientation evidence vs every MEC rival (computed once per unseen-T group!)
            rival_E = []
            if unseen_T and k_other >= 1 and rival_scms:
                rival_E = [
                    _orientation_evidence_vs_rival(scm, rscm, ctx_x, ctx_int, T)
                    for rscm in rival_scms
                ]
            else:
                rival_E = [0.0] * len(rival_scms)

            # Group-level category
            if not unseen_T:
                gcat = "seen_T"
            else:
                gcat = f"unseen_K{k_other}"

            group_rows.append(
                dict(
                    task=i,
                    group=g_idx,
                    unseen_T=unseen_T,
                    k_other=k_other,
                    gcat=gcat,
                    n_obs=n_obs,
                    min_other_rows=min(other_sizes) if other_sizes else 0,
                    med_other_rows=float(np.median(other_sizes)) if other_sizes else 0.0,
                    tot_other_rows=sum(other_sizes),
                )
            )

            for Y in range(D):
                if Y == T:
                    continue
                t_slope, t_var = scm.do_dist(T, Y)
                t_sd = float(np.sqrt(max(t_var, 1e-12)))
                max_w2 = 0.0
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
                    if w2p > max_w2:
                        max_w2 = w2p
                    if w2p >= 0.2:
                        has_mat_rival = True
                        if E_val < worst_mat_E:
                            worst_mat_E = E_val
                    if unseen_T and k_other >= 2 and w2p >= 0.2:
                        rival_evidences.append((w2p, E_val, k_other))

                if not has_mat_rival:
                    worst_mat_E = np.nan

                # Effective signal: either strong causal effect OR strong MEC ambiguity
                snr_eff = abs(t_slope) / max(t_sd, 1e-8)
                pair_rows.append(
                    dict(
                        task=i,
                        group=g_idx,
                        unseen_T=unseen_T,
                        k_other=k_other,
                        min_other_rows=min(other_sizes) if other_sizes else 0,
                        true_slope=float(t_slope),
                        true_sd=t_sd,
                        snr_eff=snr_eff,
                        max_w2=max_w2,
                        is_mec_mat=has_mat_rival,
                        worst_mat_E=worst_mat_E,
                        ident_strong=bool(has_mat_rival and np.isfinite(worst_mat_E) and worst_mat_E >= 3.0),
                    )
                )

    elapsed = time.time() - t0
    return dict(
        tasks=pd.DataFrame(task_rows),
        groups=pd.DataFrame(group_rows),
        pairs=pd.DataFrame(pair_rows),
        int_sizes=np.array(all_int_sizes, dtype=int),
        do_abs=np.concatenate(all_do_abs) if all_do_abs else np.array([]),
        rival_evidences=np.array(rival_evidences, dtype=float) if rival_evidences else np.zeros((0, 3)),
        seconds=elapsed,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n_tasks", type=int, default=2000)
    p.add_argument(
        "--out_dir",
        default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis",
    )
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p0 = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml")
    p2 = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_multireg.yaml")
    ft_cand = dataclasses.replace(
        p0,
        heldout_treatment_prob=0.90,
        heldout_other_regimes=(2, 4),
        heldout_rows_per_regime=(5, 75),
        n_ctx_range=(128, 384),
        p_k0=0.10,
        p_geom=0.15,
        qry_type_probs=(0.25, 0.70, 0.05),
        p_wide_do=0.40,
        wide_do_range=(3.0, 6.5),
        do_scale_range=(1.0, 3.5),
        qry_groups=[1, 2],
    )
    # Also test a tiny tweak: same as ft_cand but p_k0=0.45 on the 10% anchor
    # so obs-only K=0 stays at ~4.5% instead of 1.0%!
    ft_anchor = dataclasses.replace(ft_cand, p_k0=0.45)

    configs = [
        ("P0: Pretrain\n(base)", "P0: Pretrain (iw_a075_sc_filter)", p0, "#7f7f7f"),
        ("P2: 0.65 heldout\nG∈{1,2,3}, r≥15", "P2: 0.65 heldout (G=1..3, r=15..75)", p2, "#1f77b4"),
        ("Your FT prior\n(0.90, G∈{1,2}, r≥5)", "User FT (0.90 heldout, G=1..2, r=5..75, p_k0=0.10)", ft_cand, "#2ca02c"),
        ("Your FT + K0 anchor\n(p_k0=0.45 on 10%)", "User FT + K0 anchor (same, p_k0=0.45 on 10% non-heldout)", ft_anchor, "#ff7f0e"),
    ]

    results = {}
    summary_rows = []
    for idx, (short, full, cfg, color) in enumerate(configs):
        print(f"Simulating {full} (N={args.n_tasks})...", flush=True)
        res = simulate_prior(cfg, args.n_tasks, seed=20261225 + idx * 100000)
        results[short] = (res, color, full)

        t, g, pr = res["tasks"], res["groups"], res["pairs"]
        re_arr = res["rival_evidences"]
        frac_rival_strong = float((re_arr[:, 1] >= 3.0).mean()) if len(re_arr) else np.nan

        row = dict(
            short=short.replace("\n", " "),
            task_unseen_k2=float(t["has_unseen_k2"].mean()),
            task_unseen_k3=float(t["has_unseen_k3"].mean()),
            grp_seen=float((~g["unseen_T"]).mean()),
            grp_unseen_k0=float((g["gcat"] == "unseen_K0").mean()),
            grp_unseen_k1=float((g["gcat"] == "unseen_K1").mean()),
            grp_unseen_k2=float((g["unseen_T"] & (g["k_other"] >= 2)).mean()),
            grp_unseen_k3=float((g["unseen_T"] & (g["k_other"] >= 3)).mean()),
            grp_unseen_k4=float((g["unseen_T"] & (g["k_other"] == 4)).mean()),
            pair_multi2_sd15=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5)).mean()),
            pair_multi2_sd15_mec=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5) & pr["is_mec_mat"]).mean()),
            pair_multi2_sd15_ident=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5) & pr["ident_strong"]).mean()),
            pair_multi3_sd15_ident=float((pr["unseen_T"] & (pr["k_other"] >= 3) & (pr["true_sd"] <= 1.5) & pr["ident_strong"]).mean()),
            rival_E_ge_3=frac_rival_strong,
            med_n_obs=float(t["n_obs"].median()),
            frac_n_obs_40_90=float(t["n_obs"].between(40, 90).mean()),
            med_int_rows=float(np.median(res["int_sizes"])) if len(res["int_sizes"]) else 0.0,
            frac_int_rows_5_15=float(((res["int_sizes"] >= 5) & (res["int_sizes"] <= 15)).mean()) if len(res["int_sizes"]) else 0.0,
            frac_do_gt_3=float((res["do_abs"] >= 3.0).mean()) if len(res["do_abs"]) else 0.0,
            seconds=res["seconds"],
        )
        summary_rows.append(row)
        print(
            f"  done in {res['seconds']:.1f}s | grp(unseen,K>=2)={row['grp_unseen_k2']*100:.1f}% "
            f"| grp(K0)={row['grp_unseen_k0']*100:.1f}% | grp(K1)={row['grp_unseen_k1']*100:.1f}% "
            f"| grp(seen)={row['grp_seen']*100:.1f}% "
            f"| pair(K>=2,sd<=1.5,E>=3)={row['pair_multi2_sd15_ident']*100:.1f}%",
            flush=True,
        )

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(out_dir / "finetune_prior_check_summary.csv", index=False)
    print("\n=== Fine-Tune Prior Check Summary (N=2000 tasks each) ===")
    print(sdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ------------------------------------------------------------------ #
    # 6-Panel Comprehensive Diagnostic Figure
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=160)
    short_labels = [c[0] for c in configs]
    x = np.arange(len(configs))

    # Panel A: Multi-non-T + Signal Queries (Core Metric!)
    ax = axes[0, 0]
    w = 0.21
    bars_a = [
        ("grp_unseen_k2", "Groups: unseen T, K≥2", "#1f77b4"),
        ("pair_multi2_sd15", "Pairs: K≥2 & sd≤1.5", "#2ca02c"),
        ("pair_multi2_sd15_mec", "Pairs: K≥2, sd≤1.5, MEC-ambig", "#ff7f0e"),
        ("pair_multi2_sd15_ident", "Pairs: K≥2, sd≤1.5 & E≥3 nats", "#9467bd"),
    ]
    for i, (col, lbl, c) in enumerate(bars_a):
        vals = sdf[col].to_numpy() * 100.0
        b = ax.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=c, alpha=0.90, label=lbl)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Share of training distribution (%)")
    ax.set_title("A. Multi-Non-T Regimes + Signal Queries")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: 100% Query-Group Composition (Catastrophic-Forgetting Check!)
    ax = axes[0, 1]
    cats = [
        ("unseen_K0", "Unseen T, K=0 (obs only!)", "#d62728"),
        ("unseen_K1", "Unseen T, K=1 (single non-T)", "#ff9896"),
        ("unseen_K2", "Unseen T, K=2", "#9ecae1"),
        ("unseen_K3", "Unseen T, K=3", "#4292c6"),
        ("unseen_K4", "Unseen T, K=4", "#08519c"),
        ("seen_T", "Seen T (direct do(T))", "#bdbdbd"),
    ]
    bottom = np.zeros(len(configs))
    for cat_key, lbl, c in cats:
        vals = []
        for s_lbl in short_labels:
            g = results[s_lbl][0]["groups"]
            vals.append(float((g["gcat"] == cat_key).mean()) * 100.0)
        vals = np.array(vals)
        ax.bar(x, vals, bottom=bottom, width=0.58, color=c, edgecolor="white", lw=0.7, label=lbl)
        for xi, v, bt in zip(x, vals, bottom):
            if v >= 5.5:
                ax.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if cat_key in ("unseen_K3", "unseen_K4", "unseen_K0") else "#222222",
                        fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of ALL training query groups (%)")
    ax.set_title("B. Complete Query-Group Mix (Forgetting Check)")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # Panel C: Zoom into Forgetting Anchors (K=0, K=1, Seen T)
    ax = axes[0, 2]
    w = 0.25
    anc = [
        ("grp_unseen_k0", "Obs-only (K=0, Step 0 AL)", "#d62728"),
        ("grp_unseen_k1", "Single non-T (K=1, early AL)", "#ff7f0e"),
        ("grp_seen", "Direct do(T) (seen T)", "#555555"),
    ]
    for i, (col, lbl, c) in enumerate(anc):
        vals = sdf[col].to_numpy() * 100.0
        b = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=c, alpha=0.88, label=lbl)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(5.0, color="#d62728", ls=":", lw=1.1, alpha=0.7, label="5% safety floor")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Share of ALL training query groups (%)")
    ax.set_title("C. Anti-Forgetting Anchor Coverage (K0, K1, do(T))")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Rows per Non-T Interventional Regime Distribution (unseen-T groups)
    ax = axes[1, 0]
    bins = np.arange(0, 105, 5)
    for s_lbl in short_labels[:3]:
        res, color, _ = results[s_lbl]
        arr = np.clip(res["int_sizes"], 0, 100)
        ax.hist(arr, bins=bins, density=True, histtype="step", lw=2.2, color=color,
                label=f"{s_lbl.splitlines()[0]} (med={np.median(res['int_sizes']):.0f})")
    ax.axvspan(3, 15, color="#ff7f0e", alpha=0.10, label="Early AL (steps 1-5: 3-15 rows)")
    ax.axvline(40, color="#222222", ls="--", lw=1.4, label="17-regime eval (n_reg=40)")
    ax.set_xlabel("Rows per non-T interventional regime")
    ax.set_ylabel("Density")
    ax.set_title("D. Non-T Regime Sizes vs. Eval & Active Learning")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel E: Observational Rows n_obs Distribution
    ax = axes[1, 1]
    bins_obs = np.arange(20, 340, 16)
    for s_lbl in short_labels[:3]:
        res, color, _ = results[s_lbl]
        nobs = res["tasks"]["n_obs"].to_numpy()
        ax.hist(np.clip(nobs, 20, 340), bins=bins_obs, density=True, histtype="step", lw=2.2, color=color,
                label=f"{s_lbl.splitlines()[0]} (med={np.median(nobs):.0f})")
    ax.axvline(64, color="#d62728", ls="--", lw=1.6, label="Eval / AL initial n_obs = 64")
    ax.set_xlabel("Observational rows in context (n_obs)")
    ax.set_ylabel("Density")
    ax.set_title("E. Observational Context Size (n_obs) vs. Eval (64)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel F: Intervention |do_value| Tail Coverage vs U[-6, 6]
    ax = axes[1, 2]
    bins_do = np.linspace(0, 7.0, 29)
    for s_lbl in (short_labels[0], short_labels[2]):
        res, color, _ = results[s_lbl]
        dabs = np.clip(res["do_abs"], 0, 7.0)
        ax.hist(dabs, bins=bins_do, density=True, alpha=0.35, color=color, edgecolor=color, lw=1.2,
                label=f"{s_lbl.splitlines()[0]} (|do|≥3: {(res['do_abs']>=3).mean()*100:.0f}%)")
    # Reference uniform U[-6, 6] -> |do| ~ U[0, 6], density = 1/6
    ax.plot([0, 6, 6, 7], [1 / 6, 1 / 6, 0, 0], "k--", lw=1.8, label="Eval / AL U[-6, 6] (|do|≥3: 50%)")
    ax.axvspan(2.0, 5.0, color="#2ca02c", alpha=0.08, label="Query range ψ ∈ [2, 5]")
    ax.set_xlabel("Context intervention magnitude |do(X_j)|")
    ax.set_ylabel("Density")
    ax.set_title("F. Intervention Magnitude vs. AL U[-6, 6] & ψ ∈ [2, 5]")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Fine-Tune Prior Diagnostic Check (D=5 IW α₀=0.75 MEC-filtered, N=2,000 tasks/prior)",
        fontsize=13.0,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = out_dir / "finetune_prior_check.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
