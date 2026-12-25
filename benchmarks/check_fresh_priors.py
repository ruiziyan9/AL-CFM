"""Compare 4 simple, unified (zero heldout_*) fresh-training priors for D=5
active learning & multi-regime interventional inference against current P0:

  S0 (Current):   oracle_d5_iw_a075_sc_filter.yaml
  S1 (Simple-Unif):
      - Graph: [ER, ER, ER, ER, ER, SF, SF, FC], degrees {5: [3, 4, 5, 6, 7, 8, 9]}
      - Design: k_max=4, p_k0=0.10, p_geom=0.0 (EXACT UNIFORM over K=1..4!)
      - Queries: qry_groups=[1, 2], qry_type_probs=[0.25, 0.75, 0.0]
      - Context: n_ctx_range=[64, 360], n_obs_min=32, dirichlet_alpha_range=[0.5, 5.0]
      - Do-values: pure Gaussian do_scale_range=[1.0, 3.5], p_wide_do=0.0 (1 knob!)
  S2 (Simple-HardK):
      - Same as S1, except p_geom=-0.35 (monotonically more mass on harder K=3,4!)
  S3 (Simple-HardK + WideDo):
      - Same as S2, with p_wide_do=0.40, wide_do_range=[3.0, 6.0], do_scale_range=[1.0, 3.0]
        and degrees {5: [4, 5, 6, 7, 8, 9]} (cuts sparse 3-edge mostly-disconnected graphs)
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

from benchmarks.check_finetune_prior import simulate_prior  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.scm_filter import FILTER_COUNTS  # noqa: E402


def main() -> None:
    out_dir = Path("/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_tasks = 2000

    p0 = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml")

    s1 = dataclasses.replace(
        p0,
        graph_type=["ER", "ER", "ER", "ER", "ER", "SF", "SF", "FC"],
        graph_degrees={5: [3, 4, 5, 6, 7, 8, 9]},
        k_max=4,
        p_k0=0.10,
        p_geom=0.0,
        n_ctx_range=(64, 360),
        n_obs_min=32,
        dirichlet_alpha_range=(0.5, 5.0),
        do_scale_range=(1.0, 3.5),
        p_wide_do=0.0,
        qry_groups=[1, 2],
        qry_type_probs=(0.25, 0.75, 0.0),
        heldout_treatment_prob=0.0,
    )

    s2 = dataclasses.replace(s1, p_geom=-0.35)

    s3 = dataclasses.replace(
        s2,
        graph_degrees={5: [4, 5, 6, 7, 8, 9]},
        do_scale_range=(1.0, 3.0),
        p_wide_do=0.40,
        wide_do_range=(3.0, 6.0),
    )

    configs = [
        ("S0: Current\n(P0 baseline)", p0, "#7f7f7f"),
        ("S1: Simple Uniform-K\n(p_geom=0, 3-9e, Gauss)", s1, "#1f77b4"),
        ("S2: Simple Hard-K\n(p_geom=-0.35, 3-9e, Gauss)", s2, "#2ca02c"),
        ("S3: Simple Hard-K+\n(p_geom=-0.35, 4-9e, mix-do)", s3, "#ff7f0e"),
    ]

    results = {}
    rows = []
    for idx, (short, cfg, color) in enumerate(configs):
        FILTER_COUNTS["tasks"] = 0
        FILTER_COUNTS["draws"] = 0
        FILTER_COUNTS["capped"] = 0
        print(f"Simulating {short.replace(chr(10), ' ')} (N={n_tasks})...", flush=True)
        res = simulate_prior(cfg, n_tasks, seed=20261226 + idx * 100000)
        draws_per_scm = FILTER_COUNTS["draws"] / max(FILTER_COUNTS["tasks"], 1)
        results[short] = (res, color, cfg)

        t, g, pr = res["tasks"], res["groups"], res["pairs"]
        # Also get edge counts from a fast re-check? Let's compute directly via sample_graph!
        np.random.seed(12345 + idx)
        from CITNP.datasets.mixed_regime_generator import sample_graph

        edges = np.array([int(sample_graph(cfg, 5)[0].sum()) for _ in range(5000)])
        res["edges"] = edges

        row = dict(
            prior=short.replace("\n", " "),
            mean_edges=float(edges.mean()),
            frac_edges_4_7=float(((edges >= 4) & (edges <= 7)).mean()),
            frac_edges_10=float((edges == 10).mean()),
            grp_seen=float((~g["unseen_T"]).mean()),
            grp_k0=float((g["gcat"] == "unseen_K0").mean()),
            grp_k1=float((g["gcat"] == "unseen_K1").mean()),
            grp_k2p=float((g["unseen_T"] & (g["k_other"] >= 2)).mean()),
            grp_k3p=float((g["unseen_T"] & (g["k_other"] >= 3)).mean()),
            grp_k4=float((g["gcat"] == "unseen_K4").mean()),
            pair_k2_sd15=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5)).mean()),
            pair_k2_sd15_mec=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5) & pr["is_mec_mat"]).mean()),
            pair_k2_sd15_E3=float((pr["unseen_T"] & (pr["k_other"] >= 2) & (pr["true_sd"] <= 1.5) & pr["ident_strong"]).mean()),
            pair_k3_sd15_E3=float((pr["unseen_T"] & (pr["k_other"] >= 3) & (pr["true_sd"] <= 1.5) & pr["ident_strong"]).mean()),
            med_n_obs=float(t["n_obs"].median()),
            med_int_rows=float(np.median(res["int_sizes"])),
            frac_int_3_15=float(((res["int_sizes"] >= 3) & (res["int_sizes"] <= 15)).mean()),
            frac_do_gt_3=float((res["do_abs"] >= 3.0).mean()),
            draws_per_scm=draws_per_scm,
        )
        rows.append(row)
        print(
            f"  done in {res['seconds']:.1f}s | grp(K>=2)={row['grp_k2p']*100:.1f}% "
            f"| K0={row['grp_k0']*100:.1f}% K1={row['grp_k1']*100:.1f}% seen={row['grp_seen']*100:.1f}% "
            f"| pair(K>=2,sd<=1.5,E>=3)={row['pair_k2_sd15_E3']*100:.1f}% "
            f"| draws/SCM={draws_per_scm:.0f}",
            flush=True,
        )

    sdf = pd.DataFrame(rows)
    sdf.to_csv(out_dir / "fresh_priors_summary.csv", index=False)
    print("\n=== Simple Unified Fresh-Training Priors Summary (N=2000 tasks each) ===")
    print(sdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ------------------------------------------------------------------ #
    # 6-Panel Visual Comparison
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=160)
    short_labels = [c[0] for c in configs]
    x = np.arange(len(configs))

    # Panel A: Edge-count diversity (Graph Prior)
    ax = axes[0, 0]
    e_grid = np.arange(2, 11)
    w = 0.20
    for i, (short, _, color) in enumerate(configs):
        edges = results[short][0]["edges"]
        fracs = np.array([(edges == e).mean() * 100.0 for e in e_grid])
        ax.bar(e_grid + (i - 1.5) * w, fracs, width=w * 0.92, color=color, alpha=0.88, label=short.splitlines()[0])
    ax.set_xticks(e_grid)
    ax.set_xlabel("Number of edges in 5-node DAG")
    ax.set_ylabel("Share of graph prior (%)")
    ax.set_title("A. Graph Prior Edge-Count Diversity (Zero Holes!)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Complete Query-Group Composition (Broad + Hard-Weighted!)
    ax = axes[0, 1]
    cats = [
        ("unseen_K0", "Unseen T, K=0 (obs)", "#d62728"),
        ("unseen_K1", "Unseen T, K=1", "#ff9896"),
        ("unseen_K2", "Unseen T, K=2", "#9ecae1"),
        ("unseen_K3", "Unseen T, K=3", "#4292c6"),
        ("unseen_K4", "Unseen T, K=4", "#08519c"),
        ("seen_T", "Seen T (do(T))", "#bdbdbd"),
    ]
    bottom = np.zeros(len(configs))
    for cat_key, lbl, c in cats:
        vals = np.array([
            float((results[s][0]["groups"]["gcat"] == cat_key).mean()) * 100.0
            for s in short_labels
        ])
        ax.bar(x, vals, bottom=bottom, width=0.58, color=c, edgecolor="white", lw=0.7, label=lbl)
        for xi, v, bt in zip(x, vals, bottom):
            if v >= 5.5:
                ax.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.6,
                        color="white" if cat_key in ("unseen_K3", "unseen_K4", "unseen_K0") else "#222222",
                        fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Share of ALL training query groups (%)")
    ax.set_title("B. Broad Query-Group Mix (No heldout_* Needed!)")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)
    ax.grid(True, axis="y", alpha=0.22)

    # Panel C: Hard Multi-Non-T + Signal Queries
    ax = axes[0, 2]
    w = 0.21
    bars_c = [
        ("grp_k2p", "Groups: unseen T, K≥2", "#1f77b4"),
        ("pair_k2_sd15", "Pairs: K≥2 & sd≤1.5", "#2ca02c"),
        ("pair_k2_sd15_mec", "Pairs: K≥2, sd≤1.5, MEC", "#ff7f0e"),
        ("pair_k2_sd15_E3", "Pairs: K≥2, sd≤1.5, E≥3", "#9467bd"),
    ]
    for i, (col, lbl, c) in enumerate(bars_c):
        vals = sdf[col].to_numpy() * 100.0
        b = ax.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=c, alpha=0.90, label=lbl)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.6)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Share of training distribution (%)")
    ax.set_title("C. Hard Multi-Non-T + High-Signal Queries")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Non-T Regime Sizes
    ax = axes[1, 0]
    bins = np.arange(0, 105, 5)
    for short, _, color in configs:
        arr = np.clip(results[short][0]["int_sizes"], 0, 100)
        ax.hist(arr, bins=bins, density=True, histtype="step", lw=2.1, color=color,
                label=f"{short.splitlines()[0]} (med={np.median(results[short][0]['int_sizes']):.0f})")
    ax.axvspan(3, 15, color="#ff7f0e", alpha=0.10, label="Early AL (3-15 rows)")
    ax.axvline(40, color="#222222", ls="--", lw=1.4, label="17-regime eval (40)")
    ax.set_xlabel("Rows per non-T interventional regime")
    ax.set_ylabel("Density")
    ax.set_title("D. Non-T Regime Sizes (Dirichlet [0.5, 5.0])")
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel E: Observational Rows n_obs
    ax = axes[1, 1]
    bins_obs = np.arange(20, 320, 16)
    for short, _, color in configs:
        nobs = results[short][0]["tasks"]["n_obs"].to_numpy()
        ax.hist(np.clip(nobs, 20, 320), bins=bins_obs, density=True, histtype="step", lw=2.1, color=color,
                label=f"{short.splitlines()[0]} (med={np.median(nobs):.0f})")
    ax.axvline(64, color="#d62728", ls="--", lw=1.6, label="Eval / AL initial n_obs = 64")
    ax.set_xlabel("Observational rows in context (n_obs)")
    ax.set_ylabel("Density")
    ax.set_title("E. Observational Context Size vs. Eval (64)")
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel F: Intervention |do| Magnitude
    ax = axes[1, 2]
    bins_do = np.linspace(0, 7.0, 29)
    for short, _, color in (configs[0], configs[2], configs[3]):
        dabs = np.clip(results[short][0]["do_abs"], 0, 7.0)
        ax.hist(dabs, bins=bins_do, density=True, histtype="step", lw=2.2, color=color,
                label=f"{short.splitlines()[0]} (|do|≥3: {(results[short][0]['do_abs']>=3).mean()*100:.0f}%)")
    ax.plot([0, 6, 6, 7], [1 / 6, 1 / 6, 0, 0], "k--", lw=1.6, label="Eval / AL U[-6, 6] (50%)")
    ax.axvspan(2.0, 5.0, color="#2ca02c", alpha=0.08, label="Query ψ ∈ [2, 5]")
    ax.set_xlabel("Context intervention magnitude |do(X_j)|")
    ax.set_ylabel("Density")
    ax.set_title("F. Intervention Magnitude (Pure Gauss vs. Mix)")
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Simple, Unified Fresh-Training Priors (Zero heldout_*, IW α₀=0.75 MEC-filtered, N=2,000 tasks)",
        fontsize=13.0,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = out_dir / "fresh_priors_comparison.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
