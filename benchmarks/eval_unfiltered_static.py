"""Evaluate Stage 1 (all 17 regime combinations, n=20 tasks, n_reg=40) on UNFILTERED
IW(alpha0=0.75) tasks across M2, M3, M5, and Figure 4 — testing whether Exact BGe
recovers Bayes optimality over CITNP once the scm_filter mismatch is removed.

Compares on the exact same unfiltered contexts:
  - Base CITNP (P0, 500ep; trained on filtered IW)
  - Broad-800ep CITNP (BS=512; trained on filtered IW)
  - Exact BGe Oracle (P0 RB graph prior; exact on unfiltered IW)
  - Exact BGe Oracle (Broad RB graph prior; exact on unfiltered IW)
  - Known-graph NIG (exact floor on unfiltered IW)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common import components_to_mixture  # noqa: E402
from benchmarks.eval_selective_static import build_17_regime_specs  # noqa: E402
from benchmarks.plot_selective_benchmarks import _format_subset_label  # noqa: E402
from causal_active_learning.distributions import UnivariateGaussianMixture  # noqa: E402
from causal_active_learning.integrations.citnp.experiment import (  # noqa: E402
    INITIAL_CONTEXT_STREAM,
    build_tasks,
    load_experiment,
)
from causal_active_learning.strategies import query_kl  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.evaluation.model_api import load_model, predict_mixture  # noqa: E402
from CITNP.evaluation.oracle import (  # noqa: E402
    LinGaussOracle,
    known_graph_posterior_components,
)
from CITNP.evaluation.tasks import oracle_prior, rao_blackwell_graph_prior  # noqa: E402

BENCH_LIST = [
    ("m2", "M2: Mediation Chain (X1->X0->X2, key=X0)", "causal_active_learning/integrations/citnp/configs/benchmark_m2_mediation_non_t.yaml"),
    ("m3", "M3: Confounded Fork (X0->X1, X0->X2, key=X0)", "causal_active_learning/integrations/citnp/configs/benchmark_m3_fork_non_t.yaml"),
    ("m5", "M5: Direct+Mediated Tri. (X1->X0->X2, X1->X2, key=X0)", "causal_active_learning/integrations/citnp/configs/benchmark_m5_tri_med_non_t.yaml"),
    ("fig4", "ABCI Figure 4 DAG (T=X2 [X3], Y=X4 [X5])", "causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml"),
]


def main() -> None:
    out_root = Path("/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/unfiltered_check")
    plot_dir = out_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_tasks = 20
    n_reg = 40
    seed = 0
    n_mc = 2000
    quad_points = 256

    # Unfiltered IW(alpha0=0.75): identical to oracle_d5_iw_a075_sc_filter.yaml except scm_filter=None
    data_cfg = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml")
    data_cfg.scm_filter = None
    prior = oracle_prior(data_cfg)  # exact (no allow_unfiltered needed!)

    broad_cfg = load_config(_REPO_ROOT / "CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter_broad.yaml")
    gp_p0 = rao_blackwell_graph_prior(
        data_cfg, n=50000, seed=0, num_nodes=5,
        cache_path="/home/ruyan/Documents/al_diagnostics/outputs/bge_oracle_iw075/graph_prior_d5.pkl",
    )
    gp_broad = rao_blackwell_graph_prior(
        broad_cfg, n=50000, seed=0, num_nodes=5,
        cache_path="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks/prior_analysis/graph_prior_d5_broad_v2.pkl",
    )
    orc_p0 = LinGaussOracle(5, log_graph_prior=gp_p0, prior=prior)
    orc_broad = LinGaussOracle(5, log_graph_prior=gp_broad, prior=prior)

    base_dir = Path("/home/ruyan/Documents/al_diagnostics/checkpoint/d5_iw075__l_lw_joint__muon_qknorm_bf16_bs64_s0")
    broad_dir = Path("/home/ruyan/Documents/al_diagnostics/checkpoint/d5_iw075_filter_broad__l_lw_joint_mean__muon_lr6e-4_qknorm_bf16_bs512_e800_gh200_s0")

    print(f"Loading Base & Broad-800ep CITNP on {device}...", flush=True)
    m_base = load_model(str(base_dir / "best_model.pt"), str(base_dir / "resolved_model_config.yaml"), device, num_nodes=5)
    m_broad = load_model(str(broad_dir / "last_model.pt"), str(broad_dir / "resolved_model_config.yaml"), device, num_nodes=5)

    all_summary = []
    t_all = time.time()

    for bkey, btitle, ypath in BENCH_LIST:
        t0 = time.time()
        spec = load_experiment(str(_REPO_ROOT / ypath))
        D = int(spec.num_variables)
        adj = spec.adjacency()
        assert adj is not None
        T, Y = int(spec.treatment), int(spec.outcome)
        non_T = [j for j in range(D) if j != T]
        regime_specs = build_17_regime_specs(D, T)
        cond_order = [c for c, _, _ in regime_specs]
        x_labels = [_format_subset_label(c) for c in cond_order]

        groups: list[tuple[str, list[str]]] = []
        gidx: dict[str, int] = {}
        for cn, gname, _ in regime_specs:
            if gname not in gidx:
                gidx[gname] = len(groups)
                groups.append((gname, []))
            groups[gidx[gname]][1].append(cn)

        tasks = build_tasks(spec, data_cfg, seed, list(range(n_tasks)))
        sds = [float(np.sqrt(max(t.environment.scm.do_dist(T, Y)[1], 1e-12))) for t in tasks]
        print(f"\n[{bkey.upper()}] Unfiltered IW(0.75): {len(tasks)} tasks, sd(Y|do(T)) med={np.median(sds):.2f}, max={np.max(sds):.2f}", flush=True)

        rows = []
        for task in tasks:
            t_idx = task.task
            scm = task.environment.scm
            psi_t = task.query.treatment_values.to(dtype=torch.float64)
            psi = psi_t.numpy().astype(np.float64)
            t_slope, t_var = scm.do_dist(T, Y)
            t_sd = float(np.sqrt(max(t_var, 1e-12)))
            truth_mix = task.environment.true_query_distribution(T, Y, psi_t)

            init_rng = np.random.default_rng([seed, t_idx, 0, INITIAL_CONTEXT_STREAM])
            x0 = task.environment.sample_observational(spec.initial_observational_rows, init_rng).numpy()
            m0 = np.zeros_like(x0, dtype=bool)

            rng = np.random.default_rng([seed, t_idx, 7777])
            node_samples = {}
            for j in non_T + [T]:
                dv = rng.uniform(-6.0, 6.0, size=n_reg)
                node_samples[j] = scm.sample(n_reg, j, dv, rng)

            for c_idx, (cn, gname, combo) in enumerate(regime_specs):
                if combo:
                    cx = np.concatenate([x0] + [node_samples[j][0] for j in combo], axis=0)
                    cm = np.concatenate([m0] + [node_samples[j][1] for j in combo], axis=0)
                else:
                    cx, cm = x0, m0

                # Base CITNP
                mu_b, sd_b, lw_b = predict_mixture(m_base, cx, cm, T, Y, psi, device=device)
                kl_base = float(query_kl(truth_mix, UnivariateGaussianMixture(mu_b[0].cpu(), sd_b[0].cpu(), lw_b[0].cpu()), quad_points))

                # Broad-800ep CITNP
                mu_n, sd_n, lw_n = predict_mixture(m_broad, cx, cm, T, Y, psi, device=device)
                kl_broad = float(query_kl(truth_mix, UnivariateGaussianMixture(mu_n[0].cpu(), sd_n[0].cpu(), lw_n[0].cpu()), quad_points))

                # Exact BGe (P0 RB prior)
                orc_p0.fit(cx, cm)
                o_lw, o_sl, o_vr = orc_p0.predictive_components(T, Y, n_mc=n_mc, seed=t_idx * 100 + c_idx, budget="total")
                kl_bge_p0 = float(query_kl(truth_mix, components_to_mixture(o_lw, o_sl, o_vr, psi_t), quad_points))

                # Exact BGe (Broad RB prior)
                orc_broad.fit(cx, cm)
                b_lw, b_sl, b_vr = orc_broad.predictive_components(T, Y, n_mc=n_mc, seed=t_idx * 100 + c_idx, budget="total")
                kl_bge_broad = float(query_kl(truth_mix, components_to_mixture(b_lw, b_sl, b_vr, psi_t), quad_points))

                # Known-graph NIG floor
                k_lw, k_sl, k_vr = known_graph_posterior_components(cx, cm, adj, T, Y, prior=prior, n_mc=n_mc, seed=10000 + t_idx * 100 + c_idx)
                kl_floor = float(query_kl(truth_mix, components_to_mixture(k_lw, k_sl, k_vr, psi_t), quad_points))

                rows.append(dict(
                    benchmark=bkey, task=t_idx, condition=cn, group=gname, true_sd=t_sd,
                    kl_base=kl_base, kl_broad800=kl_broad,
                    kl_bge_p0=kl_bge_p0, kl_bge_broad=kl_bge_broad, kl_floor=kl_floor,
                ))

            if (t_idx + 1) % 5 == 0:
                print(f"  [{bkey.upper()}] task {t_idx+1}/{n_tasks} ({time.time()-t0:.1f}s)", flush=True)

        df = pd.DataFrame(rows)
        df.to_csv(out_root / f"unfiltered_{bkey}.csv", index=False)

        print(f"=== {bkey.upper()} UNFILTERED IW(0.75) Summary (Mean / Median KL in nats) ===")
        for gname, gconds in groups:
            sub = df[df["condition"].isin(gconds)]
            r = {"benchmark": bkey, "group": gname}
            parts = []
            for col, lbl in [
                ("kl_base", "Base"),
                ("kl_broad800", "Broad800"),
                ("kl_bge_p0", "BGe_P0"),
                ("kl_bge_broad", "BGe_Broad"),
                ("kl_floor", "Floor"),
            ]:
                vals = sub[col].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                r[f"{lbl}_mean"] = float(np.mean(vals))
                r[f"{lbl}_med"] = float(np.median(vals))
                parts.append(f"{lbl}={r[f'{lbl}_mean']:.4f}/{r[f'{lbl}_med']:.4f}")
            r["Broad800_vs_BGeBroad_mean"] = r["Broad800_mean"] / max(r["BGe_Broad_mean"], 1e-9)
            r["Broad800_vs_BGeBroad_med"] = r["Broad800_med"] / max(r["BGe_Broad_med"], 1e-9)
            all_summary.append(r)
            print(f"  {gname:18s}: " + " | ".join(parts) + f"  [Broad800/BGe_Broad: mean {r['Broad800_vs_BGeBroad_mean']:.2f}x, med {r['Broad800_vs_BGeBroad_med']:.2f}x]")

        # 5-bar 17-regime plot matching our exact Stage 1 layout
        bar_methods = [
            ("kl_base", "Base CITNP (filtered P0)", "#9ecae1"),
            ("kl_broad800", "Broad-800ep CITNP (filtered)", "#08519c"),
            ("kl_bge_p0", "Exact BGe (P0 graph prior)", "#74c476"),
            ("kl_bge_broad", "Exact BGe (Broad graph prior)", "#006d2c"),
            ("kl_floor", "Known-graph NIG (floor)", "#444444"),
        ]
        n_m = len(bar_methods)
        x = np.arange(len(cond_order), dtype=float)
        width = 0.82 / n_m

        fig, (ax_mean, ax_med) = plt.subplots(2, 1, figsize=(17.5, 9.4), dpi=160, sharex=True)
        dividers, group_centers = [], []
        cursor = 0
        for gname, gconds in groups:
            g_len = len(gconds)
            group_centers.append((gname, cursor + (g_len - 1) / 2.0))
            cursor += g_len
            if cursor < len(cond_order):
                dividers.append(cursor - 0.5)

        for ax, stat_kind, ptitle, ylabel in (
            (ax_mean, "mean", f"Mean KL across all 17 regimes @ n_reg={n_reg} (UNFILTERED IW alpha0=0.75)", "Mean KL (nats, log scale)"),
            (ax_med, "median", f"Median KL across all 17 regimes @ n_reg={n_reg} (UNFILTERED IW alpha0=0.75)", "Median KL (nats, log scale)"),
        ):
            y_pos = []
            for m_i, (col, lbl, color) in enumerate(bar_methods):
                ys, ylo, yhi = [], [], []
                for cn in cond_order:
                    vals = df.loc[df["condition"] == cn, col].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if stat_kind == "mean":
                        v = float(np.mean(vals))
                        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                        ys.append(v); ylo.append(min(se, v * 0.88)); yhi.append(se)
                        y_pos.extend([max(v - se, v * 0.2), v + se])
                    else:
                        v = float(np.median(vals))
                        ys.append(v); y_pos.append(v)
                off = (m_i - (n_m - 1) / 2.0) * width
                kw = dict(width=width * 0.94, color=color, alpha=0.92, label=lbl, zorder=3)
                if stat_kind == "mean":
                    ax.bar(x + off, ys, yerr=[ylo, yhi], capsize=1.8, error_kw=dict(lw=0.75, color="#222222", alpha=0.85, zorder=4), **kw)
                else:
                    ax.bar(x + off, ys, **kw)
            for dv in dividers:
                ax.axvline(dv, color="#888888", ls="--", lw=1.0, alpha=0.85, zorder=2)
            ax.set_yscale("log")
            ax.set_ylim(max(min(y_pos) * 0.65, 1e-4), max(y_pos) * (3.2 if stat_kind == "mean" else 1.8))
            ax.set_xlim(-0.65, len(cond_order) - 0.35)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_title(ptitle, fontsize=11.5, pad=8)
            ax.grid(True, axis="y", which="both", alpha=0.22, zorder=0)
            if stat_kind == "mean":
                for gname, gcx in group_centers:
                    ax.text(
                        gcx, 0.93, gname, transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=9.2, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f0f0", edgecolor="#666666", lw=0.9),
                        zorder=5,
                    )
        ax_med.set_xticks(x)
        ax_med.set_xticklabels(x_labels, fontsize=8.8)
        ax_med.set_xlabel("Intervened node subset (added to 64 observational rows)", fontsize=10.5, labelpad=8)
        handles, labels = ax_mean.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=n_m, fontsize=9.0, frameon=True, bbox_to_anchor=(0.5, 0.955))
        fig.suptitle(f"{btitle} — UNFILTERED IW (alpha0=0.75, n={n_tasks} tasks): Exact BGe vs Filtered CITNP", fontsize=12.6, y=0.995)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
        out_png = plot_dir / f"unfiltered_17regimes_{bkey}.png"
        fig.savefig(out_png, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_png}", flush=True)

    sdf = pd.DataFrame(all_summary)
    sdf.to_csv(out_root / "unfiltered_17regimes_summary.csv", index=False)
    print(f"\nAll 4 unfiltered benchmarks finished in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()

