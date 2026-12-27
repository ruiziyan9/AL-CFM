"""Evaluate an additional CITNP checkpoint on the exact saved Stage 1 17-regime
contexts (`contexts.npz`) across M2, M3, and M5, and generate 5-bar comparison
plots (Base CITNP vs New CITNP vs ABCI-Linear-IW vs Exact BGe vs Known-graph NIG).
"""

from __future__ import annotations

import argparse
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

from benchmarks.plot_selective_benchmarks import BENCHMARKS, _format_subset_label  # noqa: E402
from causal_active_learning.distributions import UnivariateGaussianMixture  # noqa: E402
from causal_active_learning.strategies import query_kl  # noqa: E402
from CITNP.evaluation.model_api import load_model, predict_mixture  # noqa: E402


GROUPS = [
    ("K0", ["obs"]),
    ("K1 (single)", ["X0", "X2", "X3", "X4"]),
    ("K2 (all 6 pairs)", ["X0+X2", "X0+X3", "X0+X4", "X2+X3", "X2+X4", "X3+X4"]),
    ("K3 (all 4 triples)", ["X0+X2+X3", "X0+X2+X4", "X0+X3+X4", "X2+X3+X4"]),
    ("K4", ["X0+X2+X3+X4"]),
    ("do(T)", ["X1"]),
]


def _groups_from_meta(meta: dict) -> list[tuple[str, list[str]]]:
    """Build ordered (group_name, [cond_names]) from meta.json['regime_specs']."""
    groups: list[tuple[str, list[str]]] = []
    idx_by_name: dict[str, int] = {}
    for cn, gname, _ in meta["regime_specs"]:
        if gname not in idx_by_name:
            idx_by_name[gname] = len(groups)
            groups.append((gname, []))
        groups[idx_by_name[gname]][1].append(cn)
    return groups


BENCHMARK_META = {
    "m2": "M2: Mediation Chain (X1->X0->X2, key=X0)",
    "m3": "M3: Confounded Fork (X0->X1, X0->X2, key=X0)",
    "m5": "M5: Direct+Mediated Tri. (X1->X0->X2, X1->X2, key=X0)",
    "fig4": "ABCI Figure 4 DAG (T=X2 [X3], Y=X4 [X5])",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/ruyan/Documents/al_diagnostics/outputs/selective_benchmarks")
    p.add_argument("--benchmarks", default="m2,m3,m5", help="Comma-separated benchmark keys (e.g. fig4 or m2,m3,m5)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_config", required=True)
    p.add_argument("--tag", default="broad800")
    p.add_argument("--label", default="Broad-800ep CITNP (Ours)")
    p.add_argument("--quad_points", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    root = Path(args.root)
    out_dir = root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    col_new = f"kl_citnp_{args.tag}"
    bench_keys = [k.strip() for k in args.benchmarks.split(",") if k.strip()]

    t0 = time.time()
    print(f"Loading checkpoint {args.ckpt} on {args.device}...", flush=True)
    model = load_model(args.ckpt, args.model_config, args.device, num_nodes=5)

    summary_rows = []
    for key in bench_keys:
        title = BENCHMARK_META.get(key, key)
        sdir = root / key / "static"
        df1 = pd.read_csv(sdir / "step1_citnp_bge.csv")
        abci_csv = sdir / "step2_abci.csv"
        df = df1.merge(
            pd.read_csv(abci_csv).drop(columns=["task", "condition"]),
            on="row_id",
            how="inner",
        ) if abci_csv.is_file() else df1.copy()

        npz = np.load(sdir / "contexts.npz")
        meta = json.loads((sdir / "meta.json").read_text())
        groups = _groups_from_meta(meta)
        cond_order = [c for _, cs in groups for c in cs]
        x_labels = [_format_subset_label(c) for c in cond_order]
        n_obs = int(meta.get("n_obs", 64))
        n_reg = int(meta.get("n_reg", 40))
        n_tasks = int(df["task"].nunique())

        kls = []
        tb = time.time()
        for row in df.itertuples(index=False):
            rid = int(row.row_id)
            cx = npz[f"ctx_x_{rid}"]
            cm = npz[f"ctx_int_{rid}"].astype(bool)
            psi = npz[f"psi_{rid}"].astype(np.float64)
            T, Y = int(row.T), int(row.Y)
            mean_true = torch.as_tensor(float(row.true_slope) * psi, dtype=torch.float64)
            sd_true = torch.full_like(mean_true, float(row.true_sd))
            truth_mix = UnivariateGaussianMixture.gaussian(mean_true, sd_true)

            mu_i, sd_i, lw_i = predict_mixture(model, cx, cm, T, Y, psi, device=args.device)
            cmix = UnivariateGaussianMixture(mu_i[0].cpu(), sd_i[0].cpu(), lw_i[0].cpu())
            kls.append(float(query_kl(truth_mix, cmix, args.quad_points)))

        df[col_new] = kls
        df[["row_id", "task", "condition", col_new]].to_csv(
            sdir / f"step1_citnp_{args.tag}.csv", index=False
        )
        print(f"  [{key.upper()}] evaluated {len(kls)} contexts in {time.time() - tb:.1f}s", flush=True)

        # Print per-group mean & median comparison
        print(f"\n=== {key.upper()} Stage 1 Summary (Mean / Median KL in nats) ===")
        for gname, gconds in groups:
            sub = df[df["condition"].isin(gconds)]
            row_s = {"benchmark": key, "group": gname}
            parts = []
            for cname, lbl in [
                ("kl_citnp", "Base"),
                (col_new, args.tag),
                ("kl_abci", "ABCI"),
                ("kl_bge_rb", "BGe"),
                ("kl_known_graph", "Floor"),
            ]:
                if cname in sub.columns:
                    m = float(sub[cname].mean())
                    md = float(sub[cname].median())
                    row_s[f"{lbl}_mean"] = m
                    row_s[f"{lbl}_med"] = md
                    parts.append(f"{lbl}={m:.4f}/{md:.4f}")
            ratio_base = row_s["Base_mean"] / max(row_s["BGe_mean"], 1e-9)
            ratio_new = row_s[f"{args.tag}_mean"] / max(row_s["BGe_mean"], 1e-9)
            row_s["Base_vs_BGe"] = ratio_base
            row_s[f"{args.tag}_vs_BGe"] = ratio_new
            summary_rows.append(row_s)
            print(f"  {gname:18s}: " + " | ".join(parts) + f"  [ratio vs BGe: Base {ratio_base:.2f}x -> {args.tag} {ratio_new:.2f}x]")

        # Plot 5-bar 17-regime comparison figure
        bar_methods = [
            ("kl_citnp", "Base CITNP (P0, 500ep)", "#9ecae1"),
            (col_new, args.label, "#08519c"),
            ("kl_abci", "ABCI-Linear-IW", "#ff7f0e"),
            ("kl_bge_rb", "Bayes Oracle (Exact BGe)", "#2ca02c"),
            ("kl_known_graph", "Known-graph NIG (floor)", "#444444"),
        ]
        bar_methods = [m for m in bar_methods if m[0] in df.columns]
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

        for ax, stat_kind, panel_title, ylabel in (
            (ax_mean, "mean", f"Mean KL across all 17 regime combinations at n_reg={n_reg} rows/node (psi in [2, 5])", "Mean KL (nats, log scale)"),
            (ax_med, "median", f"Median KL across all 17 regime combinations at n_reg={n_reg} rows/node (psi in [2, 5])", "Median KL (nats, log scale)"),
        ):
            y_all_pos = []
            for m_i, (col, lbl, color) in enumerate(bar_methods):
                ys, yerr_lo, yerr_hi = [], [], []
                for cn in cond_order:
                    vals = df.loc[df["condition"] == cn, col].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if stat_kind == "mean":
                        val = float(np.mean(vals))
                        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                        ys.append(val)
                        yerr_lo.append(min(se, val * 0.88))
                        yerr_hi.append(se)
                        y_all_pos.extend([max(val - se, val * 0.2), val + se])
                    else:
                        val = float(np.median(vals))
                        ys.append(val)
                        y_all_pos.append(val)
                offset = (m_i - (n_m - 1) / 2.0) * width
                kw = dict(width=width * 0.94, color=color, alpha=0.92, label=lbl, zorder=3)
                if stat_kind == "mean":
                    ax.bar(x + offset, ys, yerr=[yerr_lo, yerr_hi], capsize=1.8, error_kw=dict(lw=0.75, color="#222222", alpha=0.85, zorder=4), **kw)
                else:
                    ax.bar(x + offset, ys, **kw)
            for dv in dividers:
                ax.axvline(dv, color="#888888", ls="--", lw=1.0, alpha=0.85, zorder=2)
            ax.set_yscale("log")
            ax.set_ylim(max(min(y_all_pos) * 0.65, 1e-4), max(y_all_pos) * (3.2 if stat_kind == "mean" else 1.8))
            ax.set_xlim(-0.65, len(cond_order) - 0.35)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_title(panel_title, fontsize=11.5, pad=8)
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
        ax_med.set_xlabel(f"Intervened node subset (added to {n_obs} observational rows)", fontsize=10.5, labelpad=8)
        handles, labels = ax_mean.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=n_m, fontsize=9.4, frameon=True, bbox_to_anchor=(0.5, 0.955))
        clean_title = title.replace("\n", " ")
        fig.suptitle(f"{clean_title} (n={n_tasks} tasks): Base vs {args.label} across All 17 Regimes", fontsize=12.8, y=0.995)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
        out_path = out_dir / f"stage1_17regimes_{key}_{args.tag}.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}", flush=True)

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(out_dir / f"stage1_17regimes_summary_{args.tag}.csv", index=False)
    print(f"\nAll done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
