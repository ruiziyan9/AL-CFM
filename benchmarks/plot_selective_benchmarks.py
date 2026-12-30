"""Plot Stage 1 (static interventional prediction) and Stage 2 (active learning)
comparisons across the selective benchmarks (M2, M3, M5) for all three methods:
  - Ours (CITNP)
  - ABCI-Linear-IW
  - Exact BGe Oracle

Usage:
  python benchmarks/plot_selective_benchmarks.py --root <OUT_ROOT> --stage static
  python benchmarks/plot_selective_benchmarks.py --root <OUT_ROOT> --stage al
  python benchmarks/plot_selective_benchmarks.py --root <OUT_ROOT> --stage both
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from causal_active_learning.evaluation.plots import draw_graph  # noqa: E402
from causal_active_learning.integrations.citnp.experiment import (  # noqa: E402
    load_experiment,
)

BENCHMARKS = [
    (
        "m2",
        "M2: Mediation Chain\n(X1→X0→X2, key=X0)",
        _REPO_ROOT
        / "causal_active_learning/integrations/citnp/configs/benchmark_m2_mediation_non_t.yaml",
    ),
    (
        "m3",
        "M3: Confounded Fork\n(X0→X1, X0→X2, key=X0)",
        _REPO_ROOT
        / "causal_active_learning/integrations/citnp/configs/benchmark_m3_fork_non_t.yaml",
    ),
    (
        "m5",
        "M5: Direct+Mediated Tri.\n(X1→X0→X2, X1→X2, key=X0)",
        _REPO_ROOT
        / "causal_active_learning/integrations/citnp/configs/benchmark_m5_tri_med_non_t.yaml",
    ),
]

DESIGN_MAP = {
    "expected_information_gain": "eig",
    "abci_u_cr": "eig",
    "abci_u_cd": "discovery",
    "u_cd": "discovery",
    "random": "random",
    "abci_random": "random",
    "observational": "observational",
    "abci_observational": "observational",
}

PER_METHOD_STYLE = {
    "eig": ("EIG", "#1f77b4", "-", True),
    "discovery": ("U_CD (Discovery)", "#9467bd", "-.", True),
    "random": ("Random", "#ff7f0e", "-", True),
    "observational": ("Observational", "#555555", "--", False),
}

METHOD_COLORS = {
    "ours": "#6baed6",
    "ours_ft": "#9467bd",
    "ours_broad800": "#08519c",
    "ours_rollout": "#d62728",
    "abci": "#ff7f0e",
    "bge": "#2ca02c",
}


def _t_ci(vals: np.ndarray):
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    lv = np.log(np.maximum(vals, 1e-12))
    lm = float(np.mean(lv))
    lse = float(np.std(lv, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    lh = float(stats.t.ppf(0.975, n - 1) * lse) if n > 1 else 0.0
    return m, max(m - h, 0.0), m + h, float(np.exp(lm)), float(np.exp(lm - lh)), float(np.exp(lm + lh))


def _draw_benchmark_dag(ax, edges, treatment=1, outcome=2, key_node=0):
    """Draw a clean 0-indexed 5-node DAG diagram for M2/M3/M5."""
    from matplotlib.patches import Circle, FancyArrowPatch

    # Well-spaced horizontal layout matching X1 -- X0 -- X2 with collider X3 and distractor X4
    pos = {
        1: (-1.4, 0.55),   # T = X1
        0: (0.0, 0.80),    # Key = X0
        2: (1.4, 0.55),    # Y = X2
        3: (-0.35, -0.55), # Collider X3
        4: (0.95, -0.55),  # Distractor X4
    }
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.05, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")

    r = 0.28
    for u, v in edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        sx, sy = x1 + r * dx / dist, y1 + r * dy / dist
        ex, ey = x2 - r * dx / dist, y2 - r * dy / dist
        # Slight curve on direct edge 1->2 curving below X0 so it clears cleanly
        rad = 0.25 if (u, v) == (1, 2) else 0.0
        arrow = FancyArrowPatch(
            (sx, sy),
            (ex, ey),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5,head_width=3",
            color="#333333",
            lw=1.3,
            zorder=2,
        )
        ax.add_patch(arrow)

    for node, (nx, ny) in pos.items():
        if node == treatment:
            fc, ls, lbl = "#cfe2f3", "--", f"X{node}\n(T)"
        elif node == outcome:
            fc, ls, lbl = "#fce5cd", "-", f"X{node}\n(Y)"
        elif node == key_node:
            fc, ls, lbl = "#d9ead3", "-", f"X{node}\n(key)"
        else:
            fc, ls, lbl = "#f3f3f3", "-", f"X{node}"
        circ = Circle((nx, ny), r, facecolor=fc, edgecolor="#222222", lw=1.2, ls=ls, zorder=3)
        ax.add_patch(circ)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)


# --------------------------------------------------------------------------- #
# STAGE 1: STATIC INTERVENTIONAL PREDICTION (ALL 17 REGIME COMBINATIONS)
# --------------------------------------------------------------------------- #
def _format_subset_label(cn: str) -> str:
    if cn == "obs":
        return "obs\nonly"
    parts = cn.split("+")
    if len(parts) == 1:
        return parts[0]
    return parts[0] + "\n" + "\n".join(f"+{p}" for p in parts[1:])


def plot_static(root: Path) -> None:
    out_dir = root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact 17-regime grouping matching the Figure 4 17-regime benchmark layout:
    # K0 (1), K1 (4), K2 (6), K3 (4), K4 (1), do(T) (1)
    groups = [
        ("K0", ["obs"]),
        ("K1 (single)", ["X0", "X2", "X3", "X4"]),
        ("K2 (all 6 pairs)", ["X0+X2", "X0+X3", "X0+X4", "X2+X3", "X2+X4", "X3+X4"]),
        ("K3 (all 4 triples)", ["X0+X2+X3", "X0+X2+X4", "X0+X3+X4", "X2+X3+X4"]),
        ("K4", ["X0+X2+X3+X4"]),
        ("do(T)", ["X1"]),
    ]
    cond_order = [c for _, cs in groups for c in cs]
    x_labels = [_format_subset_label(c) for c in cond_order]

    # Exact 4-bar style matching the Figure 4 17-regime benchmark
    bar_methods_all = [
        ("kl_citnp", "Ours (CITNP)", "#1f77b4"),
        ("kl_abci", "ABCI-Linear-IW", "#ff7f0e"),
        ("kl_bge_rb", "Bayes Oracle (Exact BGe)", "#2ca02c"),
        ("kl_known_graph", "Known-graph NIG (floor)", "#444444"),
    ]
    summary_cols = [
        "kl_citnp",
        "kl_abci",
        "kl_bge_rb",
        "kl_bge_unif",
        "kl_known_graph",
        "kl_naive_obs",
    ]

    summary_rows = []
    for key, title, cfg_path in BENCHMARKS:
        sdir = root / key / "static"
        step1_path = sdir / "step1_citnp_bge.csv"
        if not step1_path.is_file():
            print(f"WARNING: missing {step1_path}, skipping {key}")
            continue
        df1 = pd.read_csv(step1_path)
        abci_csv = sdir / "step2_abci.csv"
        if abci_csv.is_file():
            df2 = pd.read_csv(abci_csv)
            df = df1.merge(df2.drop(columns=["task", "condition"]), on="row_id", how="inner")
        else:
            df = df1

        meta_path = sdir / "meta.json"
        meta = {}
        if meta_path.is_file():
            import json

            meta = json.loads(meta_path.read_text())
        n_tasks = int(df["task"].nunique())
        n_obs = int(meta.get("n_obs", 64))
        n_reg = int(meta.get("n_reg", 40))

        for gname, gconds in groups:
            for cn in gconds:
                sub = df[df["condition"] == cn]
                row = {"benchmark": key, "group": gname, "condition": cn}
                for col in summary_cols:
                    if col in sub.columns:
                        vals = sub[col].to_numpy(dtype=float)
                        vals = vals[np.isfinite(vals)]
                        row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
                        row[f"{col}_se"] = (
                            float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                            if len(vals) > 1
                            else 0.0
                        )
                        row[f"{col}_med"] = float(np.median(vals)) if len(vals) else np.nan
                summary_rows.append(row)

        bar_methods = [m for m in bar_methods_all if m[0] in df.columns]
        n_m = len(bar_methods)
        x = np.arange(len(cond_order), dtype=float)
        width = 0.78 / n_m

        fig, (ax_mean, ax_med) = plt.subplots(
            2, 1, figsize=(16.5, 9.2), dpi=160, sharex=True
        )

        # Compute group divider positions & centers
        dividers = []
        group_centers = []
        cursor = 0
        for gname, gconds in groups:
            g_len = len(gconds)
            group_centers.append((gname, cursor + (g_len - 1) / 2.0))
            cursor += g_len
            if cursor < len(cond_order):
                dividers.append(cursor - 0.5)

        for ax, stat_kind, panel_title, ylabel in (
            (
                ax_mean,
                "mean",
                f"Mean KL across all 17 regime combinations at $n_{{\\mathrm{{reg}}}}={n_reg}$ rows/node ($\\psi \\in [2, 5]$)",
                "Mean KL (nats, log scale)",
            ),
            (
                ax_med,
                "median",
                f"Median KL across all 17 regime combinations at $n_{{\\mathrm{{reg}}}}={n_reg}$ rows/node ($\\psi \\in [2, 5]$)",
                "Median KL (nats, log scale)",
            ),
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
                        # Clip lower error bar cleanly for log axis
                        yerr_lo.append(min(se, val * 0.88))
                        yerr_hi.append(se)
                        y_all_pos.extend([max(val - se, val * 0.2), val + se])
                    else:
                        val = float(np.median(vals))
                        ys.append(val)
                        y_all_pos.append(val)

                offset = (m_i - (n_m - 1) / 2.0) * width
                kw = dict(
                    width=width * 0.94,
                    color=color,
                    alpha=0.90,
                    label=lbl,
                    zorder=3,
                )
                if stat_kind == "mean":
                    ax.bar(
                        x + offset,
                        ys,
                        yerr=[yerr_lo, yerr_hi],
                        capsize=2.0,
                        error_kw=dict(lw=0.85, color="#222222", alpha=0.85, zorder=4),
                        **kw,
                    )
                else:
                    ax.bar(x + offset, ys, **kw)

            for dv in dividers:
                ax.axvline(dv, color="#888888", ls="--", lw=1.0, alpha=0.85, zorder=2)

            ax.set_yscale("log")
            y_min = max(min(y_all_pos) * 0.65, 1e-4)
            y_max = max(y_all_pos) * (3.2 if stat_kind == "mean" else 1.8)
            ax.set_ylim(y_min, y_max)
            ax.set_xlim(-0.65, len(cond_order) - 0.35)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_title(panel_title, fontsize=11.5, pad=8)
            ax.grid(True, axis="y", which="both", alpha=0.22, zorder=0)

            if stat_kind == "mean":
                for gname, gcx in group_centers:
                    ax.text(
                        gcx,
                        0.93,
                        gname,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=9.2,
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.22",
                            facecolor="#f0f0f0",
                            edgecolor="#666666",
                            lw=0.9,
                        ),
                        zorder=5,
                    )

        ax_med.set_xticks(x)
        ax_med.set_xticklabels(x_labels, fontsize=8.8)
        ax_med.set_xlabel(
            f"Intervened node subset (added to {n_obs} observational rows)",
            fontsize=10.5,
            labelpad=8,
        )

        handles, labels = ax_mean.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=n_m,
            fontsize=9.8,
            frameon=True,
            bbox_to_anchor=(0.5, 0.955),
        )
        clean_title = title.replace("\n", " ")
        fig.suptitle(
            f"{clean_title} (Filtered IW $\\alpha_0=0.75$, $n={n_tasks}$ tasks): "
            f"All 17 Regime Combinations @ $n_{{\\mathrm{{reg}}}}={n_reg}$",
            fontsize=13.0,
            y=0.995,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
        out_path = out_dir / f"stage1_17regimes_{key}.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "stage1_17regimes_summary.csv", index=False)
    print("\n=== Stage 1 (17 Regime Combinations) Mean KL Summary ===")
    cols_show = ["benchmark", "group", "condition"] + [
        f"{c}_mean" for c in ("kl_citnp", "kl_abci", "kl_bge_rb", "kl_known_graph")
        if f"{c}_mean" in summary_df.columns
    ]
    print(summary_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# --------------------------------------------------------------------------- #
# STAGE 2: ACTIVE LEARNING LOOP
# --------------------------------------------------------------------------- #
def _summarise_al(df: pd.DataFrame) -> pd.DataFrame:
    per_task = (
        df.groupby(["benchmark", "method", "design", "step", "task"], as_index=False)[
            "query_kl_to_truth"
        ]
        .mean()
    )
    rows = []
    for (bm, method, design, step), g in per_task.groupby(
        ["benchmark", "method", "design", "step"], sort=True
    ):
        vals = g["query_kl_to_truth"].to_numpy(dtype=float)
        m, lo, hi, gm, glo, ghi = _t_ci(vals)
        rows.append(
            dict(
                benchmark=bm,
                method=method,
                design=design,
                step=int(step),
                num_tasks=len(vals),
                mean=m,
                ci_low=lo,
                ci_high=hi,
                median=float(np.median(vals)),
                geomean=gm,
                gm_ci_low=glo,
                gm_ci_high=ghi,
            )
        )
    return pd.DataFrame(rows)


def plot_al(root: Path) -> None:
    out_dir = root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for key, _, _ in BENCHMARKS:
        for method in ("ours", "ours_ft", "ours_broad800", "ours_rollout", "abci", "bge"):
            p = root / key / method / "al_steps.csv"
            if not p.is_file():
                print(f"WARNING: missing {p}, skipping ({key}, {method})")
                continue
            df = pd.read_csv(p)
            df = df[df["strategy"].isin(DESIGN_MAP)].copy()
            df["design"] = df["strategy"].map(DESIGN_MAP)
            df["benchmark"] = key
            df["method"] = method
            keep = ["benchmark", "method", "design", "task", "restart", "step", "chosen_node", "query_kl_to_truth"]
            frames.append(df[keep])
    if not frames:
        raise SystemExit("No Stage 2 al_steps.csv files found.")

    raw = pd.concat(frames, ignore_index=True)
    summary = _summarise_al(raw)
    summary.to_csv(out_dir / "stage2_al_curves_summary.csv", index=False)

    # Compact summary table at steps 0, 5, 10, 25
    max_s = int(raw["step"].max())
    tbl_rows = []
    per_task = raw.groupby(["benchmark", "method", "design", "step", "task"], as_index=False)[
        "query_kl_to_truth"
    ].mean()
    for (bm, method, design), g in per_task.groupby(["benchmark", "method", "design"], sort=True):
        piv = g.pivot(index="task", columns="step", values="query_kl_to_truth")
        r = {"benchmark": bm, "method": method, "design": design}
        for s in sorted({0, 5, 10, max_s}):
            if s in piv.columns:
                r[f"mean_s{s}"] = float(piv[s].mean())
                r[f"med_s{s}"] = float(piv[s].median())
        # Also record fraction of EIG steps choosing key node X0
        if design == "eig":
            sub_e = raw[(raw.benchmark == bm) & (raw.method == method) & (raw.design == "eig") & (raw.step > 0)]
            r["frac_do_X0"] = float((sub_e["chosen_node"].astype(str).isin(["0", "0.0"])).mean())
        else:
            r["frac_do_X0"] = np.nan
        tbl_rows.append(r)
    tbl = pd.DataFrame(tbl_rows)
    tbl.to_csv(out_dir / "stage2_al_summary_table.csv", index=False)
    print("\n=== Stage 2 Active Learning Summary (Non-T intervenable, 10 tasks x 3 restarts) ===")
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    graph_specs = {
        key: load_experiment(str(cfg_path)).graph_description()
        for key, _, cfg_path in BENCHMARKS
    }

    # 1. Separate per-method 3-panel figures (EIG, Random, Observational)
    for mkey, mtitle, eig_lbl in (
        ("bge", "Exact BGe Oracle", "EIG"),
        ("abci", "ABCI-Linear-IW", "U_CR (EIG)"),
        ("ours", "Base CITNP (Old Prior)", "EIG"),
        ("ours_ft", "Fine-tuned CITNP", "EIG"),
        ("ours_broad800", "Broad-800ep CITNP (New Prior)", "EIG"),
        ("ours_rollout", "Rollout-1200ep CITNP (AL-Rollout Prior)", "EIG"),
    ):
        sub_m = summary[summary["method"] == mkey]
        if sub_m.empty:
            continue
        for log_scale, suffix in ((False, ""), (True, "_log")):
            fig = plt.figure(figsize=(15.5, 5.2), dpi=160)
            grid = fig.add_gridspec(2, 3, height_ratios=[4.2, 1.3], hspace=0.40, wspace=0.22)
            first_ax = None
            y_col = "geomean" if log_scale else "mean"
            lo_col = "gm_ci_low" if log_scale else "ci_low"
            hi_col = "gm_ci_high" if log_scale else "ci_high"
            for idx, (key, title, _) in enumerate(BENCHMARKS):
                ax = fig.add_subplot(grid[0, idx])
                first_ax = first_ax or ax
                psub = sub_m[sub_m["benchmark"] == key]
                for design in ("eig", "discovery", "random", "observational"):
                    d = psub[psub["design"] == design].sort_values("step")
                    if d.empty:
                        continue
                    dlbl, color, ls, band = PER_METHOD_STYLE[design]
                    lbl = eig_lbl if design == "eig" else dlbl
                    ax.plot(
                        d["step"],
                        d[y_col],
                        color=color,
                        ls=ls,
                        lw=2.0 if design != "observational" else 1.6,
                        label=lbl,
                    )
                    if band:
                        ax.fill_between(d["step"], d[lo_col], d[hi_col], color=color, alpha=0.15, lw=0)
                ax.set_title(title, fontsize=10.0)
                ax.set_xlabel("Acquisitions (3 rows each)")
                ax.set_xlim(0, max_s)
                if log_scale:
                    ax.set_yscale("log")
                if idx == 0:
                    ax.set_ylabel(
                        "Query KL (nats, geom. mean)" if log_scale else "Query KL (nats)"
                    )
                ax.grid(True, which="both" if log_scale else "major", alpha=0.25)

                gax = fig.add_subplot(grid[1, idx])
                gd = graph_specs[key]
                _draw_benchmark_dag(gax, gd["edges"], treatment=gd["treatment"], outcome=gd["outcome"], key_node=0)

            handles, labels = first_ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=len(labels),
                fontsize=9.5,
                frameon=True,
                bbox_to_anchor=(0.5, 1.01),
            )
            fig.suptitle(
                f"{mtitle} — Selective Benchmarks Active Learning (non-T intervenable)",
                fontsize=12.0,
                y=1.07,
            )
            out_path = out_dir / f"stage2_al_{mkey}{suffix}.png"
            fig.savefig(out_path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {out_path}")

    # 2. Combined 3-panel EIG comparison (Old-Prior, Broad-800ep, Rollout-1200ep, ABCI U_CR, BGe EIG + Obs baselines)
    has_modern_ours = any(
        not summary[summary["method"] == m].empty for m in ("ours_broad800", "ours_rollout")
    )
    m_all = (
        ("ours", "ours_broad800", "ours_rollout", "abci", "bge")
        if has_modern_ours
        else ("ours", "ours_ft", "abci", "bge")
    )
    m_order = [m for m in m_all if not summary[summary["method"] == m].empty]
    m_labels = {
        "ours": ("Old-Prior CITNP EIG", "Old-Prior CITNP Obs"),
        "ours_ft": ("Fine-tuned CITNP EIG", "Fine-tuned CITNP Obs"),
        "ours_broad800": ("Broad-800ep CITNP EIG", "Broad-800ep CITNP Obs"),
        "ours_rollout": ("Rollout-1200ep CITNP EIG", "Rollout-1200ep CITNP Obs"),
        "abci": ("ABCI-Linear-IW U_CR", "ABCI-Linear-IW Obs"),
        "bge": ("Exact BGe Oracle EIG", "Exact BGe Oracle Obs"),
    }
    for log_scale, suffix in ((False, ""), (True, "_log")):
        fig = plt.figure(figsize=(16.2, 5.8), dpi=160)
        grid = fig.add_gridspec(2, 3, height_ratios=[4.2, 1.3], hspace=0.40, wspace=0.22)
        first_ax = None
        y_col = "geomean" if log_scale else "mean"
        lo_col = "gm_ci_low" if log_scale else "ci_low"
        hi_col = "gm_ci_high" if log_scale else "ci_high"
        highlight_key = "ours_rollout" if "ours_rollout" in m_order else "ours_broad800"
        for idx, (key, title, _) in enumerate(BENCHMARKS):
            ax = fig.add_subplot(grid[0, idx])
            first_ax = first_ax or ax
            psub = summary[summary["benchmark"] == key]
            for mkey in m_order:
                d = psub[(psub["method"] == mkey) & (psub["design"] == "eig")].sort_values("step")
                if d.empty:
                    continue
                c = METHOD_COLORS[mkey]
                lw = 2.4 if mkey == highlight_key else 2.0
                ax.plot(d["step"], d[y_col], color=c, ls="-", lw=lw, label=m_labels[mkey][0])
                ax.fill_between(d["step"], d[lo_col], d[hi_col], color=c, alpha=0.13, lw=0)
            for mkey in m_order:
                d = psub[(psub["method"] == mkey) & (psub["design"] == "observational")].sort_values("step")
                if d.empty:
                    continue
                c = METHOD_COLORS[mkey]
                ax.plot(d["step"], d[y_col], color=c, ls="--", lw=1.4, alpha=0.85, label=m_labels[mkey][1])
            ax.set_title(title, fontsize=10.0)
            ax.set_xlabel("Acquisitions (3 rows each)")
            ax.set_xlim(0, max_s)
            if log_scale:
                ax.set_yscale("log")
            if idx == 0:
                ax.set_ylabel("Query KL (nats, geom. mean)" if log_scale else "Query KL (nats)")
            ax.grid(True, which="both" if log_scale else "major", alpha=0.25)

            gax = fig.add_subplot(grid[1, idx])
            gd = graph_specs[key]
            _draw_benchmark_dag(gax, gd["edges"], treatment=gd["treatment"], outcome=gd["outcome"], key_node=0)

        handles, labels = first_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(m_order),
            fontsize=8.2 if len(m_order) >= 5 else 8.8,
            frameon=True,
            bbox_to_anchor=(0.5, 1.03),
        )
        if "ours_rollout" in m_order and "ours_broad800" in m_order:
            title_str = (
                "Stage 2: EIG Active Learning — Rollout-1200ep vs. Broad-800ep vs. Old-Prior CITNP "
                "vs. ABCI-Linear-IW vs. Exact BGe Oracle"
            )
        elif "ours_rollout" in m_order:
            title_str = (
                "Stage 2: EIG Active Learning — Rollout-1200ep vs. Old-Prior CITNP vs. ABCI-Linear-IW vs. Exact BGe Oracle"
            )
        elif "ours_broad800" in m_order:
            title_str = (
                "Stage 2: EIG Active Learning — Broad-800ep vs. Old-Prior CITNP vs. ABCI-Linear-IW vs. Exact BGe Oracle"
            )
        else:
            title_str = (
                "Stage 2: EIG Active Learning — Base vs. Fine-tuned CITNP vs. ABCI-Linear-IW vs. Exact BGe Oracle"
            )
        fig.suptitle(title_str, fontsize=12.0, y=1.10)
        out_path = out_dir / f"stage2_al_eig_comparison{suffix}.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # 3. Chosen-node selection frequency for EIG across available methods x 3 benchmarks
    present_methods = [
        (mkey, mname)
        for mkey, mname in (
            ("ours", "Old-Prior CITNP EIG"),
            ("ours_broad800", "Broad-800ep CITNP EIG"),
            ("ours_rollout", "Rollout-1200ep CITNP EIG"),
            ("abci", "ABCI-Linear-IW U_CR"),
            ("bge", "Exact BGe Oracle EIG"),
        )
        if not raw[(raw["method"] == mkey) & (raw["design"] == "eig") & (raw["step"] > 0)].empty
    ]
    n_rows = len(present_methods)
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(14.5, 3.3 * n_rows + 0.6), dpi=150, sharex=True, sharey=True, squeeze=False
    )
    node_order = ["0", "2", "3", "4", "observational"]
    node_labels = {"0": "do(X0) [KEY]", "2": "do(X2) [Y]", "3": "do(X3) [coll]", "4": "do(X4) [dist]", "observational": "obs"}
    node_colors = {"0": "#2ca02c", "2": "#1f77b4", "3": "#ff7f0e", "4": "#d62728", "observational": "#888888"}
    legend_handles: dict[str, object] = {}
    for r_i, (mkey, mname) in enumerate(present_methods):
        for c_i, (key, title, _) in enumerate(BENCHMARKS):
            ax = axes[r_i, c_i]
            sub = raw[(raw["benchmark"] == key) & (raw["method"] == mkey) & (raw["design"] == "eig") & (raw["step"] > 0)].copy()
            if sub.empty:
                continue
            sub["nkey"] = sub["chosen_node"].astype(str).replace({"0.0": "0", "1.0": "1", "2.0": "2", "3.0": "3", "4.0": "4"})
            tab = pd.crosstab(sub["step"], sub["nkey"], normalize="index")
            bottom = np.zeros(len(tab))
            for nk in node_order:
                if nk not in tab.columns:
                    continue
                bars = ax.bar(tab.index, tab[nk], bottom=bottom, width=0.95, color=node_colors[nk], label=node_labels[nk])
                if node_labels[nk] not in legend_handles:
                    legend_handles[node_labels[nk]] = bars[0]
                bottom += tab[nk].to_numpy()
            if r_i == 0:
                ax.set_title(title, fontsize=9.5)
            if c_i == 0:
                ax.set_ylabel(f"{mname}\nShare of runs", fontsize=9.0)
            if r_i == n_rows - 1:
                ax.set_xlabel("Step")
    ordered_labels = [node_labels[nk] for nk in node_order if node_labels[nk] in legend_handles]
    ordered_handles = [legend_handles[lbl] for lbl in ordered_labels]
    fig.legend(ordered_handles, ordered_labels, loc="upper center", ncol=len(ordered_labels), fontsize=9.0, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Stage 2 Diagnostic: Chosen Acquisition Node per Step (EIG / U_CR)", fontsize=12.0, y=1.10 if n_rows == 1 else 1.06)
    fig.tight_layout()
    out_path = out_dir / "stage2_al_chosen_nodes.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    # 4. Per-run trajectory raster (each horizontal row = 1 exact (task, restart) run over steps 1..25)
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap([node_colors[nk] for nk in node_order])
    norm = BoundaryNorm(np.arange(len(node_order) + 1) - 0.5, len(node_order))
    code_map = {nk: i for i, nk in enumerate(node_order)}

    fig, axes = plt.subplots(
        n_rows, 3, figsize=(15.0, 3.6 * n_rows + 0.8), dpi=160, sharex=True, sharey=True, squeeze=False
    )
    steps_grid = np.arange(1, max_s + 1)
    for r_i, (mkey, mname) in enumerate(present_methods):
        for c_i, (key, title, _) in enumerate(BENCHMARKS):
            ax = axes[r_i, c_i]
            sub = raw[(raw["benchmark"] == key) & (raw["method"] == mkey) & (raw["design"] == "eig") & (raw["step"] > 0)].copy()
            if sub.empty:
                continue
            sub["nkey"] = sub["chosen_node"].astype(str).replace({"0.0": "0", "1.0": "1", "2.0": "2", "3.0": "3", "4.0": "4"})
            sub["code"] = sub["nkey"].map(code_map)
            run_pairs = sorted(sub[["task", "restart"]].drop_duplicates().itertuples(index=False, name=None))
            run_idx = {pair: idx for idx, pair in enumerate(run_pairs)}
            mat = np.full((len(run_pairs), len(steps_grid)), np.nan)
            for row in sub.itertuples(index=False):
                ri = run_idx[(row.task, row.restart)]
                ci = int(row.step) - 1
                if 0 <= ci < len(steps_grid):
                    mat[ri, ci] = row.code

            ax.imshow(
                mat,
                aspect="auto",
                interpolation="nearest",
                cmap=cmap,
                norm=norm,
                extent=[0.5, max_s + 0.5, len(run_pairs) - 0.5, -0.5],
            )
            # Subtle white separators between tasks (every 3 restarts)
            tasks_unique = sorted({t for t, _ in run_pairs})
            n_rest = len(run_pairs) // max(len(tasks_unique), 1)
            for t_i in range(1, len(tasks_unique)):
                ax.axhline(t_i * n_rest - 0.5, color="white", lw=1.0, alpha=0.9)
            # Subtle vertical grid lines between steps
            for s_x in range(1, max_s):
                ax.axvline(s_x + 0.5, color="white", lw=0.35, alpha=0.45)

            if r_i == 0:
                ax.set_title(title, fontsize=9.8)
            if c_i == 0:
                ax.set_ylabel(f"{mname}\nRun (Task T0-T9 x 3)", fontsize=8.8)
                ax.set_yticks([t_i * n_rest + (n_rest - 1) / 2.0 for t_i in range(len(tasks_unique))])
                ax.set_yticklabels([f"T{t}" for t in tasks_unique], fontsize=7.5)
            if r_i == n_rows - 1:
                ax.set_xlabel("Acquisition step (time order)")
                ax.set_xticks([1, 5, 10, 15, 20, max_s])

    traj_handles = [Patch(facecolor=node_colors[nk], edgecolor="#333333", lw=0.5, label=node_labels[nk]) for nk in node_order]
    fig.legend(
        handles=traj_handles,
        loc="upper center",
        ncol=len(node_order),
        fontsize=9.2,
        frameon=True,
        bbox_to_anchor=(0.5, 1.015),
    )
    fig.suptitle(
        "Stage 2 Per-Run Acquisition Trajectories (Each Row = One Exact (Task, Restart) Run Across Steps 1-25)",
        fontsize=12.0,
        y=1.045,
    )
    fig.tight_layout()
    traj_path = out_dir / "stage2_al_trajectories.png"
    fig.savefig(traj_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {traj_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="Selective benchmarks output root")
    p.add_argument("--stage", choices=("static", "al", "both"), default="both")
    args = p.parse_args()
    root = Path(args.root)
    if args.stage in ("static", "both"):
        plot_static(root)
    if args.stage in ("al", "both"):
        plot_al(root)


if __name__ == "__main__":
    main()
