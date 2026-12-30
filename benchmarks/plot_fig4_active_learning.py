"""Plot Figure 4 active learning results for Ours (CITNP), ABCI-Linear-IW, and
the exact BGe Oracle.

Produces (both linear-y and log-y variants, with ABCI Figure 4 two-panel +
DAG layout):
  1. Separate per-method figures showing EIG, Random, and Observational
     (plus U_CD discovery for ABCI if present; excludes random_fixed_value):
       - fig4_bge_oracle.png / fig4_bge_oracle_log.png
       - fig4_abci.png       / fig4_abci_log.png
       - fig4_ours.png       / fig4_ours_log.png
  2. Combined EIG comparison across all three methods on the same axes,
     together with observational design baselines:
       - fig4_eig_comparison.png / fig4_eig_comparison_log.png
  3. Numeric summary table:
       - fig4_comparison_summary.csv

Statistics: restarts are averaged within each task first, then mean and
95% Student-t CI (num_tasks - 1 df) are computed across tasks so every
comparison is paired at the task level.
"""

from __future__ import annotations

import argparse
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

DEFAULT_PANEL_A_CFG = (
    _REPO_ROOT
    / "causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml"
)
DEFAULT_PANEL_B_CFG = (
    _REPO_ROOT
    / "causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml"
)

PANEL_TITLES = {
    "a": "(a) All nodes intervenable",
    "b": "(b) X3 not intervenable",
}

# Canonical design names after mapping each source's strategy strings.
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

COMBINED_METHOD_COLOURS = {
    "ours": "#6baed6",
    "ours_new": "#08519c",
    "ours_rollout": "#d62728",
    "abci": "#ff7f0e",
    "bge": "#2ca02c",
}


def _find_steps_csv(folder: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = folder / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"None of {candidates} found in {folder}"
    )


def load_method_steps(
    folder: Path,
    panel: str,
    method_key: str,
    candidates: list[str],
) -> pd.DataFrame:
    path = _find_steps_csv(folder, candidates)
    df = pd.read_csv(path)
    df = df[df["strategy"].isin(DESIGN_MAP)].copy()
    df["design"] = df["strategy"].map(DESIGN_MAP)
    df["panel"] = panel
    df["method"] = method_key
    keep_cols = ["panel", "method", "design", "task", "restart", "step", "query_kl_to_truth"]
    return df[keep_cols]


def summarise_task_level(df: pd.DataFrame) -> pd.DataFrame:
    """Average restarts within each task, then compute task-level mean & 95% t-CI."""
    per_task = (
        df.groupby(["panel", "method", "design", "step", "task"], as_index=False)[
            "query_kl_to_truth"
        ]
        .mean()
    )
    rows = []
    for (panel, method, design, step), g in per_task.groupby(
        ["panel", "method", "design", "step"], sort=True
    ):
        vals = g["query_kl_to_truth"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        n = len(vals)
        mean = float(np.mean(vals)) if n else np.nan
        med = float(np.median(vals)) if n else np.nan
        gm = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-12))))) if n else np.nan
        if n > 1:
            se = float(np.std(vals, ddof=1) / np.sqrt(n))
            half = float(stats.t.ppf(0.975, n - 1) * se)
            log_vals = np.log(np.maximum(vals, 1e-12))
            log_m = float(np.mean(log_vals))
            log_se = float(np.std(log_vals, ddof=1) / np.sqrt(n))
            log_half = float(stats.t.ppf(0.975, n - 1) * log_se)
            gm_lo = float(np.exp(log_m - log_half))
            gm_hi = float(np.exp(log_m + log_half))
        else:
            se, half, gm_lo, gm_hi = np.nan, np.nan, np.nan, np.nan
        rows.append(
            dict(
                panel=panel,
                method=method,
                design=design,
                step=int(step),
                num_tasks=n,
                mean=mean,
                se=se,
                ci_low=max(mean - half, 0.0) if np.isfinite(half) else np.nan,
                ci_high=mean + half if np.isfinite(half) else np.nan,
                median=med,
                geomean=gm,
                gm_ci_low=gm_lo,
                gm_ci_high=gm_hi,
            )
        )
    return pd.DataFrame(rows)


def _attach_graphs(fig, grid, graph_specs: dict[str, dict]) -> None:
    gg = grid[0, 2].subgridspec(2, 1, hspace=0.35)
    for j, panel in enumerate(("a", "b")):
        gax = fig.add_subplot(gg[j, 0])
        spec = graph_specs[panel]
        draw_graph(
            gax,
            spec["num_variables"],
            spec["edges"],
            spec["treatment"],
            spec["outcome"],
            spec.get("intervenable_nodes"),
        )
        gax.set_title(PANEL_TITLES[panel], fontsize=8.5)


def plot_single_method(
    summary: pd.DataFrame,
    method_key: str,
    method_title: str,
    graph_specs: dict[str, dict],
    out_path: Path,
    *,
    log_scale: bool = False,
    eig_label: str = "EIG",
) -> None:
    sub = summary[summary["method"] == method_key]
    fig = plt.figure(figsize=(13.2, 4.9), dpi=160)
    grid = fig.add_gridspec(1, 3, width_ratios=[4.2, 4.2, 1.6], wspace=0.22)
    first_ax = None
    design_order = ["eig", "discovery", "random", "observational"]
    max_step = int(sub["step"].max()) if len(sub) else 50

    for i, panel in enumerate(("a", "b")):
        ax = fig.add_subplot(grid[0, i], sharey=first_ax)
        first_ax = first_ax or ax
        psub = sub[sub["panel"] == panel]
        for design in design_order:
            d = psub[psub["design"] == design].sort_values("step")
            if d.empty:
                continue
            default_lbl, color, ls, draw_band = PER_METHOD_STYLE[design]
            lbl = eig_label if design == "eig" else default_lbl
            y_col = "geomean" if log_scale else "mean"
            lo_col = "gm_ci_low" if log_scale else "ci_low"
            hi_col = "gm_ci_high" if log_scale else "ci_high"
            ax.plot(
                d["step"],
                d[y_col],
                color=color,
                ls=ls,
                lw=2.0 if design != "observational" else 1.6,
                label=lbl,
            )
            if draw_band:
                ax.fill_between(
                    d["step"], d[lo_col], d[hi_col], color=color, alpha=0.15, lw=0
                )
        ax.set_title(PANEL_TITLES[panel], fontsize=10.5)
        ax.set_xlabel("Number of acquisitions (3 rows each)")
        ax.set_xlim(0, max_step)
        if log_scale:
            ax.set_yscale("log")
        if i == 0:
            ax.set_ylabel(
                "Query KL to truth (nats, geometric mean)"
                if log_scale
                else "Query KL to truth (nats)"
            )
        ax.grid(True, which="both" if log_scale else "major", alpha=0.25)

    _attach_graphs(fig, grid, graph_specs)
    handles, labels = first_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.43, -0.04),
    )
    fig.suptitle(
        f"{method_title} — Figure 4 Active Learning (IW α₀=0.75 filtered prior)",
        fontsize=12,
        y=1.01,
    )
    fig.subplots_adjust(bottom=0.20)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_eig_comparison(
    summary: pd.DataFrame,
    method_labels: dict[str, tuple[str, str]],
    graph_specs: dict[str, dict],
    out_path: Path,
    *,
    log_scale: bool = False,
) -> None:
    """Plot EIG (U_CR for ABCI) across all three methods on the same axes,
    together with each method's observational design baseline (dashed)."""
    fig = plt.figure(figsize=(13.5, 5.1), dpi=160)
    grid = fig.add_gridspec(1, 3, width_ratios=[4.2, 4.2, 1.6], wspace=0.22)
    first_ax = None
    max_step = int(summary["step"].max()) if len(summary) else 50

    for i, panel in enumerate(("a", "b")):
        ax = fig.add_subplot(grid[0, i], sharey=first_ax)
        first_ax = first_ax or ax
        psub = summary[summary["panel"] == panel]

        y_col = "geomean" if log_scale else "mean"
        lo_col = "gm_ci_low" if log_scale else "ci_low"
        hi_col = "gm_ci_high" if log_scale else "ci_high"

        m_order = [
            m for m in ("ours", "ours_new", "ours_rollout", "abci", "bge") if m in method_labels
        ]
        highlight_key = "ours_rollout" if "ours_rollout" in method_labels else "ours_new"

        # Solid lines + 95% CI bands for EIG
        for mkey in m_order:
            d = psub[(psub["method"] == mkey) & (psub["design"] == "eig")].sort_values("step")
            if d.empty:
                continue
            color = COMBINED_METHOD_COLOURS[mkey]
            eig_lbl, _ = method_labels[mkey]
            lw = 2.4 if mkey == highlight_key else 2.0
            ax.plot(d["step"], d[y_col], color=color, ls="-", lw=lw, label=eig_lbl)
            ax.fill_between(
                d["step"], d[lo_col], d[hi_col], color=color, alpha=0.14, lw=0
            )

        # Dashed lines for Observational design
        for mkey in m_order:
            d = psub[
                (psub["method"] == mkey) & (psub["design"] == "observational")
            ].sort_values("step")
            if d.empty:
                continue
            color = COMBINED_METHOD_COLOURS[mkey]
            _, obs_lbl = method_labels[mkey]
            ax.plot(
                d["step"],
                d[y_col],
                color=color,
                ls="--",
                lw=1.4,
                alpha=0.85,
                label=obs_lbl,
            )

        ax.set_title(PANEL_TITLES[panel], fontsize=10.5)
        ax.set_xlabel("Number of acquisitions (3 rows each)")
        ax.set_xlim(0, max_step)
        if log_scale:
            ax.set_yscale("log")
        if i == 0:
            ax.set_ylabel(
                "Query KL to truth (nats, geometric mean)"
                if log_scale
                else "Query KL to truth (nats)"
            )
        ax.grid(True, which="both" if log_scale else "major", alpha=0.25)

    _attach_graphs(fig, grid, graph_specs)
    handles, labels = first_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(method_labels),
        fontsize=8.0 if len(method_labels) >= 5 else 8.8,
        frameon=True,
        bbox_to_anchor=(0.43, -0.09),
    )
    if "ours_rollout" in method_labels and "ours_new" in method_labels:
        title_str = (
            "Figure 4 EIG Active Learning: Rollout-1200ep vs. Broad-800ep vs. Old-Prior CITNP "
            "vs. ABCI-Linear-IW vs. Exact BGe Oracle"
        )
    elif "ours_rollout" in method_labels:
        title_str = (
            "Figure 4 EIG Active Learning: Rollout-1200ep vs. Old-Prior CITNP "
            "vs. ABCI-Linear-IW vs. Exact BGe Oracle"
        )
    elif "ours_new" in method_labels:
        title_str = (
            "Figure 4 EIG Active Learning: Broad-800ep vs. Old-Prior CITNP "
            "vs. ABCI-Linear-IW vs. Exact BGe Oracle"
        )
    else:
        title_str = (
            "EIG Active Learning Comparison: Ours vs. ABCI-Linear-IW vs. Exact BGe Oracle"
        )
    fig.suptitle(
        title_str,
        fontsize=12,
        y=1.01,
    )
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_summary_table(raw: pd.DataFrame) -> pd.DataFrame:
    per_task = (
        raw.groupby(["panel", "method", "design", "step", "task"], as_index=False)[
            "query_kl_to_truth"
        ]
        .mean()
    )
    rows = []
    for (panel, method, design), g in per_task.groupby(
        ["panel", "method", "design"], sort=True
    ):
        piv = g.pivot(index="task", columns="step", values="query_kl_to_truth")
        row: dict = {"panel": panel, "method": method, "design": design}
        for s in (0, 10, 25, 50):
            if s in piv.columns:
                vals = piv[s].dropna().to_numpy(dtype=float)
                row[f"mean_s{s}"] = float(np.mean(vals))
                row[f"med_s{s}"] = float(np.median(vals))
        late_cols = [c for c in range(41, 51) if c in piv.columns]
        if late_cols:
            late = piv[late_cols].mean(axis=1).dropna().to_numpy(dtype=float)
            m = float(np.mean(late))
            se = float(np.std(late, ddof=1) / np.sqrt(len(late))) if len(late) > 1 else np.nan
            h = float(stats.t.ppf(0.975, len(late) - 1) * se) if len(late) > 1 else np.nan
            row["late41_50_mean"] = m
            row["late41_50_ci_lo"] = m - h
            row["late41_50_ci_hi"] = m + h
            row["late41_50_med"] = float(np.median(late))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Plot Fig. 4 active learning curves for Ours, ABCI, and BGe Oracle."
    )
    p.add_argument("--ours_dir", required=True, help="Directory with old-prior fig4_{a,b}_steps.csv")
    p.add_argument("--ours_new_dir", default=None, help="Optional directory with broad800 fig4_{a,b}_steps.csv")
    p.add_argument("--ours_rollout_dir", default=None, help="Optional directory with rollout-prior fig4_{a,b}_steps.csv")
    p.add_argument("--abci_dir", required=True, help="Directory with ABCI C_{a,b}_steps.csv")
    p.add_argument("--bge_dir", required=True, help="Directory with BGe fig4_{a,b}_steps.csv")
    p.add_argument("--out_dir", required=True, help="Output directory for figures and CSV")
    p.add_argument("--ours_label", default="Old-Prior CITNP")
    p.add_argument("--ours_new_label", default="Broad-800ep CITNP")
    p.add_argument("--ours_rollout_label", default="Rollout-1200ep CITNP")
    p.add_argument("--abci_variant", default="C", help="ABCI variant prefix (default: C)")
    p.add_argument("--abci_label", default="ABCI-Linear-IW")
    p.add_argument("--bge_label", default="Exact BGe Oracle")
    p.add_argument("--panel_a_cfg", default=str(DEFAULT_PANEL_A_CFG))
    p.add_argument("--panel_b_cfg", default=str(DEFAULT_PANEL_B_CFG))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ours_dir, abci_dir, bge_dir = Path(args.ours_dir), Path(args.abci_dir), Path(args.bge_dir)
    ours_new_dir = Path(args.ours_new_dir) if args.ours_new_dir else None
    ours_rollout_dir = Path(args.ours_rollout_dir) if args.ours_rollout_dir else None

    spec_a = load_experiment(args.panel_a_cfg)
    spec_b = load_experiment(args.panel_b_cfg)
    graph_specs = {"a": spec_a.graph_description(), "b": spec_b.graph_description()}

    frames = []
    for panel, full_name in (("a", "all_intervenable"), ("b", "treatment_not_intervenable")):
        frames.append(
            load_method_steps(
                ours_dir,
                panel,
                "ours",
                [f"fig4_{panel}_steps.csv", f"fig4_{full_name}_steps.csv", f"old_dag_{full_name}_steps.csv"],
            )
        )
        if ours_new_dir is not None:
            frames.append(
                load_method_steps(
                    ours_new_dir,
                    panel,
                    "ours_new",
                    [f"fig4_{panel}_steps.csv", f"fig4_{full_name}_steps.csv"],
                )
            )
        if ours_rollout_dir is not None:
            frames.append(
                load_method_steps(
                    ours_rollout_dir,
                    panel,
                    "ours_rollout",
                    [f"fig4_{panel}_steps.csv", f"fig4_{full_name}_steps.csv"],
                )
            )
        frames.append(
            load_method_steps(
                abci_dir,
                panel,
                "abci",
                [f"{args.abci_variant}_{panel}_steps.csv"],
            )
        )
        frames.append(
            load_method_steps(
                bge_dir,
                panel,
                "bge",
                [f"fig4_{panel}_steps.csv", f"bge_{panel}_steps.csv", f"fig4_{full_name}_steps.csv"],
            )
        )

    raw = pd.concat(frames, ignore_index=True)
    summary = summarise_task_level(raw)
    summary.to_csv(out_dir / "fig4_curves_summary.csv", index=False)

    table = build_summary_table(raw)
    table.to_csv(out_dir / "fig4_comparison_summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    comb_labels = {
        "ours": (f"{args.ours_label} (EIG)", f"{args.ours_label} (Obs)"),
        "abci": (f"{args.abci_label} (U_CR)", f"{args.abci_label} (Obs)"),
        "bge": (f"{args.bge_label} (EIG)", f"{args.bge_label} (Obs)"),
    }
    if ours_new_dir is not None:
        comb_labels["ours_new"] = (f"{args.ours_new_label} (EIG)", f"{args.ours_new_label} (Obs)")
    if ours_rollout_dir is not None:
        comb_labels["ours_rollout"] = (
            f"{args.ours_rollout_label} (EIG)",
            f"{args.ours_rollout_label} (Obs)",
        )

    for log_scale, suffix in ((False, ""), (True, "_log")):
        plot_single_method(
            summary,
            "bge",
            args.bge_label,
            graph_specs,
            out_dir / f"fig4_bge_oracle{suffix}.png",
            log_scale=log_scale,
            eig_label="EIG",
        )
        plot_single_method(
            summary,
            "abci",
            args.abci_label,
            graph_specs,
            out_dir / f"fig4_abci{suffix}.png",
            log_scale=log_scale,
            eig_label="U_CR (EIG)",
        )
        plot_single_method(
            summary,
            "ours",
            args.ours_label,
            graph_specs,
            out_dir / f"fig4_ours{suffix}.png",
            log_scale=log_scale,
            eig_label="EIG",
        )
        if ours_new_dir is not None:
            plot_single_method(
                summary,
                "ours_new",
                args.ours_new_label,
                graph_specs,
                out_dir / f"fig4_ours_broad800{suffix}.png",
                log_scale=log_scale,
                eig_label="EIG",
            )
        if ours_rollout_dir is not None:
            plot_single_method(
                summary,
                "ours_rollout",
                args.ours_rollout_label,
                graph_specs,
                out_dir / f"fig4_ours_rollout{suffix}.png",
                log_scale=log_scale,
                eig_label="EIG",
            )
        plot_eig_comparison(
            summary,
            comb_labels,
            graph_specs,
            out_dir / f"fig4_eig_comparison{suffix}.png",
            log_scale=log_scale,
        )

    print(f"\nSaved all figures and tables to {out_dir}")


if __name__ == "__main__":
    main()
