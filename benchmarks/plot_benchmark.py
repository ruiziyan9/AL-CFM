"""Step 3: Merge Step 1 (+ optional Step 2 ABCI), print summary tables, and
generate multi-regime benchmark comparison plots.

Works both with and without `step2_abci.csv` present in `--bench_dir`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _condition_order(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    k_conds = sorted(
        [c for c in df["condition"].unique() if str(c).startswith("K")],
        key=lambda c: int(str(c)[1:]),
    )
    conds = list(k_conds)
    if "doT" in set(df["condition"].unique()):
        conds.append("doT")
    labels = []
    for c in conds:
        if c == "K0":
            labels.append("K0\n(obs)")
        elif c == "doT":
            labels.append("do(T)\n(control)")
        else:
            k = int(c[1:])
            labels.append(f"K{k}\n(+{k} reg)")
    return k_conds, conds, labels


def _method_specs(has_abci: bool, model_label: str):
    specs = [
        ("kl_naive_obs", "Naive obs regression", "#7F7F7F", ":", "x"),
        ("kl_citnp", model_label, "#1F77B4", "-", "o"),
    ]
    if has_abci:
        specs.append(("kl_abci", "ABCI-Linear-IW (DiBS)", "#FF7F0E", "-", "s"))
    specs.extend(
        [
            ("kl_oracle", "Bayes Oracle (LinGaussOracle)", "#2CA02C", "--", "^"),
            ("kl_known_graph", "Known-graph NIG (floor)", "#222222", ":", "d"),
        ]
    )
    return specs


def agg_stats(df: pd.DataFrame, col: str, conds: list[str]):
    means, ses, meds, q25s, q75s = [], [], [], [], []
    for c in conds:
        v = df.loc[df["condition"] == c, col].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            means.append(np.nan)
            ses.append(np.nan)
            meds.append(np.nan)
            q25s.append(np.nan)
            q75s.append(np.nan)
            continue
        means.append(float(np.mean(v)))
        ses.append(
            float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        )
        meds.append(float(np.median(v)))
        q25s.append(float(np.quantile(v, 0.25)))
        q75s.append(float(np.quantile(v, 0.75)))
    return (
        np.array(means),
        np.array(ses),
        np.array(meds),
        np.array(q25s),
        np.array(q75s),
    )


def plot_curves_panel(
    ax,
    df: pd.DataFrame,
    title: str,
    methods,
    k_conds: list[str],
    conds: list[str],
    x_labels: list[str],
    stat: str = "mean",
) -> None:
    n_k = len(k_conds)
    has_dot = "doT" in conds
    x_k = np.arange(n_k, dtype=float)
    x_dot = n_k - 1 + 1.6

    if len(df) == 0:
        ax.text(0.5, 0.5, "No tasks in subset", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        return

    for col, label, color, ls, mk in methods:
        means, ses, meds, q25s, q75s = agg_stats(df, col, conds)
        if stat == "mean":
            y, lo, hi = means, np.maximum(means - ses, 1e-4), means + ses
        else:
            y, lo, hi = meds, q25s, q75s

        ax.plot(x_k, y[:n_k], color=color, ls=ls, marker=mk, lw=2.1, ms=5.5, label=label)
        ax.fill_between(
            x_k, lo[:n_k], hi[:n_k], color=color, alpha=0.12 if stat == "mean" else 0.10
        )

        if has_dot:
            ax.errorbar(
                [x_dot],
                [y[n_k]],
                yerr=[[max(y[n_k] - lo[n_k], 0.0)], [max(hi[n_k] - y[n_k], 0.0)]],
                color=color,
                marker=mk,
                ms=6.5,
                capsize=3,
                lw=1.6,
            )

    if has_dot:
        ax.axvline(n_k - 0.2, color="grey", ls=":", lw=1.0)
        ax.set_xticks(list(x_k) + [x_dot])
    else:
        ax.set_xticks(list(x_k))
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel(f"{stat.capitalize()} KL(truth || pred) (nats, log scale)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, which="both", alpha=0.22)


def make_figure_a(
    df: pd.DataFrame,
    out_path: Path,
    *,
    has_abci: bool,
    model_label: str,
    title: str,
) -> None:
    k_conds, conds, x_labels = _condition_order(df)
    methods = _method_specs(has_abci, model_label)
    mat = df[df["is_mec_material"]]
    non_mat = df[~df["is_mec_material"]]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=150)
    n_all = df["task"].nunique()
    n_mat = mat["task"].nunique()
    n_non = non_mat["task"].nunique()

    plot_curves_panel(
        axes[0, 0], df, f"A1. All prior tasks (n={n_all}) — Mean ± SE",
        methods, k_conds, conds, x_labels, "mean",
    )
    plot_curves_panel(
        axes[0, 1], mat, f"A2. Materially MEC-ambiguous (n={n_mat}, W2/sd≥0.2) — Mean ± SE",
        methods, k_conds, conds, x_labels, "mean",
    )
    plot_curves_panel(
        axes[0, 2], non_mat, f"A3. Obs-identified / small-gap (n={n_non}) — Mean ± SE",
        methods, k_conds, conds, x_labels, "mean",
    )
    plot_curves_panel(
        axes[1, 0], df, f"B1. All prior tasks (n={n_all}) — Median & IQR",
        methods, k_conds, conds, x_labels, "median",
    )
    plot_curves_panel(
        axes[1, 1], mat, f"B2. Materially MEC-ambiguous (n={n_mat}, W2/sd≥0.2) — Median & IQR",
        methods, k_conds, conds, x_labels, "median",
    )
    plot_curves_panel(
        axes[1, 2], non_mat, f"B3. Obs-identified / small-gap (n={n_non}) — Median & IQR",
        methods, k_conds, conds, x_labels, "median",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(methods),
        bbox_to_anchor=(0.5, 1.01),
        fontsize=9.5,
        frameon=True,
    )
    fig.suptitle(title, fontsize=12.5, y=1.055)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_figure_b(
    df: pd.DataFrame,
    out_path: Path,
    *,
    has_abci: bool,
    model_label: str,
    title: str,
) -> None:
    k_conds, conds, x_labels = _condition_order(df)
    n_k = len(k_conds)
    has_dot = "doT" in conds
    k_max = k_conds[-1]
    x_k = np.arange(n_k, dtype=float)
    x_dot = n_k - 1 + 1.6

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)

    # Panel 1: Per-task scatter at K_max
    ax = axes[0, 0]
    kmax_df = df[df["condition"] == k_max]
    for is_m, mk, alpha, lbl_suf in [
        (True, "o", 0.9, "MEC-ambiguous"),
        (False, "x", 0.65, "obs-identified"),
    ]:
        sub = kmax_df[kmax_df["is_mec_material"] == is_m]
        if len(sub) == 0:
            continue
        ax.scatter(
            np.maximum(sub["kl_oracle"], 1e-4),
            np.maximum(sub["kl_citnp"], 1e-4),
            c="#1F77B4",
            marker=mk,
            s=42,
            alpha=alpha,
            label=f"{model_label} ({lbl_suf})",
        )
        if has_abci:
            ax.scatter(
                np.maximum(sub["kl_oracle"], 1e-4),
                np.maximum(sub["kl_abci"], 1e-4),
                c="#FF7F0E",
                marker=mk,
                s=42,
                alpha=alpha,
                label=f"ABCI-Linear-IW ({lbl_suf})",
            )
    lo = 1e-3
    max_cols = ["kl_citnp", "kl_oracle"] + (["kl_abci"] if has_abci else [])
    hi = max(float(kmax_df[c].max()) for c in max_cols) * 1.5
    hi = max(hi, lo * 10.0)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="y = x (Oracle parity)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Bayes Oracle KL at {k_max} (nats)")
    ax.set_ylabel(f"Model KL at {k_max} (nats)")
    ax.set_title(f"A. Per-task KL at {k_max} (all non-T regimes present)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 2: Slope error on MEC-ambiguous tasks (falls back to all tasks if none)
    ax = axes[0, 1]
    mat = df[df["is_mec_material"]].copy()
    panel_title = "B. Causal slope error on MEC-ambiguous tasks"
    if len(mat) == 0:
        mat = df.copy()
        panel_title = "B. Causal slope error (all tasks)"
    mat["err_citnp"] = (mat["citnp_slope"] - mat["true_slope"]).abs()
    mat["err_oracle"] = (mat["oracle_slope"] - mat["true_slope"]).abs()
    slope_series = [
        ("err_citnp", model_label, "#1F77B4", "-", "o"),
        ("err_oracle", "Bayes Oracle", "#2CA02C", "--", "^"),
    ]
    if has_abci:
        mat["err_abci"] = (mat["abci_slope"] - mat["true_slope"]).abs()
        slope_series.insert(1, ("err_abci", "ABCI-Linear-IW (DiBS)", "#FF7F0E", "-", "s"))
    for col, lbl, col_hex, ls, mk in slope_series:
        means, ses, _, _, _ = agg_stats(mat, col, conds)
        ax.plot(x_k, means[:n_k], color=col_hex, ls=ls, marker=mk, lw=2.0, label=lbl)
        ax.fill_between(
            x_k, np.maximum(means[:n_k] - ses[:n_k], 0), means[:n_k] + ses[:n_k],
            color=col_hex, alpha=0.12,
        )
        if has_dot:
            ax.errorbar([x_dot], [means[n_k]], yerr=[ses[n_k]], color=col_hex, marker=mk, ms=6.5, capsize=3)
    if has_dot:
        ax.axvline(n_k - 0.2, color="grey", ls=":", lw=1.0)
        ax.set_xticks(list(x_k) + [x_dot])
    else:
        ax.set_xticks(list(x_k))
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Mean |predicted slope − true slope|")
    ax.set_title(panel_title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 3: Median KL by graph family
    ax = axes[1, 0]
    markers = ["o", "s", "^", "d", "v"]
    for idx, gt in enumerate(sorted(df["graph_type"].dropna().unique())):
        sub = df[df["graph_type"] == gt]
        n_gt = sub["task"].nunique()
        if n_gt == 0:
            continue
        mk = markers[idx % len(markers)]
        _, _, med_c, _, _ = agg_stats(sub, "kl_citnp", k_conds)
        _, _, med_o, _, _ = agg_stats(sub, "kl_oracle", k_conds)
        ax.plot(x_k, med_c, color="#1F77B4", ls="-", marker=mk, lw=1.7, label=f"CITNP {gt} (n={n_gt})")
        if has_abci:
            _, _, med_a, _, _ = agg_stats(sub, "kl_abci", k_conds)
            ax.plot(x_k, med_a, color="#FF7F0E", ls="-", marker=mk, lw=1.7, label=f"ABCI {gt}")
        ax.plot(x_k, med_o, color="#2CA02C", ls="--", marker=mk, lw=1.5, label=f"Oracle {gt}")
    ax.set_xticks(x_k)
    ax.set_xticklabels(x_labels[:n_k], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("Median KL(truth || pred) (nats)")
    ax.set_title("C. Median KL by graph family")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.5, ncol=3 if has_abci else 2, loc="lower left")

    # Panel 4: Graph posterior recovery
    ax = axes[1, 1]
    struct_series = [
        ("oracle_p_true_dag", "Oracle P(true DAG | D)", "#2CA02C", "-", "^"),
        ("oracle_p_true_pa_T", "Oracle P(true pa(T) | D)", "#2CA02C", "--", "^"),
    ]
    if has_abci:
        struct_series.extend(
            [
                ("abci_p_true_dag", "ABCI P(true DAG | D)", "#FF7F0E", "-", "s"),
                ("abci_p_true_pa_T", "ABCI P(true pa(T) | D)", "#FF7F0E", "--", "s"),
            ]
        )
    for col, lbl, c, ls, mk in struct_series:
        means, ses, _, _, _ = agg_stats(df, col, k_conds)
        ax.plot(x_k, means, color=c, ls=ls, marker=mk, lw=2.0, label=lbl)
        ax.fill_between(x_k, np.clip(means - ses, 0, 1), np.clip(means + ses, 0, 1), color=c, alpha=0.10)
    ax.set_xticks(x_k)
    ax.set_xticklabels(x_labels[:n_k], fontsize=8.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Posterior probability")
    ax.set_title(
        "D. Structure recovery: exact Oracle vs. ABCI (DiBS)"
        if has_abci
        else "D. Oracle structure recovery"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_tables(df: pd.DataFrame, *, has_abci: bool) -> None:
    _, conds, _ = _condition_order(df)
    cols = ["kl_naive_obs", "kl_citnp"] + (["kl_abci"] if has_abci else []) + [
        "kl_oracle",
        "kl_known_graph",
    ]
    groups = [
        (f"ALL TASKS (n={df['task'].nunique()})", df),
        (
            f"MATERIALLY MEC-AMBIGUOUS TASKS (n={df[df['is_mec_material']]['task'].nunique()}, W2/sd>=0.2)",
            df[df["is_mec_material"]],
        ),
        (
            f"OBS-IDENTIFIED / SMALL-GAP TASKS (n={df[~df['is_mec_material']]['task'].nunique()}, W2/sd<0.2)",
            df[~df["is_mec_material"]],
        ),
    ]
    for title, sub in groups:
        if len(sub) == 0:
            continue
        print(f"\n==================== {title} ====================")
        print("-- MEAN KL(truth || pred) --")
        print(sub.groupby("condition")[cols].mean().loc[conds].to_string(float_format=lambda v: f"{v:.4f}"))
        print("-- MEDIAN KL(truth || pred) --")
        print(sub.groupby("condition")[cols].median().loc[conds].to_string(float_format=lambda v: f"{v:.4f}"))

    df_ex = df.copy()
    df_ex["citnp_minus_oracle"] = df_ex["kl_citnp"] - df_ex["kl_oracle"]
    ex_cols = ["citnp_minus_oracle"]
    if has_abci:
        df_ex["abci_minus_oracle"] = df_ex["kl_abci"] - df_ex["kl_oracle"]
        ex_cols.append("abci_minus_oracle")
    mat = df_ex[df_ex["is_mec_material"]]
    if len(mat) > 0:
        print("\n==================== EXCESS KL OVER ORACLE (MEC-AMBIGUOUS) ====================")
        print("Mean:")
        print(mat.groupby("condition")[ex_cols].mean().loc[conds].to_string(float_format=lambda v: f"{v:+.4f}"))
        print("Median:")
        print(mat.groupby("condition")[ex_cols].median().loc[conds].to_string(float_format=lambda v: f"{v:+.4f}"))

    struct_cols = ["oracle_p_true_dag", "oracle_p_true_pa_T"]
    if has_abci:
        struct_cols.extend(["abci_p_true_dag", "abci_p_true_pa_T", "abci_cyclic_mass"])
    print("\n==================== STRUCTURE RECOVERY (ALL TASKS) ====================")
    print(df.groupby("condition")[struct_cols].mean().loc[conds].to_string(float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 3: Merge Step 1 (+ optional Step 2 ABCI) and plot benchmark."
    )
    p.add_argument("--bench_dir", required=True)
    p.add_argument("--model_label", default="CITNP")
    p.add_argument(
        "--title",
        default="Interventional Prediction KL vs. Number of Non-Treatment Regimes",
    )
    args = p.parse_args()

    bdir = Path(args.bench_dir)
    df1 = pd.read_csv(bdir / "step1_citnp_oracle.csv")
    step2_path = bdir / "step2_abci.csv"
    has_abci = step2_path.exists()

    if has_abci:
        df2 = pd.read_csv(step2_path)
        df = df1.merge(
            df2.drop(columns=["task", "condition"]),
            on="row_id",
            how="inner",
            validate="one_to_one",
        )
        assert len(df) == len(df1), f"merge mismatch: {len(df)} vs {len(df1)}"
        df.to_csv(bdir / "merged_benchmark.csv", index=False)
    else:
        df = df1

    print_tables(df, has_abci=has_abci)
    fa = bdir / "bench_kl_curves.png"
    fb = bdir / "bench_breakdown.png"
    make_figure_a(
        df, fa, has_abci=has_abci, model_label=args.model_label, title=args.title
    )
    make_figure_b(
        df,
        fb,
        has_abci=has_abci,
        model_label=args.model_label,
        title=f"{args.title} — Diagnostic Breakdown",
    )
    print(f"\nSaved plots:\n  {fa}\n  {fb}")


if __name__ == "__main__":
    main()
