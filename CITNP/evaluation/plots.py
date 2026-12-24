"""All evaluation figures. Reads saved CSVs (or DataFrames loaded from them)
only; never imports torch or calls a model.

K-shot figures, from <prefix>.csv and <prefix>_by_t.csv written by `kshot`:
    <prefix>_main.png       KL vs number of experiments, 4 curves, oracle dashed
    <prefix>_by_query.png   the same per query
    <prefix>_effect.png     implied-effect error vs number of experiments
    <prefix>_flag.png       model-vs-oracle KL with flags on (solid) and off (dashed)
    <prefix>_varratio.png   model / oracle predictive variance (1 = matches oracle)
    <prefix>_qtype.png      KL to truth split by query type
    <prefix>_by_t.png       KL to truth against |do-value t|, for a few k
K-shot figures on tasks drawn from the training prior, from the CSV part(s)
written by `kshot-prior` (ONLY these show a true oracle lower bound; per D):
    <prefix>_D{D}_main.png         (a) KL to truth, model solid / oracle dashed,
                                   (b) excess KL(truth) with a line at 0,
                                   (c) KL(oracle || model); curves = mean +/- s.e.
                                   over tasks, pairs averaged within a task first
    <prefix>_D{D}_by_relation.png  excess KL by question class (the bound need
                                   not hold within a class)
  after a run without the oracle (`kshot-prior --no_oracle`: the oracle's
  columns are entirely missing) the same two files show the model only:
    <prefix>_D{D}_main.png         KL(truth || model) against k, per design
    <prefix>_D{D}_by_relation.png  KL(truth || model) by question class
Joint models, from the CSV part(s) written by `kshot-prior-joint` (per D):
    <prefix>_D{D}_joint.png        against k, per treatment-relative design:
                                   (a) KL(truth || model joint), (b) KL(truth ||
                                   product of the model's marginals), (c) their
                                   difference (dependence gain), (d) correlation
                                   error; mean +/- s.e. over tasks, treatments
                                   averaged within a task first
Training monitoring, from oracle_gap.csv / train_stats.csv in run directories:
    plot_monitoring(run_dirs, out)
Flag probe, from <prefix>.csv written by `probe-flag`:
    <prefix>.png            probe AUC (flags on / off) and relative change of the
                            representation against encoder depth

KL = Kullback-Leibler divergence, in nats per query point. Curves are means
over seeds (queries averaged within a seed first), bands are +/- one standard
error over seeds. k = 0 (observational only) is shared by all designs.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from CITNP.evaluation.tasks import (
    DESIGNS,
    MAIN_QUERY,
    OBSERVATIONAL_DESIGN,
    QUERIES,
    example_design_names,
    qname,
)

COLORS = {
    "random": "C0",
    "do(treatment)": "C1",
    "do(confounder)": "C2",
    "do(outcome)": "C3",
}
XLAB = "number of experiments (interventional samples)"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def with_k0(df: pd.DataFrame, design: str) -> pd.DataFrame:
    """Rows for one design, with the shared observational-only (k = 0) rows prepended."""
    return pd.concat([df[df.k == 0], df[df.design == design]])


def seed_curve(d: pd.DataFrame, col, agg="mean", unit="seed"):
    """Mean and standard error over seeds (or, with unit="task", over tasks)
    of `col` against k."""
    per_seed = d.groupby([unit, "k"])[col].agg(agg)
    g = per_seed.groupby("k")
    return g.mean(), g.sem()


def _curve(
    df: pd.DataFrame, design: str, cols: list[str], query: str | None = None
):
    """Mean and s.e. over seeds of cols vs k, with k = 0 prepended; averages
    over queries within a seed first when query is None."""
    d = df if query is None else df[df["query"] == query]
    return seed_curve(with_k0(d, design), cols)


def band(ax, mu, se, color, ls="-", label=None, marker="o") -> None:
    ax.plot(
        mu.index, mu.values, ls, marker=marker, ms=3, color=color, label=label
    )
    ax.fill_between(mu.index, mu - se, mu + se, color=color, alpha=0.15)


def finish(ax, ks, title: str, ylabel: str | None = None) -> None:
    ax.set_xticks(ks)
    ax.set_xlabel(XLAB)
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)


def _save(fig, path: str, dpi: int = 150) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# K-shot: main figures
# --------------------------------------------------------------------------- #
def plot_kshot_main(df: pd.DataFrame, prefix: str) -> None:
    """KL to truth (main query, mean of queries) and to the oracle vs k."""
    panels = [
        (
            "kl_truth_model",
            "kl_truth_oracle",
            MAIN_QUERY,
            f"KL(truth || ·): {MAIN_QUERY}",
        ),
        (
            "kl_truth_model",
            "kl_truth_oracle",
            None,
            "KL(truth || ·): mean of 6 queries",
        ),
        (
            "kl_oracle_model",
            None,
            None,
            "KL(Bayes oracle || model): mean of 6 queries",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (mcol, ocol, q, title) in zip(axes, panels):
        for d in DESIGNS:
            cols = [mcol] + ([ocol] if ocol else [])
            mu, se = _curve(df, d, cols, q)
            ax.plot(
                mu.index,
                mu[mcol],
                "-o",
                ms=3,
                color=COLORS[d],
                label=f"model, {d}",
            )
            ax.fill_between(mu.index, mu[mcol] - se[mcol], mu[mcol] + se[mcol],
                            color=COLORS[d], alpha=0.15)  # fmt: skip
            if ocol:
                ax.plot(
                    mu.index,
                    mu[ocol],
                    "--",
                    color=COLORS[d],
                    label=f"oracle, {d}",
                )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(sorted(df.k.unique()))
        ax.set_xlabel(XLAB)
        ax.set_title(title)
    axes[0].set_ylabel("KL, nats per query point")
    axes[0].legend(fontsize=7, ncol=2)
    _save(fig, prefix + "_main.png")


def plot_kshot_by_query(df: pd.DataFrame, prefix: str) -> None:
    """KL to truth per query, model solid, oracle dashed."""
    queries = [qname(T, Y) for T, Y in QUERIES]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for ax, q in zip(axes.flat, queries):
        for d in DESIGNS:
            mu, _ = _curve(df, d, ["kl_truth_model", "kl_truth_oracle"], q)
            ax.plot(
                mu.index,
                mu.kl_truth_model,
                "-o",
                ms=3,
                color=COLORS[d],
                label=f"model, {d}",
            )
            ax.plot(
                mu.index,
                mu.kl_truth_oracle,
                "--",
                color=COLORS[d],
                label=f"oracle, {d}",
            )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"KL(truth || ·): {q}")
    for ax in axes[1]:
        ax.set_xlabel(XLAB)
    axes[0, 0].legend(fontsize=7, ncol=2)
    _save(fig, prefix + "_by_query.png")


def plot_kshot_effect(df: pd.DataFrame, prefix: str) -> None:
    """Implied causal effect error per query (model solid, oracle dashed,
    naive observational regression dotted)."""
    queries = [qname(T, Y) for T, Y in QUERIES]
    cols = [
        "slope_err_model_truth",
        "slope_err_oracle_truth",
        "slope_err_naive_truth",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for ax, q in zip(axes.flat, queries):
        for d in DESIGNS:
            mu, _ = _curve(df, d, cols, q)
            ax.plot(mu.index, mu.slope_err_model_truth, "-o", ms=3, color=COLORS[d],
                    label=f"model, {d}")  # fmt: skip
            ax.plot(mu.index, mu.slope_err_oracle_truth, "--", color=COLORS[d],
                    label=f"oracle, {d}")  # fmt: skip
        ax.axhline(mu.slope_err_naive_truth.iloc[0], color="r", ls=":", lw=1,
                   label="naive obs regression")  # fmt: skip
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"effect error (estimate - truth): {q}")
    for ax in axes[1]:
        ax.set_xlabel(XLAB)
    axes[0, 0].legend(fontsize=7, ncol=2)
    _save(fig, prefix + "_effect.png")


# --------------------------------------------------------------------------- #
# K-shot: diagnostics
# --------------------------------------------------------------------------- #
def plot_flag(df: pd.DataFrame, prefix: str, ks) -> None:
    """KL(oracle || model) with intervention flags on and off."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    for ax, d in zip(axes, DESIGNS):
        h = with_k0(df, d)
        mu, se = seed_curve(h, "kl_oracle_model")
        band(ax, mu, se, COLORS[d], "-", "flags on")
        mu, se = seed_curve(h, "kl_oracle_model_noflag")
        band(ax, mu, se, "grey", "--", "flags off")
        ax.axhline(0, color="k", lw=0.5)
        finish(ax, ks, f"KL(oracle || model): {d}")
    axes[0].set_ylabel("KL, nats per query point")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Does the model use the intervention flags? "
        "(gap between the curves = flag contribution)"
    )
    _save(fig, prefix + "_flag.png")


def plot_varratio(df: pd.DataFrame, prefix: str, ks) -> None:
    """Model / oracle predictive variance against k."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for d in DESIGNS:
        # median over queries within a seed: ratios are skewed
        mu, se = seed_curve(
            with_k0(df, d), "var_ratio_model_oracle", agg="median"
        )
        band(ax, mu, se, COLORS[d], label=d)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log")
    finish(ax, ks, "Predictive variance, model / oracle (>1 underconfident, <1 overconfident)",
           "variance ratio (log scale)")  # fmt: skip
    ax.legend(fontsize=8)
    _save(fig, prefix + "_varratio.png")


def plot_qtype(
    df: pd.DataFrame, prefix: str, ks, *, min_contexts: int = 20
) -> None:
    """KL to truth split by query type. Points backed by fewer than
    `min_contexts` contexts (seeds) are skipped; each point is annotated with
    its number of contexts."""
    types = [
        t
        for t in ["seen", "unseen_identified", "unidentified"]
        if t in set(df.query_type)
    ]
    fig, axes = plt.subplots(
        1, len(types), figsize=(6 * len(types), 4.5), sharey=True
    )
    axes = [axes] if len(types) == 1 else axes
    for ax, qt in zip(axes, types):
        for d in DESIGNS:
            h = with_k0(df, d)
            h = h[h.query_type == qt]
            if h.empty:
                continue
            n = h.groupby("k")["seed"].nunique()
            keep = n.index[n >= min_contexts]
            if len(keep) == 0:
                continue
            mu, se = seed_curve(h, "kl_truth_model")
            mu, se, n = mu.loc[keep], se.loc[keep], n.loc[keep]
            band(ax, mu, se, COLORS[d], "-", f"model, {d}")
            for k, v, c in zip(mu.index, mu.values, n.values):
                ax.annotate(str(c), (k, v), textcoords="offset points", xytext=(0, 4),
                            ha="center", fontsize=6, color=COLORS[d])  # fmt: skip
            mu, _ = seed_curve(h, "kl_truth_oracle")
            mu = mu.loc[keep]
            ax.plot(
                mu.index, mu.values, "--", color=COLORS[d], label=f"oracle, {d}"
            )
        ax.axhline(0, color="k", lw=0.5)
        finish(ax, ks, f"KL(truth || ·): query type = {qt}")
    axes[0].set_ylabel("KL, nats per query point")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(
        f"numbers = contexts per point; points with < {min_contexts} contexts omitted"
    )
    _save(fig, prefix + "_qtype.png")


def plot_by_t(bt: pd.DataFrame, prefix: str, ks) -> None:
    """KL to truth against |do-value t| for k in {0, 10, max k}."""
    show = [k for k in (0, 10, max(ks)) if k in ks]
    bt = bt.assign(abs_t=bt.t.abs().round(6))
    fig, axes = plt.subplots(1, len(DESIGNS), figsize=(20, 4.5), sharey=True)
    for ax, d in zip(axes, DESIGNS):
        h = with_k0(bt, d)
        for i, k in enumerate(show):
            hk = h[h.k == k]
            per_seed = hk.groupby(["seed", "abs_t"])[
                ["kl_truth_model", "kl_truth_oracle"]
            ].mean()
            g = per_seed.groupby("abs_t").mean()
            c = plt.cm.viridis(i / max(len(show) - 1, 1))
            ax.plot(
                g.index,
                g.kl_truth_model,
                "-o",
                ms=3,
                color=c,
                label=f"model, k={k}",
            )
            ax.plot(
                g.index, g.kl_truth_oracle, "--", color=c, label=f"oracle, k={k}"
            )
        ax.set_xlabel("|do-value t| (context do-values have sd 1.5)")
        ax.set_title(f"KL(truth || ·) vs |t|: {d}")
    axes[0].set_ylabel("KL, nats per query point")
    axes[0].legend(fontsize=7)
    _save(fig, prefix + "_by_t.png")


def plot_kshot_all(csv_path: str) -> None:
    """Every k-shot figure from <prefix>.csv and, if present, <prefix>_by_t.csv."""
    prefix = csv_path.removesuffix(".csv")
    df = pd.read_csv(csv_path)
    ks = sorted(df.k.unique())
    plot_kshot_main(df, prefix)
    plot_kshot_by_query(df, prefix)
    plot_kshot_effect(df, prefix)
    plot_flag(df, prefix, ks)
    plot_varratio(df, prefix, ks)
    plot_qtype(df, prefix, ks)
    written = ["_main", "_by_query", "_effect", "_flag", "_varratio", "_qtype"]
    if Path(prefix + "_by_t.csv").exists():
        plot_by_t(pd.read_csv(prefix + "_by_t.csv"), prefix, ks)
        written.append("_by_t")
    else:
        print(f"no {prefix}_by_t.csv, skipping the |t| figure")
    print("wrote " + ", ".join(f"{prefix}{s}.png" for s in written))


# --------------------------------------------------------------------------- #
# K-shot on tasks drawn from the training prior
# --------------------------------------------------------------------------- #
PRIOR_COLORS = {
    "random": "C0",
    "do(T)": "C1",
    "do(Y)": "C3",
    "do(other)": "C2",
}
# The extra-observational design is not interventional, so it is drawn set
# apart from the four interventional designs: grey and dashed.
_OBSERVATIONAL_COLOR = "0.45"
_OBSERVATIONAL_LINESTYLE = "--"


def _plot_observational_design(ax, dd: pd.DataFrame, col: str) -> None:
    """Draw the extra-observational design on `ax` as a grey dashed line, if
    the rows contain it (a CSV without the design is drawn unchanged)."""
    if OBSERVATIONAL_DESIGN not in set(dd["design"]):
        return
    mu, se = _prior_curve(dd, OBSERVATIONAL_DESIGN, [col])
    band(
        ax, mu[col], se[col], _OBSERVATIONAL_COLOR,
        ls=_OBSERVATIONAL_LINESTYLE, label=OBSERVATIONAL_DESIGN,
    )  # fmt: skip


_ID_COLS = ["D", "task", "T", "Y", "design", "k"]


def _prior_curve(df: pd.DataFrame, design: str, cols: list[str]):
    """Mean and s.e. over tasks of cols vs k, with k = 0 prepended; pairs are
    averaged within a task first."""
    return seed_curve(with_k0(df, design), cols, unit="task")


# Oracle scores the kshot-prior figures draw: entirely missing after a run
# without the oracle.
_PRIOR_ORACLE_COLUMNS = ["kl_truth_oracle", "excess_kl_truth", "kl_oracle_model"]


def _has_oracle_scores(df: pd.DataFrame) -> bool:
    """Whether kshot-prior rows hold any oracle score: False for a run
    without the oracle, which leaves the oracle's columns entirely missing."""
    present = [c for c in _PRIOR_ORACLE_COLUMNS if c in df]
    return bool(df[present].notna().any().any())


def _fixed_graph_title(dd: pd.DataFrame) -> str:
    """Title line naming the fixed graph of kshot-prior rows, e.g. "fixed
    graph 0->1, 0->2"; "" when the rows come from the training prior (also
    for CSV files written before the column `fixed_graph` existed)."""
    if "fixed_graph" not in dd:
        return ""
    graphs = dd["fixed_graph"].fillna("").unique()
    if len(graphs) == 1 and graphs[0] == "":
        return ""
    if len(graphs) == 1:
        return "fixed graph " + graphs[0].replace(",", ", ")
    return "several graphs (fixed and training-prior tasks mixed)"


def plot_kshot_prior_main(df: pd.DataFrame, prefix: str) -> None:
    """One figure <prefix>_D{D}_main.png per D, from kshot-prior rows.

    (a) KL(truth || model) solid and KL(truth || oracle) dashed per design;
    (b) excess KL(truth) = KL(truth || model) - KL(truth || oracle), +/- s.e.
    over tasks (>= 0 in expectation: the oracle is a lower bound);
    (c) KL(oracle || model), which equals (b) in expectation.

    Without oracle scores (a run without the oracle) the figure has one
    panel: KL(truth || model) against k per design, +/- s.e. over tasks.
    Rows with a fixed graph (column `fixed_graph`) add a line naming it, so
    that they are not mistaken for training-prior results. The
    extra-observational design, when present, is drawn as a grey dashed line.
    """
    for D, dd in df.groupby("D"):
        ks = sorted(dd.k.unique())
        if not _has_oracle_scores(dd):
            fig, ax = plt.subplots(figsize=(7, 5))
            for d, c in PRIOR_COLORS.items():
                mu, se = _prior_curve(dd, d, ["kl_truth_model"])
                band(ax, mu["kl_truth_model"], se["kl_truth_model"], c,
                     label=d)  # fmt: skip
            _plot_observational_design(ax, dd, "kl_truth_model")
            ax.axhline(0, color="k", lw=0.5)
            finish(
                ax, ks,
                f"D={D}: KL(truth || model), model only (oracle not run)",
                "KL(truth || model), nats per query point",
            )  # fmt: skip
            ax.legend(fontsize=7)
            if _fixed_graph_title(dd):
                fig.suptitle(_fixed_graph_title(dd), fontsize=9)
            _save(fig, f"{prefix}_D{D}_main.png")
            continue
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for d in PRIOR_COLORS:
            c = PRIOR_COLORS[d]
            mu, se = _prior_curve(
                dd, d, ["kl_truth_model", "kl_truth_oracle", "excess_kl_truth",
                        "kl_oracle_model"]
            )  # fmt: skip
            band(axes[0], mu["kl_truth_model"], se["kl_truth_model"], c,
                 label=f"model, {d}")  # fmt: skip
            axes[0].plot(mu.index, mu["kl_truth_oracle"], "--", color=c,
                         label=f"oracle, {d}")  # fmt: skip
            band(axes[1], mu["excess_kl_truth"], se["excess_kl_truth"], c,
                 label=d)  # fmt: skip
            band(axes[2], mu["kl_oracle_model"], se["kl_oracle_model"], c,
                 label=d)  # fmt: skip
        _plot_observational_design(axes[0], dd, "kl_truth_model")
        _plot_observational_design(axes[1], dd, "excess_kl_truth")
        _plot_observational_design(axes[2], dd, "kl_oracle_model")
        titles = [
            f"D={D}: KL(truth || ·)",
            f"D={D}: excess KL(truth) = KL(truth||model) - KL(truth||oracle)",
            f"D={D}: KL(oracle || model)",
        ]
        for ax, title in zip(axes, titles):
            ax.axhline(0, color="k", lw=0.5)
            finish(ax, ks, title)
        axes[0].set_ylabel("KL, nats per query point")
        axes[0].legend(fontsize=7, ncol=2)
        axes[1].legend(fontsize=7)
        if _fixed_graph_title(dd):
            fig.suptitle(_fixed_graph_title(dd), fontsize=9)
        _save(fig, f"{prefix}_D{D}_main.png")


def plot_kshot_prior_by_relation(df: pd.DataFrame, prefix: str) -> None:
    """One figure <prefix>_D{D}_by_relation.png per D: excess KL(truth) by
    design, one panel per question class. The lower bound holds on average
    over the whole prior, not within a class, so a facet may dip below 0.

    Without oracle scores (a run without the oracle) the panels show
    KL(truth || model) in place of the excess. Rows with a fixed graph add a
    line naming it to the title. The extra-observational design, when
    present, is drawn as a grey dashed line."""
    for D, dd in df.groupby("D"):
        if _has_oracle_scores(dd):
            col = "excess_kl_truth"
            ylabel = "excess KL(truth), nats per query point"
            title = (
                f"D={D}: excess KL by question class (the bound >= 0 need "
                "not hold within a class)"
            )
        else:
            col = "kl_truth_model"
            ylabel = "KL(truth || model), nats per query point"
            title = (
                f"D={D}: KL(truth || model) by question class, model only "
                "(oracle not run)"
            )
        rels = sorted(dd["relation"].unique())
        ks = sorted(dd.k.unique())
        fig, axes = plt.subplots(
            1, len(rels), figsize=(4.5 * len(rels), 4.5), sharey=True,
            squeeze=False,
        )  # fmt: skip
        for ax, rel in zip(axes[0], rels):
            sub = dd[dd["relation"] == rel]
            for d, c in PRIOR_COLORS.items():
                mu, se = _prior_curve(sub, d, [col])
                band(ax, mu[col], se[col], c, label=d)
            _plot_observational_design(ax, sub, col)
            ax.axhline(0, color="k", lw=0.5)
            finish(ax, ks, rel)
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].legend(fontsize=7)
        if _fixed_graph_title(dd):
            title += "\n" + _fixed_graph_title(dd)
        fig.suptitle(title)
        _save(fig, f"{prefix}_D{D}_by_relation.png")


def plot_kshot_prior_all(csv_paths: list[str], prefix: str | None = None) -> None:
    """Every kshot-prior figure from one or more CSV parts (array jobs over
    task_offset), concatenated. Raises if a (D, task, T, Y, design, k) row
    appears twice, i.e. parts overlap. Parts of a run without the oracle
    give the model-only versions of the figures."""
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    if df.duplicated(_ID_COLS).any():
        raise ValueError("overlapping parts: duplicate rows")
    if prefix is None:
        prefix = re.sub(r"_part\d+$", "", csv_paths[0].removesuffix(".csv"))
    plot_kshot_prior_main(df, prefix)
    plot_kshot_prior_by_relation(df, prefix)
    written = [
        f"{prefix}_D{D}{s}.png"
        for D in sorted(df["D"].unique())
        for s in ("_main", "_by_relation")
    ]
    print("wrote " + ", ".join(written))


# --------------------------------------------------------------------------- #
# Joint models on tasks drawn from the training prior (kshot-prior-joint)
# --------------------------------------------------------------------------- #
JOINT_PRIOR_COLORS = {"random": "C0", "do(T)": "C1", "do(other)": "C2"}
_JOINT_ID_COLS = ["D", "task", "T", "design", "k"]
_JOINT_PANELS = [
    ("kl_truth_model_joint", "KL(truth || model joint)"),
    ("kl_truth_model_product", "KL(truth || product of model marginals)"),
    ("kl_dependence_gain", "dependence gain = product KL - joint KL"),
    ("correlation_error", "mean |correlation error|"),
]


def plot_kshot_prior_joint(df: pd.DataFrame, prefix: str) -> None:
    """One figure <prefix>_D{D}_joint.png per D, from kshot-prior-joint rows:
    the four scores of `run_kshot_prior_joint` against k per design, mean
    +/- s.e. over tasks (treatments averaged within a task first), the
    extra-observational design grey and dashed. All KLs are over the D - 1
    non-intervened variables, in nats per do-value, so they are not
    comparable with the marginal kshot-prior KLs."""
    for D, dd in df.groupby("D"):
        ks = sorted(dd.k.unique())
        fig, axes = plt.subplots(1, len(_JOINT_PANELS), figsize=(24, 5))
        for ax, (col, title) in zip(axes, _JOINT_PANELS):
            for design, color in JOINT_PRIOR_COLORS.items():
                mu, se = _prior_curve(dd, design, [col])
                band(ax, mu[col], se[col], color, label=design)
            _plot_observational_design(ax, dd, col)
            ax.axhline(0, color="k", lw=0.5)
            finish(ax, ks, f"D={D}: {title}")
        axes[0].set_ylabel("nats per do-value (non-intervened variables)")
        axes[0].legend(fontsize=7)
        if _fixed_graph_title(dd):
            fig.suptitle(_fixed_graph_title(dd), fontsize=9)
        _save(fig, f"{prefix}_D{D}_joint.png")


def plot_kshot_prior_joint_all(
    csv_paths: list[str], prefix: str | None = None
) -> list[str]:
    """Every kshot-prior-joint figure from one or more CSV parts,
    concatenated; raises if parts overlap. Returns the files written."""
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    if df.duplicated(_JOINT_ID_COLS).any():
        raise ValueError("overlapping parts: duplicate rows")
    if prefix is None:
        prefix = re.sub(r"_part\d+$", "", csv_paths[0].removesuffix(".csv"))
    plot_kshot_prior_joint(df, prefix)
    return [f"{prefix}_D{D}_joint.png" for D in sorted(df["D"].unique())]


# --------------------------------------------------------------------------- #
# One fixed example (kshot-example)
# --------------------------------------------------------------------------- #
EXAMPLE_XLAB = "number of added context rows (k)"


def example_design_order(df: pd.DataFrame, designs=None) -> list[str]:
    """The kshot-example designs to draw, in legend order: `designs` (a list,
    or a comma-separated string of design names as they appear in the legend)
    or, by default, every design do(X1) .. do(XD), random and observational.

    Raises ValueError, listing the valid names, for an unknown design."""
    valid = example_design_names(int(df["D"].iloc[0]))
    if designs is None:
        return valid
    if isinstance(designs, str):
        designs = [d.strip() for d in designs.split(",") if d.strip()]
    unknown = [d for d in designs if d not in valid]
    if unknown:
        raise ValueError(
            f"unknown design(s) {unknown}; the valid names are {valid}"
        )
    return list(designs)


def _example_design_color(design: str, D: int) -> str:
    """Colour of a kshot-example design: a distinct colour per interventional
    design (do(X1) .. do(XD), then random), and grey for the observational
    design (which is also drawn dashed)."""
    if design == OBSERVATIONAL_DESIGN:
        return _OBSERVATIONAL_COLOR
    order = [f"do(X{j + 1})" for j in range(D)] + ["random"]
    return f"C{order.index(design) % 10}"


def _example_linestyle(design: str) -> str:
    """Dashed for the (non-interventional) observational design, solid else."""
    return _OBSERVATIONAL_LINESTYLE if design == OBSERVATIONAL_DESIGN else "-"


def _example_curve(df: pd.DataFrame, design: str, col: str):
    """Mean and s.e. over repetitions of `col` against k, k = 0 prepended."""
    return seed_curve(with_k0(df, design), col, unit="rep")


def _example_effect_band(df: pd.DataFrame, design: str):
    """Mean and the central-80% interval (10th, 90th percentiles) over
    repetitions of the estimated effect `slope_model` against k, k = 0
    prepended."""
    per_rep = with_k0(df, design).groupby(["rep", "k"])["slope_model"].mean()
    g = per_rep.groupby("k")
    return g.mean(), g.quantile(0.1), g.quantile(0.9)


def _example_header(df: pd.DataFrame):
    """(D, T, Y, repetitions, graph text with X names, query text) of a
    kshot-example CSV."""
    D = int(df["D"].iloc[0])
    T, Y = int(df["T"].iloc[0]), int(df["Y"].iloc[0])
    reps = df["rep"].nunique()
    edges = str(df["graph"].iloc[0]) if df["graph"].notna().iloc[0] else ""
    named = ", ".join(
        f"X{int(s) + 1}->X{int(t) + 1}"
        for s, t in (e.split("->") for e in edges.split(",") if e)
    )
    query = f"X{Y + 1} | do(X{T + 1} = t)"
    return D, T, Y, reps, named, query


def plot_kshot_example_kl(df: pd.DataFrame, prefix: str, designs=None) -> None:
    """<prefix>_kl.png: KL(truth || model) against k, one line per design
    (mean over repetitions, +/- s.e. band), the observational design grey and
    dashed. `designs` selects and orders the lines (see `example_design_order`).
    """
    D, T, Y, reps, named, query = _example_header(df)
    chosen = example_design_order(df, designs)
    ks = sorted(df.k.unique())
    fig, ax = plt.subplots(figsize=(7, 5))
    for d in chosen:
        mu, se = _example_curve(df, d, "kl_truth_model")
        band(
            ax, mu, se, _example_design_color(d, D),
            ls=_example_linestyle(d), label=d,
        )  # fmt: skip
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(ks)
    ax.set_xlabel(EXAMPLE_XLAB)
    ax.set_ylabel("KL(truth || model), nats per query point")
    ax.set_title(
        f"{query}  on  {named}\n"
        f"KL(truth || model) vs k, mean of {reps} repetitions"
    )
    ax.legend(fontsize=8)
    _save(fig, prefix + "_kl.png")


def plot_kshot_example_effect(
    df: pd.DataFrame, prefix: str, designs=None
) -> None:
    """<prefix>_effect.png: the model's estimated effect (slope of its
    predictive mean) against k, one line per design (mean over repetitions,
    band = central 80% of repetitions), with a red dashed line at the true
    effect. `designs` selects and orders the lines."""
    D, T, Y, reps, named, query = _example_header(df)
    chosen = example_design_order(df, designs)
    true_effect = float(df["slope_truth"].iloc[0])
    ks = sorted(df.k.unique())
    fig, ax = plt.subplots(figsize=(7, 5))
    for d in chosen:
        mu, lo, hi = _example_effect_band(df, d)
        color = _example_design_color(d, D)
        ax.plot(
            mu.index, mu.values, _example_linestyle(d), marker="o", ms=3,
            color=color, label=d,
        )  # fmt: skip
        ax.fill_between(mu.index, lo.values, hi.values, color=color, alpha=0.15)
    ax.axhline(
        true_effect, color="r", ls="--", lw=1.2,
        label=f"true effect ({true_effect:+.3f})",
    )  # fmt: skip
    ax.set_xticks(ks)
    ax.set_xlabel(EXAMPLE_XLAB)
    ax.set_ylabel("estimated total effect (slope of predictive mean)")
    ax.set_title(
        f"{query}  on  {named}\n"
        f"estimated effect vs k, band = central 80% of {reps} repetitions"
    )
    ax.legend(fontsize=8)
    _save(fig, prefix + "_effect.png")


def plot_kshot_example_all(csv_path: str, designs=None) -> None:
    """Both kshot-example figures from <prefix>.csv: the KL and the effect
    against k. `designs` (a comma-separated list of design names, or None for
    all) selects and orders the lines in both."""
    prefix = csv_path.removesuffix(".csv")
    df = pd.read_csv(csv_path)
    plot_kshot_example_kl(df, prefix, designs)
    plot_kshot_example_effect(df, prefix, designs)
    print(f"wrote {prefix}_kl.png and {prefix}_effect.png")


# --------------------------------------------------------------------------- #
# Training monitoring
# --------------------------------------------------------------------------- #
def _read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json_if_exists(path: Path) -> dict | None:
    import json

    return json.loads(path.read_text()) if path.exists() else None


def plot_monitoring(run_dirs: list[str], out: str = "monitoring.png") -> None:
    """Plot validation loss (with a horizontal line for the one-off BGe
    `oracle_val_loss` from `oracle_val.json` when present) alongside
    `train_stats.csv` metrics against training step."""
    runs = {}
    for d in map(Path, run_dirs):
        runs[d.name] = {
            "val": _read_if_exists(d / "val_stats.csv"),
            "oracle_val": _read_json_if_exists(d / "oracle_val.json"),
            "train": _read_if_exists(d / "train_stats.csv"),
        }

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Panel 1: Validation loss + one-off BGe oracle point at the final step
    ax = axes[0, 0]
    oracle_points_drawn: set[tuple[float, float]] = set()
    max_step = 0.0
    for name, r in runs.items():
        vdf = r["val"]
        if vdf is not None and "val_loss" in vdf and len(vdf) > 0:
            ax.plot(vdf["step"], vdf["val_loss"], "-o", ms=3, label=name)
            max_step = max(max_step, float(vdf["step"].iloc[-1]))
    for name, r in runs.items():
        vdf = r["val"]
        ov = r["oracle_val"]
        ov_val = (
            float(ov["oracle_val_loss"])
            if ov is not None and "oracle_val_loss" in ov
            else (
                float(vdf["oracle_val_loss"].dropna().iloc[0])
                if vdf is not None
                and "oracle_val_loss" in vdf
                and vdf["oracle_val_loss"].notna().any()
                else None
            )
        )
        if ov_val is not None:
            x_pt = (
                float(vdf["step"].iloc[-1])
                if vdf is not None and len(vdf) > 0
                else max_step
            )
            key = (x_pt, round(ov_val, 6))
            if key not in oracle_points_drawn:
                oracle_points_drawn.add(key)
                ax.scatter(
                    [x_pt],
                    [ov_val],
                    marker="*",
                    s=150,
                    color="k",
                    zorder=5,
                    label=f"BGe oracle ({ov_val:.4f})",
                )
    ax.set_title("Validation loss vs. BGe oracle", fontsize=10.5)
    ax.set_xlabel("step")
    ax.set_ylabel("val_loss (NLL)")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)

    # Panels 2-4: Training statistics
    train_panels = [
        (axes[0, 1], "train/loss_mean", "Training loss"),
        (axes[1, 0], "train/clip_frac", "Fraction of clipped steps"),
        (axes[1, 1], "train/data_wait_frac", "Fraction of time waiting for data"),
    ]
    for ax_t, key, title in train_panels:
        for name, r in runs.items():
            tdf = r["train"]
            if tdf is not None and key in tdf:
                ax_t.plot(tdf["step"], tdf[key], label=name)
        ax_t.set_title(title, fontsize=10.5)
        ax_t.set_xlabel("step")
        ax_t.grid(True, alpha=0.25)
        if ax_t.get_legend_handles_labels()[0]:
            ax_t.legend(fontsize=8)

    _save(fig, out, dpi=120)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Flag probe
# --------------------------------------------------------------------------- #
def plot_flag_probe(df: pd.DataFrame, out: str) -> None:
    """Two panels against encoder depth (`run_flag_probe` output):
    left, out-of-fold AUC of the linear probe for ctx_int with flags on
    (solid) and off (dashed), value-only baseline dotted; right, relative
    change ||h_on - h_off|| / ||h_off|| on intervened and other cells."""
    d = df[df.depth >= 0].sort_values("depth")
    on = d[d["condition"] == "flags_on"]
    off = d[d["condition"] == "flags_off"]
    ticks = on.depth.to_numpy()
    labels = on.point.to_list()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    for g, ls, lab in ((on, "-", "flags on"), (off, "--", "flags off")):
        ax1.errorbar(g.depth, g.auc, yerr=g.auc_se, ls=ls, marker="o",
                     color="C0", capsize=3, label=lab)  # fmt: skip
    base = df[df.point == "value_baseline"]
    if len(base):
        ax1.axhline(float(base.auc.iloc[0]), color="grey", ls=":",
                    label="value + variable only")  # fmt: skip
    ax1.axhline(0.5, color="k", lw=0.6)
    ax1.set_ylim(0.45, 1.01)
    ax1.set_ylabel("probe AUC for ctx_int (out of fold)")
    ax1.set_title("Is the intervention flag linearly decodable?")

    ax2.plot(on.depth, on.rel_change_int, "-o", color="C1",
             label="intervened cells")  # fmt: skip
    ax2.plot(on.depth, on.rel_change_obs, "-o", color="C2",
             label="other context cells")  # fmt: skip
    ax2.set_ylabel("||h_on - h_off|| / ||h_off||")
    ax2.set_title("How much do the flags move the representation?")

    for ax in (ax1, ax2):
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("encoder depth")
        ax.legend(fontsize=8)
    _save(fig, out)
    print(f"wrote {out}")
