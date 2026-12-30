"""Diagnostics for the `nonlinear_scm` prior: throughput, varsortability,
family/noise balance, per-task purity, nonlinearity index, noise moments,
extrapolation tails under interventions, and example curves/densities.

    python -m CITNP.prior_diagnostics nonlinear \
        --config CITNP/experiments/configs/nonlinear_d5_scm_mix_al_rollout.yaml \
        --num_tasks 2000 --out nonlinear_prior.png
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

import numpy as np
from tqdm import trange

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import (
    SOURCE_ADHOC,
    generate_task,
    make_key,
)
from CITNP.datasets.nonlinear_scm_prior import (
    MECHANISM_FAMILIES,
    NOISE_FAMILIES,
    NONLINEAR_FILTER_COUNTS,
)

__all__ = ["audit", "main", "plot", "varsortability"]


def varsortability(obs_x: np.ndarray, graph: np.ndarray) -> float:
    """Fraction of directed ancestor pairs (u ->* v) with Var(X_u) < Var(X_v).

    Returns NaN when the graph has no directed paths. A value near 0.50 means
    no variance-order leak; near 1.0 means variance systematically grows with
    causal depth.
    """
    adj = (np.asarray(graph) != 0).astype(int)
    D = adj.shape[0]
    reach = adj.copy()
    for _ in range(D - 1):
        reach = np.clip(reach + (reach @ adj), 0, 1)
    np.fill_diagonal(reach, 0)
    us, vs = np.nonzero(reach)
    if len(us) == 0:
        return float("nan")
    var = np.var(obs_x, axis=0)
    strict = (var[us] < var[vs]).astype(float)
    ties = (var[us] == var[vs]).astype(float)
    return float(np.mean(strict + 0.5 * ties))


def _nonlinearity_index(pa: np.ndarray, y_signal: np.ndarray) -> float:
    """1 - R^2 of OLS fit of y_signal on [1, pa]. 0 = purely linear, 1 = orthogonal to linear."""
    var_y = float(np.var(y_signal))
    if var_y < 1e-12 or pa.shape[1] == 0:
        return 0.0
    design = np.column_stack([np.ones(pa.shape[0]), pa])
    coef, *_ = np.linalg.lstsq(design, y_signal, rcond=None)
    resid = y_signal - design @ coef
    return float(np.clip(np.var(resid) / var_y, 0.0, 1.0))


def _skew_and_excess_kurtosis(z: np.ndarray) -> tuple[float, float]:
    z = z - np.mean(z)
    v = float(np.mean(z * z))
    if v < 1e-12:
        return 0.0, 0.0
    s = np.sqrt(v)
    u = z / s
    skew = float(np.mean(u**3))
    kurt = float(np.mean(u**4) - 3.0)
    return skew, kurt


def audit(
    cfg,
    num_tasks: int = 2000,
    base_seed: int = 0,
    detail_tasks: int = 400,
) -> dict:
    """Sample `num_tasks` tasks and gather aggregate + per-family statistics."""
    if cfg.function_generator != "nonlinear_scm":
        raise ValueError(
            f"Expected function_generator='nonlinear_scm', got {cfg.function_generator!r}"
        )
    start_nodes = NONLINEAR_FILTER_COUNTS["nodes"]
    start_draws = NONLINEAR_FILTER_COUNTS["draws"]
    start_capped = NONLINEAR_FILTER_COUNTS["capped"]

    mech_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    noise_counts: Counter = Counter()
    task_mech_pure = 0
    task_noise_pure = 0
    task_mech_unique: list[int] = []
    task_noise_unique: list[int] = []
    r2_vals: list[float] = []
    scale_vals: list[float] = []
    redraw_vals: list[int] = []
    resampled: list[int] = []
    max_abs_vals: list[float] = []
    p01_vals: list[float] = []
    p99_vals: list[float] = []
    vsort_vals: list[float] = []
    nonlin_by_family: dict[str, list[float]] = defaultdict(list)
    skew_by_noise: dict[str, list[float]] = defaultdict(list)
    kurt_by_noise: dict[str, list[float]] = defaultdict(list)
    example_scms = []

    rng_eval = np.random.default_rng(base_seed + 104729)
    t0 = time.perf_counter()

    for i in trange(num_tasks, desc="Auditing nonlinear_scm"):
        key = make_key(SOURCE_ADHOC, 0, base_seed, i)
        want_debug = i < detail_tasks
        if want_debug:
            task, debug = generate_task(cfg, key, return_debug=True)
        else:
            task = generate_task(cfg, key)
            debug = None

        m = task.meta
        nl = m["nonlinear"]
        fams = [f for f in nl["families"] if f != "root"]
        modes = [md for md in nl["modes"] if md != "root"]
        noises = list(nl["noises"])
        mech_counts.update(fams)
        mode_counts.update(modes)
        noise_counts.update(noises)
        if fams:
            u_m = len(set(fams))
            task_mech_unique.append(u_m)
            task_mech_pure += int(u_m == 1)
        u_n = len(set(noises))
        task_noise_unique.append(u_n)
        task_noise_pure += int(u_n == 1)

        r2_vals.extend(
            r for r, f in zip(nl["r2"], nl["families"]) if f != "root"
        )
        scale_vals.extend(nl["node_scales"])
        redraw_vals.extend(
            rd for rd, f in zip(nl["node_redraws"], nl["families"]) if f != "root"
        )
        resampled.append(int(m["resample_attempts"]))
        max_abs_vals.append(float(m["max_abs"]))
        x_all = np.concatenate([task.ctx_x, task.qry_x], axis=0)
        p01_vals.extend(np.percentile(x_all, 1, axis=0).tolist())
        p99_vals.extend(np.percentile(x_all, 99, axis=0).tolist())

        obs_mask = ~task.ctx_int.any(axis=1)
        if int(obs_mask.sum()) >= 10:
            vs = varsortability(task.ctx_x[obs_mask], task.graph)
            if np.isfinite(vs):
                vsort_vals.append(vs)

        if debug is not None:
            scm = debug["nonlinear_scm"]
            if len(example_scms) < 6:
                example_scms.append(scm)
            # Measure nonlinearity index & noise moments on fresh observational rows.
            x_obs, _ = scm.sample(512, None, None, rng_eval)
            for j, node in enumerate(scm.mechanisms):
                pa = scm.parents[j]
                if len(pa) > 0:
                    sig = node.mean_function(x_obs[:, pa])
                    nonlin_by_family[node.family].append(
                        _nonlinearity_index(x_obs[:, pa], sig)
                    )
                eps_sample = node.noise.sample(1024, rng_eval)
                sk, kt = _skew_and_excess_kurtosis(eps_sample)
                skew_by_noise[node.noise.kind].append(sk)
                kurt_by_noise[node.noise.kind].append(kt)

    elapsed = time.perf_counter() - t0
    nodes_delta = NONLINEAR_FILTER_COUNTS["nodes"] - start_nodes
    draws_delta = NONLINEAR_FILTER_COUNTS["draws"] - start_draws
    capped_delta = NONLINEAR_FILTER_COUNTS["capped"] - start_capped

    return {
        "num_tasks": num_tasks,
        "elapsed_seconds": elapsed,
        "ms_per_task": 1000.0 * elapsed / max(num_tasks, 1),
        "resample_rate": float(np.mean(np.asarray(resampled) > 0)),
        "total_resamples": int(np.sum(resampled)),
        "filter_draws_per_node": float(draws_delta / max(nodes_delta, 1)),
        "filter_capped_rate": float(capped_delta / max(nodes_delta, 1)),
        "mech_counts": dict(mech_counts),
        "mode_counts": dict(mode_counts),
        "noise_counts": dict(noise_counts),
        "task_mech_pure_rate": float(
            task_mech_pure / max(len(task_mech_unique), 1)
        ),
        "task_noise_pure_rate": float(task_noise_pure / max(num_tasks, 1)),
        "task_mech_unique": task_mech_unique,
        "task_noise_unique": task_noise_unique,
        "r2_vals": r2_vals,
        "scale_vals": scale_vals,
        "redraw_vals": redraw_vals,
        "max_abs_vals": max_abs_vals,
        "p01_vals": p01_vals,
        "p99_vals": p99_vals,
        "vsort_vals": vsort_vals,
        "nonlin_by_family": {k: list(v) for k, v in nonlin_by_family.items()},
        "skew_by_noise": {k: list(v) for k, v in skew_by_noise.items()},
        "kurt_by_noise": {k: list(v) for k, v in kurt_by_noise.items()},
        "example_scms": example_scms,
    }


def print_report(stats: dict) -> None:
    print(
        f"Audited {stats['num_tasks']} tasks in {stats['elapsed_seconds']:.2f}s "
        f"({stats['ms_per_task']:.2f} ms/task)"
    )
    print(
        f"  Task resample rate:    {100.0 * stats['resample_rate']:.3f}% "
        f"({stats['total_resamples']} extra attempts)"
    )
    print(
        f"  Active-edge filter:    {stats['filter_draws_per_node']:.2f} draws/node, "
        f"capped={100.0 * stats['filter_capped_rate']:.2f}%"
    )
    vsort = np.asarray(stats["vsort_vals"], dtype=float)
    if len(vsort) > 0:
        print(
            f"  Varsortability:        mean={np.mean(vsort):.4f} "
            f"(std={np.std(vsort):.4f}; target ~0.50)"
        )
    else:
        print("  Varsortability:        n/a (no directed paths)")
    ma = np.asarray(stats["max_abs_vals"], dtype=float)
    print(
        f"  max |X| per task:      median={np.median(ma):.2f}, "
        f"p95={np.percentile(ma, 95):.2f}, p99={np.percentile(ma, 99):.2f}, "
        f"max={np.max(ma):.2f}"
    )
    print(
        f"  Per-task purity:       mech pure={100.0 * stats['task_mech_pure_rate']:.1f}%, "
        f"noise pure={100.0 * stats['task_noise_pure_rate']:.1f}%"
    )

    total_m = max(sum(stats["mech_counts"].values()), 1)
    print("\n  Mechanism families (non-root nodes):")
    for fam in MECHANISM_FAMILIES:
        c = stats["mech_counts"].get(fam, 0)
        nl_list = stats["nonlin_by_family"].get(fam, [])
        nl_str = (
            f"nonlin 1-R^2_lin={np.mean(nl_list):.3f}"
            if nl_list
            else "nonlin n/a"
        )
        print(f"    {fam:14s}: {100.0 * c / total_m:5.1f}%  ({c:6d})  {nl_str}")

    total_n = max(sum(stats["noise_counts"].values()), 1)
    print("\n  Noise families (all nodes):")
    for nf in NOISE_FAMILIES:
        c = stats["noise_counts"].get(nf, 0)
        sk = stats["skew_by_noise"].get(nf, [])
        kt = stats["kurt_by_noise"].get(nf, [])
        m_str = (
            f"|skew|={np.mean(np.abs(sk)):.2f}, ex_kurt={np.mean(kt):+.2f}"
            if sk
            else "moments n/a"
        )
        print(f"    {nf:14s}: {100.0 * c / total_n:5.1f}%  ({c:6d})  {m_str}")


def plot(stats: dict, out: str, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    ax = axes.ravel()

    # 1. Mechanism family shares
    m_tot = max(sum(stats["mech_counts"].values()), 1)
    m_shares = [100.0 * stats["mech_counts"].get(k, 0) / m_tot for k in MECHANISM_FAMILIES]
    ax[0].bar(list(MECHANISM_FAMILIES), m_shares, color="#4C72B0")
    ax[0].set_title("Mechanism share (%)")
    ax[0].tick_params(axis="x", rotation=30)

    # 2. Noise family shares
    n_tot = max(sum(stats["noise_counts"].values()), 1)
    n_shares = [100.0 * stats["noise_counts"].get(k, 0) / n_tot for k in NOISE_FAMILIES]
    ax[1].bar(list(NOISE_FAMILIES), n_shares, color="#55A868")
    ax[1].set_title("Noise share (%)")
    ax[1].tick_params(axis="x", rotation=30)

    # 3. Per-task unique mechanisms & noises
    u_m = stats["task_mech_unique"]
    u_n = stats["task_noise_unique"]
    bins = np.arange(0.5, 6.5, 1.0)
    ax[2].hist(u_m, bins=bins, alpha=0.6, label="mech", color="#4C72B0")
    ax[2].hist(u_n, bins=bins, alpha=0.6, label="noise", color="#55A868")
    ax[2].set_title("Unique families per task")
    ax[2].legend()

    # 4. Varsortability
    if stats["vsort_vals"]:
        ax[3].hist(stats["vsort_vals"], bins=30, color="#8172B3")
        ax[3].axvline(0.5, color="k", linestyle="--", lw=1.2)
        ax[3].set_title(
            f"Varsortability (mean={np.mean(stats['vsort_vals']):.3f})"
        )
    else:
        ax[3].set_title("Varsortability (n/a)")

    # 5. Nonlinearity index by family
    fams_present = [f for f in MECHANISM_FAMILIES if stats["nonlin_by_family"].get(f)]
    if fams_present:
        ax[4].boxplot(
            [stats["nonlin_by_family"][f] for f in fams_present],
            tick_labels=fams_present,
        )
        ax[4].tick_params(axis="x", rotation=30)
    ax[4].set_title("Nonlinearity 1 - R^2_OLS")

    # 6. Node R^2
    ax[5].hist(stats["r2_vals"], bins=35, color="#C44E52")
    ax[5].set_title("Node R^2")

    # 7. Node marginal scale
    ax[6].hist(stats["scale_vals"], bins=35, color="#DD8452")
    ax[6].set_title("Node marginal scale s_j")

    # 8. log10(max |X|)
    ax[7].hist(np.log10(np.maximum(stats["max_abs_vals"], 1e-6)), bins=50, color="#4C72B0")
    ax[7].set_title("log10(max |X|) per task")

    # 9. p01 / p99 range
    ax[8].hist(stats["p01_vals"], bins=50, alpha=0.6, label="p01", color="#4C72B0")
    ax[8].hist(stats["p99_vals"], bins=50, alpha=0.6, label="p99", color="#DD8452")
    ax[8].set_title("Per-variable p01 / p99")
    ax[8].legend()

    # 10. Noise |skew| and excess kurtosis
    n_present = [k for k in NOISE_FAMILIES if stats["skew_by_noise"].get(k)]
    if n_present:
        x_idx = np.arange(len(n_present))
        sk_means = [np.mean(np.abs(stats["skew_by_noise"][k])) for k in n_present]
        kt_means = [np.mean(stats["kurt_by_noise"][k]) for k in n_present]
        ax[9].bar(x_idx - 0.18, sk_means, width=0.35, label="|skew|")
        ax[9].bar(x_idx + 0.18, kt_means, width=0.35, label="ex_kurt")
        ax[9].set_xticks(x_idx)
        ax[9].set_xticklabels(n_present, rotation=30)
        ax[9].legend()
    ax[9].set_title("Noise higher moments")

    # 11-12. Example Rao-Blackwellized interventional densities
    rng = np.random.default_rng(123)
    for slot, scm in enumerate(stats["example_scms"][:2]):
        if scm.num_variables < 2:
            continue
        a = ax[10 + slot]
        edges = list(zip(*np.nonzero(scm.graph)))
        T, Y = (int(edges[0][0]), int(edges[0][1])) if edges else (0, 1)
        psi = np.array([-3.0, 0.0, 3.0])
        pts, _, lp = scm.rao_blackwell_query_density(
            T, Y, psi, num_mc=512, num_grid_points=512, rng=rng
        )
        for q, v in enumerate(psi):
            a.plot(pts[q], np.exp(lp[q]), label=f"do={v:+.0f}")
        nf = scm.mechanisms[Y].noise.kind
        mf = scm.mechanisms[Y].family
        a.set_title(f"p(X{Y}|do(X{T})) [{mf}/{nf}]")
        a.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--num_tasks", type=int, default=2000)
    parser.add_argument("--detail_tasks", type=int, default=400)
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    stats = audit(
        cfg,
        num_tasks=args.num_tasks,
        base_seed=args.base_seed,
        detail_tasks=args.detail_tasks,
    )
    print_report(stats)
    if args.out:
        plot(stats, args.out, f"{cfg.function_generator} ({args.num_tasks} tasks)")
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
