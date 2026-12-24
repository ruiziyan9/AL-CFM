"""Step 1: Multi-regime benchmark of CITNP vs exact Bayes Oracle (LinGaussOracle),
Known-Graph NIG, and Naive Observational Regression.

Generates `num_tasks` tasks from `--data_config` and builds nested contexts:
  K0         : n_obs observational rows
  K1..K{D-1} : n_obs obs + n_reg rows for each of 1..(D-1) random non-T nodes
  doT        : n_obs obs + n_reg rows of direct do(T) intervention (control)

Reuses `CITNP.evaluation.oracle.LinGaussOracle`,
`CITNP.evaluation.oracle.known_graph_posterior_components`, and
`CITNP.evaluation.tasks.rao_blackwell_graph_prior` directly (zero duplication).

Saves:
  - `<out_dir>/step1_citnp_oracle.csv`
  - `<out_dir>/contexts.npz` + `<out_dir>/contexts_meta.json` (for Step 2 ABCI)
  - `<out_dir>/meta.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Ensure repository root is importable when invoked as `python benchmarks/...`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common import (  # noqa: E402
    components_to_mixture,
    mec_ambiguity_stats,
    mix_log_density_on_grid,
    mixture_summary,
    naive_obs_regression_mixture,
    quadrature_grid,
    save_benchmark_contexts,
    trapezoid_kl,
)
from causal_active_learning.context import ExperimentalContext  # noqa: E402
from causal_active_learning.distributions import (  # noqa: E402
    QUADRATURE_HALF_WIDTH_IN_STANDARD_DEVIATIONS,
    UnivariateGaussianMixture,
)
from causal_active_learning.integrations.citnp.support import (  # noqa: E402
    training_support_from_data_config,
)
from causal_active_learning.strategies import query_kl  # noqa: E402
from causal_active_learning.support_check import context_violations  # noqa: E402
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.datasets.mixed_regime_generator import (  # noqa: E402
    SOURCE_ADHOC,
    generate_task,
    make_key,
    sample_do_values,
)
from CITNP.evaluation.model_api import load_model, predict_mixture  # noqa: E402
from CITNP.evaluation.oracle import (  # noqa: E402
    LinearSCM,
    LinGaussOracle,
    known_graph_posterior_components,
)
from CITNP.evaluation.tasks import (  # noqa: E402
    empirical_graph_prior,
    oracle_prior,
    rao_blackwell_graph_prior,
    require_exact_oracle,
    resolve_graph_prior_samples,
)
from CITNP.prior_diagnostics.linear_gaussian import scm_from_debug  # noqa: E402
from CITNP.prior_diagnostics.stats import (  # noqa: E402
    DIFFER_CLASSES,
    query_treatments,
    question_class,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-regime benchmark: CITNP vs exact Bayes Oracle & baselines."
    )
    p.add_argument("--ckpt", required=True, help="Path to CITNP checkpoint (.pt)")
    p.add_argument(
        "--model_config",
        default=None,
        help="Path to model config YAML (optional for self-describing checkpoints)",
    )
    p.add_argument("--data_config", required=True, help="Path to data config YAML")
    p.add_argument("--out_dir", required=True, help="Output directory")
    p.add_argument(
        "--num_variables",
        type=int,
        default=None,
        help="D (default: max num_variables in data_config)",
    )
    p.add_argument("--num_tasks", type=int, default=36)
    p.add_argument("--n_obs", type=int, default=64)
    p.add_argument("--n_reg", type=int, default=40)
    p.add_argument("--n_mc", type=int, default=2000)
    p.add_argument("--min_graph_prob", type=float, default=1e-6)
    p.add_argument("--quad_points", type=int, default=201)
    p.add_argument("--psi_lo", type=float, default=-3.0)
    p.add_argument("--psi_hi", type=float, default=3.0)
    p.add_argument("--n_psi", type=int, default=16)
    p.add_argument("--base_seed", type=int, default=42075)
    p.add_argument(
        "--graph_prior_samples",
        type=int,
        default=None,
        help="Raw graphs sampled for graph prior (default: 50000 RB for D=5)",
    )
    p.add_argument(
        "--graph_prior_cache",
        default=None,
        help="Optional pickle cache path for D >= 5 Rao-Blackwellized graph prior",
    )
    p.add_argument(
        "--allow_unfiltered_oracle",
        action="store_true",
        help="Allow running the unfiltered conjugate oracle on scm_filter configs",
    )
    p.add_argument(
        "--no_save_contexts",
        action="store_true",
        help="Skip saving contexts.npz / contexts_meta.json for Step 2 ABCI",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_config(args.data_config)
    require_exact_oracle(data_cfg)
    prior = oracle_prior(data_cfg, allow_unfiltered=args.allow_unfiltered_oracle)

    D = (
        int(args.num_variables)
        if args.num_variables is not None
        else max(int(d) for d in data_cfg.num_variables)
    )
    if D > 5:
        raise ValueError(f"Exact LinGaussOracle supports D <= 5, got D={D}")

    print(f"Loading model from {args.ckpt} on {args.device} (D={D})...", flush=True)
    model = load_model(args.ckpt, args.model_config, args.device, num_nodes=D)
    support = training_support_from_data_config(data_cfg, model)

    t0 = time.time()
    n_gp = resolve_graph_prior_samples(D, args.graph_prior_samples)
    if D >= 5:
        gp_cache = args.graph_prior_cache or str(out_dir / f"graph_prior_d{D}.pkl")
        print(
            f"Building/loading Rao-Blackwellized D={D} graph prior (n={n_gp})...",
            flush=True,
        )
        graph_prior = rao_blackwell_graph_prior(
            data_cfg, n=n_gp, seed=0, num_nodes=D, cache_path=gp_cache
        )
    else:
        graph_prior = empirical_graph_prior(data_cfg, n=n_gp, seed=0, num_nodes=D)
    print(
        f"Graph prior ready ({len(graph_prior)} supported DAGs) in {time.time() - t0:.1f}s",
        flush=True,
    )

    t1 = time.time()
    oracle = LinGaussOracle(D, log_graph_prior=graph_prior, prior=prior)
    print(
        f"LinGaussOracle ready in {time.time() - t1:.1f}s ({len(oracle.dags)} DAGs)",
        flush=True,
    )

    psi = np.linspace(args.psi_lo, args.psi_hi, args.n_psi, dtype=np.float64)
    psi_t = torch.as_tensor(psi, dtype=torch.float64)
    cond_names = [f"K{k}" for k in range(D)] + ["doT"]

    saved_contexts: list[dict] = []
    rows: list[dict] = []
    max_kl_diff = 0.0

    t_start = time.time()
    for task_idx in range(args.num_tasks):
        task, debug = generate_task(
            data_cfg,
            make_key(SOURCE_ADHOC, D, args.base_seed, task_idx),
            num_variables=D,
            return_debug=True,
        )
        lg_scm = scm_from_debug(debug)
        scm = LinearSCM(lg_scm.B.copy(), lg_scm.omega.copy())
        adj = task.graph.astype(int)
        g_type = str(task.meta.get("graph_type", "unknown"))
        do_dist = dict(task.meta["do_dist"])

        rng = np.random.default_rng([args.base_seed, task_idx, 999])
        T = int(query_treatments(task)[0])
        other_nodes = [j for j in range(D) if j != T]
        Y = int(rng.choice(other_nodes))
        cls = question_class(adj, T, Y)
        is_differ = cls in DIFFER_CLASSES

        mec_stats = mec_ambiguity_stats(lg_scm, scm, adj, T, Y)
        t_slope = mec_stats["true_slope"]
        t_sd = mec_stats["true_sd"]

        mean_true = t_slope * psi
        sd_true = np.full_like(psi, t_sd)
        truth_mix = UnivariateGaussianMixture.gaussian(
            torch.as_tensor(mean_true, dtype=torch.float64),
            torch.as_tensor(sd_true, dtype=torch.float64),
        )
        grid = quadrature_grid(
            mean_true,
            sd_true,
            args.quad_points,
            QUADRATURE_HALF_WIDTH_IN_STANDARD_DEVIATIONS,
        )

        # Nested contexts: K0 (obs), K1..K{D-1} (+non-T regimes), doT (+do(T))
        non_T_order = [int(j) for j in rng.permutation(other_nodes)]
        x_obs, m_obs = scm.sample(args.n_obs, None, None, rng)
        reg_samples = {}
        for j in non_T_order + [T]:
            dv = sample_do_values(do_dist, args.n_reg, rng)
            reg_samples[j] = scm.sample(args.n_reg, j, dv, rng)

        cond_ctxs = {"K0": (x_obs.copy(), m_obs.copy(), [])}
        for k in range(1, D):
            nodes_k = non_T_order[:k]
            xs = [x_obs] + [reg_samples[j][0] for j in nodes_k]
            ms = [m_obs] + [reg_samples[j][1] for j in nodes_k]
            cond_ctxs[f"K{k}"] = (np.concatenate(xs), np.concatenate(ms), nodes_k)
        cond_ctxs["doT"] = (
            np.concatenate([x_obs, reg_samples[T][0]]),
            np.concatenate([m_obs, reg_samples[T][1]]),
            [T],
        )

        ec_list = [
            ExperimentalContext(
                torch.as_tensor(cond_ctxs[cn][0], dtype=torch.float64),
                torch.as_tensor(cond_ctxs[cn][1], dtype=torch.bool),
            )
            for cn in cond_names
        ]
        # Works for both marginal and joint checkpoints; kept on CPU float64
        # to match truth_mix / oracle mixtures inside query_kl.
        citnp_mixes = []
        for cn in cond_names:
            cx_i, cm_i, _ = cond_ctxs[cn]
            mu_i, sd_i, lw_i = predict_mixture(
                model, cx_i, cm_i, T, Y, psi, device=args.device
            )
            citnp_mixes.append(
                UnivariateGaussianMixture(
                    mu_i[0].cpu(), sd_i[0].cpu(), lw_i[0].cpu()
                )
            )
        true_pa_T = np.where(adj[:, T])[0]

        for c_idx, cn in enumerate(cond_names):
            cx, cm, _ = cond_ctxs[cn]
            ec = ec_list[c_idx]
            outside_sup = bool(context_violations(ec, support))

            # 1. CITNP
            cmix = citnp_mixes[c_idx]
            kl_citnp = float(query_kl(truth_mix, cmix, args.quad_points))
            lq_citnp = mix_log_density_on_grid(cmix, grid)
            kl_citnp_trap = float(
                trapezoid_kl(mean_true, sd_true, grid, lq_citnp).mean()
            )
            max_kl_diff = max(max_kl_diff, abs(kl_citnp - kl_citnp_trap))
            citnp_sum = mixture_summary(cmix, psi)

            # 2. Exact Bayes Oracle (LinGaussOracle)
            oracle.fit(cx, cm)
            o_lw, o_sl, o_var = oracle.predictive_components(
                T,
                Y,
                n_mc=args.n_mc,
                min_graph_prob=args.min_graph_prob,
                seed=args.base_seed + task_idx * 10 + c_idx,
                budget="total",
            )
            omix = components_to_mixture(o_lw, o_sl, o_var, psi_t)
            kl_oracle = float(query_kl(truth_mix, omix, args.quad_points))
            oracle_sum = mixture_summary(omix, psi)

            # 3. Known-graph NIG (irreducible parameter noise floor)
            k_lw, k_sl, k_var = known_graph_posterior_components(
                cx,
                cm,
                adj,
                T,
                Y,
                prior=prior,
                n_mc=args.n_mc,
                seed=args.base_seed + 10000 + task_idx * 10 + c_idx,
            )
            kmix = components_to_mixture(k_lw, k_sl, k_var, psi_t)
            kl_known_g = float(query_kl(truth_mix, kmix, args.quad_points))

            # 4. Naive observational regression
            nmix = naive_obs_regression_mixture(cx, cm, T, Y, psi)
            kl_naive_obs = float(query_kl(truth_mix, nmix, args.quad_points))

            row_id = len(rows)
            rows.append(
                dict(
                    row_id=row_id,
                    task=task_idx,
                    condition=cn,
                    K_non_T=int(cn[1:]) if cn.startswith("K") else 0,
                    n_rows=int(len(cx)),
                    graph_type=g_type,
                    T=T,
                    Y=Y,
                    question_class=cls,
                    is_differ=bool(is_differ),
                    mec_size=mec_stats["mec_size"],
                    n_wrong_rivals=mec_stats["n_wrong_rivals"],
                    w2_obs_vs_do_sd=mec_stats["w2_obs_vs_do_sd"],
                    max_rival_w2_sd=mec_stats["max_rival_w2_sd"],
                    is_mec_material=mec_stats["is_mec_material"],
                    outside_support=outside_sup,
                    true_slope=t_slope,
                    true_sd=t_sd,
                    kl_citnp=kl_citnp,
                    kl_oracle=kl_oracle,
                    kl_known_graph=kl_known_g,
                    kl_naive_obs=kl_naive_obs,
                    citnp_slope=citnp_sum["slope"],
                    citnp_sd=citnp_sum["sd"],
                    oracle_slope=oracle_sum["slope"],
                    oracle_sd=oracle_sum["sd"],
                    oracle_p_true_dag=oracle.prob_dag(adj),
                    oracle_p_true_pa_T=oracle.prob_parents(T, true_pa_T),
                    oracle_graph_entropy=oracle.graph_entropy(),
                )
            )

            if not args.no_save_contexts:
                saved_contexts.append(
                    dict(
                        row_id=row_id,
                        task=task_idx,
                        condition=cn,
                        ctx_x=cx,
                        ctx_int=cm,
                        T=T,
                        Y=Y,
                        adj=adj,
                        grid=grid,
                        mean_true=mean_true,
                        sd_true=sd_true,
                    )
                )

        if (task_idx + 1) % 6 == 0 or task_idx == args.num_tasks - 1:
            print(
                f"  task {task_idx + 1}/{args.num_tasks} done "
                f"({time.time() - t_start:.1f}s)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step1_citnp_oracle.csv", index=False)

    if not args.no_save_contexts:
        save_benchmark_contexts(
            out_dir,
            D=D,
            alpha0=float(prior.root_shape),
            ig_scale=float(prior.ig_scale),
            eta=float(prior.eta),
            psi=psi,
            contexts=saved_contexts,
            is_iw_compatible=bool(prior.is_iw_compatible),
        )

    meta = dict(
        D=D,
        ckpt=str(args.ckpt),
        model_config=str(args.model_config) if args.model_config else None,
        data_config=str(args.data_config),
        num_tasks=args.num_tasks,
        n_obs=args.n_obs,
        n_reg=args.n_reg,
        n_mc=args.n_mc,
        quad_points=args.quad_points,
        base_seed=args.base_seed,
        psi=psi.tolist(),
        cond_names=cond_names,
        max_trapezoid_vs_query_kl_diff=float(max_kl_diff),
        outside_support_count=int(df["outside_support"].sum()),
    )
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSelf-check max |query_kl - trapezoid_kl| = {max_kl_diff:.2e}")
    print(
        f"Outside training support contexts: "
        f"{int(df['outside_support'].sum())} / {len(df)}"
    )
    print("\n=== Step 1 Preview: Mean KL(truth || pred) across ALL tasks ===")
    print(
        df.groupby("condition")[
            ["kl_naive_obs", "kl_citnp", "kl_oracle", "kl_known_graph"]
        ]
        .mean()
        .loc[cond_names]
        .to_string(float_format=lambda v: f"{v:.4f}")
    )
    mat_df = df[df["is_mec_material"]]
    if len(mat_df) > 0:
        print(
            f"\n=== Step 1 Preview: Mean KL on MATERIALLY MEC-AMBIGUOUS tasks "
            f"(n={mat_df['task'].nunique()}/{args.num_tasks} tasks, W2/sd>=0.2) ==="
        )
        print(
            mat_df.groupby("condition")[
                ["kl_naive_obs", "kl_citnp", "kl_oracle", "kl_known_graph"]
            ]
            .mean()
            .loc[cond_names]
            .to_string(float_format=lambda v: f"{v:.4f}")
        )


if __name__ == "__main__":
    main()
