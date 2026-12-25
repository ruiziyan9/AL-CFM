"""Stage 1: Static interventional prediction benchmark on the selective DAG
benchmarks (M2, M3, M5) across ALL 17 regime combinations (matching the
Figure 4 17-regime prediction benchmark layout):

  K0               : obs only (n_obs=64)
  K1 (single)      : all 4 single non-T nodes (X0, X2, X3, X4)
  K2 (all 6 pairs) : all 4C2 = 6 pairs of non-T nodes
  K3 (all 4 triples): all 4C3 = 4 triples of non-T nodes
  K4               : all 4 non-T nodes (X0+X2+X3+X4)
  do(T)            : direct treatment intervention (X1, control)

Each intervened node adds `n_reg` rows (default 40) with do-values drawn from
U[-6, 6] (matching the experiment's random_value_range) on top of the exact 64
initial observational rows of restart 0.

Evaluates:
  - Ours (CITNP checkpoint)
  - Exact BGe Oracle (training RB graph prior)
  - Exact BGe Oracle (uniform graph prior)
  - Known-graph NIG (irreducible parameter-noise floor)
  - Naive observational regression
  - Saves `contexts.npz` + `contexts_meta.json` (with per-row `psi_{row_id}`)
    so `benchmarks/eval_abci.py` evaluates ABCI-Linear-IW on the exact same
    contexts and quadrature grids.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common import (  # noqa: E402
    components_to_mixture,
    naive_obs_regression_mixture,
    quadrature_grid,
    save_benchmark_contexts,
)
from causal_active_learning.distributions import (  # noqa: E402
    QUADRATURE_HALF_WIDTH_IN_STANDARD_DEVIATIONS,
    UnivariateGaussianMixture,
)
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
from CITNP.evaluation.tasks import (  # noqa: E402
    oracle_prior,
    rao_blackwell_graph_prior,
    require_exact_oracle,
    resolve_graph_prior_samples,
)


def build_17_regime_specs(D: int, T: int) -> list[tuple[str, str, tuple[int, ...]]]:
    """Return ordered list of (condition_name, group_label, node_tuple) for all
    2^(D-1) + 1 = 17 regime combinations (D=5):
      K0 (obs), K1 (4), K2 (6), K3 (4), K4 (1), do(T) (1)."""
    non_T = [j for j in range(D) if j != T]
    specs: list[tuple[str, str, tuple[int, ...]]] = [("obs", "K0", ())]
    group_names = {
        1: "K1 (single)",
        2: "K2 (all 6 pairs)",
        3: "K3 (all 4 triples)",
        4: "K4",
    }
    for k in range(1, len(non_T) + 1):
        gname = group_names.get(k, f"K{k}")
        for combo in itertools.combinations(non_T, k):
            cname = "+".join(f"X{j}" for j in combo)
            specs.append((cname, gname, combo))
    specs.append((f"X{T}", "do(T)", (T,)))
    return specs


def main() -> None:
    p = argparse.ArgumentParser(
        description="Stage 1 static 17-regime prediction benchmark on selective DAGs."
    )
    p.add_argument("--experiment", required=True, help="Experiment YAML (M2/M3/M5)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_config", required=True)
    p.add_argument("--data_config", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_tasks", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_reg", type=int, default=40)
    p.add_argument("--n_mc", type=int, default=2000)
    p.add_argument("--quad_points", type=int, default=256)
    p.add_argument("--graph_prior_cache", default=None)
    p.add_argument("--allow_unfiltered_oracle", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = load_experiment(args.experiment)
    data_cfg = load_config(args.data_config)
    require_exact_oracle(data_cfg)
    prior = oracle_prior(data_cfg, allow_unfiltered=args.allow_unfiltered_oracle)
    D = int(spec.num_variables)
    adj = spec.adjacency()
    assert adj is not None

    print(f"[{spec.name}] Loading CITNP model on {args.device}...", flush=True)
    model = load_model(args.ckpt, args.model_config, args.device, num_nodes=D)

    gp_cache = args.graph_prior_cache or str(out_dir / "graph_prior_d5.pkl")
    graph_prior = rao_blackwell_graph_prior(
        data_cfg,
        n=resolve_graph_prior_samples(D, None),
        seed=0,
        num_nodes=D,
        cache_path=gp_cache,
    )
    orc_rb = LinGaussOracle(D, log_graph_prior=graph_prior, prior=prior)
    orc_un = LinGaussOracle(D, log_graph_prior=None, prior=prior)

    tasks = build_tasks(spec, data_cfg, args.seed, list(range(args.num_tasks)))
    T, Y = int(spec.treatment), int(spec.outcome)
    non_T = [j for j in range(D) if j != T]
    regime_specs = build_17_regime_specs(D, T)
    cond_names = [c for c, _, _ in regime_specs]
    print(
        f"[{spec.name}] Evaluating {len(tasks)} tasks x {len(regime_specs)} regime combinations "
        f"(n_obs={spec.initial_observational_rows}, n_reg={args.n_reg})...",
        flush=True,
    )

    rows: list[dict] = []
    saved_contexts: list[dict] = []
    t0 = time.time()

    for task in tasks:
        t_idx = task.task
        scm = task.environment.scm
        psi = task.query.treatment_values.numpy().astype(np.float64)
        psi_t = torch.as_tensor(psi, dtype=torch.float64)
        t_slope, t_var = scm.do_dist(T, Y)
        t_sd = float(np.sqrt(max(t_var, 1e-12)))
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

        init_rng = np.random.default_rng([args.seed, t_idx, 0, INITIAL_CONTEXT_STREAM])
        x0 = task.environment.sample_observational(
            spec.initial_observational_rows, init_rng
        ).numpy()
        m0 = np.zeros_like(x0, dtype=bool)

        # Draw one paired pool of `n_reg` interventional rows per node so subsets
        # combine cleanly without extra Monte Carlo variance between K1/K2/K3/K4.
        rng = np.random.default_rng([args.seed, t_idx, 7777])
        node_samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for j in non_T + [T]:
            dv = rng.uniform(-6.0, 6.0, size=args.n_reg)
            node_samples[j] = scm.sample(args.n_reg, j, dv, rng)

        for c_idx, (cn, gname, combo) in enumerate(regime_specs):
            if combo:
                cx = np.concatenate([x0] + [node_samples[j][0] for j in combo], axis=0)
                cm = np.concatenate([m0] + [node_samples[j][1] for j in combo], axis=0)
            else:
                cx, cm = x0, m0

            # 1. CITNP
            mu_i, sd_i, lw_i = predict_mixture(model, cx, cm, T, Y, psi, device=args.device)
            cmix = UnivariateGaussianMixture(mu_i[0].cpu(), sd_i[0].cpu(), lw_i[0].cpu())
            kl_citnp = float(query_kl(truth_mix, cmix, args.quad_points))

            # 2. Exact BGe (training RB prior)
            orc_rb.fit(cx, cm)
            o_lw, o_sl, o_vr = orc_rb.predictive_components(
                T, Y, n_mc=args.n_mc, seed=t_idx * 100 + c_idx, budget="total"
            )
            kl_bge_rb = float(
                query_kl(
                    truth_mix, components_to_mixture(o_lw, o_sl, o_vr, psi_t), args.quad_points
                )
            )
            p_true_rb = orc_rb.prob_dag(adj)

            # 3. Exact BGe (uniform graph prior)
            orc_un.fit(cx, cm)
            u_lw, u_sl, u_vr = orc_un.predictive_components(
                T, Y, n_mc=args.n_mc, seed=t_idx * 100 + c_idx, budget="total"
            )
            kl_bge_unif = float(
                query_kl(
                    truth_mix, components_to_mixture(u_lw, u_sl, u_vr, psi_t), args.quad_points
                )
            )
            p_true_unif = orc_un.prob_dag(adj)

            # 4. Known-graph NIG
            k_lw, k_sl, k_vr = known_graph_posterior_components(
                cx,
                cm,
                adj,
                T,
                Y,
                prior=prior,
                n_mc=args.n_mc,
                seed=10000 + t_idx * 100 + c_idx,
            )
            kl_known = float(
                query_kl(
                    truth_mix, components_to_mixture(k_lw, k_sl, k_vr, psi_t), args.quad_points
                )
            )

            # 5. Naive obs
            nmix = naive_obs_regression_mixture(cx, cm, T, Y, psi)
            kl_naive = float(query_kl(truth_mix, nmix, args.quad_points))

            row_id = len(rows)
            rows.append(
                dict(
                    row_id=row_id,
                    benchmark=spec.name,
                    task=t_idx,
                    condition=cn,
                    group=gname,
                    k_regimes=len(combo),
                    n_rows=int(len(cx)),
                    T=T,
                    Y=Y,
                    true_slope=float(t_slope),
                    true_sd=t_sd,
                    kl_naive_obs=kl_naive,
                    kl_citnp=kl_citnp,
                    kl_bge_rb=kl_bge_rb,
                    kl_bge_unif=kl_bge_unif,
                    kl_known_graph=kl_known,
                    bge_rb_p_true_dag=p_true_rb,
                    bge_unif_p_true_dag=p_true_unif,
                )
            )
            saved_contexts.append(
                dict(
                    row_id=row_id,
                    task=t_idx,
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

        if (t_idx + 1) % 5 == 0 or (t_idx + 1) == len(tasks):
            print(
                f"  [{spec.name}] completed task {t_idx + 1}/{len(tasks)} "
                f"({len(rows)} contexts, {time.time() - t0:.1f}s)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "step1_citnp_bge.csv", index=False)

    save_benchmark_contexts(
        out_dir,
        D=D,
        alpha0=float(prior.root_shape),
        ig_scale=float(prior.ig_scale),
        eta=float(prior.eta),
        psi=tasks[0].query.treatment_values.numpy().astype(np.float64),
        contexts=saved_contexts,
        is_iw_compatible=bool(prior.is_iw_compatible),
    )
    psi_by_row = {
        f"psi_{r['row_id']}": tasks[r["task"]].query.treatment_values.numpy().astype(np.float64)
        for r in rows
    }
    existing = dict(np.load(out_dir / "contexts.npz"))
    existing.update(psi_by_row)
    np.savez(out_dir / "contexts.npz", **existing)

    with open(out_dir / "meta.json", "w") as f:
        json.dump(
            dict(
                benchmark=spec.name,
                experiment=args.experiment,
                data_config=args.data_config,
                ckpt=args.ckpt,
                cond_names=cond_names,
                regime_specs=[(c, g, list(cb)) for c, g, cb in regime_specs],
                num_tasks=len(tasks),
                n_obs=int(spec.initial_observational_rows),
                n_reg=args.n_reg,
                seed=args.seed,
                seconds=time.time() - t0,
            ),
            f,
            indent=2,
        )

    print(f"\n[{spec.name}] Step 1 done in {time.time() - t0:.1f}s:")
    print(
        df.groupby("condition")[
            ["kl_naive_obs", "kl_citnp", "kl_bge_rb", "kl_bge_unif", "kl_known_graph"]
        ]
        .mean()
        .loc[cond_names]
        .to_string(float_format=lambda v: f"{v:.4f}")
    )


if __name__ == "__main__":
    main()
