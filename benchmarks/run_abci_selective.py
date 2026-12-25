"""Self-contained ABCI-Linear-IW (Variant C) active learning pipeline for any
experiment YAML (M2, M3, M5).

Three subcommands (matching the two conda envs):
  1. `export` (citnp env, Python 3.10):
       Builds the exact paired tasks from `--experiment` + `--data_config`
       (`seed=0`) and writes `<out_dir>/tasks/t<t>_r<r>.npz`.
  2. `run` (abci env, Python 3.7+):
       Runs ABCI-Linear-IW (`u_cr`, `random`, `observational`) in parallel on
       CPU using an exact-U_CR subclass (fixes both the cyclic-graph stack bug
       and the `graph_info_gains[particle_idx, graph_idx]` bug of ABCI 61110ed,
       plus `target_nodes` support in `LinearIWMechanismModel.sample`).
       Resumable: skips existing `<out_dir>/runs/t<t>_r<r>_<strategy>.npz`.
  3. `merge` (citnp env, Python 3.10):
       Computes exact trapezoidal quadrature query KL from the saved `log_q`
       arrays and writes `<out_dir>/al_steps.csv` and `<out_dir>/al_summary.csv`.
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed


def _strategy_key(name):
    return zlib.crc32(name.encode())


# --------------------------------------------------------------------------- #
# 1. EXPORT (citnp env)
# --------------------------------------------------------------------------- #
def cmd_export(args):
    import numpy as np

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from causal_active_learning.distributions import (
        QUADRATURE_HALF_WIDTH_IN_STANDARD_DEVIATIONS,
    )
    from causal_active_learning.integrations.citnp.experiment import (
        INITIAL_CONTEXT_STREAM,
        build_tasks,
        load_experiment,
    )
    from CITNP.datasets.create_mixed_regime_chunks import load_config
    from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior

    spec = load_experiment(args.experiment)
    data_cfg = load_config(args.data_config)
    prior = LinearGaussianPrior.from_config(data_cfg)
    cfg = spec.config("random")
    D = int(spec.num_variables)
    nodes = (
        list(range(D))
        if cfg.intervenable_nodes is None
        else [int(n) for n in cfg.intervenable_nodes]
    )
    tasks_dir = os.path.join(args.out_dir, "tasks")
    os.makedirs(tasks_dir, exist_ok=True)
    tasks = build_tasks(spec, data_cfg, args.seed, list(range(spec.num_tasks)))
    unit = np.linspace(0.0, 1.0, cfg.quadrature_points)
    w = QUADRATURE_HALF_WIDTH_IN_STANDARD_DEVIATIONS
    count = 0
    for task in tasks:
        scm = task.environment.scm
        T, Y = task.query.treatment, task.query.outcome
        psi = task.query.treatment_values.numpy().astype(float)
        slope, variance = scm.do_dist(T, Y)
        mean = slope * psi
        sd = np.full_like(psi, np.sqrt(max(variance, 1e-12)))
        low, high = mean - w * sd, mean + w * sd
        grid = low[:, None] + (high - low)[:, None] * unit
        do_slopes, do_covs = zip(*(scm.do_joint_dist(i) for i in range(D)))
        A = np.linalg.inv(np.eye(D) - scm.B.T)
        obs_cov = A @ np.diag(scm.s2) @ A.T
        for restart in range(spec.restarts_per_task):
            rng = np.random.default_rng(
                [args.seed, task.task, restart, INITIAL_CONTEXT_STREAM]
            )
            rows = task.environment.sample_observational(
                spec.initial_observational_rows, rng
            ).numpy()
            fname = "t{}_r{}.npz".format(task.task, restart)
            np.savez(
                os.path.join(tasks_dir, fname),
                setting=spec.name,
                panel="b",
                task=task.task,
                restart=restart,
                seed=args.seed,
                B=scm.B,
                s2=scm.s2,
                adjacency=spec.adjacency(),
                treatment=T,
                outcome=Y,
                psi=psi,
                true_slope=slope,
                true_variance=variance,
                quadrature_grid=grid,
                do_joint_slopes=np.stack(do_slopes),
                do_joint_covariances=np.stack(do_covs),
                observational_covariance=obs_cov,
                initial_rows=rows,
                intervenable_nodes=np.asarray(nodes),
                value_range=np.asarray(cfg.random_value_range, float),
                fixed_intervention_value=cfg.fixed_intervention_value,
                rows_per_acquisition=cfg.rows_per_acquisition,
                acquisition_budget=cfg.acquisition_budget,
                treatment_range=np.asarray(spec.treatment_range, float),
                prior_alpha0=float(prior.root_shape),
                prior_ig_scale=float(prior.ig_scale),
                prior_eta=float(prior.eta),
                prior_shape_per_parent=float(prior.shape_per_parent),
                data_config=os.path.abspath(args.data_config),
            )
            count += 1
    print("[{}] Exported {} task files to {}".format(spec.name, count, tasks_dir), flush=True)


# --------------------------------------------------------------------------- #
# 2. RUN (abci env, Python 3.7+)
# --------------------------------------------------------------------------- #
def _run_one_abci(job):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    for p in (job["abci_bridge"], job["abci_repo"]):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    out_file = job["out_file"]
    if os.path.isfile(out_file):
        return (job["tag"], 0.0, 0)

    from linear_iw_environment import LinearIWEnvironment, label, node_index
    from linear_iw_mechanisms import (
        ABCIDiBSLinearIW,
        LinearIWMechanismModel,
        LinearIWPrior,
    )
    from run_abci import POLICIES, query_log_density, seed_everything, trapezoid_kl
    from src.experimental_design.exp_designer_abci_dibs_gp import ExpDesignerABCIDiBSGP
    from src.models.graph_models import get_graph_key, get_parents

    class PatchedLinearIWMechanismModel(LinearIWMechanismModel):
        def sample(self, interventions, batch_size, num_batches, graph, target_nodes=None):
            return super(PatchedLinearIWMechanismModel, self).sample(
                interventions, batch_size, num_batches, graph
            )

    class ExactUCRExpDesigner(ExpDesignerABCIDiBSGP):
        """Exact U_CR designer fixing both the cyclic-graph stack bug and the
        graph_info_gains[particle_idx, graph_idx] indexing bug in ABCI 61110ed."""

        def intervention_info_gain(
            self,
            interventions,
            experiments,
            interventional_queries,
            inner_mc_graphs,
            log_inner_graph_weights,
            log_inner_particle_weights,
            outer_mc_graphs,
            outer_graph_weights,
            outer_particle_weights,
            num_mc_queries=1,
            num_batches_per_query=1,
            batch_size=1,
            num_exp_per_graph=1,
        ):
            num_particles = len(outer_mc_graphs)
            num_outer_graphs = len(outer_mc_graphs[0])
            num_inner_graphs = len(inner_mc_graphs[0])

            log_igw = log_inner_graph_weights.clone()
            for particle_idx in range(num_particles):
                for graph_idx, graph in enumerate(inner_mc_graphs[particle_idx]):
                    if get_graph_key(graph) not in self.model.topological_orders:
                        log_igw[particle_idx, graph_idx] = torch.tensor(-1e8)

            ogw = outer_graph_weights.clone()
            with torch.no_grad():
                graph_info_gains = torch.zeros(num_particles, num_outer_graphs)
                for particle_idx in range(num_particles):
                    for graph_idx, graph in enumerate(outer_mc_graphs[particle_idx]):
                        if get_graph_key(graph) not in self.model.topological_orders:
                            ogw[particle_idx, graph_idx] = 0.0
                            continue
                        self.model.set_data(experiments)
                        self.model.clear_posterior_mll_cache()
                        simulated_experiments = [
                            self.model.sample(interventions, batch_size, num_exp_per_graph, graph)
                        ]
                        posterior_mlls = self.compute_graph_posterior_mlls(
                            simulated_experiments, inner_mc_graphs, reduce=False
                        )
                        particle_posterior_mlls = (
                            posterior_mlls + log_igw.unsqueeze(-1)
                        ).logsumexp(dim=1)
                        data_mll = (
                            log_inner_particle_weights.unsqueeze(-1) + particle_posterior_mlls
                        ).logsumexp(dim=0).mean()

                        self.model.set_data(experiments + simulated_experiments)
                        self.model.clear_posterior_mll_cache()
                        mc_queries = self.model.sample_queries(
                            interventional_queries, num_mc_queries, num_batches_per_query, graph
                        )
                        query_lls = []
                        for i in range(num_particles):
                            for g in inner_mc_graphs[i]:
                                if get_graph_key(g) in self.model.topological_orders:
                                    query_lls.append(self.model.query_log_probs(mc_queries, g))
                                else:
                                    query_lls.append(
                                        torch.zeros(num_mc_queries, num_batches_per_query)
                                    )
                        query_lls = torch.stack(query_lls).view(
                            num_particles, num_inner_graphs, num_mc_queries, num_batches_per_query
                        )
                        tmp = (
                            posterior_mlls.view(num_particles, num_inner_graphs, 1, 1, num_exp_per_graph)
                            + query_lls.unsqueeze(-1)
                            + log_igw.view(num_particles, num_inner_graphs, 1, 1, 1)
                        )
                        tmp = tmp.logsumexp(dim=1)
                        tmp = (
                            tmp + log_inner_particle_weights.view(num_particles, 1, 1, 1)
                        ).logsumexp(dim=0)
                        graph_info_gains[particle_idx, graph_idx] = tmp.mean() - data_mll

            row_sums = ogw.sum(dim=1, keepdim=True).clamp_min(1e-12)
            ogw_norm = ogw / row_sums
            expected_info_gain = outer_particle_weights @ (ogw_norm * graph_info_gains).sum(dim=1)
            return expected_info_gain

    class ExactUCRABCIDiBSLinearIW(ABCIDiBSLinearIW):
        def __init__(self, env, policy, prior, **kwargs):
            super(ExactUCRABCIDiBSLinearIW, self).__init__(env, policy, prior=prior, **kwargs)
            self.mechanism_model = PatchedLinearIWMechanismModel(env.node_labels, prior=prior)

        def experiment_designer_factory(self):
            return ExactUCRExpDesigner(
                self.env.intervention_bounds, opt_strategy="gp-ucb", distributed=False
            )

    probe = np.load(job["task_file"])
    task = int(probe["task"])
    restart = int(probe["restart"])
    budget = int(probe["acquisition_budget"]) if job["budget"] is None else int(job["budget"])
    batch_size = int(probe["rows_per_acquisition"])
    n_init = int(probe["initial_rows"].shape[0])
    key = _strategy_key(job["strategy"])

    seed_everything([task, restart, 1])
    env = LinearIWEnvironment(job["task_file"], key)
    seed_everything([task, restart, 2])
    prior = LinearIWPrior(
        float(probe["prior_alpha0"]),
        float(probe["prior_ig_scale"]),
        float(probe["prior_eta"]),
        float(probe["prior_shape_per_parent"]),
    )
    abci = ExactUCRABCIDiBSLinearIW(env, POLICIES[job["strategy"]], prior=prior, num_workers=1)
    grid = env.task_data["quadrature_grid"]

    class Hook(list):
        def __init__(self):
            super(Hook, self).__init__()
            self.log_q = []
            self.nodes = []
            self.values = []
            self.cyclic = []

        def append(self, value):
            super(Hook, self).append(value)
            exp = abci.experiments[-1]
            step = len(abci.experiments) - 1
            if step == 0 or not exp.interventions:
                node, val = -1, float("nan")
            else:
                (lbl, v), = exp.interventions.items()
                node, val = node_index(lbl), float(v)
            log_q, cyc = query_log_density(abci, env, grid, job["mc"])
            self.log_q.append(log_q.float().numpy())
            self.nodes.append(node)
            self.values.append(val)
            self.cyclic.append(cyc)
            if step == 0:
                seed_everything([task, restart, key, 3])

    hook = Hook()
    abci.query_kld_list = hook
    env.arm_initial_rows()

    log_path = out_file[:-4] + ".log"
    t0 = time.time()
    with open(log_path, "w") as lf:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = lf
        sys.stderr = lf
        try:
            abci.run(
                num_experiments=budget + 1,
                batch_size=batch_size,
                num_initial_obs_samples=n_init,
                log_interval=1,
            )
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    elapsed = time.time() - t0

    tmp_file = out_file[:-4] + ".tmp{}.npz".format(os.getpid())
    np.savez_compressed(
        tmp_file,
        setting=probe["setting"],
        task=task,
        restart=restart,
        strategy="abci_" + job["strategy"],
        log_q=np.stack(hook.log_q),
        chosen_node=np.asarray(hook.nodes),
        chosen_value=np.asarray(hook.values),
        abci_query_kld=np.asarray([float(v) for v in hook]),
        eshd=np.asarray([float(v) for v in abci.eshd_list]),
        cyclic_mass=np.asarray(hook.cyclic),
        total_seconds=elapsed,
    )
    os.replace(tmp_file, out_file)
    return (job["tag"], elapsed, 1)


def cmd_run(args):
    tasks_dir = os.path.join(args.out_dir, "tasks")
    runs_dir = os.path.join(args.out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    task_files = sorted(glob.glob(os.path.join(tasks_dir, "t*_r*.npz")))
    if args.tasks is not None:
        want_t = set(int(x) for x in args.tasks.split(",") if x.strip())
        task_files = [
            f for f in task_files if int(os.path.basename(f).split("_")[0][1:]) in want_t
        ]
    if args.restarts is not None:
        want_r = set(int(x) for x in args.restarts.split(",") if x.strip())
        task_files = [
            f
            for f in task_files
            if int(os.path.basename(f).split("_")[1].split(".")[0][1:]) in want_r
        ]

    jobs = []
    for st in strategies:
        for tf in task_files:
            stem = os.path.basename(tf)[:-4]
            out_file = os.path.join(runs_dir, "{}_{}.npz".format(stem, st))
            jobs.append(
                dict(
                    tag="{}_{}".format(stem, st),
                    task_file=tf,
                    strategy=st,
                    budget=args.budget,
                    mc=args.mc,
                    abci_repo=args.abci_repo,
                    abci_bridge=args.abci_bridge,
                    out_file=out_file,
                )
            )
    print(
        "Launching {} ABCI-Linear-IW runs ({}) with {} CPU workers...".format(
            len(jobs), args.strategies, args.workers
        ),
        flush=True,
    )
    t_start = time.time()
    done = ran = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one_abci, j): j["tag"] for j in jobs}
        for fut in as_completed(futs):
            tag, elapsed, did_run = fut.result()
            done += 1
            ran += did_run
            wall = time.time() - t_start
            rem = len(jobs) - done
            eta = (wall / ran * rem) if ran > 0 else 0.0
            status = "{:.1f}s".format(elapsed) if did_run else "cached"
            print(
                "  [{:2d}/{}] {}: {} (wall {:.1f}m, ETA {:.1f}m)".format(
                    done, len(jobs), tag, status, wall / 60.0, eta / 60.0
                ),
                flush=True,
            )


# --------------------------------------------------------------------------- #
# 3. MERGE (citnp env)
# --------------------------------------------------------------------------- #
def cmd_merge(args):
    import numpy as np
    import pandas as pd
    import torch

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from causal_active_learning.distributions import (
        UnivariateGaussianMixture,
        mixture_log_density,
    )
    from causal_active_learning.evaluation.summaries import summarise

    tasks_dir = os.path.join(args.out_dir, "tasks")
    runs_dir = os.path.join(args.out_dir, "runs")

    def kl_on_grid(truth, grid, log_q):
        G = grid.shape[-1]
        trap = torch.ones(G, dtype=torch.float64)
        trap[0] = trap[-1] = 0.5
        delta = ((grid[:, -1] - grid[:, 0]) / (G - 1))[:, None] * trap
        log_p = mixture_log_density(truth, grid)
        return (delta * log_p.exp() * (log_p - log_q)).sum(-1)

    rows = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "*.npz"))):
        if ".tmp" in os.path.basename(f):
            continue
        r = np.load(f)
        tf = os.path.join(tasks_dir, "t{}_r{}.npz".format(int(r["task"]), int(r["restart"])))
        t = np.load(tf)
        psi = torch.as_tensor(t["psi"], dtype=torch.float64)
        truth = UnivariateGaussianMixture.gaussian(
            float(t["true_slope"]) * psi,
            torch.full_like(psi, float(np.sqrt(max(float(t["true_variance"]), 1e-12)))),
        )
        log_q = torch.as_tensor(r["log_q"], dtype=torch.float64)
        kl = kl_on_grid(truth, torch.as_tensor(t["quadrature_grid"], dtype=torch.float64), log_q).mean(-1)
        for s in range(log_q.shape[0]):
            node = int(r["chosen_node"][s])
            rows.append(
                dict(
                    setting=str(r["setting"]),
                    task=int(r["task"]),
                    restart=int(r["restart"]),
                    strategy=str(r["strategy"]),
                    step=s,
                    chosen_node="" if s == 0 else ("observational" if node < 0 else str(node)),
                    chosen_value="" if s == 0 or node < 0 else float(r["chosen_value"][s]),
                    query_kl_to_truth=float(kl[s]),
                    abci_query_kld=float(r["abci_query_kld"][s]),
                    abci_eshd=float(r["eshd"][s]),
                    cyclic_graph_mass=float(r["cyclic_mass"][s]),
                    outside_training_support=False,
                    observational_candidate_available=True,
                )
            )
    df = pd.DataFrame(rows).sort_values(["strategy", "task", "restart", "step"]).reset_index(drop=True)
    steps_path = os.path.join(args.out_dir, "al_steps.csv")
    df.to_csv(steps_path, index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(args.out_dir, "al_summary.csv"), index=False)
    print("Merged {} rows -> {}".format(len(df), steps_path))
    if not summary.empty:
        max_s = int(summary["step"].max())
        show = summary[summary["step"].isin(sorted({0, 5, 10, max_s}))]
        print(show[["strategy", "step", "num_runs", "mean_query_kl"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export")
    pe.add_argument("--experiment", required=True)
    pe.add_argument("--data_config", required=True)
    pe.add_argument("--out_dir", required=True)
    pe.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("run")
    pr.add_argument("--out_dir", required=True)
    pr.add_argument("--abci_repo", default="/home/ruyan/Documents/abci")
    pr.add_argument("--abci_bridge", default="/home/ruyan/Documents/al_diagnostics/abci_bridge")
    pr.add_argument("--strategies", default="u_cr,random,observational")
    pr.add_argument("--tasks", default=None)
    pr.add_argument("--restarts", default=None)
    pr.add_argument("--budget", type=int, default=None)
    pr.add_argument("--mc", type=int, default=500)
    pr.add_argument("--workers", type=int, default=12)

    pm = sub.add_parser("merge")
    pm.add_argument("--out_dir", required=True)

    args = ap.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_merge(args)


if __name__ == "__main__":
    main()

