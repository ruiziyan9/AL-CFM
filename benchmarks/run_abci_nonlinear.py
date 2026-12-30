"""Self-contained paired ABCI-GP active learning benchmark on `nonlinear_scm`
environments (supports all 6 mechanism families & 5 noise families).

Three subcommands (matching the two conda envs, mirroring `run_abci_selective.py`):
  1. `export` (`citnp` env, Python 3.10+):
       Builds the exact paired nonlinear tasks from `--experiment` + `--data_config`
       (`seed=0`), computes exact Rao-Blackwellized ground-truth log-densities
       `log_p_true` on the quadrature grid, serializes each `NonlinearSCM` as JSON,
       and writes `<out_dir>/tasks/t<t>_r<r>.npz`.
  2. `run` (`abci` env, Python 3.7+):
       Runs native ABCI-GP (`ABCIDiBSGP` with GP-ANM mechanisms and `u_cr`,
       `random`, `observational`) against `StandaloneNonlinearSCM` in parallel
       on CPU, evaluating ABCI's predictive `log_q` on the exact same quadrature
       grid at every step. Resumable: skips existing `<out_dir>/runs/t<t>_r<r>_<strategy>.npz`.
  3. `merge` (`citnp` env, Python 3.10+):
       Computes exact trapezoidal quadrature `KL(p_true || q_abci)` from the
       saved `(quadrature_weights, log_p_true, log_q)` arrays and writes
       `<out_dir>/al_steps.csv` and `<out_dir>/al_summary.csv`.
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
# 1. EXPORT (`citnp` env)
# --------------------------------------------------------------------------- #
def cmd_export(args):
    import numpy as np

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from causal_active_learning.integrations.citnp.environment import (
        NonlinearSCMEnvironment,
    )
    from causal_active_learning.integrations.citnp.experiment import (
        INITIAL_CONTEXT_STREAM,
        build_tasks,
        load_experiment,
    )
    from CITNP.datasets.create_mixed_regime_chunks import load_config

    spec = load_experiment(args.experiment)
    data_cfg = load_config(args.data_config)
    if data_cfg.function_generator != "nonlinear_scm":
        raise ValueError(
            "run_abci_nonlinear.py expects function_generator='nonlinear_scm', "
            "got {!r}".format(data_cfg.function_generator)
        )
    cfg = spec.config("random")
    tasks_dir = os.path.join(args.out_dir, "tasks")
    os.makedirs(tasks_dir, exist_ok=True)
    tasks = build_tasks(spec, data_cfg, args.seed, list(range(spec.num_tasks)))
    count = 0
    for task in tasks:
        env = task.environment
        assert isinstance(env, NonlinearSCMEnvironment)
        D = int(env.num_variables)
        nodes = (
            list(range(D))
            if cfg.intervenable_nodes is None
            else [int(n) for n in cfg.intervenable_nodes]
        )
        T, Y = int(task.query.treatment), int(task.query.outcome)
        psi = task.query.treatment_values.numpy().astype(np.float64)
        truth = env.true_query_distribution(T, Y, psi)
        scm_json = json.dumps(env.scm.to_dict())
        mech_families = [m.family for m in env.scm.mechanisms]
        mech_modes = [m.mode for m in env.scm.mechanisms]
        noise_kinds = [m.noise.kind for m in env.scm.mechanisms]
        raw_val_range = (
            cfg.random_value_range
            if cfg.random_value_range is not None
            else (
                spec.treatment_range
                if spec.treatment_range is not None
                else (-6.0, 6.0)
            )
        )
        tr_range = (
            spec.treatment_range
            if spec.treatment_range is not None
            else (float(psi.min()), float(psi.max()))
        )
        for restart in range(spec.restarts_per_task):
            rng = np.random.default_rng(
                [args.seed, task.task, restart, INITIAL_CONTEXT_STREAM]
            )
            rows = env.sample_observational(
                spec.initial_observational_rows, rng
            ).numpy()
            fname = "t{}_r{}.npz".format(task.task, restart)
            np.savez(
                os.path.join(tasks_dir, fname),
                setting=spec.name,
                task=task.task,
                restart=restart,
                seed=args.seed,
                scm_json=scm_json,
                adjacency=env.graph.astype(np.int8),
                treatment=T,
                outcome=Y,
                psi=psi,
                treatment_range=np.asarray(tr_range, dtype=np.float64),
                quadrature_grid=truth.points.numpy().astype(np.float64),
                quadrature_weights=truth.weights.numpy().astype(np.float64),
                log_p_true=truth.log_density.numpy().astype(np.float64),
                initial_rows=rows.astype(np.float64),
                intervenable_nodes=np.asarray(nodes, dtype=np.int64),
                value_range=np.asarray(raw_val_range, dtype=np.float64),
                fixed_intervention_value=float(cfg.fixed_intervention_value),
                rows_per_acquisition=int(cfg.rows_per_acquisition),
                acquisition_budget=int(cfg.acquisition_budget),
                mech_families=np.asarray(mech_families),
                mech_modes=np.asarray(mech_modes),
                noise_kinds=np.asarray(noise_kinds),
                relation=str(task.relation),
                data_config=os.path.abspath(args.data_config),
            )
            count += 1
    print(
        "[{}] Exported {} nonlinear task files to {}".format(
            spec.name, count, tasks_dir
        ),
        flush=True,
    )


# --------------------------------------------------------------------------- #
# 2. RUN (`abci` env, Python 3.7+)
# --------------------------------------------------------------------------- #
def _run_one_abci_gp(job):
    import gpytorch
    import networkx as nx
    import numpy as np
    import torch

    torch.set_num_threads(1)
    bench_dir = os.path.dirname(os.path.abspath(__file__))
    for p in (bench_dir, job["abci_repo"]):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    out_file = job["out_file"]
    if os.path.isfile(out_file):
        return (job["tag"], 0.0, 0)

    from nonlinear_scm_standalone import StandaloneNonlinearSCM
    from src.abci_dibs_gp import ABCIDiBSGP
    from src.environments.environment import InterventionalDistributionsQuery
    from src.environments.experiment import Experiment
    from src.experimental_design.exp_designer_abci_dibs_gp import (
        ExpDesignerABCIDiBSGP,
    )
    from src.models.graph_models import get_graph_key, get_parents
    from src.models.mechanisms import GaussianRootNode

    probe = np.load(job["task_file"], allow_pickle=False)
    scm = StandaloneNonlinearSCM.from_json(str(probe["scm_json"]))
    D = scm.num_variables
    T = int(probe["treatment"])
    Y = int(probe["outcome"])
    psi = np.asarray(probe["psi"], dtype=np.float64)
    if "treatment_range" in probe.files:
        tr_lo, tr_hi = [float(v) for v in probe["treatment_range"]]
    else:
        tr_lo, tr_hi = float(psi.min()), float(psi.max())
    if tr_hi <= tr_lo:
        tr_hi = tr_lo + 1e-4
    grid = np.asarray(probe["quadrature_grid"], dtype=np.float64)
    init_rows = np.asarray(probe["initial_rows"], dtype=np.float64)
    intervenable = [int(i) for i in probe["intervenable_nodes"]]
    v_lo, v_hi = [float(v) for v in probe["value_range"]]
    seed = int(probe["seed"]) if "seed" in probe.files else 0
    task = int(probe["task"])
    restart = int(probe["restart"])
    budget = (
        int(probe["acquisition_budget"])
        if job["budget"] is None
        else int(job["budget"])
    )
    batch_size = int(probe["rows_per_acquisition"])
    n_init = int(init_rows.shape[0])
    key = _strategy_key(job["strategy"])

    def _seed_all(vals):
        ss = np.random.SeedSequence(list(vals))
        words = ss.generate_state(4, dtype=np.uint32)
        np.random.seed(int(words[0]))
        random.seed(int(words[1]))
        torch.manual_seed(int(words[2]))

    class StandaloneABCIEnv(object):
        """ABCI Environment adapter backed by `StandaloneNonlinearSCM`."""

        def __init__(self):
            self.num_nodes = D
            self.node_labels = ["X{}".format(i) for i in range(D)]
            self.intervenable_nodes = set(
                "X{}".format(i) for i in intervenable
            )
            self.non_intervenable_nodes = (
                set(self.node_labels) - self.intervenable_nodes
            )
            self.intervention_bounds = {
                lbl: (v_lo, v_hi) for lbl in self.node_labels
            }
            self.name = str(probe["setting"])
            self.treatment = T
            self.outcome = Y
            self.psi = psi
            self.graph = nx.DiGraph()
            self.graph.add_nodes_from(self.node_labels)
            adj = np.asarray(probe["adjacency"])
            for u in range(D):
                for v in range(D):
                    if adj[u, v]:
                        self.graph.add_edge(
                            "X{}".format(u), "X{}".format(v)
                        )
            self.topological_order = list(nx.topological_sort(self.graph))
            self._rng = np.random.default_rng([seed, task, restart, key, 13])
            self._armed_initial = False

            # Minimal test-set placeholders read by `ABCIDiBSGP.run()` so it
            # runs unmodified without touching `init_rows` or `self._rng`.
            dummy_rng = np.random.default_rng([seed, task, restart, 991])
            self.num_test_samples_per_intervention = 1
            self.observational_test_data = [
                self._sample_with_rng({}, 1, 1, dummy_rng)
            ]
            self.interventional_test_data = {}
            self.query_ll = torch.tensor(0.0)

            t_lbl = "X{}".format(T)
            y_lbl = "X{}".format(Y)
            q_obj = InterventionalDistributionsQuery(
                query_nodes=[y_lbl],
                intervention_targets={
                    t_lbl: torch.distributions.Uniform(
                        torch.tensor(tr_lo, dtype=torch.float32),
                        torch.tensor(tr_hi, dtype=torch.float32),
                    )
                },
            )
            q_mid = {
                t_lbl: torch.tensor(0.5 * (tr_lo + tr_hi), dtype=torch.float32)
            }
            q_obj.set_sample_queries(
                [self._sample_with_rng(q_mid, 1, 1, dummy_rng)]
            )
            self.interventional_queries = [q_obj]

        def log_likelihood(self, experiments):
            return torch.tensor(0.0)

        def arm_initial_rows(self):
            self._armed_initial = True

        def _sample_with_rng(self, interventions, batch_size, num_batches, rng):
            total = int(batch_size) * int(num_batches)
            if not interventions:
                arr, _ = scm.sample(total, None, None, rng)
            else:
                (lbl, val), = interventions.items()
                node_idx = int(lbl[1:])
                v_scalar = float(val.item() if hasattr(val, "item") else val)
                arr, _ = scm.sample(total, node_idx, v_scalar, rng)
            data = {
                "X{}".format(i): torch.as_tensor(
                    arr[:, i], dtype=torch.float32
                ).view(int(num_batches), int(batch_size), 1)
                for i in range(D)
            }
            return Experiment(dict(interventions), data)

        def sample(self, interventions, batch_size, num_batches=1):
            if self._armed_initial and not interventions:
                self._armed_initial = False
                arr = init_rows
                data = {
                    "X{}".format(i): torch.as_tensor(
                        arr[:, i], dtype=torch.float32
                    ).view(1, -1, 1)
                    for i in range(D)
                }
                return Experiment({}, data)
            return self._sample_with_rng(
                interventions, batch_size, num_batches, self._rng
            )

    class ExactUCRExpDesigner(ExpDesignerABCIDiBSGP):
        """Fixes cyclic-graph stack & particle/graph indexing bugs of ABCI 61110ed."""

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
            for p_idx in range(num_particles):
                for g_idx, graph in enumerate(inner_mc_graphs[p_idx]):
                    if get_graph_key(graph) not in self.model.topological_orders:
                        log_igw[p_idx, g_idx] = torch.tensor(-1e8)

            ogw = outer_graph_weights.clone()
            with torch.no_grad():
                graph_ig = torch.zeros(num_particles, num_outer_graphs)
                for p_idx in range(num_particles):
                    for g_idx, graph in enumerate(outer_mc_graphs[p_idx]):
                        if get_graph_key(graph) not in self.model.topological_orders:
                            ogw[p_idx, g_idx] = 0.0
                            continue
                        self.model.set_data(experiments)
                        self.model.clear_posterior_mll_cache()
                        sim_exps = [
                            self.model.sample(
                                interventions,
                                batch_size,
                                num_exp_per_graph,
                                graph,
                            )
                        ]
                        post_mlls = self.compute_graph_posterior_mlls(
                            sim_exps, inner_mc_graphs, reduce=False
                        )
                        p_post = (post_mlls + log_igw.unsqueeze(-1)).logsumexp(
                            dim=1
                        )
                        data_mll = (
                            (log_inner_particle_weights.unsqueeze(-1) + p_post)
                            .logsumexp(dim=0)
                            .mean()
                        )
                        self.model.set_data(experiments + sim_exps)
                        self.model.clear_posterior_mll_cache()
                        mc_q = self.model.sample_queries(
                            interventional_queries,
                            num_mc_queries,
                            num_batches_per_query,
                            graph,
                        )
                        q_lls = []
                        for i in range(num_particles):
                            for g in inner_mc_graphs[i]:
                                if get_graph_key(g) in self.model.topological_orders:
                                    q_lls.append(self.model.query_log_probs(mc_q, g))
                                else:
                                    q_lls.append(
                                        torch.zeros(
                                            num_mc_queries, num_batches_per_query
                                        )
                                    )
                        q_lls = torch.stack(q_lls).view(
                            num_particles,
                            num_inner_graphs,
                            num_mc_queries,
                            num_batches_per_query,
                        )
                        tmp = (
                            post_mlls.view(
                                num_particles,
                                num_inner_graphs,
                                1,
                                1,
                                num_exp_per_graph,
                            )
                            + q_lls.unsqueeze(-1)
                            + log_igw.view(
                                num_particles, num_inner_graphs, 1, 1, 1
                            )
                        )
                        tmp = tmp.logsumexp(dim=1)
                        tmp = (
                            tmp
                            + log_inner_particle_weights.view(
                                num_particles, 1, 1, 1
                            )
                        ).logsumexp(dim=0)
                        graph_ig[p_idx, g_idx] = tmp.mean() - data_mll

            row_sums = ogw.sum(dim=1, keepdim=True).clamp_min(1e-12)
            ogw_norm = ogw / row_sums
            return outer_particle_weights @ (ogw_norm * graph_ig).sum(dim=1)

    class PatchedABCIDiBSGP(ABCIDiBSGP):
        def experiment_designer_factory(self):
            return ExactUCRExpDesigner(
                self.env.intervention_bounds,
                opt_strategy="gp-ucb",
                distributed=False,
            )

    def _eval_abci_gp_log_q(abci_model, mc_graphs, grid_np, num_mc):
        """Evaluate ABCI-GP's posterior predictive log q(y | do(X_T = psi_q))
        on `grid_np` [Q, G] by ancestral MC over posterior DAGs & GP posteriors.

        Saves and restores Python, NumPy, and PyTorch RNG states so evaluation
        MC sampling never perturbs ABCI's active learning trajectory.
        """
        py_state = random.getstate()
        np_state = np.random.get_state()
        th_state = torch.random.get_rng_state()
        try:
            t_lbl = "X{}".format(T)
            y_lbl = "X{}".format(Y)
            Q, G = grid_np.shape
            log_q_out = np.empty((Q, G), dtype=np.float64)
            with torch.no_grad():
                log_gw, log_pw = abci_model.compute_importance_weights(
                    mc_graphs, use_cache=True, log_weights=True
                )
                all_lw = (log_gw + log_pw[:, None]).reshape(-1).double()
                log_total = float(all_lw.logsumexp(0).item())
                valid = []
                valid_lw = []
                for i, glist in enumerate(mc_graphs):
                    for j, g in enumerate(glist):
                        lw = float(log_gw[i, j] + log_pw[i])
                        if (
                            get_graph_key(g)
                            in abci_model.mechanism_model.topological_orders
                        ):
                            valid.append(g)
                            valid_lw.append(lw)
                if valid_lw:
                    lw_t = torch.tensor(valid_lw, dtype=torch.float64)
                    log_valid = float(lw_t.logsumexp(0).item())
                    cyc_mass = max(
                        0.0, min(1.0, 1.0 - math.exp(min(0.0, log_valid - log_total)))
                    )
                else:
                    cyc_mass = 1.0
                if not valid:
                    for q in range(Q):
                        y_g = grid_np[q]
                        log_q_out[q] = (
                            -0.5 * y_g * y_g - 0.5 * math.log(2.0 * math.pi)
                        )
                    return log_q_out, cyc_mass

                lw_t = lw_t - lw_t.logsumexp(0)
                weights_np = lw_t.exp().numpy()
                weights_np = weights_np / weights_np.sum()
                g_counts = np.random.multinomial(int(num_mc), weights_np)
                log_num_mc = math.log(int(num_mc))

                for q in range(Q):
                    y_grid = torch.as_tensor(grid_np[q], dtype=torch.float64)
                    y_grid_f32 = y_grid.float().unsqueeze(-1)  # [G, 1]
                    terms = []
                    for g_idx, cnt in enumerate(g_counts):
                        if cnt <= 0:
                            continue
                        g = valid[g_idx]
                        parents = get_parents(y_lbl, g)
                        mech = abci_model.mechanism_model.get_mechanism(
                            y_lbl, parents=parents
                        )
                        if len(parents) == 0 or isinstance(
                            mech, GaussianRootNode
                        ):
                            # Exact Student-t marginal predictive log-density
                            lp_row = (
                                mech.mll(
                                    None,
                                    y_grid_f32,
                                    prior_mode=False,
                                    reduce=False,
                                )
                                .double()
                                .unsqueeze(0)
                            )  # [1, G]
                            terms.append(lp_row + math.log(int(cnt)))
                            continue

                        if len(parents) == 1 and parents[0] == t_lbl:
                            pa_inputs = torch.full(
                                (1, 1, 1), float(psi[q]), dtype=torch.float32
                            )
                            log_mult = math.log(int(cnt))
                        else:
                            sim_exp = abci_model.mechanism_model.sample(
                                {
                                    t_lbl: torch.tensor(
                                        float(psi[q]), dtype=torch.float32
                                    )
                                },
                                batch_size=int(cnt),
                                num_batches=1,
                                graph=g,
                            )
                            # [cnt, 1, len(parents)]: independent marginal
                            # GP posteriors (avoids O(cnt^3) Cholesky and
                            # duplicate-row singularity).
                            pa_inputs = (
                                torch.cat(
                                    [sim_exp.data[p] for p in parents], dim=-1
                                )
                                .squeeze(0)
                                .unsqueeze(1)
                            )
                            log_mult = 0.0

                        mech.eval()
                        ti = mech.gp.train_inputs
                        use_prior = (
                            ti is None or len(ti) == 0 or ti[0] is None
                        )
                        with gpytorch.settings.prior_mode(use_prior):
                            mech.gp.select_hyperparameters(use_prior)
                            mu_parts = []
                            sd_parts = []
                            for s_idx in range(0, pa_inputs.shape[0], 64):
                                f_dist = mech.gp(pa_inputs[s_idx : s_idx + 64])
                                y_dist = mech.gp.likelihood(f_dist)
                                mu_parts.append(
                                    y_dist.mean.reshape(-1).double()
                                )
                                sd_parts.append(
                                    y_dist.variance.clamp_min(1e-12)
                                    .sqrt()
                                    .reshape(-1)
                                    .double()
                                )
                            mu = torch.cat(mu_parts, dim=0)
                            sd = torch.cat(sd_parts, dim=0)
                        lp = (
                            -0.5
                            * ((y_grid[None, :] - mu[:, None]) / sd[:, None])
                            ** 2
                            - sd.log()[:, None]
                            - 0.5 * math.log(2.0 * math.pi)
                            + log_mult
                        )  # [n_eff, G]
                        terms.append(lp)

                    all_lp = torch.cat(terms, dim=0)
                    log_q_out[q] = (
                        all_lp.logsumexp(dim=0) - log_num_mc
                    ).numpy()
            return log_q_out, cyc_mass
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(th_state)

    policy_map = {
        "u_cr": "intervention-info-gain",
        "random": "random",
        "observational": "observational",
    }
    if job["strategy"] not in policy_map:
        raise ValueError("Unknown strategy: {}".format(job["strategy"]))

    _seed_all([seed, task, restart, 1])
    env = StandaloneABCIEnv()
    _seed_all([seed, task, restart, 2])
    abci = PatchedABCIDiBSGP(
        env, policy=policy_map[job["strategy"]], num_workers=1
    )

    class EshdCapture(list):
        """Captures full `num_mc_graphs` (40/particle) before ABCI's internal
        query_kld block overwrites `abci.mc_graphs` with `num_graphs=5`."""

        def __init__(self):
            super(EshdCapture, self).__init__()
            self.full_mc_graphs = None

        def append(self, value):
            super(EshdCapture, self).append(value)
            self.full_mc_graphs = abci.mc_graphs

    class Hook(list):
        def __init__(self, eshd_cap):
            super(Hook, self).__init__()
            self._eshd_cap = eshd_cap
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
                node, val = (
                    int(lbl[1:]),
                    float(v.item() if hasattr(v, "item") else v),
                )
            graphs_for_eval = (
                self._eshd_cap.full_mc_graphs
                if self._eshd_cap.full_mc_graphs is not None
                else abci.mc_graphs
            )
            lq, cyc = _eval_abci_gp_log_q(
                abci, graphs_for_eval, grid, job["mc"]
            )
            self.log_q.append(lq.astype(np.float32))
            self.nodes.append(node)
            self.values.append(val)
            self.cyclic.append(cyc)
            if step == 0:
                _seed_all([seed, task, restart, key, 3])

    eshd_cap = EshdCapture()
    hook = Hook(eshd_cap)
    abci.eshd_list = eshd_cap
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
        strategy="abci_gp_" + job["strategy"],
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
            f
            for f in task_files
            if int(os.path.basename(f).split("_")[0][1:]) in want_t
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
                    out_file=out_file,
                )
            )
    print(
        "Launching {} ABCI-GP runs ({}) with {} CPU workers...".format(
            len(jobs), args.strategies, args.workers
        ),
        flush=True,
    )
    t_start = time.time()
    done = ran = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one_abci_gp, j): j["tag"] for j in jobs}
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
# 3. MERGE (`citnp` env)
# --------------------------------------------------------------------------- #
def cmd_merge(args):
    import numpy as np
    import pandas as pd

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from causal_active_learning.evaluation.summaries import summarise

    tasks_dir = os.path.join(args.out_dir, "tasks")
    runs_dir = os.path.join(args.out_dir, "runs")

    rows = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "*.npz"))):
        if ".tmp" in os.path.basename(f):
            continue
        r = np.load(f)
        tf = os.path.join(
            tasks_dir, "t{}_r{}.npz".format(int(r["task"]), int(r["restart"]))
        )
        t = np.load(tf)
        wts = np.asarray(t["quadrature_weights"], dtype=np.float64)  # [Q, G]
        log_p = np.asarray(t["log_p_true"], dtype=np.float64)  # [Q, G]
        p_w = wts * np.exp(log_p)  # [Q, G]
        log_q = np.asarray(r["log_q"], dtype=np.float64)  # [S, Q, G]
        kl = (p_w[None, :, :] * (log_p[None, :, :] - log_q)).sum(axis=-1).mean(axis=-1)
        for s in range(log_q.shape[0]):
            node = int(r["chosen_node"][s])
            rows.append(
                dict(
                    setting=str(r["setting"]),
                    task=int(r["task"]),
                    restart=int(r["restart"]),
                    strategy=str(r["strategy"]),
                    step=s,
                    chosen_node=(
                        ""
                        if s == 0
                        else ("observational" if node < 0 else str(node))
                    ),
                    chosen_value=(
                        ""
                        if s == 0 or node < 0
                        else float(r["chosen_value"][s])
                    ),
                    query_kl_to_truth=float(kl[s]),
                    abci_query_kld=float(r["abci_query_kld"][s]),
                    abci_eshd=float(r["eshd"][s]),
                    cyclic_graph_mass=float(r["cyclic_mass"][s]),
                    outside_training_support=False,
                    observational_candidate_available=True,
                )
            )
    if not rows:
        raise FileNotFoundError(
            "No completed ABCI run files found in {}".format(runs_dir)
        )
    df = (
        pd.DataFrame(rows)
        .sort_values(["strategy", "task", "restart", "step"])
        .reset_index(drop=True)
    )
    steps_path = os.path.join(args.out_dir, "al_steps.csv")
    df.to_csv(steps_path, index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(args.out_dir, "al_summary.csv"), index=False)
    print("Merged {} rows -> {}".format(len(df), steps_path))
    if not summary.empty:
        max_s = int(summary["step"].max())
        show = summary[summary["step"].isin(sorted({0, 5, 10, max_s}))]
        print(
            show[["strategy", "step", "num_runs", "mean_query_kl"]].to_string(
                index=False
            )
        )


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
    pr.add_argument(
        "--abci_repo",
        default=os.environ.get("ABCI_REPO", "/home/ruyan/Documents/abci"),
    )
    pr.add_argument("--strategies", default="u_cr,random,observational")
    pr.add_argument("--tasks", default=None)
    pr.add_argument("--restarts", default=None)
    pr.add_argument("--budget", type=int, default=None)
    pr.add_argument("--mc", type=int, default=500)
    pr.add_argument("--workers", type=int, default=8)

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
