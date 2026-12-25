"""Step 2 (optional): Evaluate ABCI-Linear-IW on the exact contexts saved by Step 1.

Designed to stay Python 3.7+ compatible with zero CITNP imports so it runs
cleanly inside an external `abci` conda environment.

Reads `<bench_dir>/contexts_meta.json` and `<bench_dir>/contexts.npz`, fits
ABCI-Linear-IW (DiBS + exact conjugate linear-IW mechanisms) on every saved
context, evaluates `query_log_density` on the exact same quadrature grid, and
writes `<bench_dir>/step2_abci.csv`.
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import networkx as nx
import numpy as np
import pandas as pd
import torch


class DummyEnv(object):
    """Minimal environment stub providing the attributes ABCIDiBSLinearIW reads."""

    def __init__(self, D, treatment, outcome, psi):
        self.num_nodes = D
        self.node_labels = ["X{}".format(i) for i in range(D)]
        self.intervenable_nodes = list(self.node_labels)
        self.intervention_bounds = {lbl: (-6.0, 6.0) for lbl in self.node_labels}
        self.name = "bench_iw"
        self.treatment = int(treatment)
        self.outcome = int(outcome)
        self.psi = np.asarray(psi, dtype=np.float64)
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.node_labels)


def context_to_experiments(ctx_x, ctx_int):
    """Convert (ctx_x [N, D], ctx_int [N, D] bool) to ABCI List[Experiment]."""
    from src.environments.experiment import Experiment

    D = ctx_x.shape[1]
    exps = []
    obs_mask = ~ctx_int.any(axis=1)
    if obs_mask.any():
        sub = ctx_x[obs_mask]
        data = {
            "X{}".format(i): torch.as_tensor(sub[:, i], dtype=torch.float32).view(
                1, -1, 1
            )
            for i in range(D)
        }
        exps.append(Experiment({}, data))
    for j in range(D):
        m_j = ctx_int[:, j]
        if m_j.any():
            sub = ctx_x[m_j]
            data = {
                "X{}".format(i): torch.as_tensor(sub[:, i], dtype=torch.float32).view(
                    1, -1, 1
                )
                for i in range(D)
            }
            # gather_data inspects `node not in exp.interventions` and reads
            # row-wise values from exp.data["X{j}"].
            exps.append(Experiment({"X{}".format(j): torch.tensor(0.0)}, data))
    return exps


def trapezoid_kl(mean, sd, grid, log_q):
    log_p = -0.5 * (
        np.log(2.0 * np.pi)
        + 2.0 * np.log(sd)[:, None]
        + ((grid - mean[:, None]) / sd[:, None]) ** 2
    )
    w = np.ones(grid.shape[1])
    w[0] = w[-1] = 0.5
    delta = (grid[:, -1] - grid[:, 0])[:, None] / (grid.shape[1] - 1) * w
    return (delta * np.exp(log_p) * (log_p - log_q)).sum(-1)


def grid_predictive_summary(grid, log_q, psi):
    """Mean slope and mean sd of q(y | do(T=psi)) integrated over `grid`."""
    w = np.ones(grid.shape[1])
    w[0] = w[-1] = 0.5
    delta = (grid[:, -1] - grid[:, 0])[:, None] / (grid.shape[1] - 1) * w
    q = np.exp(log_q)
    z = (delta * q).sum(-1, keepdims=True)
    qn = q / np.maximum(z, 1e-30)
    mean = (delta * qn * grid).sum(-1)
    var = (delta * qn * (grid - mean[:, None]) ** 2).sum(-1)
    slope, _ = np.polyfit(psi, mean, 1)
    return float(slope), float(np.sqrt(np.maximum(var, 0.0)).mean())


def _configure_paths(abci_repo, abci_bridge):
    for p in (abci_bridge, abci_repo):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def eval_one_context(item, prior_cfg, num_steps, num_mc, seed_base, abci_repo, abci_bridge):
    torch.set_num_threads(1)
    _configure_paths(abci_repo, abci_bridge)
    from linear_iw_mechanisms import ABCIDiBSLinearIW, LinearIWPrior
    from run_abci import query_log_density
    from src.models.graph_models import get_graph_key

    row_id = int(item["row_id"])
    seed = int(seed_base + row_id * 17)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    random.seed(seed)

    ctx_x = item["ctx_x"]
    ctx_int = item["ctx_int"]
    D = ctx_x.shape[1]
    T = int(item["T"])
    Y = int(item["Y"])
    psi = item["psi"]
    grid = item["grid"]
    mean_true = item["mean_true"]
    sd_true = item["sd_true"]
    adj_true = item["adj"].astype(bool)

    t0 = time.time()
    env = DummyEnv(D, T, Y, psi)
    prior = LinearIWPrior(
        alpha0=prior_cfg["alpha0"],
        ig_scale=prior_cfg["ig_scale"],
        eta=prior_cfg["eta"],
    )
    abci = ABCIDiBSLinearIW(env, "random", prior=prior)
    abci.experiments = context_to_experiments(ctx_x, ctx_int)
    abci.mechanism_model.clear_prior_mll_cache()
    abci.mechanism_model.clear_posterior_mll_cache()
    abci.mechanism_model.entropy_cache.clear()

    losses = abci.update_latent_particles(num_steps, log_interval=0)
    abci.mc_graphs, abci.mc_adj_mats = abci.sample_mc_graphs(set_data=True)

    log_q, cyc_mass = query_log_density(abci, env, grid, num_mc=num_mc)
    log_q_np = log_q.detach().cpu().numpy().astype(np.float64)
    kl = float(trapezoid_kl(mean_true, sd_true, grid, log_q_np).mean())
    abci_slope, abci_sd = grid_predictive_summary(grid, log_q_np, psi)

    with torch.no_grad():
        log_gw, log_pw = abci.compute_importance_weights(
            abci.mc_graphs, use_cache=True, log_weights=True
        )
        p_true = 0.0
        p_pa_T = 0.0
        total_w = []
        true_w = []
        pa_w = []
        true_pa_T = adj_true[:, T]
        for i, glist in enumerate(abci.mc_graphs):
            for j, g in enumerate(glist):
                w = float(log_gw[i, j] + log_pw[i])
                if get_graph_key(g) not in abci.mechanism_model.topological_orders:
                    continue
                total_w.append(w)
                a = np.zeros((D, D), dtype=bool)
                for u, v in g.edges():
                    a[int(u[1:]), int(v[1:])] = True
                if np.array_equal(a, adj_true):
                    true_w.append(w)
                if np.array_equal(a[:, T], true_pa_T):
                    pa_w.append(w)
        if total_w:
            tw = torch.tensor(total_w, dtype=torch.float64).logsumexp(0)
            if true_w:
                p_true = float(
                    (torch.tensor(true_w, dtype=torch.float64).logsumexp(0) - tw).exp()
                )
            if pa_w:
                p_pa_T = float(
                    (torch.tensor(pa_w, dtype=torch.float64).logsumexp(0) - tw).exp()
                )

    elapsed = time.time() - t0
    return dict(
        row_id=row_id,
        task=int(item["task"]),
        condition=str(item["condition"]),
        kl_abci=kl,
        abci_slope=abci_slope,
        abci_sd=abci_sd,
        abci_cyclic_mass=float(cyc_mass),
        abci_p_true_dag=p_true,
        abci_p_true_pa_T=p_pa_T,
        abci_svgd_steps=len(losses),
        abci_seconds=elapsed,
    )


def main():
    p = argparse.ArgumentParser(
        description="Step 2: Evaluate ABCI-Linear-IW on saved benchmark contexts."
    )
    p.add_argument("--bench_dir", required=True)
    p.add_argument(
        "--abci_repo",
        default=os.environ.get("ABCI_REPO", None),
        help="Path to ABCI repository (or set ABCI_REPO env var)",
    )
    p.add_argument(
        "--abci_bridge",
        default=os.environ.get("ABCI_BRIDGE", None),
        help="Path to abci_bridge directory (or set ABCI_BRIDGE env var)",
    )
    p.add_argument("--num_steps", type=int, default=500)
    p.add_argument("--num_mc", type=int, default=500)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()

    _configure_paths(args.abci_repo, args.abci_bridge)

    with open(os.path.join(args.bench_dir, "contexts_meta.json"), "r") as f:
        meta = json.load(f)
    if not meta.get("is_iw_compatible", True):
        print(
            "WARNING: contexts were generated from a non-IW prior, but "
            "ABCI-Linear-IW assumes an IW-compatible BGe prior.",
            flush=True,
        )
    npz = np.load(os.path.join(args.bench_dir, "contexts.npz"))
    prior_cfg = dict(
        alpha0=meta["alpha0"], ig_scale=meta["ig_scale"], eta=meta["eta"]
    )
    contexts = []
    for rec in meta["items"]:
        rid = rec["row_id"]
        psi_key = "psi_{}".format(rid)
        psi_val = npz[psi_key] if psi_key in npz.files else npz["psi"]
        contexts.append(
            dict(
                row_id=rid,
                task=rec["task"],
                condition=rec["condition"],
                T=rec["T"],
                Y=rec["Y"],
                ctx_x=npz["ctx_x_{}".format(rid)],
                ctx_int=npz["ctx_int_{}".format(rid)],
                adj=npz["adj_{}".format(rid)],
                psi=psi_val,
                grid=npz["grid_{}".format(rid)],
                mean_true=npz["mean_true_{}".format(rid)],
                sd_true=npz["sd_true_{}".format(rid)],
            )
        )
    print(
        "Running ABCI-Linear-IW on {} contexts with {} workers (SVGD={}, MC={})...".format(
            len(contexts), args.workers, args.num_steps, args.num_mc
        ),
        flush=True,
    )

    t0 = time.time()
    out_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                eval_one_context,
                item,
                prior_cfg,
                args.num_steps,
                args.num_mc,
                args.seed,
                args.abci_repo,
                args.abci_bridge,
            ): item["row_id"]
            for item in contexts
        }
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            out_rows.append(res)
            done += 1
            if done % 24 == 0 or done == len(contexts):
                print(
                    "  completed {}/{} contexts ({:.1f}s)".format(
                        done, len(contexts), time.time() - t0
                    ),
                    flush=True,
                )

    df = pd.DataFrame(out_rows).sort_values("row_id").reset_index(drop=True)
    out_csv = os.path.join(args.bench_dir, "step2_abci.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved {} ({:.1f}s total)".format(out_csv, time.time() - t0))
    print(
        df.groupby("condition")[
            ["kl_abci", "abci_cyclic_mass", "abci_p_true_dag", "abci_svgd_steps"]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
