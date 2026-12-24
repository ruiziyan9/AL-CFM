"""Shared helpers for multi-regime causal benchmarks.

Reuses CITNP / causal_active_learning primitives without duplicating oracle,
model, or prior implementations. Handles:
  - Quadrature grid + trapezoid KL (exact 1D KL(truth || mixture))
  - MEC enumeration and covariance projection (identifying MEC-ambiguous tasks)
  - Naive observational regression baseline
  - Cross-Python-version portable context I/O (`contexts.npz` + `contexts_meta.json`)
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from causal_active_learning.distributions import UnivariateGaussianMixture
from CITNP.evaluation.oracle import LinearSCM, dag_key, skeleton, v_structures


# --------------------------------------------------------------------------- #
# 1D Quadrature KL and mixture summaries
# --------------------------------------------------------------------------- #
def quadrature_grid(
    mean: np.ndarray, sd: np.ndarray, num_points: int, half_width_sd: float
) -> np.ndarray:
    """Uniform grid [P, G] spanning mean +/- half_width_sd * sd."""
    unit = np.linspace(0.0, 1.0, num_points)
    low, high = mean - half_width_sd * sd, mean + half_width_sd * sd
    return low[:, None] + (high - low)[:, None] * unit


def trapezoid_kl(
    mean: np.ndarray, sd: np.ndarray, grid: np.ndarray, log_q: np.ndarray
) -> np.ndarray:
    """KL(N(mean, sd^2) || q) integrated by the trapezoid rule on `grid [P, G]`."""
    log_p = -0.5 * (
        np.log(2.0 * np.pi)
        + 2.0 * np.log(sd)[:, None]
        + ((grid - mean[:, None]) / sd[:, None]) ** 2
    )
    w = np.ones(grid.shape[1], dtype=np.float64)
    w[0] = w[-1] = 0.5
    delta = (grid[:, -1] - grid[:, 0])[:, None] / (grid.shape[1] - 1) * w
    return (delta * np.exp(log_p) * (log_p - log_q)).sum(-1)


def mix_log_density_on_grid(
    mix: UnivariateGaussianMixture, grid: np.ndarray
) -> np.ndarray:
    """Evaluate `UnivariateGaussianMixture` log-density on `grid [P, G]` -> `[P, G]`."""
    g = torch.as_tensor(grid, dtype=torch.float64)
    mu = mix.mean.double().cpu()[:, None, :]
    sd = mix.standard_deviation.double().cpu().clamp_min(1e-12)[:, None, :]
    lw = mix.log_weights.double().cpu()[:, None, :]
    z = (g[:, :, None] - mu) / sd
    lp = -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sd) + z**2) + lw
    return torch.logsumexp(lp, dim=-1).numpy()


def mixture_summary(mix: UnivariateGaussianMixture, psi: np.ndarray) -> dict[str, float]:
    """Linear slope, intercept, and mean predictive sd of a 1D mixture over `psi`."""
    w = torch.exp(mix.log_weights).double().cpu()
    mu = mix.mean.double().cpu()
    sd = mix.standard_deviation.double().cpu()
    mean = (w * mu).sum(-1)
    var = (w * (sd**2 + mu**2)).sum(-1) - mean**2
    slope, intercept = np.polyfit(psi, mean.numpy(), 1)
    return dict(
        slope=float(slope),
        intercept=float(intercept),
        sd=float(var.clamp(min=0.0).sqrt().mean()),
    )


def components_to_mixture(
    log_w: np.ndarray, slope: np.ndarray, var: np.ndarray, psi: torch.Tensor
) -> UnivariateGaussianMixture:
    """Convert `(log_w [M], slope [M], var [M])` into a `UnivariateGaussianMixture`
    evaluated on do-value grid `psi [P]`."""
    n_p = len(psi)
    n_m = len(slope)
    lw = torch.as_tensor(log_w, dtype=torch.float64)
    lw = lw - torch.logsumexp(lw, dim=0)
    mu = torch.as_tensor(slope, dtype=torch.float64)[None, :] * psi[:, None]
    sd = (
        torch.as_tensor(np.sqrt(np.maximum(var, 1e-12)), dtype=torch.float64)[None, :]
        .expand(n_p, n_m)
        .contiguous()
    )
    return UnivariateGaussianMixture(mu, sd, lw[None, :].expand(n_p, n_m).contiguous())


# --------------------------------------------------------------------------- #
# Baselines & MEC ambiguity analysis
# --------------------------------------------------------------------------- #
def naive_obs_regression_mixture(
    x: np.ndarray, m: np.ndarray, T: int, Y: int, psi: np.ndarray
) -> UnivariateGaussianMixture:
    """No-intercept OLS of Y on T using observational rows only."""
    obs = ~m.any(axis=1)
    xt = x[obs, T]
    xy = x[obs, Y]
    denom = float(xt @ xt)
    slope = float(xt @ xy) / denom if denom > 1e-12 else 0.0
    resid = xy - slope * xt
    var = float(resid @ resid) / max(len(xy) - 1, 1)
    g = torch.as_tensor(psi, dtype=torch.float64)
    return UnivariateGaussianMixture.gaussian(
        slope * g, torch.full_like(g, float(np.sqrt(max(var, 1e-12))))
    )


def enumerate_mec(adj: np.ndarray) -> list[np.ndarray]:
    """Enumerate every DAG in the Markov equivalence class (same skeleton and
    v-structures) of `adj`."""
    D = adj.shape[0]
    skel = skeleton(adj)
    target_v = v_structures(adj)
    edges = list(zip(*np.where(np.triu(skel, 1))))
    seen: dict[tuple[int, ...], np.ndarray] = {}
    for perm in itertools.permutations(range(D)):
        pos = [0] * D
        for idx, node in enumerate(perm):
            pos[node] = idx
        g = np.zeros((D, D), dtype=int)
        for u, v in edges:
            if pos[u] < pos[v]:
                g[u, v] = 1
            else:
                g[v, u] = 1
        gk = dag_key(g)
        if gk not in seen and v_structures(g) == target_v:
            seen[gk] = g
    return list(seen.values())


def project_cov_to_dag(
    Sigma: np.ndarray, adj: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cholesky/regression projection of observational covariance `Sigma` onto
    DAG `adj`: returns `(B, s2)` whose observational covariance equals `Sigma`
    whenever `adj` is in the same MEC."""
    D = Sigma.shape[0]
    B = np.zeros((D, D), dtype=np.float64)
    s2 = np.zeros(D, dtype=np.float64)
    for r in range(D):
        pa = np.where(adj[:, r])[0]
        if len(pa) == 0:
            s2[r] = Sigma[r, r]
        else:
            w = np.linalg.solve(Sigma[np.ix_(pa, pa)], Sigma[pa, r])
            B[pa, r] = w
            s2[r] = Sigma[r, r] - float(w @ Sigma[pa, r])
    return B, np.maximum(s2, 1e-15)


def mec_ambiguity_stats(
    lg_scm, scm: LinearSCM, adj: np.ndarray, T: int, Y: int, threshold: float = 0.2
) -> dict[str, Any]:
    """Compute observational vs interventional W2 gap and MEC rival statistics
    for query `Y | do(T)`."""
    _, Sigma = lg_scm.moments()
    sd_obs = np.sqrt(np.diag(Sigma))
    t_slope, t_var = scm.do_dist(T, Y)
    t_sd = float(np.sqrt(max(t_var, 1e-12)))
    _, c_slope, c_var = lg_scm.conditional_line(T, Y)
    w2_obs_vs_do_sd = float(
        np.sqrt(
            (t_slope - c_slope) ** 2 * Sigma[T, T]
            + (t_sd - np.sqrt(max(c_var, 1e-12))) ** 2
        )
        / sd_obs[Y]
    )

    mec_dags = enumerate_mec(adj)
    n_wrong_rivals = 0
    max_rival_w2_sd = 0.0
    for g_m in mec_dags:
        if np.array_equal(g_m, adj):
            continue
        Bp, s2p = project_cov_to_dag(Sigma, g_m)
        sl_p, var_p = LinearSCM(Bp, s2p).do_dist(T, Y)
        w2p = float(
            np.sqrt(
                (t_slope - sl_p) ** 2 * Sigma[T, T]
                + (t_sd - np.sqrt(max(var_p, 1e-12))) ** 2
            )
            / sd_obs[Y]
        )
        if w2p > 1e-6:
            n_wrong_rivals += 1
            max_rival_w2_sd = max(max_rival_w2_sd, w2p)

    return dict(
        true_slope=float(t_slope),
        true_sd=t_sd,
        mec_size=len(mec_dags),
        n_wrong_rivals=n_wrong_rivals,
        w2_obs_vs_do_sd=w2_obs_vs_do_sd,
        max_rival_w2_sd=max_rival_w2_sd,
        is_mec_material=bool(max_rival_w2_sd >= threshold),
    )


# --------------------------------------------------------------------------- #
# Portable cross-Python-version context I/O (contexts.npz + contexts_meta.json)
# --------------------------------------------------------------------------- #
def save_benchmark_contexts(
    out_dir: str | Path,
    *,
    D: int,
    alpha0: float,
    ig_scale: float,
    eta: float,
    psi: np.ndarray,
    contexts: list[dict[str, Any]],
    is_iw_compatible: bool = True,
) -> tuple[Path, Path]:
    """Save benchmark contexts in a pickle-free format (`contexts.npz` +
    `contexts_meta.json`) readable from any Python / NumPy version (including
    Python 3.7 ABCI environments)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"psi": np.asarray(psi, dtype=np.float64)}
    items: list[dict[str, Any]] = []
    for rec in contexts:
        rid = int(rec["row_id"])
        items.append(
            dict(
                row_id=rid,
                task=int(rec["task"]),
                condition=str(rec["condition"]),
                T=int(rec["T"]),
                Y=int(rec["Y"]),
            )
        )
        arrays[f"ctx_x_{rid}"] = np.asarray(rec["ctx_x"], dtype=np.float32)
        arrays[f"ctx_int_{rid}"] = np.asarray(rec["ctx_int"], dtype=bool)
        arrays[f"adj_{rid}"] = np.asarray(rec["adj"], dtype=np.int8)
        arrays[f"grid_{rid}"] = np.asarray(rec["grid"], dtype=np.float64)
        arrays[f"mean_true_{rid}"] = np.asarray(rec["mean_true"], dtype=np.float64)
        arrays[f"sd_true_{rid}"] = np.asarray(rec["sd_true"], dtype=np.float64)

    npz_path = out_path / "contexts.npz"
    meta_path = out_path / "contexts_meta.json"
    np.savez_compressed(npz_path, **arrays)
    with open(meta_path, "w") as f:
        json.dump(
            dict(
                D=int(D),
                alpha0=float(alpha0),
                ig_scale=float(ig_scale),
                eta=float(eta),
                is_iw_compatible=bool(is_iw_compatible),
                items=items,
            ),
            f,
            indent=2,
        )
    return npz_path, meta_path
