"""Exact BGe / linear-Gaussian NIG Bayesian oracle as a `CausalPredictiveModel`.

Implements `BGeOraclePredictiveModel`, a vectorized PyTorch (CPU or CUDA)
exact Bayesian oracle over all labelled DAGs on D <= 5 nodes (29,281 DAGs,
80 unique (node, parent_set) pairs for D = 5), reusing the DAG enumeration
and prior definitions from `CITNP.evaluation.oracle` and
`CITNP.evaluation.tasks`.

Design highlights:
- **Exact posterior over DAGs and parameters (`_fit_batch`)**: computes
  sufficient statistics M_{b,j} = sum_{r: ~m_{b,r,j}} x_{b,r} x_{b,r}^T once
  per node j, solves the batched conjugate NIG updates grouped by parent-set
  size p in {0..D-1}, and sums log marginal likelihoods across all DAGs.
  Matches `CITNP.evaluation.oracle.LinGaussOracle.fit` to machine precision.
- **Exact Bayesian chain-rule fantasies (`sample_fantasies`)**: for an exact
  Bayesian model, drawing one (G_s, B_s, s2_s) ~ p(G, theta | D) per fantasy
  and then R i.i.d. rows from p(X | a, G_s, B_s, s2_s) is mathematically
  identical to the autoregressive predictive chain rule
  p(x^(1) | a, D) p(x^(2) | a, D + x^(1)) ... p(x^(R) | a, D + x^(1:R-1)).
  Works identically for both interventional (`do(X_i = v)`) and observational
  (`None`) acquisitions (`supports_observational_prediction = True`). All
  randomness enters solely through `BGeFantasyNoise` from `draw_fantasy_noise`.
- **Fast interventional query prediction (`predict_query`)**: uses systematic
  stratified graph sampling and vectorized interventional linear-Gaussian
  algebra, with optional sorted moment-matched mixture compression (preserving
  exact within-bucket mean and variance via the law of total variance) so
  quadrature EIG stays fast while retaining near-exact posterior predictive
  fidelity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import gammaincinv

from causal_active_learning.acquisitions import Acquisition
from causal_active_learning.context import ExperimentalContext, stack_contexts
from causal_active_learning.distributions import UnivariateGaussianMixture
from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior
from CITNP.evaluation.oracle import _dag_index
from CITNP.evaluation.tasks import (
    empirical_graph_prior,
    oracle_prior,
    rao_blackwell_graph_prior,
    require_exact_oracle,
    resolve_graph_prior_samples,
)


@dataclass
class BGeFantasyNoise:
    """Standard noise consumed by `BGeOraclePredictiveModel.sample_fantasies`.

    Attributes:
    -----------
    graph_uniform : torch.Tensor
        [S] float64 in (0, 1), inverse-CDF quantile for sampling G_s ~ P(G | D).
    variance_uniform : torch.Tensor
        [S, D] float64 in (0, 1), inverse-CDF quantile for Gamma(a_n, 1) draws.
    weight_normal : torch.Tensor
        [S, D, D] float64 standard normal, for w_j | s2_j.
    row_normal : torch.Tensor
        [S, R, D] float64 standard normal, for the R structural noise draws.
    """

    graph_uniform: torch.Tensor
    variance_uniform: torch.Tensor
    weight_normal: torch.Tensor
    row_normal: torch.Tensor


@dataclass
class _FittedBatch:
    """Batched exact BGe posterior over DAGs and per-(node, parent_set) NIGs."""

    log_post: torch.Tensor  # [B, n_dags] float64
    a_n: torch.Tensor  # [B, n_pairs] float64
    b_n: torch.Tensor  # [B, n_pairs] float64
    m_pad: torch.Tensor  # [B, n_pairs, D] float64
    L_pad: torch.Tensor  # [B, n_pairs, D, D] float64 (R^T where R^T R = V_n)


def _compress_slope_var_mixture(
    slope: torch.Tensor,
    var: torch.Tensor,
    psi: torch.Tensor,
    num_components: int,
) -> UnivariateGaussianMixture:
    """Compress equal-weight linear-Gaussian components (slope [B, M],
    var [B, M]) into `K = num_components` sorted moment-matched components.

    Sorting by `slope` isolates modes (e.g. non-ancestor zero-slope DAGs vs
    ancestor DAGs) into separate buckets; within each bucket k of size m_k,
        E[Y | do(T = psi), k]   = mean(slope_k) * psi,
        Var[Y | do(T = psi), k] = mean(var_k) + var(slope_k) * psi^2,
    which is exact by the law of total variance.
    """
    B, M = slope.shape
    K = min(int(num_components), M)
    if K >= M:
        mean = psi[None, :, None] * slope[:, None, :]
        sd = var.clamp(min=1e-12).sqrt()[:, None, :].expand(B, len(psi), M).clone()
        lw = torch.full(
            (B, len(psi), M), -math.log(M), dtype=torch.float64, device=slope.device
        )
        return UnivariateGaussianMixture(mean, sd, lw)

    order = torch.argsort(slope, dim=-1)
    s_sorted = torch.gather(slope, -1, order)
    v_sorted = torch.gather(var, -1, order)

    if M % K == 0:
        bucket_size = M // K
        s_blk = s_sorted.reshape(B, K, bucket_size)
        v_blk = v_sorted.reshape(B, K, bucket_size)
        s_mean = s_blk.mean(dim=-1)  # [B, K]
        s_var = s_blk.var(dim=-1, correction=0)  # [B, K]
        v_mean = v_blk.mean(dim=-1)  # [B, K]
        log_w = torch.full(
            (B, 1, K), -math.log(K), dtype=torch.float64, device=slope.device
        ).expand(B, len(psi), K).clone()
    else:
        splits = torch.tensor_split(torch.arange(M, device=slope.device), K)
        s_means, s_vars, v_means, weights = [], [], [], []
        for idx in splits:
            sb = s_sorted[:, idx]
            vb = v_sorted[:, idx]
            s_means.append(sb.mean(dim=-1))
            s_vars.append(sb.var(dim=-1, correction=0))
            v_means.append(vb.mean(dim=-1))
            weights.append(len(idx) / M)
        s_mean = torch.stack(s_means, dim=-1)
        s_var = torch.stack(s_vars, dim=-1)
        v_mean = torch.stack(v_means, dim=-1)
        log_w = (
            torch.tensor(weights, dtype=torch.float64, device=slope.device)
            .log()[None, None, :]
            .expand(B, len(psi), K)
            .clone()
        )

    mean = psi[None, :, None] * s_mean[:, None, :]  # [B, Q, K]
    var_y = (v_mean[:, None, :] + (psi[None, :, None] ** 2) * s_var[:, None, :]).clamp(
        min=1e-12
    )
    return UnivariateGaussianMixture(mean, var_y.sqrt(), log_w)


class BGeOraclePredictiveModel:
    """Exact linear-Gaussian NIG / IW-BGe Bayesian oracle implementing
    `CausalPredictiveModel` (`supports_observational_prediction = True`).

    Args:
    ----------
    num_variables : int
        Number of variables D (supports D <= 5).

    prior : LinearGaussianPrior
        Conjugate zero-mean linear-Gaussian NIG/IW prior (`weight_mean == 0`).

    log_graph_prior : dict | np.ndarray | None
        Log prior over labelled DAGs (same format as `LinGaussOracle`).
        None = uniform over all labelled DAGs on D nodes.

    device : str | torch.device
        Device for posterior fitting, sampling, and returned query mixtures
        ("cuda" or "cpu").

    num_mc_samples : int
        Posterior draws per context for batched calls (`len(contexts) > 1`,
        used during EIG estimation).

    eval_num_mc_samples : int
        Posterior draws for single-context calls (`len(contexts) == 1`, used
        for real-step query predictions and query KL to truth).

    num_mixture_components : int | None
        If set, compress the MC posterior predictive into this many sorted
        moment-matched Gaussian components (default 32). None returns all
        raw MC components.

    predictive_seed : int
        Seed for deterministic sampling inside `predict_query`.

    batch_chunk_size : int
        Maximum contexts processed together on device to bound memory.
    """

    supports_observational_prediction: bool = True

    def __init__(
        self,
        num_variables: int,
        prior: LinearGaussianPrior,
        log_graph_prior: dict | np.ndarray | None = None,
        *,
        device: str | torch.device = "cpu",
        num_mc_samples: int = 512,
        eval_num_mc_samples: int = 2048,
        num_mixture_components: int | None = 32,
        predictive_seed: int = 0,
        batch_chunk_size: int = 64,
    ):
        if prior.weight_mean != 0.0:
            raise NotImplementedError(
                "BGeOraclePredictiveModel only supports zero-mean NIG/IW priors "
                f"(weight_mean == 0), got weight_mean={prior.weight_mean}"
            )
        if num_variables > 5:
            raise ValueError(
                f"Exact BGeOraclePredictiveModel supports D <= 5, got D={num_variables}"
            )
        if num_mc_samples < 1 or eval_num_mc_samples < 1:
            raise ValueError("num_mc_samples and eval_num_mc_samples must be >= 1")
        if num_mixture_components is not None and num_mixture_components < 1:
            raise ValueError("num_mixture_components must be >= 1 or None")

        self.d = int(num_variables)
        self.prior = prior
        self.device = torch.device(device)
        self.num_mc_samples = int(num_mc_samples)
        self.eval_num_mc_samples = int(eval_num_mc_samples)
        self.num_mixture_components = (
            None if num_mixture_components is None else int(num_mixture_components)
        )
        self.predictive_seed = int(predictive_seed)
        self.batch_chunk_size = int(batch_chunk_size)

        dags_cached, dag_keys, unique_pairs, _, keys_np = _dag_index(self.d)
        self.n_dags = len(dags_cached)
        self.n_pairs = len(unique_pairs)
        self._keys = torch.as_tensor(
            np.array(keys_np, copy=True), dtype=torch.long, device=self.device
        )

        if log_graph_prior is None:
            lp = np.full(self.n_dags, -math.log(self.n_dags), dtype=np.float64)
        elif isinstance(log_graph_prior, np.ndarray):
            lp = np.asarray(log_graph_prior, dtype=np.float64)
            if lp.shape != (self.n_dags,):
                raise ValueError(
                    f"log_graph_prior array has shape {lp.shape}, expected ({self.n_dags},)"
                )
        else:
            lp = np.array(
                [log_graph_prior.get(k, -np.inf) for k in dag_keys], dtype=np.float64
            )
        if not np.isfinite(lp).any():
            raise ValueError(
                f"log_graph_prior assigns finite probability to no DAGs on d={self.d}"
            )
        self._log_prior = torch.as_tensor(
            np.array(lp, copy=True), dtype=torch.float64, device=self.device
        )

        # Group unique (node, parent_set) pairs by parent count p in 0..D-1
        groups: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {
            p: [] for p in range(self.d)
        }
        pa_cols = np.zeros((self.n_pairs, self.d), dtype=np.int64)
        pa_mask = np.zeros((self.n_pairs, self.d), dtype=np.float64)
        for idx, (j, pa) in enumerate(unique_pairs):
            groups[len(pa)].append((idx, j, pa))
            for k_i, parent_node in enumerate(pa):
                pa_cols[idx, k_i] = parent_node
                pa_mask[idx, k_i] = 1.0

        self._group_specs: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None, float, float]
        ] = []
        for p, items in groups.items():
            if not items:
                continue
            p_idx = torch.tensor(
                [it[0] for it in items], dtype=torch.long, device=self.device
            )
            j_idx = torch.tensor(
                [it[1] for it in items], dtype=torch.long, device=self.device
            )
            pa_idx = (
                torch.tensor(
                    [list(it[2]) for it in items], dtype=torch.long, device=self.device
                )
                if p > 0
                else None
            )
            a0 = float(self.prior.node_shape(p))
            lgamma_a0 = float(math.lgamma(a0))
            self._group_specs.append((p, p_idx, j_idx, pa_idx, a0, lgamma_a0))

        self._pa_cols = torch.as_tensor(pa_cols, dtype=torch.long, device=self.device)
        self._pa_mask = torch.as_tensor(
            pa_mask, dtype=torch.float64, device=self.device
        )
        self._eye_d = torch.eye(self.d, dtype=torch.float64, device=self.device)
        self._eye_by_p = {
            p: torch.eye(p, dtype=torch.float64, device=self.device)
            for p in range(1, self.d)
        }
        # Single-context cache (avoids refitting D_t on every BO round)
        self._cached_ctx: tuple[torch.Tensor, torch.Tensor, _FittedBatch] | None = None

    # --------------------------------------------------------------- fitting
    def _fit_batch(
        self, values: torch.Tensor, intervened: torch.Tensor
    ) -> _FittedBatch:
        """Exact batched BGe posterior for values [B, N, D], intervened [B, N, D]."""
        x_t = values.to(device=self.device, dtype=torch.float64)
        m_t = intervened.to(device=self.device, dtype=torch.bool)
        B = x_t.shape[0]
        keep = (~m_t).to(torch.float64)  # [B, N, D]
        n_j = keep.sum(dim=1)  # [B, D]
        # M[b, j, u, v] = sum_{r: ~m[b, r, j]} x[b, r, u] * x[b, r, v]
        M = torch.einsum("bnj,bnu,bnv->bjuv", keep, x_t, x_t)

        eta = float(self.prior.eta)
        b0 = float(self.prior.ig_scale)
        log_2pi = math.log(2.0 * math.pi)
        log_b0 = math.log(b0)
        log_eta = math.log(eta)

        lml = torch.empty((B, self.n_pairs), dtype=torch.float64, device=self.device)
        a_all = torch.empty((B, self.n_pairs), dtype=torch.float64, device=self.device)
        b_all = torch.empty((B, self.n_pairs), dtype=torch.float64, device=self.device)
        m_pad = torch.zeros(
            (B, self.n_pairs, self.d), dtype=torch.float64, device=self.device
        )
        L_pad = torch.zeros(
            (B, self.n_pairs, self.d, self.d), dtype=torch.float64, device=self.device
        )

        for p, p_idx, j_idx, pa_idx, a0, lgamma_a0 in self._group_specs:
            n = n_j[:, j_idx]  # [B, Gp]
            a_n = a0 + 0.5 * n
            yy = M[:, j_idx, j_idx, j_idx]  # [B, Gp]
            if p == 0:
                b_n = b0 + 0.5 * yy
                logdet = torch.zeros_like(b_n)
            else:
                assert pa_idx is not None
                M_j = M[:, j_idx]  # [B, Gp, D, D]
                Gp = len(j_idx)
                g_ar = torch.arange(Gp, device=self.device)
                Xty = M_j[:, g_ar[:, None], pa_idx, j_idx[:, None]]  # [B, Gp, p]
                XtX = M_j[
                    :, g_ar[:, None, None], pa_idx[:, :, None], pa_idx[:, None, :]
                ]  # [B, Gp, p, p]
                eye = self._eye_by_p[p]
                prec = XtX + eye / eta
                L_prec = torch.linalg.cholesky(prec)  # prec = L_prec @ L_prec^T
                m_n = torch.cholesky_solve(Xty.unsqueeze(-1), L_prec).squeeze(-1)
                quad = (Xty * m_n).sum(dim=-1)
                b_n = b0 + 0.5 * torch.clamp(yy - quad, min=0.0)
                logdet = (
                    p * log_eta
                    + 2.0
                    * torch.diagonal(L_prec, dim1=-2, dim2=-1).log().sum(dim=-1)
                )
                # R = L_prec^{-1} => R^T R = prec^{-1} = V_n
                inv_L = torch.linalg.solve_triangular(
                    L_prec, eye.expand_as(L_prec), upper=False
                )
                m_pad[:, p_idx, :p] = m_n
                L_pad[:, p_idx, :p, :p] = inv_L.transpose(-1, -2)

            val = (
                torch.lgamma(a_n)
                - lgamma_a0
                + a0 * log_b0
                - a_n * torch.log(b_n)
                - 0.5 * n * log_2pi
                - 0.5 * logdet
            )
            lml[:, p_idx] = val
            a_all[:, p_idx] = a_n
            b_all[:, p_idx] = b_n

        log_post = torch.empty(
            (B, self.n_dags), dtype=torch.float64, device=self.device
        )
        for s in range(0, B, self.batch_chunk_size):
            e = min(B, s + self.batch_chunk_size)
            lj = self._log_prior[None, :] + lml[s:e][:, self._keys[:, 0]]
            for j in range(1, self.d):
                lj = lj + lml[s:e][:, self._keys[:, j]]
            log_post[s:e] = lj - torch.logsumexp(lj, dim=1, keepdim=True)
        return _FittedBatch(log_post, a_all, b_all, m_pad, L_pad)

    def _fit_single_cached(self, context: ExperimentalContext) -> _FittedBatch:
        if self._cached_ctx is not None:
            cv, cm, fitted = self._cached_ctx
            if (
                cv.shape == context.values.shape
                and torch.equal(cv, context.values)
                and torch.equal(cm, context.intervened)
            ):
                return fitted
        fitted = self._fit_batch(
            context.values.unsqueeze(0), context.intervened.unsqueeze(0)
        )
        self._cached_ctx = (
            context.values.detach().clone(),
            context.intervened.detach().clone(),
            fitted,
        )
        return fitted

    def _sample_scm_from_fitted(
        self,
        fitted: _FittedBatch,
        graph_u: torch.Tensor,
        z_weight: torch.Tensor,
        *,
        variance_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw (B_T [B, M, D, D], s2 [B, M, D]) from `_FittedBatch`.

        `B_T[..., j, i]` is weight `i -> j`.
        If `variance_u` ([B, M, D] in (0, 1)) is provided, exact inverse-CDF
        Gamma draws via `scipy.special.gammaincinv` are used (fully driven by
        caller noise); otherwise `torch._standard_gamma` is used on `device`.
        """
        B, M = graph_u.shape
        cdf = fitted.log_post.exp().cumsum(dim=-1)
        cdf[:, -1] = 1.0
        g_draws = torch.searchsorted(cdf, graph_u.contiguous()).clamp(
            max=self.n_dags - 1
        )  # [B, M]
        pair_idx = self._keys[g_draws]  # [B, M, D]
        b_ar = torch.arange(B, device=self.device)[:, None, None]
        a_s = fitted.a_n[b_ar, pair_idx]  # [B, M, D]
        b_s = fitted.b_n[b_ar, pair_idx]  # [B, M, D]

        if variance_u is not None:
            a_np = a_s.detach().cpu().numpy()
            u_np = variance_u.detach().cpu().numpy().clip(1e-12, 1.0 - 1e-12)
            g_np = np.maximum(gammaincinv(a_np, u_np), 1e-30)
            g_draw = torch.as_tensor(g_np, dtype=torch.float64, device=self.device)
        else:
            g_draw = torch._standard_gamma(a_s).clamp(min=1e-30)
        s2 = b_s / g_draw  # [B, M, D]

        m_s = fitted.m_pad[b_ar, pair_idx]  # [B, M, D, D]
        L_s = fitted.L_pad[b_ar, pair_idx]  # [B, M, D, D, D]
        w_s = m_s + s2.sqrt().unsqueeze(-1) * torch.einsum(
            "bmjik,bmjk->bmji", L_s, z_weight
        )
        w_s = w_s * self._pa_mask[pair_idx]
        B_T = torch.zeros(
            (B, M, self.d, self.d), dtype=torch.float64, device=self.device
        )
        B_T.scatter_add_(-1, self._pa_cols[pair_idx], w_s)
        return B_T, s2

    # ------------------------------------------------------------------ query
    def _predict_chunk(
        self,
        contexts: Sequence[ExperimentalContext],
        treatment: int,
        outcome: int,
        psi: torch.Tensor,
        num_mc: int,
    ) -> UnivariateGaussianMixture:
        B = len(contexts)
        if B == 1:
            fitted = self._fit_single_cached(contexts[0])
        else:
            values, intervened = stack_contexts(contexts)
            fitted = self._fit_batch(values, intervened)

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.predictive_seed)
            # Systematic stratified quantiles across the DAG posterior
            u_base = (
                torch.arange(num_mc, dtype=torch.float64, device=self.device) + 0.5
            ) / float(num_mc)
            graph_u = u_base[None, :].expand(B, num_mc)
            # Common weight noise across contexts reduces MC variance in EIG
            z_weight = torch.randn(
                (1, num_mc, self.d, self.d), dtype=torch.float64, device=self.device
            ).expand(B, num_mc, self.d, self.d)
            B_T, s2 = self._sample_scm_from_fitted(fitted, graph_u, z_weight)

        # Interventional linear-Gaussian algebra: cut edges into T
        B_T[:, :, treatment, :] = 0.0
        s2[:, :, treatment] = 0.0
        A = torch.linalg.inv(self._eye_d - B_T)  # [B, M, D, D]
        slope = A[:, :, outcome, treatment]  # [B, M]
        var = (A[:, :, outcome, :] ** 2 * s2).sum(dim=-1)  # [B, M]

        if self.num_mixture_components is not None:
            return _compress_slope_var_mixture(
                slope, var, psi, self.num_mixture_components
            )
        mean = psi[None, :, None] * slope[:, None, :]
        sd = var.clamp(min=1e-12).sqrt()[:, None, :].expand(B, len(psi), num_mc).clone()
        lw = torch.full(
            (B, len(psi), num_mc),
            -math.log(num_mc),
            dtype=torch.float64,
            device=self.device,
        )
        return UnivariateGaussianMixture(mean, sd, lw)

    def predict_query(
        self,
        contexts: Sequence[ExperimentalContext],
        treatment: int,
        outcome: int,
        treatment_values: torch.Tensor,
    ) -> UnivariateGaussianMixture:
        """p(X_outcome | do(X_treatment = psi), context_b) [B, Q, K] float64."""
        if not contexts:
            raise ValueError("contexts must be non-empty")
        psi = torch.as_tensor(
            treatment_values, dtype=torch.float64, device=self.device
        )
        num_mc = (
            self.eval_num_mc_samples if len(contexts) == 1 else self.num_mc_samples
        )
        parts = []
        for start in range(0, len(contexts), self.batch_chunk_size):
            parts.append(
                self._predict_chunk(
                    contexts[start : start + self.batch_chunk_size],
                    int(treatment),
                    int(outcome),
                    psi,
                    num_mc,
                )
            )
        return UnivariateGaussianMixture.concatenate(parts)

    # -------------------------------------------------------------- fantasies
    def draw_fantasy_noise(
        self,
        num_variables: int,
        num_fantasies: int,
        num_rows: int,
        generator: torch.Generator,
    ) -> BGeFantasyNoise:
        """Draw standard noise for `num_fantasies` fantasies of `num_rows` rows."""
        D, S, R = int(num_variables), int(num_fantasies), int(num_rows)
        return BGeFantasyNoise(
            graph_uniform=torch.rand(S, generator=generator, dtype=torch.float64),
            variance_uniform=torch.rand(
                (S, D), generator=generator, dtype=torch.float64
            ),
            weight_normal=torch.randn(
                (S, D, D), generator=generator, dtype=torch.float64
            ),
            row_normal=torch.randn(
                (S, R, D), generator=generator, dtype=torch.float64
            ),
        )

    def sample_fantasies(
        self,
        contexts: Sequence[ExperimentalContext],
        acquisitions: Sequence[Acquisition],
        noise: Sequence[BGeFantasyNoise],
    ) -> torch.Tensor:
        """Exact chain-rule fantasies [C, S, R, D] on CPU float64."""
        acquisitions = list(acquisitions)
        contexts = list(contexts)
        C = len(acquisitions)
        if C == 0:
            raise ValueError("acquisitions must be non-empty")
        R = acquisitions[0].num_rows
        if any(a.num_rows != R for a in acquisitions):
            raise ValueError("all acquisitions must have the same number of rows")
        S = int(noise[0].graph_uniform.shape[0])

        # Fast path when every candidate shares the same context (the normal EIG case)
        all_same = all(
            contexts[c].values.shape == contexts[0].values.shape
            and torch.equal(contexts[c].values, contexts[0].values)
            and torch.equal(contexts[c].intervened, contexts[0].intervened)
            for c in range(1, C)
        )
        if all_same:
            f0 = self._fit_single_cached(contexts[0])
            fitted = _FittedBatch(
                log_post=f0.log_post.expand(C, -1),
                a_n=f0.a_n.expand(C, -1),
                b_n=f0.b_n.expand(C, -1),
                m_pad=f0.m_pad.expand(C, -1, -1),
                L_pad=f0.L_pad.expand(C, -1, -1, -1),
            )
        else:
            values, intervened = stack_contexts(contexts)
            fitted = self._fit_batch(values, intervened)

        graph_u = torch.stack([n.graph_uniform for n in noise]).to(
            device=self.device, dtype=torch.float64
        )  # [C, S]
        var_u = torch.stack([n.variance_uniform for n in noise]).to(
            device=self.device, dtype=torch.float64
        )  # [C, S, D]
        z_w = torch.stack([n.weight_normal for n in noise]).to(
            device=self.device, dtype=torch.float64
        )  # [C, S, D, D]
        z_row = torch.stack([n.row_normal[:, :R, :] for n in noise]).to(
            device=self.device, dtype=torch.float64
        )  # [C, S, R, D]

        B_T, s2 = self._sample_scm_from_fitted(
            fitted, graph_u, z_w, variance_u=var_u
        )  # [C, S, D, D], [C, S, D]

        # Apply each acquisition's intervention (or leave intact for observational)
        do_vec = torch.zeros(
            (C, S, R, self.d), dtype=torch.float64, device=self.device
        )
        s2_acq = s2.clone()
        for c, acq in enumerate(acquisitions):
            if not acq.is_observational:
                assert acq.target_node is not None
                assert acq.intervention_value is not None
                node = int(acq.target_node)
                B_T[c, :, node, :] = 0.0
                s2_acq[c, :, node] = 0.0
                do_vec[c, :, :, node] = float(acq.intervention_value)

        A = torch.linalg.inv(self._eye_d - B_T)  # [C, S, D, D]
        eps = z_row * s2_acq.sqrt().unsqueeze(2)  # [C, S, R, D]
        rhs = eps + do_vec  # [C, S, R, D]
        fantasies = torch.einsum("csij,csrj->csri", A, rhs)

        # Enforce exact target column value (eliminates float roundoff)
        for c, acq in enumerate(acquisitions):
            if not acq.is_observational:
                assert acq.target_node is not None
                assert acq.intervention_value is not None
                fantasies[c, :, :, int(acq.target_node)] = float(
                    acq.intervention_value
                )
        return fantasies.cpu()


def build_bge_oracle_model(
    data_config,
    num_variables: int,
    *,
    device: str | torch.device = "cpu",
    allow_unfiltered_oracle: bool = False,
    graph_prior_samples: int | None = None,
    graph_prior_cache: str | None = None,
    graph_prior_seed: int = 0,
    num_mc_samples: int = 512,
    eval_num_mc_samples: int = 2048,
    num_mixture_components: int | None = 32,
    predictive_seed: int = 0,
    batch_chunk_size: int = 64,
) -> BGeOraclePredictiveModel:
    """Build `BGeOraclePredictiveModel` matching a training `data_config`."""
    require_exact_oracle(data_config)
    prior = oracle_prior(data_config, allow_unfiltered=allow_unfiltered_oracle)
    D = int(num_variables)
    n_gp = resolve_graph_prior_samples(D, graph_prior_samples)
    if D >= 5:
        graph_prior = rao_blackwell_graph_prior(
            data_config,
            n=n_gp,
            seed=graph_prior_seed,
            num_nodes=D,
            cache_path=graph_prior_cache,
        )
    else:
        graph_prior = empirical_graph_prior(
            data_config, n=n_gp, seed=graph_prior_seed, num_nodes=D
        )
    return BGeOraclePredictiveModel(
        D,
        prior=prior,
        log_graph_prior=graph_prior,
        device=device,
        num_mc_samples=num_mc_samples,
        eval_num_mc_samples=eval_num_mc_samples,
        num_mixture_components=num_mixture_components,
        predictive_seed=predictive_seed,
        batch_chunk_size=batch_chunk_size,
    )
