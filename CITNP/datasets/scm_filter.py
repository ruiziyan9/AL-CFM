"""MEC-invariant rejection filter on the parameters of a linear-Gaussian SCM.

The training prior (`linear_iw`, raw scale) puts much of its mass on SCMs
whose edges are nearly invisible (tiny partial correlations, R^2 near 0) and,
for small alpha0, on near-deterministic nodes (R^2 near 1). The filter keeps
the graph the generator drew and redraws the weights and noise variances from
the same per-node prior until the SCM passes every rule below:

  1. edge strength: every skeleton edge i - j has
         |pcorr(x_i, x_j | all other variables)| >= min_abs_corr  and
         |corr(x_i, x_j)|                        >= min_abs_corr
     (the marginal rule catches weak edges inflated by conditioning on a
     common child);
  2. no near-determinism: max_j VIF_j <= max_vif, where VIF_j = (R^-1)_jj and
     R is the correlation matrix, i.e. R^2(x_j | all others) <= 1 - 1/max_vif
     (this bounds R^2 of x_j on its parents);
  3. bounded raw scale: max_j Var(x_j) <= max_var.

Every rule reads only the observational covariance S and the skeleton. Under
the score-equivalent IW prior, p(S | G) is the same for Markov-equivalent G and
the skeleton is shared within a Markov equivalence class (MEC), so P(accept |
G) and p(S | G, accept) stay equal within an MEC: the filter adds no
information about edge orientation beyond the MEC. (For a prior that is not
IW-compatible, e.g. linear_nig with weight_mean > 0, the filter still works
but this guarantee does not hold, because the prior itself is not
score-equivalent.) The graph prior is unchanged: the graph is never redrawn.

Draws are tested in vectorised batches; only the accepted parameters reach
the mechanisms, so no rows are simulated for rejected draws. If no draw passes
within `max_draws`, the last draw is kept and the task is marked capped
(P(capped | G) is also equal within an MEC).

Checked against the reference implementation in al_diagnostics
(strong_prior/scripts/mec_filter.py, rule "ends"); see
testing/test_scm_filter.py.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior

# Diagnostic counters (read-only; never change the generated tasks).
FILTER_COUNTS = {"tasks": 0, "draws": 0, "capped": 0}


@dataclass(frozen=True)
class SCMFilter:
    """Settings of the MEC-invariant filter (`scm_filter:` in a data config).

    Args:
    ----------
    min_abs_corr : float
        Lower bound on |partial correlation given all others| and on
        |marginal correlation| of every skeleton edge. 0 switches the edge
        rule off.

    max_vif : float | None
        Upper bound on every node's variance inflation factor (R^-1)_jj.
        None switches the rule off.

    max_var : float | None
        Upper bound on every node's raw observational variance. None
        switches the rule off.

    max_draws : int
        Parameter draws per task before giving up (the last draw is kept and
        the task is marked capped).

    batch_size : int
        Draws tested per vectorised batch.
    """

    min_abs_corr: float = 0.2
    max_vif: float | None = 20.0
    max_var: float | None = 10.0
    max_draws: int = 20000
    batch_size: int = 256

    def __post_init__(self):
        """Validate the settings."""
        if not 0.0 <= self.min_abs_corr < 1.0:
            raise ValueError("scm_filter.min_abs_corr must be in [0, 1)")
        if self.max_vif is not None and not self.max_vif >= 1.0:
            raise ValueError("scm_filter.max_vif must be >= 1 (or null)")
        if self.max_var is not None and not self.max_var > 0.0:
            raise ValueError("scm_filter.max_var must be > 0 (or null)")
        if self.max_draws < 1 or self.batch_size < 1:
            raise ValueError("scm_filter.max_draws and batch_size must be >= 1")

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "SCMFilter":
        """Settings from a config mapping; unknown keys raise."""
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown scm_filter keys {sorted(unknown)}; allowed: "
                f"{sorted(cls.__dataclass_fields__)}"
            )
        kw = dict(m)
        for k in ("min_abs_corr", "max_vif", "max_var"):
            if kw.get(k) is not None:
                kw[k] = float(kw[k])
        for k in ("max_draws", "batch_size"):
            if k in kw:
                kw[k] = int(kw[k])
        # YAML `.inf` means "no bound", the same as null.
        for k in ("max_vif", "max_var"):
            if kw.get(k) is not None and math.isinf(kw[k]):
                kw[k] = None
        return cls(**kw)

    def to_mapping(self) -> dict:
        """Canonical JSON-friendly form (stored in MixedRegimeConfig)."""
        return asdict(self)


def sample_parameters(
    graph: np.ndarray, prior: LinearGaussianPrior, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k draws of (B, s2) for `graph` from the per-node prior, from np.random.

    s2_j ~ IG(prior.node_shape(|pa_j|), prior.ig_scale),
    w_j | s2_j ~ N(sign * weight_mean, eta * s2_j * I), sign = +-1 w.p. 1/2.

    Returns B [k, D, D] (B[:, i, j] = weight of edge i -> j), s2 [k, D] and
    the signs [k, D, D] (+-1 on edges when weight_mean > 0, else 0).
    """
    g = (np.asarray(graph) != 0).astype(float)
    D = g.shape[0]
    npa = g.sum(0).astype(int)
    shape = np.array([prior.node_shape(int(n)) for n in npa])
    s2 = prior.ig_scale / np.random.gamma(shape, 1.0, size=(k, D))
    B = np.random.normal(size=(k, D, D)) * np.sqrt(prior.eta * s2)[:, None, :] * g
    sign = np.zeros((k, D, D))
    if prior.weight_mean > 0:
        sign = np.where(np.random.random(size=(k, D, D)) < 0.5, -1.0, 1.0) * g
        B = B + prior.weight_mean * sign
    return B, s2, sign


def evaluate(B: np.ndarray, s2: np.ndarray, graph: np.ndarray) -> dict:
    """Per-draw MEC-invariant statistics of a batch of SCMs.

    Returns arrays of shape [k]: ok (finite, non-singular covariance),
    min_edge_corr (min over skeleton edges of min(|pcorr | rest|, |corr|);
    +inf without edges), max_vif and max_var.
    """
    k, D = s2.shape
    A = np.linalg.inv(np.eye(D)[None] - np.transpose(B, (0, 2, 1)))
    S = A @ (s2[:, :, None] * np.transpose(A, (0, 2, 1)))
    ok = np.isfinite(S).all((1, 2))
    S = np.where(ok[:, None, None], S, np.eye(D))
    var = np.diagonal(S, axis1=1, axis2=2)
    sd = np.sqrt(var)
    R = S / (sd[:, :, None] * sd[:, None, :])
    ev = np.linalg.eigvalsh(R)
    ok &= ev[:, 0] > 1e-12 * ev[:, -1]
    R = np.where(ok[:, None, None], R, np.eye(D))
    P = np.linalg.inv(R)
    dp = np.sqrt(np.diagonal(P, axis1=1, axis2=2))
    PC = np.abs(P) / (dp[:, :, None] * dp[:, None, :])
    g = np.asarray(graph) != 0
    i, j = np.where(np.triu(g | g.T))
    if len(i):
        edge = np.minimum(PC[:, i, j].min(1), np.abs(R[:, i, j]).min(1))
    else:
        edge = np.full(k, np.inf)
    return dict(
        ok=ok,
        min_edge_corr=edge,
        max_vif=np.diagonal(P, axis1=1, axis2=2).max(1),
        max_var=var.max(1),
    )


def accept(stats: dict, flt: SCMFilter) -> np.ndarray:
    """Boolean [k]: which draws pass every rule of `flt`."""
    a = stats["ok"] & (stats["min_edge_corr"] >= flt.min_abs_corr)
    if flt.max_vif is not None:
        a &= stats["max_vif"] <= flt.max_vif
    if flt.max_var is not None:
        a &= stats["max_var"] <= flt.max_var
    return a


def draw_filtered(
    graph: np.ndarray, prior: LinearGaussianPrior, flt: SCMFilter
) -> dict:
    """First draw of (B, s2) for `graph` that passes `flt`, from np.random.

    Returns {"B" [D, D], "s2" [D], "sign" [D, D], "draws" (number of draws
    used, including the accepted one), "capped" (True if none passed within
    flt.max_draws; the last draw is then returned)}.
    """
    used = 0
    while used < flt.max_draws:
        k = min(flt.batch_size, flt.max_draws - used)
        B, s2, sign = sample_parameters(graph, prior, k)
        hit = np.flatnonzero(accept(evaluate(B, s2, graph), flt))
        if len(hit):
            n = int(hit[0])
            out = dict(
                B=B[n], s2=s2[n], sign=sign[n], draws=used + n + 1, capped=False
            )
            break
        used += k
    else:
        out = dict(B=B[-1], s2=s2[-1], sign=sign[-1], draws=used, capped=True)
    FILTER_COUNTS["tasks"] += 1
    FILTER_COUNTS["draws"] += out["draws"]
    FILTER_COUNTS["capped"] += int(out["capped"])
    return out
