"""Heterogeneous nonlinear, non-additive & non-Gaussian SCM prior (`nonlinear_scm`).

Design principles:
  - Kumo-style uniform base weights across 6 causal mechanism families
    (`rff_gp`, `mlp`, `tree_plateau`, `poly_product`, `non_additive`, `linear`)
    and 5 unit-variance zero-mean noise families (`gaussian`, `laplace`,
    `student_t`, `skew_normal`, `bimodal_mog`), coupled per task by a
    hierarchical Dirichlet prior and Beta-correlated continuous hyperparameters
    (`TaskCorrelatedContext`, adapted from NVIDIA `structured-data-models`).
  - Depth-independent marginal scale and controlled node R^2 calibrated once on
    `n_ref` hidden observational rows, preventing both variance explosion under
    strong interventions (do in [-6, 6]) and varsortability shortcuts.
  - Fast per-parent permutation sensitivity filter eliminating dead edges.
  - Pure NumPy (CPU-only, O(N) per node, SeedSequence-deterministic), explicit
    reusable callable mechanisms, full JSON/dict serialization (for paired
    Python 3.7+ ABCI-GP evaluation), and exact closed-form conditional
    log-densities `log p(x_j | pa_j)` for every mechanism (including
    heteroscedastic and invertible post-nonlinear non-additive nodes) and every
    noise family, enabling exact Rao-Blackwellized ground-truth KL.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

MECHANISM_FAMILIES: tuple[str, ...] = (
    "rff_gp",
    "mlp",
    "tree_plateau",
    "poly_product",
    "non_additive",
    "linear",
)

NOISE_FAMILIES: tuple[str, ...] = (
    "gaussian",
    "laplace",
    "student_t",
    "skew_normal",
    "bimodal_mog",
)

DEFAULT_MECHANISM_WEIGHTS: dict[str, float] = {
    k: 1.0 for k in MECHANISM_FAMILIES
}
DEFAULT_NOISE_WEIGHTS: dict[str, float] = {k: 1.0 for k in NOISE_FAMILIES}

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

# Diagnostic counters (read-only; never change generated tasks).
NONLINEAR_FILTER_COUNTS = {"nodes": 0, "draws": 0, "capped": 0}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def _canonical_weights(
    raw: Mapping[str, Any] | None,
    allowed: tuple[str, ...],
    name: str,
) -> dict[str, float]:
    """Validate weight mapping; missing keys default to 0.0 when a subset is
    supplied, or 1.0 each when `raw` is None."""
    if raw is None:
        return {k: 1.0 for k in allowed}
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"unknown {name} keys {unknown}; allowed: {list(allowed)}"
        )
    out = {k: 0.0 for k in allowed}
    for k, v in raw.items():
        fv = float(v)
        if not (math.isfinite(fv) and fv >= 0.0):
            raise ValueError(f"{name}[{k!r}] must be finite and >= 0, got {v!r}")
        out[k] = fv
    if sum(out.values()) <= 0.0:
        raise ValueError(f"{name} must have at least one positive weight")
    return out


def _as_pair(value: Any, name: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi), got {value!r}")
    lo, hi = float(value[0]), float(value[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"{name} must satisfy lo <= hi, got {(lo, hi)!r}")
    return (lo, hi)


@dataclass(frozen=True)
class NonlinearPriorConfig:
    """Hyperparameters of the `nonlinear_scm` mechanism and noise prior."""

    mechanism_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_MECHANISM_WEIGHTS)
    )
    noise_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_NOISE_WEIGHTS)
    )
    dirichlet_s_range: tuple[float, float] = (0.05, 3.0)
    correlated_hp_s_range: tuple[float, float] = (2.0, 100.0)
    r2_range: tuple[float, float] = (0.20, 0.92)
    node_scale_range: tuple[float, float] = (0.5, 2.5)
    node_loc_zero_prob: float = 0.5
    node_loc_std: float = 0.5
    min_parent_sensitivity: float = 0.05
    max_node_draws: int = 32
    rff_num_features: int = 128
    rff_lengthscale_range: tuple[float, float] = (0.8, 4.5)
    p_linear_skip: float = 0.35
    student_t_df_range: tuple[float, float] = (4.0, 10.0)
    skew_alpha_range: tuple[float, float] = (3.0, 8.0)
    bimodal_sep_range: tuple[float, float] = (2.5, 4.5)

    def __post_init__(self):
        object.__setattr__(
            self,
            "mechanism_weights",
            _canonical_weights(
                self.mechanism_weights, MECHANISM_FAMILIES, "mechanism_weights"
            ),
        )
        object.__setattr__(
            self,
            "noise_weights",
            _canonical_weights(
                self.noise_weights, NOISE_FAMILIES, "noise_weights"
            ),
        )
        for field_name in (
            "dirichlet_s_range",
            "correlated_hp_s_range",
            "r2_range",
            "node_scale_range",
            "rff_lengthscale_range",
            "student_t_df_range",
            "skew_alpha_range",
            "bimodal_sep_range",
        ):
            object.__setattr__(
                self, field_name, _as_pair(getattr(self, field_name), field_name)
            )
        if not self.dirichlet_s_range[0] > 0.0:
            raise ValueError("dirichlet_s_range must be > 0")
        if not self.correlated_hp_s_range[0] > 0.0:
            raise ValueError("correlated_hp_s_range must be > 0")
        if not (0.0 < self.r2_range[0] <= self.r2_range[1] < 1.0):
            raise ValueError("r2_range must lie strictly inside (0, 1)")
        if not self.node_scale_range[0] > 0.0:
            raise ValueError("node_scale_range must be > 0")
        if not 0.0 <= float(self.node_loc_zero_prob) <= 1.0:
            raise ValueError("node_loc_zero_prob must be in [0, 1]")
        if not float(self.node_loc_std) >= 0.0:
            raise ValueError("node_loc_std must be >= 0")
        if not 0.0 <= float(self.min_parent_sensitivity) < 1.0:
            raise ValueError("min_parent_sensitivity must be in [0, 1)")
        if int(self.max_node_draws) < 1:
            raise ValueError("max_node_draws must be >= 1")
        if int(self.rff_num_features) < 8:
            raise ValueError("rff_num_features must be >= 8")
        if not self.rff_lengthscale_range[0] > 0.0:
            raise ValueError("rff_lengthscale_range must be > 0")
        if not 0.0 <= float(self.p_linear_skip) <= 1.0:
            raise ValueError("p_linear_skip must be in [0, 1]")
        if not self.student_t_df_range[0] > 2.0:
            raise ValueError("student_t_df_range[0] must be > 2.0")
        if not self.skew_alpha_range[0] > 0.0:
            raise ValueError("skew_alpha_range[0] must be > 0")
        if not self.bimodal_sep_range[0] > 0.0:
            raise ValueError("bimodal_sep_range[0] must be > 0")

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any] | None) -> "NonlinearPriorConfig":
        if m is None:
            return cls()
        if isinstance(m, cls):
            return m
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(m) - allowed)
        if unknown:
            raise ValueError(
                f"unknown nonlinear_prior keys {unknown}; allowed: {sorted(allowed)}"
            )
        kw = dict(m)
        for k in ("max_node_draws", "rff_num_features"):
            if k in kw:
                kw[k] = int(kw[k])
        for k in (
            "node_loc_zero_prob",
            "node_loc_std",
            "min_parent_sensitivity",
            "p_linear_skip",
        ):
            if k in kw:
                kw[k] = float(kw[k])
        return cls(**kw)

    def to_mapping(self) -> dict[str, Any]:
        out = asdict(self)
        # Convert tuples to lists for clean YAML/JSON parity with MixedRegimeConfig.
        for k, v in list(out.items()):
            if isinstance(v, tuple):
                out[k] = list(v)
        return out


# --------------------------------------------------------------------------- #
# Kumo-style per-task CorrelatedContext (hierarchical Dirichlet + Beta HPs)
# --------------------------------------------------------------------------- #


class TaskCorrelatedContext:
    """Share sampling preferences across nodes of one SCM task.

    Directly mirrors `sdm.prior.CorrelatedContext` from NVIDIA Kumo Tabular:
    - Discrete mixtures draw per-task probabilities
      `w ~ Dirichlet(s * base / mean(base))` with `s ~ LogUniform(s_lo, s_hi)`.
    - Continuous hyperparameters draw per-task Beta(alpha, beta) parameters
      with `t ~ U(0, 1)` and total concentration `c ~ LogUniform(c_lo, c_hi)`,
      so nodes within a DAG have correlated smoothness, SNR, scale, and tails.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        dirichlet_s_range: tuple[float, float] = (0.05, 3.0),
        hp_s_range: tuple[float, float] = (2.0, 100.0),
    ):
        self.rng = rng
        self.dirichlet_s_range = dirichlet_s_range
        self.hp_s_range = hp_s_range
        self._mixture_probs: dict[str, np.ndarray] = {}
        self._beta_params: dict[str, tuple[float, float]] = {}

    def mixture_probs(self, key: str, weights: np.ndarray) -> np.ndarray:
        """Per-task Dirichlet probabilities over active entries of `weights`."""
        if key not in self._mixture_probs:
            w = np.asarray(weights, dtype=np.float64)
            active = w > 0.0
            n_active = int(active.sum())
            probs = np.zeros_like(w, dtype=np.float64)
            if n_active == 1:
                probs[active] = 1.0
            else:
                lo, hi = self.dirichlet_s_range
                s = float(
                    np.exp(self.rng.uniform(math.log(lo), math.log(hi)))
                )
                wa = w[active]
                alpha = s * wa / wa.mean()
                # Gamma sampling avoids numerical zeros for very small alpha.
                g = self.rng.gamma(alpha, 1.0)
                total = float(g.sum())
                if not (math.isfinite(total) and total > 0.0):
                    # Extremely small alpha can underflow all gammas; fall back
                    # to picking one active component proportionally to alpha.
                    idx = int(self.rng.choice(n_active, p=alpha / alpha.sum()))
                    p_act = np.zeros(n_active, dtype=np.float64)
                    p_act[idx] = 1.0
                else:
                    p_act = g / total
                probs[active] = p_act
            self._mixture_probs[key] = probs
        return self._mixture_probs[key]

    def pick(self, key: str, items: tuple[str, ...] | list[Any], weights: np.ndarray) -> Any:
        probs = self.mixture_probs(key, weights)
        idx = int(self.rng.choice(len(items), p=probs))
        return items[idx]

    def sample_unit(self, key: str) -> float:
        """Draw u in (0, 1) from this task's shared Beta(alpha, beta) for `key`."""
        if key not in self._beta_params:
            eps = 1e-6
            t = float(np.clip(self.rng.uniform(0.0, 1.0), eps, 1.0 - eps))
            lo, hi = self.hp_s_range
            c = float(np.exp(self.rng.uniform(math.log(lo), math.log(hi))))
            self._beta_params[key] = (c * t, c * (1.0 - t))
        a, b = self._beta_params[key]
        u = float(self.rng.beta(a, b))
        return float(np.clip(u, 1e-9, 1.0 - 1e-9))

    def sample_uniform(self, key: str, lo: float, hi: float) -> float:
        if lo == hi:
            return float(lo)
        return float(lo + (hi - lo) * self.sample_unit(key))

    def sample_log_uniform(self, key: str, lo: float, hi: float) -> float:
        if lo == hi:
            return float(lo)
        return float(
            math.exp(
                math.log(lo) + (math.log(hi) - math.log(lo)) * self.sample_unit(key)
            )
        )

    def sample_int(self, key: str, lo: int, hi: int) -> int:
        if lo == hi:
            return int(lo)
        u = self.sample_unit(key)
        val = int(math.floor(lo + (hi - lo + 1) * u))
        return min(max(val, lo), hi)


# --------------------------------------------------------------------------- #
# Noise Distributions (exact mean 0, exact variance 1, exact log_pdf)
# --------------------------------------------------------------------------- #


def _erfc_vec(x: np.ndarray) -> np.ndarray:
    """Vectorised math.erfc without requiring scipy."""
    arr = np.asarray(x, dtype=np.float64)
    flat = arr.ravel()
    out = np.empty_like(flat)
    erfc = math.erfc
    for i in range(flat.size):
        out[i] = erfc(float(flat[i]))
    return out.reshape(arr.shape)


def _log_ndtr(u: np.ndarray) -> np.ndarray:
    """Accurate log Phi(u) for all float64 inputs, including far left tails."""
    u = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u, dtype=np.float64)
    # For u >= -25, erfc(-u / sqrt(2)) stays well above float64 underflow (~1e-138).
    mid = u >= -25.0
    if np.any(mid):
        um = u[mid]
        try:
            from scipy.special import log_ndtr as _scipy_log_ndtr

            out[mid] = _scipy_log_ndtr(um)
        except Exception:
            out[mid] = np.log(0.5 * _erfc_vec(-um / _SQRT_2))
    if np.any(~mid):
        # Asymptotic Mills-ratio expansion, accurate to < 1e-10 for u < -25.
        ul = u[~mid]
        inv2 = 1.0 / (ul * ul)
        series = 1.0 - inv2 * (1.0 - inv2 * (3.0 - 15.0 * inv2))
        out[~mid] = (
            -0.5 * ul * ul
            - _LOG_SQRT_2PI
            - np.log(-ul)
            + np.log(np.maximum(series, 1e-12))
        )
    return out


class NoiseDistribution(ABC):
    """Base class for unit-variance, zero-mean exogenous noise."""

    kind: str

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def tail_bounds(self) -> tuple[float, float]:
        """Support interval [lo, hi] covering > 99.998% of standardised mass."""
        raise NotImplementedError

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "NoiseDistribution":
        kind = str(d["kind"])
        if kind == "gaussian":
            return GaussianNoise()
        if kind == "laplace":
            return LaplaceNoise()
        if kind == "student_t":
            return StudentTNoise(df=float(d["df"]))
        if kind == "skew_normal":
            return SkewNormalNoise(alpha=float(d["alpha"]))
        if kind == "bimodal_mog":
            return BimodalMoGNoise(
                pi=float(d["pi"]),
                sep=float(d["sep"]),
                std_ratio=float(d["std_ratio"]),
            )
        raise ValueError(f"Unknown noise kind {kind!r}")


class GaussianNoise(NoiseDistribution):
    kind = "gaussian"

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(n)

    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return -0.5 * z * z - _LOG_SQRT_2PI

    def tail_bounds(self) -> tuple[float, float]:
        return (-8.0, 8.0)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}


class LaplaceNoise(NoiseDistribution):
    kind = "laplace"
    _B = 1.0 / _SQRT_2
    _LOG_2B = math.log(2.0 * _B)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.laplace(0.0, self._B, size=n)

    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return -self._LOG_2B - np.abs(z) / self._B

    def tail_bounds(self) -> tuple[float, float]:
        return (-14.0, 14.0)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}


class StudentTNoise(NoiseDistribution):
    """Standardised Student-t with df > 2 so exact mean = 0, variance = 1."""

    kind = "student_t"

    def __init__(self, df: float):
        if not df > 2.0:
            raise ValueError(f"StudentTNoise requires df > 2, got {df}")
        self.df = float(df)
        self.scale = math.sqrt((self.df - 2.0) / self.df)
        self._log_norm = (
            math.lgamma(0.5 * (self.df + 1.0))
            - math.lgamma(0.5 * self.df)
            - 0.5 * math.log(self.df * math.pi)
            - math.log(self.scale)
        )

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.scale * rng.standard_t(self.df, size=n)

    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        t = z / self.scale
        return self._log_norm - 0.5 * (self.df + 1.0) * np.log1p(
            (t * t) / self.df
        )

    def tail_bounds(self) -> tuple[float, float]:
        # At df=4, +-24 covers > 99.999%; scales down smoothly as df grows.
        w = max(12.0, 24.0 * math.sqrt(4.0 / self.df))
        return (-w, w)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "df": self.df}


class SkewNormalNoise(NoiseDistribution):
    """Azzalini skew-normal standardised analytically to mean 0, variance 1."""

    kind = "skew_normal"

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.delta = self.alpha / math.sqrt(1.0 + self.alpha * self.alpha)
        self.mu_w = self.delta * _SQRT_2_OVER_PI
        self.sigma_w = math.sqrt(1.0 - self.mu_w * self.mu_w)
        self._log_const = (
            math.log(2.0) - _LOG_SQRT_2PI + math.log(self.sigma_w)
        )

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        u0 = rng.standard_normal(n)
        u1 = rng.standard_normal(n)
        w = self.delta * np.abs(u0) + math.sqrt(1.0 - self.delta * self.delta) * u1
        return (w - self.mu_w) / self.sigma_w

    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        w = self.mu_w + self.sigma_w * z
        return self._log_const - 0.5 * w * w + _log_ndtr(self.alpha * w)

    def tail_bounds(self) -> tuple[float, float]:
        return (-10.0, 10.0)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "alpha": self.alpha}


class BimodalMoGNoise(NoiseDistribution):
    """2-component bimodal Gaussian mixture standardised to mean 0, variance 1."""

    kind = "bimodal_mog"

    def __init__(self, pi: float, sep: float, std_ratio: float = 1.0):
        self.pi = float(pi)
        self.sep = float(sep)
        self.std_ratio = float(std_ratio)
        s1_raw = 1.0
        s2_raw = self.std_ratio
        s_bar = 0.5 * (s1_raw + s2_raw)
        m1_raw = 0.0
        m2_raw = self.sep * s_bar
        mu_mix = self.pi * m1_raw + (1.0 - self.pi) * m2_raw
        var_mix = (
            self.pi * (s1_raw**2 + (m1_raw - mu_mix) ** 2)
            + (1.0 - self.pi) * (s2_raw**2 + (m2_raw - mu_mix) ** 2)
        )
        sd_mix = math.sqrt(var_mix)
        self.m1 = (m1_raw - mu_mix) / sd_mix
        self.m2 = (m2_raw - mu_mix) / sd_mix
        self.s1 = s1_raw / sd_mix
        self.s2 = s2_raw / sd_mix
        self._log_w1 = math.log(self.pi)
        self._log_w2 = math.log(1.0 - self.pi)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        pick1 = rng.random(n) < self.pi
        z = rng.standard_normal(n)
        return np.where(pick1, self.m1 + self.s1 * z, self.m2 + self.s2 * z)

    def log_pdf(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        lp1 = (
            self._log_w1
            - _LOG_SQRT_2PI
            - math.log(self.s1)
            - 0.5 * ((z - self.m1) / self.s1) ** 2
        )
        lp2 = (
            self._log_w2
            - _LOG_SQRT_2PI
            - math.log(self.s2)
            - 0.5 * ((z - self.m2) / self.s2) ** 2
        )
        hi = np.maximum(lp1, lp2)
        return hi + np.log(np.exp(lp1 - hi) + np.exp(lp2 - hi))

    def tail_bounds(self) -> tuple[float, float]:
        lo = min(self.m1 - 8.0 * self.s1, self.m2 - 8.0 * self.s2)
        hi = max(self.m1 + 8.0 * self.s1, self.m2 + 8.0 * self.s2)
        return (float(lo), float(hi))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pi": self.pi,
            "sep": self.sep,
            "std_ratio": self.std_ratio,
        }


def sample_noise_distribution(
    kind: str,
    cfg: NonlinearPriorConfig,
    ctx: TaskCorrelatedContext,
) -> NoiseDistribution:
    if kind == "gaussian":
        return GaussianNoise()
    if kind == "laplace":
        return LaplaceNoise()
    if kind == "student_t":
        df = ctx.sample_log_uniform("noise.student_t_df", *cfg.student_t_df_range)
        return StudentTNoise(df=df)
    if kind == "skew_normal":
        mag = ctx.sample_uniform("noise.skew_alpha", *cfg.skew_alpha_range)
        sign = -1.0 if ctx.rng.random() < 0.5 else 1.0
        return SkewNormalNoise(alpha=sign * mag)
    if kind == "bimodal_mog":
        pi = ctx.sample_uniform("noise.bimodal_pi", 0.25, 0.75)
        sep = ctx.sample_uniform("noise.bimodal_sep", *cfg.bimodal_sep_range)
        ratio = ctx.sample_log_uniform("noise.bimodal_ratio", 0.7, 1.4)
        return BimodalMoGNoise(pi=pi, sep=sep, std_ratio=ratio)
    raise ValueError(f"Unknown noise family {kind!r}")


# --------------------------------------------------------------------------- #
# Invertible Smooth Warps (for exact-density Post-Nonlinear non-additive nodes)
# --------------------------------------------------------------------------- #


class InvertibleWarp(ABC):
    """Strictly monotonic C^1 bijection R -> R with exact inverse & Jacobian."""

    kind: str

    @abstractmethod
    def forward(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def inverse_and_log_abs_det(
        self, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (u = phi^-1(z), log |d phi^-1(z) / dz|)."""
        raise NotImplementedError

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "InvertibleWarp":
        kind = str(d["kind"])
        if kind == "shash":
            return SHASHWarp(beta=float(d["beta"]), kappa=float(d["kappa"]))
        if kind == "signed_power":
            return SignedPowerWarp(
                gamma=float(d["gamma"]), alpha=float(d["alpha"])
            )
        raise ValueError(f"Unknown warp kind {kind!r}")


class SHASHWarp(InvertibleWarp):
    """Sinh-arcsinh bijection phi(u) = sinh(beta * arcsinh(u) + kappa)."""

    kind = "shash"

    def __init__(self, beta: float, kappa: float):
        if not beta > 0.0:
            raise ValueError("SHASHWarp requires beta > 0")
        self.beta = float(beta)
        self.kappa = float(kappa)

    def forward(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        return np.sinh(self.beta * np.arcsinh(u) + self.kappa)

    def inverse_and_log_abs_det(
        self, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        t = (np.arcsinh(z) - self.kappa) / self.beta
        u = np.sinh(t)
        # log cosh(t) computed without overflow: |t| + log(1 + exp(-2|t|)) - log 2
        at = np.abs(t)
        log_cosh_t = at + np.log1p(np.exp(-2.0 * at)) - math.log(2.0)
        log_det = log_cosh_t - math.log(self.beta) - 0.5 * np.log1p(z * z)
        return u, log_det

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "beta": self.beta, "kappa": self.kappa}


class SignedPowerWarp(InvertibleWarp):
    """Smooth signed power bijection: sign(u) * ((1 + alpha*|u|)^gamma - 1)/(alpha*gamma)."""

    kind = "signed_power"

    def __init__(self, gamma: float, alpha: float):
        if not (gamma > 0.0 and alpha > 0.0):
            raise ValueError("SignedPowerWarp requires gamma > 0 and alpha > 0")
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        au = np.abs(u)
        mag = (np.power(1.0 + self.alpha * au, self.gamma) - 1.0) / (
            self.alpha * self.gamma
        )
        return np.sign(u) * mag

    def inverse_and_log_abs_det(
        self, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        az = np.abs(z)
        base = 1.0 + self.alpha * self.gamma * az
        inv_gamma = 1.0 / self.gamma
        u = np.sign(z) * (np.power(base, inv_gamma) - 1.0) / self.alpha
        log_det = (inv_gamma - 1.0) * np.log(base)
        return u, log_det

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "gamma": self.gamma, "alpha": self.alpha}


def sample_invertible_warp(ctx: TaskCorrelatedContext) -> InvertibleWarp:
    if ctx.rng.random() < 0.5:
        beta = ctx.sample_log_uniform("pnl.shash_beta", 0.6, 1.35)
        sign = -1.0 if ctx.rng.random() < 0.5 else 1.0
        kappa = sign * ctx.sample_uniform("pnl.shash_kappa", 0.4, 1.2)
        return SHASHWarp(beta=beta, kappa=kappa)
    # Pick clearly non-unit gamma either in [0.45, 0.75] or [1.25, 1.45].
    if ctx.rng.random() < 0.5:
        gamma = ctx.sample_uniform("pnl.pow_gamma_lo", 0.45, 0.75)
    else:
        gamma = ctx.sample_uniform("pnl.pow_gamma_hi", 1.25, 1.45)
    alpha = ctx.sample_log_uniform("pnl.pow_alpha", 0.5, 2.0)
    return SignedPowerWarp(gamma=gamma, alpha=alpha)


# --------------------------------------------------------------------------- #
# Deterministic Raw Mechanism Families (pure NumPy, serializable, O(N))
# --------------------------------------------------------------------------- #

_MLP_ACTIVATIONS: tuple[str, ...] = (
    "tanh",
    "silu",
    "gelu",
    "softplus",
    "leaky_relu",
    "sin",
    "rbf_bump",
)


def _apply_activation(z: np.ndarray, name: str) -> np.ndarray:
    if name == "tanh":
        return np.tanh(z)
    if name == "silu":
        # Numerically stable z * sigmoid(z)
        pos = z >= 0.0
        out = np.empty_like(z)
        out[pos] = z[pos] / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = z[~pos] * ez / (1.0 + ez)
        return out
    if name == "gelu":
        # Tanh approximation (fast, smooth, exact-enough for prior generation).
        return 0.5 * z * (
            1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z * z * z))
        )
    if name == "softplus":
        return np.logaddexp(0.0, z)
    if name == "leaky_relu":
        return np.where(z > 0.0, z, 0.1 * z)
    if name == "sin":
        return np.sin(z)
    if name == "rbf_bump":
        return np.exp(-0.5 * np.minimum(z * z, 100.0))
    raise ValueError(f"Unknown MLP activation {name!r}")


class RawMechanism(ABC):
    """Deterministic map R^{n x d} -> R^{n}."""

    family: str

    @abstractmethod
    def __call__(self, pa: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_to_reference(
        self, pa_ref: np.ndarray, rng: np.random.Generator
    ) -> None:
        """Optional hook to align thresholds/centers to observational support."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "RawMechanism":
        fam = str(d["family"])
        if fam == "linear":
            return LinearMechanism.from_dict(d)
        if fam == "rff_gp":
            return RFFGPMechanism.from_dict(d)
        if fam == "mlp":
            return MLPMechanism.from_dict(d)
        if fam == "tree_plateau":
            return TreePlateauMechanism.from_dict(d)
        if fam == "poly_product":
            return PolyProductMechanism.from_dict(d)
        raise ValueError(f"Unknown mechanism family {fam!r}")


class LinearMechanism(RawMechanism):
    family = "linear"

    def __init__(self, weights: np.ndarray):
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)

    def __call__(self, pa: np.ndarray) -> np.ndarray:
        return np.asarray(pa, dtype=np.float64) @ self.weights

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, "weights": self.weights.tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LinearMechanism":
        return cls(np.asarray(d["weights"], dtype=np.float64))


class RFFGPMechanism(RawMechanism):
    """Multi-kernel Spectral Random Fourier Features GP (+ optional linear skip).

    Supports joint-parent RFF and additive-over-parents RFF across RBF,
    Matérn-5/2, Matérn-3/2, and Kumo-style power-law spectral densities.
    """

    family = "rff_gp"

    def __init__(
        self,
        omega: np.ndarray,
        phase: np.ndarray,
        alpha: np.ndarray,
        structure: str,
        kernel: str,
        linear_weights: np.ndarray | None = None,
        linear_mix: float = 0.0,
    ):
        self.omega = np.asarray(omega, dtype=np.float64)
        self.phase = np.asarray(phase, dtype=np.float64)
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.structure = str(structure)
        self.kernel = str(kernel)
        self.linear_weights = (
            None
            if linear_weights is None
            else np.asarray(linear_weights, dtype=np.float64).reshape(-1)
        )
        self.linear_mix = float(linear_mix)

    def __call__(self, pa: np.ndarray) -> np.ndarray:
        x = np.asarray(pa, dtype=np.float64)
        if self.structure == "joint":
            # omega: [M, d], phase: [M], alpha: [M]
            M = self.omega.shape[0]
            feat = np.cos(x @ self.omega.T + self.phase[None, :])
            rff_out = math.sqrt(2.0 / M) * (feat @ self.alpha)
        elif self.structure == "additive":
            # omega: [d, M], phase: [d, M], alpha: [d, M]
            d, M = self.omega.shape
            rff_out = np.zeros(x.shape[0], dtype=np.float64)
            scale = math.sqrt(2.0 / (M * d))
            for k in range(d):
                feat = np.cos(
                    x[:, k : k + 1] * self.omega[k : k + 1, :]
                    + self.phase[k : k + 1, :]
                )
                rff_out += scale * (feat @ self.alpha[k])
        else:
            raise ValueError(f"Unknown RFF structure {self.structure!r}")
        if self.linear_weights is not None and self.linear_mix > 0.0:
            lin = x @ self.linear_weights
            return (1.0 - self.linear_mix) * rff_out + self.linear_mix * lin
        return rff_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "structure": self.structure,
            "kernel": self.kernel,
            "omega": self.omega.tolist(),
            "phase": self.phase.tolist(),
            "alpha": self.alpha.tolist(),
            "linear_weights": (
                None
                if self.linear_weights is None
                else self.linear_weights.tolist()
            ),
            "linear_mix": self.linear_mix,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RFFGPMechanism":
        return cls(
            omega=np.asarray(d["omega"], dtype=np.float64),
            phase=np.asarray(d["phase"], dtype=np.float64),
            alpha=np.asarray(d["alpha"], dtype=np.float64),
            structure=str(d["structure"]),
            kernel=str(d["kernel"]),
            linear_weights=(
                None
                if d.get("linear_weights") is None
                else np.asarray(d["linear_weights"], dtype=np.float64)
            ),
            linear_mix=float(d.get("linear_mix", 0.0)),
        )


class MLPMechanism(RawMechanism):
    """Compact 1–2 hidden-layer extrapolation-safe MLP (+ optional linear skip)."""

    family = "mlp"

    def __init__(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        activation: str,
        input_gain: np.ndarray,
        input_bias: np.ndarray,
        linear_weights: np.ndarray | None = None,
        linear_mix: float = 0.0,
    ):
        self.weights = [np.asarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in biases]
        self.activation = str(activation)
        self.input_gain = np.asarray(input_gain, dtype=np.float64).reshape(-1)
        self.input_bias = np.asarray(input_bias, dtype=np.float64).reshape(-1)
        self.linear_weights = (
            None
            if linear_weights is None
            else np.asarray(linear_weights, dtype=np.float64).reshape(-1)
        )
        self.linear_mix = float(linear_mix)

    def __call__(self, pa: np.ndarray) -> np.ndarray:
        x = np.asarray(pa, dtype=np.float64)
        h = x * self.input_gain[None, :] + self.input_bias[None, :]
        for idx in range(len(self.weights) - 1):
            h = _apply_activation(
                h @ self.weights[idx] + self.biases[idx][None, :],
                self.activation,
            )
        out = (h @ self.weights[-1] + self.biases[-1][None, :]).reshape(-1)
        if self.linear_weights is not None and self.linear_mix > 0.0:
            lin = x @ self.linear_weights
            return (1.0 - self.linear_mix) * out + self.linear_mix * lin
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "activation": self.activation,
            "input_gain": self.input_gain.tolist(),
            "input_bias": self.input_bias.tolist(),
            "linear_weights": (
                None
                if self.linear_weights is None
                else self.linear_weights.tolist()
            ),
            "linear_mix": self.linear_mix,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MLPMechanism":
        return cls(
            weights=[np.asarray(w, dtype=np.float64) for w in d["weights"]],
            biases=[np.asarray(b, dtype=np.float64) for b in d["biases"]],
            activation=str(d["activation"]),
            input_gain=np.asarray(d["input_gain"], dtype=np.float64),
            input_bias=np.asarray(d["input_bias"], dtype=np.float64),
            linear_weights=(
                None
                if d.get("linear_weights") is None
                else np.asarray(d["linear_weights"], dtype=np.float64)
            ),
            linear_mix=float(d.get("linear_mix", 0.0)),
        )


class TreePlateauMechanism(RawMechanism):
    """Non-smooth / local mechanisms: shallow oblivious trees or EM RBF plateaus."""

    family = "tree_plateau"

    def __init__(
        self,
        subkind: str,
        *,
        # Oblivious tree parameters:
        tree_features: np.ndarray | None = None,
        tree_thresholds: np.ndarray | None = None,
        tree_leaf_values: np.ndarray | None = None,
        # EM / RBF cluster plateau parameters:
        centers: np.ndarray | None = None,
        inv_temp: float = 1.0,
        cluster_values: np.ndarray | None = None,
        parent_scale: np.ndarray | None = None,
    ):
        self.subkind = str(subkind)
        self.tree_features = (
            None
            if tree_features is None
            else np.asarray(tree_features, dtype=np.int64)
        )
        self.tree_thresholds = (
            None
            if tree_thresholds is None
            else np.asarray(tree_thresholds, dtype=np.float64)
        )
        self.tree_leaf_values = (
            None
            if tree_leaf_values is None
            else np.asarray(tree_leaf_values, dtype=np.float64)
        )
        self.centers = (
            None if centers is None else np.asarray(centers, dtype=np.float64)
        )
        self.inv_temp = float(inv_temp)
        self.cluster_values = (
            None
            if cluster_values is None
            else np.asarray(cluster_values, dtype=np.float64)
        )
        self.parent_scale = (
            None
            if parent_scale is None
            else np.asarray(parent_scale, dtype=np.float64)
        )

    def fit_to_reference(
        self, pa_ref: np.ndarray, rng: np.random.Generator
    ) -> None:
        """Align split thresholds or cluster centers to the observational support
        plus wide interventional reach, then freeze them."""
        pa = np.asarray(pa_ref, dtype=np.float64)
        mu = pa.mean(axis=0)
        sd = np.maximum(pa.std(axis=0), 1e-3)
        if self.subkind == "oblivious_tree":
            assert self.tree_features is not None
            n_trees, depth = self.tree_features.shape
            thr = np.empty((n_trees, depth), dtype=np.float64)
            for t in range(n_trees):
                for lv in range(depth):
                    f = int(self.tree_features[t, lv])
                    if rng.random() < 0.75:
                        q = rng.uniform(0.10, 0.90)
                        thr[t, lv] = float(np.quantile(pa[:, f], q))
                    else:
                        thr[t, lv] = float(rng.uniform(-5.0, 5.0))
            self.tree_thresholds = thr
        elif self.subkind == "em_plateau":
            assert self.centers is not None
            n_clusters, d = self.centers.shape
            # Keep cluster centers well-placed on the actual parent support.
            self.parent_scale = sd.copy()
            if pa.shape[0] >= n_clusters:
                idx = rng.choice(pa.shape[0], size=n_clusters, replace=False)
                base = pa[idx]
                jitter = rng.normal(0.0, 0.35, size=(n_clusters, d)) * sd[None, :]
                self.centers = base + jitter
            else:
                self.centers = mu[None, :] + rng.normal(
                    0.0, 1.2, size=(n_clusters, d)
                ) * sd[None, :]

    def __call__(self, pa: np.ndarray) -> np.ndarray:
        x = np.asarray(pa, dtype=np.float64)
        n = x.shape[0]
        if self.subkind == "oblivious_tree":
            assert self.tree_features is not None
            assert self.tree_thresholds is not None
            assert self.tree_leaf_values is not None
            n_trees, depth = self.tree_features.shape
            out = np.zeros(n, dtype=np.float64)
            for t in range(n_trees):
                idx = np.zeros(n, dtype=np.int64)
                for lv in range(depth):
                    f = int(self.tree_features[t, lv])
                    idx = (idx << 1) | (x[:, f] > self.tree_thresholds[t, lv])
                out += self.tree_leaf_values[t, idx]
            return out / math.sqrt(n_trees)
        if self.subkind == "em_plateau":
            assert self.centers is not None
            assert self.cluster_values is not None
            sd = (
                np.ones(x.shape[1], dtype=np.float64)
                if self.parent_scale is None
                else self.parent_scale
            )
            xs = x / sd[None, :]
            cs = self.centers / sd[None, :]
            # Squared Euclidean distances [n, C]
            diff = xs[:, None, :] - cs[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            logits = -self.inv_temp * d2
            logits -= logits.max(axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=-1, keepdims=True)
            return probs @ self.cluster_values
        raise ValueError(f"Unknown TreePlateau subkind {self.subkind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "subkind": self.subkind,
            "tree_features": (
                None
                if self.tree_features is None
                else self.tree_features.tolist()
            ),
            "tree_thresholds": (
                None
                if self.tree_thresholds is None
                else self.tree_thresholds.tolist()
            ),
            "tree_leaf_values": (
                None
                if self.tree_leaf_values is None
                else self.tree_leaf_values.tolist()
            ),
            "centers": None if self.centers is None else self.centers.tolist(),
            "inv_temp": self.inv_temp,
            "cluster_values": (
                None
                if self.cluster_values is None
                else self.cluster_values.tolist()
            ),
            "parent_scale": (
                None
                if self.parent_scale is None
                else self.parent_scale.tolist()
            ),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TreePlateauMechanism":
        return cls(
            subkind=str(d["subkind"]),
            tree_features=d.get("tree_features"),
            tree_thresholds=d.get("tree_thresholds"),
            tree_leaf_values=d.get("tree_leaf_values"),
            centers=d.get("centers"),
            inv_temp=float(d.get("inv_temp", 1.0)),
            cluster_values=d.get("cluster_values"),
            parent_scale=d.get("parent_scale"),
        )


class PolyProductMechanism(RawMechanism):
    """Soft-bounded quadratic or bounded multiplicative product interactions."""

    family = "poly_product"

    def __init__(
        self,
        subkind: str,
        *,
        lin_w: np.ndarray,
        quad_w: np.ndarray | None = None,
        cross_w: np.ndarray | None = None,
        cap_c: float = 6.0,
        prod_u: np.ndarray | None = None,
        prod_v: np.ndarray | None = None,
        prod_mix: float = 0.65,
    ):
        self.subkind = str(subkind)
        self.lin_w = np.asarray(lin_w, dtype=np.float64).reshape(-1)
        self.quad_w = (
            None
            if quad_w is None
            else np.asarray(quad_w, dtype=np.float64).reshape(-1)
        )
        self.cross_w = (
            None if cross_w is None else np.asarray(cross_w, dtype=np.float64)
        )
        self.cap_c = float(cap_c)
        self.prod_u = (
            None if prod_u is None else np.asarray(prod_u, dtype=np.float64)
        )
        self.prod_v = (
            None if prod_v is None else np.asarray(prod_v, dtype=np.float64)
        )
        self.prod_mix = float(prod_mix)

    def __call__(self, pa: np.ndarray) -> np.ndarray:
        x = np.asarray(pa, dtype=np.float64)
        c2 = self.cap_c * self.cap_c
        if self.subkind == "soft_quad":
            assert self.quad_w is not None
            out = x @ self.lin_w
            x2 = x * x
            out = out + (x2 / (1.0 + x2 / c2)) @ self.quad_w
            if self.cross_w is not None and x.shape[1] >= 2:
                # Bounded pairwise cross-terms: x_i x_j / (1 + (x_i^2 + x_j^2)/c^2)
                d = x.shape[1]
                for i in range(d):
                    for j in range(i + 1, d):
                        w_ij = self.cross_w[i, j]
                        if w_ij != 0.0:
                            out = out + w_ij * (
                                (x[:, i] * x[:, j])
                                / (1.0 + (x2[:, i] + x2[:, j]) / c2)
                            )
            return out
        if self.subkind == "product":
            assert self.prod_u is not None and self.prod_v is not None
            # prod_u, prod_v: [K_terms, d]
            p_term = np.tanh(x @ self.prod_u.T) * np.tanh(x @ self.prod_v.T)
            prod_out = p_term.mean(axis=-1)
            lin_out = x @ self.lin_w
            return self.prod_mix * prod_out + (1.0 - self.prod_mix) * lin_out
        raise ValueError(f"Unknown PolyProduct subkind {self.subkind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "subkind": self.subkind,
            "lin_w": self.lin_w.tolist(),
            "quad_w": None if self.quad_w is None else self.quad_w.tolist(),
            "cross_w": None if self.cross_w is None else self.cross_w.tolist(),
            "cap_c": self.cap_c,
            "prod_u": None if self.prod_u is None else self.prod_u.tolist(),
            "prod_v": None if self.prod_v is None else self.prod_v.tolist(),
            "prod_mix": self.prod_mix,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PolyProductMechanism":
        return cls(
            subkind=str(d["subkind"]),
            lin_w=np.asarray(d["lin_w"], dtype=np.float64),
            quad_w=d.get("quad_w"),
            cross_w=d.get("cross_w"),
            cap_c=float(d.get("cap_c", 6.0)),
            prod_u=d.get("prod_u"),
            prod_v=d.get("prod_v"),
            prod_mix=float(d.get("prod_mix", 0.65)),
        )


# --------------------------------------------------------------------------- #
# Mechanism Samplers
# --------------------------------------------------------------------------- #


def _sample_active_linear_weights(
    d: int, rng: np.random.Generator
) -> np.ndarray:
    """Random linear weights with no near-zero entries, unit L2 norm."""
    signs = np.where(rng.random(d) < 0.5, -1.0, 1.0)
    mags = 0.35 + np.abs(rng.standard_normal(d))
    w = signs * mags
    return w / np.linalg.norm(w)


def _sample_rff_frequencies(
    kernel: str,
    shape: tuple[int, ...],
    rng: np.random.Generator,
    ctx: TaskCorrelatedContext,
) -> np.ndarray:
    if kernel == "rbf":
        return rng.standard_normal(shape)
    if kernel == "matern52":
        z = rng.standard_normal(shape)
        g = rng.chisquare(5.0, size=shape[:-1] + (1,)) / 5.0
        return z / np.sqrt(g)
    if kernel == "matern32":
        z = rng.standard_normal(shape)
        g = rng.chisquare(3.0, size=shape[:-1] + (1,)) / 3.0
        return z / np.sqrt(g)
    if kernel == "kumo_powerlaw":
        # Kumo RandomGP spectral density: power-law radial or product frequencies.
        a = ctx.sample_log_uniform("rff.kumo_a", 2.5, 16.0)
        eps = 1e-7
        if rng.random() < 0.5:
            # Product power-law per coordinate with random signs.
            u = rng.uniform(0.0, 1.0 - eps, size=shape)
            r = np.power(1.0 - u, 1.0 / (1.0 - a)) - 1.0
            signs = np.where(rng.random(shape) < 0.5, -1.0, 1.0)
            return signs * np.minimum(r, 12.0)
        # Radial power-law magnitude x uniform unit-sphere direction.
        u = rng.uniform(0.0, 1.0 - eps, size=shape[:-1] + (1,))
        r = np.minimum(np.power(1.0 - u, 1.0 / (1.0 - a)) - 1.0, 12.0)
        z = rng.standard_normal(shape)
        norm = np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
        return r * (z / norm)
    raise ValueError(f"Unknown RFF kernel {kernel!r}")


def sample_raw_mechanism(
    family: str,
    num_parents: int,
    cfg: NonlinearPriorConfig,
    ctx: TaskCorrelatedContext,
) -> RawMechanism:
    rng = ctx.rng
    d = int(num_parents)
    assert d >= 1

    if family == "linear":
        return LinearMechanism(_sample_active_linear_weights(d, rng))

    if family == "rff_gp":
        M = cfg.rff_num_features
        kernels = ("rbf", "matern52", "matern32", "kumo_powerlaw")
        k_weights = np.array([0.40, 0.20, 0.20, 0.20], dtype=np.float64)
        kernel = str(ctx.pick("rff.kernel", kernels, k_weights))
        structure = (
            "joint"
            if d == 1
            else str(
                ctx.pick(
                    "rff.structure",
                    ("joint", "additive"),
                    np.array([0.60, 0.40]),
                )
            )
        )
        ell0 = ctx.sample_log_uniform("rff.ell", *cfg.rff_lengthscale_range)
        ard = np.exp(rng.uniform(math.log(0.7), math.log(1.4), size=d))
        if structure == "joint":
            # Scale lengthscale by sqrt(d) so multi-parent RBF kernels stay smooth.
            ell = ell0 * math.sqrt(d) * ard
            omega = _sample_rff_frequencies(kernel, (M, d), rng, ctx) / ell[None, :]
            phase = rng.uniform(0.0, 2.0 * math.pi, size=M)
            alpha = rng.standard_normal(M)
        else:
            ell = ell0 * ard
            omega = np.empty((d, M), dtype=np.float64)
            for k in range(d):
                omega[k] = (
                    _sample_rff_frequencies(kernel, (M, 1), rng, ctx).reshape(M)
                    / ell[k]
                )
            phase = rng.uniform(0.0, 2.0 * math.pi, size=(d, M))
            alpha = rng.standard_normal((d, M))

        linear_weights = None
        linear_mix = 0.0
        if rng.random() < cfg.p_linear_skip:
            linear_weights = _sample_active_linear_weights(d, rng)
            linear_mix = float(rng.uniform(0.20, 0.60))
        return RFFGPMechanism(
            omega=omega,
            phase=phase,
            alpha=alpha,
            structure=structure,
            kernel=kernel,
            linear_weights=linear_weights,
            linear_mix=linear_mix,
        )

    if family == "mlp":
        n_hidden = ctx.sample_int("mlp.n_hidden", 1, 2)
        width_choices = (16, 32, 64)
        width = width_choices[ctx.sample_int("mlp.width_idx", 0, 2)]
        act = str(
            ctx.pick(
                "mlp.activation",
                _MLP_ACTIVATIONS,
                np.ones(len(_MLP_ACTIVATIONS)),
            )
        )
        gain_base = ctx.sample_log_uniform("mlp.gain", 0.5, 2.0)
        input_gain = gain_base * np.exp(
            rng.uniform(math.log(0.75), math.log(1.35), size=d)
        )
        input_bias = rng.uniform(-2.5, 2.5, size=d)
        dims = [d] + [width] * n_hidden + [1]
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for idx in range(len(dims) - 1):
            in_d, out_d = dims[idx], dims[idx + 1]
            std = math.sqrt(2.0 / max(in_d, 1))
            w = rng.normal(0.0, std, size=(in_d, out_d))
            b = (
                rng.uniform(-1.0, 1.0, size=out_d)
                if idx < len(dims) - 2
                else np.zeros(out_d, dtype=np.float64)
            )
            weights.append(w)
            biases.append(b)
        linear_weights = None
        linear_mix = 0.0
        if rng.random() < cfg.p_linear_skip:
            linear_weights = _sample_active_linear_weights(d, rng)
            linear_mix = float(rng.uniform(0.20, 0.55))
        return MLPMechanism(
            weights=weights,
            biases=biases,
            activation=act,
            input_gain=input_gain,
            input_bias=input_bias,
            linear_weights=linear_weights,
            linear_mix=linear_mix,
        )

    if family == "tree_plateau":
        subkind = str(
            ctx.pick(
                "tree_plateau.subkind",
                ("oblivious_tree", "em_plateau"),
                np.array([0.5, 0.5]),
            )
        )
        if subkind == "oblivious_tree":
            n_trees = ctx.sample_int("tree.n_trees", 2, 4)
            depth = ctx.sample_int("tree.depth", 2, 3)
            # Ensure every parent appears at least once across the trees.
            total_slots = n_trees * depth
            feats = rng.integers(0, d, size=total_slots)
            if total_slots >= d:
                perm = rng.permutation(total_slots)
                for k in range(d):
                    feats[perm[k]] = k
            tree_features = feats.reshape(n_trees, depth)
            tree_thresholds = rng.uniform(-3.0, 3.0, size=(n_trees, depth))
            tree_leaf_values = rng.standard_normal((n_trees, 1 << depth))
            return TreePlateauMechanism(
                "oblivious_tree",
                tree_features=tree_features,
                tree_thresholds=tree_thresholds,
                tree_leaf_values=tree_leaf_values,
            )
        n_clusters = ctx.sample_int("plateau.n_clusters", 3, 5)
        tau = ctx.sample_log_uniform("plateau.tau", 0.5, 3.0) * d
        centers = rng.normal(0.0, 1.2, size=(n_clusters, d))
        cluster_values = rng.standard_normal(n_clusters)
        return TreePlateauMechanism(
            "em_plateau",
            centers=centers,
            inv_temp=1.0 / tau,
            cluster_values=cluster_values,
        )

    if family == "poly_product":
        subkind = (
            "soft_quad"
            if d == 1
            else str(
                ctx.pick(
                    "poly_product.subkind",
                    ("soft_quad", "product"),
                    np.array([0.5, 0.5]),
                )
            )
        )
        lin_w = _sample_active_linear_weights(d, rng)
        if subkind == "soft_quad":
            quad_w = _sample_active_linear_weights(d, rng) * rng.uniform(
                0.6, 1.6
            )
            cross_w = None
            if d >= 2:
                cross_w = np.zeros((d, d), dtype=np.float64)
                for i in range(d):
                    for j in range(i + 1, d):
                        if rng.random() < 0.7:
                            cross_w[i, j] = rng.normal(0.0, 0.8)
            cap_c = ctx.sample_uniform("poly.cap_c", 4.0, 8.0)
            return PolyProductMechanism(
                "soft_quad",
                lin_w=lin_w * rng.uniform(0.3, 1.0),
                quad_w=quad_w,
                cross_w=cross_w,
                cap_c=cap_c,
            )
        # Product interaction: K_terms pairs of tanh projections.
        k_terms = max(2, d)
        tau = ctx.sample_log_uniform("poly.prod_tau", 1.5, 4.0) * math.sqrt(d)
        prod_u = rng.standard_normal((k_terms, d)) / tau
        prod_v = rng.standard_normal((k_terms, d)) / tau
        # Boost diagonal pairs so every parent clearly enters a product term.
        for k in range(d):
            prod_u[k, k] += (1.0 if rng.random() < 0.5 else -1.0) / tau
            other = (k + 1) % d
            prod_v[k, other] += (1.0 if rng.random() < 0.5 else -1.0) / tau
        prod_mix = float(rng.uniform(0.55, 0.85))
        return PolyProductMechanism(
            "product",
            lin_w=lin_w,
            prod_u=prod_u,
            prod_v=prod_v,
            prod_mix=prod_mix,
        )

    raise ValueError(f"Unknown raw mechanism family {family!r}")


# --------------------------------------------------------------------------- #
# Per-Parent Active-Edge Filter & Calibrated Node Mechanism
# --------------------------------------------------------------------------- #


def _parent_sensitivities(
    fn: RawMechanism, pa_ref: np.ndarray, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
    """Return (std(fn(pa_ref)), sensitivities [d]) via fast permutation proxy."""
    y0 = fn(pa_ref)
    if not np.isfinite(y0).all():
        return 0.0, np.zeros(pa_ref.shape[1], dtype=np.float64)
    sd = float(np.std(y0))
    var = sd * sd
    d = pa_ref.shape[1]
    if var < 1e-8:
        return sd, np.zeros(d, dtype=np.float64)
    sens = np.empty(d, dtype=np.float64)
    n = pa_ref.shape[0]
    for k in range(d):
        pa_perm = pa_ref.copy()
        pa_perm[:, k] = pa_ref[rng.permutation(n), k]
        yk = fn(pa_perm)
        if not np.isfinite(yk).all():
            sens[k] = 0.0
        else:
            sens[k] = float(np.var(y0 - yk) / (2.0 * var))
    return sd, sens


class CalibratedNodeMechanism:
    """One node's frozen structural equation with exact `conditional_log_pdf`.

    Modes:
      - `root`:            X = mu + s * eps
      - `additive`:        X = mu + s * (sqrt(r2) * f_tilde(pa) + sqrt(1-r2) * eps)
      - `heteroscedastic`: X = mu + s * sqrt(r2) * f_tilde(pa) + sigma(pa) * eps
      - `pnl`:             U = sqrt(r2) * f_tilde(pa) + sqrt(1-r2) * eps
                           X = mu + s * (warp(U) - warp_loc) / warp_scale
    """

    def __init__(
        self,
        *,
        num_parents: int,
        mode: str,
        family: str,
        noise: NoiseDistribution,
        node_scale: float,
        node_loc: float,
        r2: float = 0.0,
        raw_mech: RawMechanism | None = None,
        loc_f: float = 0.0,
        scale_f: float = 1.0,
        # Heteroscedastic fields:
        scale_mech: RawMechanism | None = None,
        loc_h: float = 0.0,
        scale_h: float = 1.0,
        hetero_gamma: float = 0.6,
        hetero_norm: float = 1.0,
        # PNL fields:
        warp: InvertibleWarp | None = None,
        warp_loc: float = 0.0,
        warp_scale: float = 1.0,
        # Diagnostics:
        node_redraws: int = 0,
        capped: bool = False,
    ):
        self.num_parents = int(num_parents)
        self.mode = str(mode)
        self.family = str(family)
        self.noise = noise
        self.node_scale = float(node_scale)
        self.node_loc = float(node_loc)
        self.r2 = float(r2)
        self.raw_mech = raw_mech
        self.loc_f = float(loc_f)
        self.scale_f = float(scale_f)
        self.scale_mech = scale_mech
        self.loc_h = float(loc_h)
        self.scale_h = float(scale_h)
        self.hetero_gamma = float(hetero_gamma)
        self.hetero_norm = float(hetero_norm)
        self.warp = warp
        self.warp_loc = float(warp_loc)
        self.warp_scale = float(warp_scale)
        self.node_redraws = int(node_redraws)
        self.capped = bool(capped)

    def _f_tilde(self, pa: np.ndarray) -> np.ndarray:
        assert self.raw_mech is not None
        return (self.raw_mech(pa) - self.loc_f) / self.scale_f

    def _hetero_sigma(self, pa: np.ndarray) -> np.ndarray:
        assert self.scale_mech is not None
        h_tilde = (self.scale_mech(pa) - self.loc_h) / self.scale_h
        log_mult = np.clip(self.hetero_gamma * h_tilde, -1.4, 1.4)
        base_sigma = self.node_scale * math.sqrt(1.0 - self.r2)
        return base_sigma * (np.exp(log_mult) / self.hetero_norm)

    def mean_function(self, pa: np.ndarray) -> np.ndarray:
        """Deterministic signal g(pa) for additive/heteroscedastic (or pre-warp mean for PNL)."""
        n = pa.shape[0]
        if self.mode == "root":
            return np.full(n, self.node_loc, dtype=np.float64)
        if self.mode in ("additive", "heteroscedastic"):
            return self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)
        if self.mode == "pnl":
            assert self.warp is not None
            u0 = math.sqrt(self.r2) * self._f_tilde(pa)
            return self.node_loc + self.node_scale * (
                (self.warp.forward(u0) - self.warp_loc) / self.warp_scale
            )
        raise ValueError(f"Unknown mode {self.mode!r}")

    def sample(
        self, pa: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample [n] values given parent matrix `pa` [n, num_parents]."""
        pa = np.asarray(pa, dtype=np.float64)
        n = pa.shape[0]
        eps = self.noise.sample(n, rng)
        if self.mode == "root":
            return self.node_loc + self.node_scale * eps
        if self.mode == "additive":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)
            sigma = self.node_scale * math.sqrt(1.0 - self.r2)
            return g + sigma * eps
        if self.mode == "heteroscedastic":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)
            sigma = self._hetero_sigma(pa)
            return g + sigma * eps
        if self.mode == "pnl":
            assert self.warp is not None
            u = (
                math.sqrt(self.r2) * self._f_tilde(pa)
                + math.sqrt(1.0 - self.r2) * eps
            )
            w = self.warp.forward(u)
            return self.node_loc + self.node_scale * (
                (w - self.warp_loc) / self.warp_scale
            )
        raise ValueError(f"Unknown mode {self.mode!r}")

    def conditional_log_pdf(
        self, y: np.ndarray, pa: np.ndarray
    ) -> np.ndarray:
        """Exact log p(y_g | pa_m) for y [G] and pa [M, d] -> [M, G]."""
        y = np.asarray(y, dtype=np.float64)
        pa = np.asarray(pa, dtype=np.float64)
        if self.mode == "root":
            z = (y[None, :] - self.node_loc) / self.node_scale
            lp = self.noise.log_pdf(z) - math.log(self.node_scale)  # [1, G]
            return np.broadcast_to(lp, (pa.shape[0], y.shape[0])).copy()
        if self.mode == "additive":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)  # [M]
            sigma = self.node_scale * math.sqrt(1.0 - self.r2)
            z = (y[None, :] - g[:, None]) / sigma
            return self.noise.log_pdf(z) - math.log(sigma)
        if self.mode == "heteroscedastic":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)  # [M]
            sigma = self._hetero_sigma(pa)  # [M]
            z = (y[None, :] - g[:, None]) / sigma[:, None]
            return self.noise.log_pdf(z) - np.log(sigma)[:, None]
        if self.mode == "pnl":
            assert self.warp is not None
            # y -> z_warp -> u = phi^-1(z_warp) -> eps
            z_warp = (
                self.warp_loc
                + self.warp_scale * (y - self.node_loc) / self.node_scale
            )  # [G]
            u_grid, log_det_inv = self.warp.inverse_and_log_abs_det(z_warp)
            sd_u = math.sqrt(1.0 - self.r2)
            f_part = math.sqrt(self.r2) * self._f_tilde(pa)  # [M]
            eps = (u_grid[None, :] - f_part[:, None]) / sd_u  # [M, G]
            return (
                self.noise.log_pdf(eps)
                - math.log(sd_u)
                + log_det_inv[None, :]
                + math.log(self.warp_scale / self.node_scale)
            )
        raise ValueError(f"Unknown mode {self.mode!r}")

    def conditional_support_bounds(
        self, pa: np.ndarray
    ) -> tuple[float, float]:
        """Support [lo, hi] covering essentially all probability mass of p(Y | pa_m)."""
        lo_e, hi_e = self.noise.tail_bounds()
        if self.mode == "root":
            return (
                self.node_loc + self.node_scale * lo_e,
                self.node_loc + self.node_scale * hi_e,
            )
        if self.mode == "additive":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)
            sigma = self.node_scale * math.sqrt(1.0 - self.r2)
            return (
                float(g.min() + sigma * lo_e),
                float(g.max() + sigma * hi_e),
            )
        if self.mode == "heteroscedastic":
            g = self.node_loc + self.node_scale * math.sqrt(
                self.r2
            ) * self._f_tilde(pa)
            sigma = self._hetero_sigma(pa)
            return (
                float((g + sigma * lo_e).min()),
                float((g + sigma * hi_e).max()),
            )
        if self.mode == "pnl":
            assert self.warp is not None
            f_part = math.sqrt(self.r2) * self._f_tilde(pa)
            sd_u = math.sqrt(1.0 - self.r2)
            u_lo = float(f_part.min() + sd_u * lo_e)
            u_hi = float(f_part.max() + sd_u * hi_e)
            w_lo = float(self.warp.forward(np.array([u_lo]))[0])
            w_hi = float(self.warp.forward(np.array([u_hi]))[0])
            y_lo = self.node_loc + self.node_scale * (
                (w_lo - self.warp_loc) / self.warp_scale
            )
            y_hi = self.node_loc + self.node_scale * (
                (w_hi - self.warp_loc) / self.warp_scale
            )
            return (min(y_lo, y_hi), max(y_lo, y_hi))
        raise ValueError(f"Unknown mode {self.mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_parents": self.num_parents,
            "mode": self.mode,
            "family": self.family,
            "noise": self.noise.to_dict(),
            "node_scale": self.node_scale,
            "node_loc": self.node_loc,
            "r2": self.r2,
            "raw_mech": (
                None if self.raw_mech is None else self.raw_mech.to_dict()
            ),
            "loc_f": self.loc_f,
            "scale_f": self.scale_f,
            "scale_mech": (
                None if self.scale_mech is None else self.scale_mech.to_dict()
            ),
            "loc_h": self.loc_h,
            "scale_h": self.scale_h,
            "hetero_gamma": self.hetero_gamma,
            "hetero_norm": self.hetero_norm,
            "warp": None if self.warp is None else self.warp.to_dict(),
            "warp_loc": self.warp_loc,
            "warp_scale": self.warp_scale,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CalibratedNodeMechanism":
        return cls(
            num_parents=int(d["num_parents"]),
            mode=str(d["mode"]),
            family=str(d["family"]),
            noise=NoiseDistribution.from_dict(d["noise"]),
            node_scale=float(d["node_scale"]),
            node_loc=float(d["node_loc"]),
            r2=float(d.get("r2", 0.0)),
            raw_mech=(
                None
                if d.get("raw_mech") is None
                else RawMechanism.from_dict(d["raw_mech"])
            ),
            loc_f=float(d.get("loc_f", 0.0)),
            scale_f=float(d.get("scale_f", 1.0)),
            scale_mech=(
                None
                if d.get("scale_mech") is None
                else RawMechanism.from_dict(d["scale_mech"])
            ),
            loc_h=float(d.get("loc_h", 0.0)),
            scale_h=float(d.get("scale_h", 1.0)),
            hetero_gamma=float(d.get("hetero_gamma", 0.6)),
            hetero_norm=float(d.get("hetero_norm", 1.0)),
            warp=(
                None
                if d.get("warp") is None
                else InvertibleWarp.from_dict(d["warp"])
            ),
            warp_loc=float(d.get("warp_loc", 0.0)),
            warp_scale=float(d.get("warp_scale", 1.0)),
        )


def build_calibrated_node(
    *,
    num_parents: int,
    pa_ref: np.ndarray,
    cfg: NonlinearPriorConfig,
    ctx: TaskCorrelatedContext,
    zero_loc: bool,
) -> CalibratedNodeMechanism:
    """Sample, active-edge filter, and calibrate one node on `pa_ref`."""
    rng = ctx.rng
    noise_w = np.array(
        [cfg.noise_weights[k] for k in NOISE_FAMILIES], dtype=np.float64
    )
    noise_kind = str(ctx.pick("task.noise", NOISE_FAMILIES, noise_w))
    noise = sample_noise_distribution(noise_kind, cfg, ctx)
    node_scale = ctx.sample_log_uniform("node.scale", *cfg.node_scale_range)
    node_loc = (
        0.0
        if zero_loc or cfg.node_loc_std == 0.0
        else float(rng.normal(0.0, cfg.node_loc_std))
    )

    if num_parents == 0:
        return CalibratedNodeMechanism(
            num_parents=0,
            mode="root",
            family="root",
            noise=noise,
            node_scale=node_scale,
            node_loc=node_loc,
            r2=0.0,
        )

    mech_w = np.array(
        [cfg.mechanism_weights[k] for k in MECHANISM_FAMILIES], dtype=np.float64
    )
    family = str(ctx.pick("task.mech", MECHANISM_FAMILIES, mech_w))
    r2 = ctx.sample_uniform("node.r2", *cfg.r2_range)
    sens_floor = cfg.min_parent_sensitivity / max(1.0, num_parents / 2.0)

    if family != "non_additive":
        raw_mech, loc_f, scale_f, redraws, capped = _draw_active_raw(
            family, num_parents, pa_ref, cfg, ctx, sens_floor
        )
        return CalibratedNodeMechanism(
            num_parents=num_parents,
            mode="additive",
            family=family,
            noise=noise,
            node_scale=node_scale,
            node_loc=node_loc,
            r2=r2,
            raw_mech=raw_mech,
            loc_f=loc_f,
            scale_f=scale_f,
            node_redraws=redraws,
            capped=capped,
        )

    # Non-additive node: 50% location-scale heteroscedastic, 50% invertible PNL.
    na_sub = str(
        ctx.pick(
            "non_additive.subkind",
            ("heteroscedastic", "pnl"),
            np.array([0.5, 0.5]),
        )
    )
    inner_families = ("rff_gp", "mlp", "poly_product", "linear")
    inner_fam = str(
        ctx.pick(
            "non_additive.inner_mech",
            inner_families,
            np.ones(len(inner_families)),
        )
    )

    if na_sub == "heteroscedastic":
        scale_families = ("rff_gp", "mlp", "linear")
        scale_fam = str(
            ctx.pick(
                "non_additive.scale_mech",
                scale_families,
                np.ones(len(scale_families)),
            )
        )
        hetero_gamma = ctx.sample_uniform("non_additive.gamma", 0.4, 1.0)
        best = None
        redraws = 0
        capped = False
        for attempt in range(cfg.max_node_draws):
            redraws = attempt
            mf = sample_raw_mechanism(inner_fam, num_parents, cfg, ctx)
            mf.fit_to_reference(pa_ref, rng)
            sf = sample_raw_mechanism(scale_fam, num_parents, cfg, ctx)
            sf.fit_to_reference(pa_ref, rng)
            sd_f, sens_f = _parent_sensitivities(mf, pa_ref, rng)
            sd_h, sens_h = _parent_sensitivities(sf, pa_ref, rng)
            # Parent is active if it moves either the mean OR the variance.
            joint_sens = np.maximum(sens_f, sens_h)
            score = (
                float(joint_sens.min())
                if sd_f > 1e-4 and sd_h > 1e-4
                else -1.0
            )
            if best is None or score > best[0]:
                best = (score, mf, sf, sd_f, sd_h)
            if sd_f > 1e-4 and sd_h > 1e-4 and (
                sens_floor <= 0.0 or float(joint_sens.min()) >= sens_floor
            ):
                break
        else:
            capped = True
        assert best is not None
        _, mf, sf, sd_f, sd_h = best
        f_ref = mf(pa_ref)
        h_ref = sf(pa_ref)
        loc_f = float(np.mean(f_ref))
        scale_f = max(float(sd_f), 1e-4)
        loc_h = float(np.mean(h_ref))
        scale_h = max(float(sd_h), 1e-4)
        h_tilde = (h_ref - loc_h) / scale_h
        log_mult = np.clip(hetero_gamma * h_tilde, -1.4, 1.4)
        hetero_norm = float(math.sqrt(float(np.mean(np.exp(2.0 * log_mult)))))
        NONLINEAR_FILTER_COUNTS["nodes"] += 1
        NONLINEAR_FILTER_COUNTS["draws"] += redraws + 1
        NONLINEAR_FILTER_COUNTS["capped"] += int(capped)
        return CalibratedNodeMechanism(
            num_parents=num_parents,
            mode="heteroscedastic",
            family="non_additive",
            noise=noise,
            node_scale=node_scale,
            node_loc=node_loc,
            r2=r2,
            raw_mech=mf,
            loc_f=loc_f,
            scale_f=scale_f,
            scale_mech=sf,
            loc_h=loc_h,
            scale_h=scale_h,
            hetero_gamma=hetero_gamma,
            hetero_norm=max(hetero_norm, 1e-4),
            node_redraws=redraws,
            capped=capped,
        )

    # Invertible Post-Nonlinear (PNL) node:
    raw_mech, loc_f, scale_f, redraws, capped = _draw_active_raw(
        inner_fam, num_parents, pa_ref, cfg, ctx, sens_floor
    )
    warp = sample_invertible_warp(ctx)
    # Calibrate (warp_loc, warp_scale) on reference distribution of U
    # (4x tiled reference rows for lower-variance calibration under heavy tails).
    f_tilde_ref = (raw_mech(pa_ref) - loc_f) / scale_f
    f_tiled = np.tile(f_tilde_ref, 4)
    u_ref = (
        math.sqrt(r2) * f_tiled
        + math.sqrt(1.0 - r2) * noise.sample(f_tiled.shape[0], rng)
    )
    w_ref = warp.forward(u_ref)
    if not np.isfinite(w_ref).all():
        warp_loc, warp_scale = 0.0, 1.0
    else:
        warp_loc = float(np.mean(w_ref))
        warp_scale = max(float(np.std(w_ref)), 1e-4)
    return CalibratedNodeMechanism(
        num_parents=num_parents,
        mode="pnl",
        family="non_additive",
        noise=noise,
        node_scale=node_scale,
        node_loc=node_loc,
        r2=r2,
        raw_mech=raw_mech,
        loc_f=loc_f,
        scale_f=scale_f,
        warp=warp,
        warp_loc=warp_loc,
        warp_scale=warp_scale,
        node_redraws=redraws,
        capped=capped,
    )


def _draw_active_raw(
    family: str,
    num_parents: int,
    pa_ref: np.ndarray,
    cfg: NonlinearPriorConfig,
    ctx: TaskCorrelatedContext,
    sens_floor: float,
) -> tuple[RawMechanism, float, float, int, bool]:
    rng = ctx.rng
    best: tuple[float, RawMechanism, float, float] | None = None
    redraws = 0
    capped = False
    for attempt in range(cfg.max_node_draws):
        redraws = attempt
        raw = sample_raw_mechanism(family, num_parents, cfg, ctx)
        raw.fit_to_reference(pa_ref, rng)
        sd, sens = _parent_sensitivities(raw, pa_ref, rng)
        if sd > 1e-4:
            y_ref = raw(pa_ref)
            loc_f = float(np.mean(y_ref))
            min_s = float(sens.min())
            if best is None or min_s > best[0]:
                best = (min_s, raw, loc_f, sd)
            if sens_floor <= 0.0 or min_s >= sens_floor:
                break
        elif best is None:
            best = (-1.0, raw, 0.0, max(sd, 1e-4))
    else:
        capped = True
    assert best is not None
    _, raw, loc_f, sd = best
    NONLINEAR_FILTER_COUNTS["nodes"] += 1
    NONLINEAR_FILTER_COUNTS["draws"] += redraws + 1
    NONLINEAR_FILTER_COUNTS["capped"] += int(capped)
    return raw, loc_f, max(sd, 1e-4), redraws, capped


# --------------------------------------------------------------------------- #
# NonlinearSCM (reusable simulator + exact Rao-Blackwellized query density)
# --------------------------------------------------------------------------- #


def _topological_order(graph: np.ndarray) -> list[int]:
    adj = np.asarray(graph) != 0
    D = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int)
    ready = sorted(np.where(indeg == 0)[0].tolist())
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in np.where(adj[i])[0]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(int(j))
        ready.sort()
    if len(order) != D:
        raise ValueError("Graph is not a DAG")
    return order


class NonlinearSCM:
    """Immutable nonlinear / non-additive / non-Gaussian SCM.

    Can be simulated repeatedly (observational or hard-interventional),
    permuted in variable indices, serialized to plain JSON/dict for standalone
    Python 3.7+ ABCI execution, and queried for exact Rao-Blackwellized
    interventional densities `p(X_Y | do(X_T = psi))`.
    """

    def __init__(
        self,
        graph: np.ndarray,
        mechanisms: list[CalibratedNodeMechanism],
    ):
        self.graph = (np.asarray(graph) != 0).astype(np.int8)
        self.num_variables = self.graph.shape[0]
        if self.graph.shape != (self.num_variables, self.num_variables):
            raise ValueError(f"Expected square graph, got {self.graph.shape}")
        if len(mechanisms) != self.num_variables:
            raise ValueError("mechanisms length must match graph size")
        self.mechanisms = list(mechanisms)
        self.topo = _topological_order(self.graph)
        # Precompute parent index arrays (ascending, matching mechanism order).
        self.parents: list[np.ndarray] = [
            np.flatnonzero(self.graph[:, j]) for j in range(self.num_variables)
        ]

    def permuted(self, perm: np.ndarray) -> "NonlinearSCM":
        """Return an equivalent SCM with variable indices permuted by `perm`
        (new column k is old variable perm[k], matching `generate_task`)."""
        perm = np.asarray(perm, dtype=int)
        g_new = self.graph[perm][:, perm]
        inv = np.argsort(perm)
        mechs_new: list[CalibratedNodeMechanism] = []
        for new_j in range(self.num_variables):
            old_j = int(perm[new_j])
            old_pa = self.parents[old_j]
            # New parent columns in ascending new index order vs old parent order.
            new_pa_of_old = inv[old_pa]
            order = np.argsort(new_pa_of_old)
            mech = self.mechanisms[old_j]
            if len(old_pa) <= 1 or np.array_equal(order, np.arange(len(old_pa))):
                mechs_new.append(mech)
            else:
                mechs_new.append(_permute_node_parents(mech, order))
        return NonlinearSCM(g_new, mechs_new)

    def sample(
        self,
        num_rows: int,
        do_node: int | None,
        do_values: np.ndarray | float | None,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample `(x [num_rows, D], int_mask [num_rows, D] bool)`."""
        n = int(num_rows)
        D = self.num_variables
        x = np.zeros((n, D), dtype=np.float64)
        mask = np.zeros((n, D), dtype=bool)
        if do_node is not None:
            if do_values is None:
                raise ValueError(
                    "do_values must be provided when do_node is not None"
                )
            t = int(do_node)
            mask[:, t] = True
            vals = np.asarray(do_values, dtype=np.float64)
            if vals.ndim == 0:
                x[:, t] = float(vals)
            else:
                if vals.shape != (n,):
                    raise ValueError(
                        f"do_values shape {vals.shape} != ({n},)"
                    )
                x[:, t] = vals
        for j in self.topo:
            if do_node is not None and j == int(do_node):
                continue
            pa = self.parents[j]
            x[:, j] = self.mechanisms[j].sample(x[:, pa], rng)
        return x, mask

    def rao_blackwell_query_density(
        self,
        treatment: int,
        outcome: int,
        psi: np.ndarray,
        *,
        num_mc: int = 2048,
        num_grid_points: int = 1024,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rao-Blackwellized ground-truth density p(X_outcome | do(X_treatment = psi)).

        Draws `num_mc` ancestral samples of all non-outcome variables under
        each `do(X_T = psi_q)` and averages the exact conditional density
        `p(y | PA_Y^{(m)})` on a tail-safe 1-D trapezoidal quadrature grid.

        Returns `(points [Q, G], weights [Q, G], log_density [Q, G])` float64.
        """
        T, Y = int(treatment), int(outcome)
        if T == Y:
            raise ValueError("treatment and outcome must differ")
        psi_arr = np.asarray(psi, dtype=np.float64).reshape(-1)
        Q = psi_arr.shape[0]
        G = int(num_grid_points)
        if rng is None:
            rng = np.random.default_rng(0)

        mech_y = self.mechanisms[Y]
        pa_y = self.parents[Y]
        # Exact M = 1 when Y has no parents or its only parent is T!
        exact_single = len(pa_y) == 0 or (len(pa_y) == 1 and int(pa_y[0]) == T)
        M = 1 if exact_single else int(num_mc)

        unit = np.linspace(0.0, 1.0, G, dtype=np.float64)
        trap = np.ones(G, dtype=np.float64)
        trap[0] = trap[-1] = 0.5

        points = np.empty((Q, G), dtype=np.float64)
        weights = np.empty((Q, G), dtype=np.float64)
        log_density = np.empty((Q, G), dtype=np.float64)

        for q in range(Q):
            # Ancestral sampling up to Y's parents under do(X_T = psi_q).
            if len(pa_y) == 0:
                pa_samples = np.zeros((1, 0), dtype=np.float64)
            elif exact_single:
                pa_samples = np.full((1, 1), psi_arr[q], dtype=np.float64)
            else:
                x_mc = np.zeros((M, self.num_variables), dtype=np.float64)
                x_mc[:, T] = psi_arr[q]
                for j in self.topo:
                    if j == Y:
                        break
                    if j == T:
                        continue
                    x_mc[:, j] = self.mechanisms[j].sample(
                        x_mc[:, self.parents[j]], rng
                    )
                pa_samples = x_mc[:, pa_y]

            lo, hi = mech_y.conditional_support_bounds(pa_samples)
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                lo, hi = -20.0, 20.0
            pts = lo + (hi - lo) * unit
            wts = ((hi - lo) / (G - 1)) * trap

            # Chunk over M to keep memory bounded even for large M x G.
            log_accum: np.ndarray | None = None
            chunk = max(1, (1 << 19) // G)
            for start in range(0, M, chunk):
                lp = mech_y.conditional_log_pdf(
                    pts, pa_samples[start : start + chunk]
                )  # [m, G]
                m_max = lp.max(axis=0)
                c_lse = m_max + np.log(np.exp(lp - m_max[None, :]).sum(axis=0))
                if log_accum is None:
                    log_accum = c_lse
                else:
                    hi_v = np.maximum(log_accum, c_lse)
                    log_accum = hi_v + np.log(
                        np.exp(log_accum - hi_v) + np.exp(c_lse - hi_v)
                    )
            assert log_accum is not None
            lp_q = log_accum - math.log(M)
            # Renormalise tiny numerical quadrature drift so integral = 1.
            log_z = float(
                lp_q.max()
                + math.log(
                    max(float((wts * np.exp(lp_q - lp_q.max())).sum()), 1e-300)
                )
            )
            points[q] = pts
            weights[q] = wts
            log_density[q] = lp_q - log_z

        return points, weights, log_density

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "graph": self.graph.astype(int).tolist(),
            "mechanisms": [m.to_dict() for m in self.mechanisms],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "NonlinearSCM":
        graph = np.asarray(d["graph"], dtype=np.int8)
        mechs = [
            CalibratedNodeMechanism.from_dict(m) for m in d["mechanisms"]
        ]
        return cls(graph, mechs)


def _permute_raw_parents(
    mech: RawMechanism, order: np.ndarray
) -> RawMechanism:
    """Re-index parent columns of a RawMechanism by `order` (new_pa[k] = old_pa[order[k]])."""
    order = np.asarray(order, dtype=int)
    inv_order = np.argsort(order)
    if isinstance(mech, LinearMechanism):
        return LinearMechanism(mech.weights[order])
    if isinstance(mech, RFFGPMechanism):
        omega = (
            mech.omega[:, order]
            if mech.structure == "joint"
            else mech.omega[order, :]
        )
        phase = mech.phase if mech.structure == "joint" else mech.phase[order, :]
        alpha = mech.alpha if mech.structure == "joint" else mech.alpha[order, :]
        lw = (
            None
            if mech.linear_weights is None
            else mech.linear_weights[order]
        )
        return RFFGPMechanism(
            omega=omega,
            phase=phase,
            alpha=alpha,
            structure=mech.structure,
            kernel=mech.kernel,
            linear_weights=lw,
            linear_mix=mech.linear_mix,
        )
    if isinstance(mech, MLPMechanism):
        w0 = mech.weights[0][order, :]
        lw = (
            None
            if mech.linear_weights is None
            else mech.linear_weights[order]
        )
        return MLPMechanism(
            weights=[w0, *mech.weights[1:]],
            biases=list(mech.biases),
            activation=mech.activation,
            input_gain=mech.input_gain[order],
            input_bias=mech.input_bias[order],
            linear_weights=lw,
            linear_mix=mech.linear_mix,
        )
    if isinstance(mech, TreePlateauMechanism):
        if mech.subkind == "oblivious_tree":
            assert mech.tree_features is not None
            return TreePlateauMechanism(
                "oblivious_tree",
                tree_features=inv_order[mech.tree_features],
                tree_thresholds=mech.tree_thresholds,
                tree_leaf_values=mech.tree_leaf_values,
            )
        assert mech.centers is not None
        return TreePlateauMechanism(
            "em_plateau",
            centers=mech.centers[:, order],
            inv_temp=mech.inv_temp,
            cluster_values=mech.cluster_values,
            parent_scale=(
                None
                if mech.parent_scale is None
                else mech.parent_scale[order]
            ),
        )
    if isinstance(mech, PolyProductMechanism):
        cross_w = None
        if mech.cross_w is not None:
            sym = mech.cross_w + mech.cross_w.T
            perm_sym = sym[order][:, order]
            cross_w = np.triu(perm_sym, k=1)
        return PolyProductMechanism(
            mech.subkind,
            lin_w=mech.lin_w[order],
            quad_w=None if mech.quad_w is None else mech.quad_w[order],
            cross_w=cross_w,
            cap_c=mech.cap_c,
            prod_u=None if mech.prod_u is None else mech.prod_u[:, order],
            prod_v=None if mech.prod_v is None else mech.prod_v[:, order],
            prod_mix=mech.prod_mix,
        )
    raise TypeError(f"Unsupported mechanism type {type(mech)}")


def _permute_node_parents(
    node: CalibratedNodeMechanism, order: np.ndarray
) -> CalibratedNodeMechanism:
    return CalibratedNodeMechanism(
        num_parents=node.num_parents,
        mode=node.mode,
        family=node.family,
        noise=node.noise,
        node_scale=node.node_scale,
        node_loc=node.node_loc,
        r2=node.r2,
        raw_mech=(
            None
            if node.raw_mech is None
            else _permute_raw_parents(node.raw_mech, order)
        ),
        loc_f=node.loc_f,
        scale_f=node.scale_f,
        scale_mech=(
            None
            if node.scale_mech is None
            else _permute_raw_parents(node.scale_mech, order)
        ),
        loc_h=node.loc_h,
        scale_h=node.scale_h,
        hetero_gamma=node.hetero_gamma,
        hetero_norm=node.hetero_norm,
        warp=node.warp,
        warp_loc=node.warp_loc,
        warp_scale=node.warp_scale,
        node_redraws=node.node_redraws,
        capped=node.capped,
    )


def simulate_nonlinear_scm_task(
    graph: np.ndarray,
    topo: list[int],
    X: np.ndarray,
    int_mask: np.ndarray,
    int_val: np.ndarray,
    n_ref: int,
    cfg: NonlinearPriorConfig,
    rng: np.random.Generator,
) -> tuple[NonlinearSCM, dict[str, Any]]:
    """Calibrate and simulate a full `nonlinear_scm` task in-place on `X`.

    Mutates `X` [n_tot, D] in topological order:
      1. For each node `i` in `topo`, builds & calibrates its mechanism on
         `X[:n_ref, pa]` (hidden observational reference rows only).
      2. Evaluates the frozen mechanism on ALL `n_tot` rows and applies
         interventions `int_mask[:, i] -> int_val[:, i]`.
    Returns `(NonlinearSCM, summary_meta)`.
    """
    D = graph.shape[0]
    ctx = TaskCorrelatedContext(
        rng=rng,
        dirichlet_s_range=cfg.dirichlet_s_range,
        hp_s_range=cfg.correlated_hp_s_range,
    )
    zero_loc = bool(rng.random() < cfg.node_loc_zero_prob)
    mechanisms: list[CalibratedNodeMechanism | None] = [None] * D

    for i in topo:
        pa = np.flatnonzero(graph[:, i])
        pa_ref = X[:n_ref, pa]
        node_mech = build_calibrated_node(
            num_parents=len(pa),
            pa_ref=pa_ref,
            cfg=cfg,
            ctx=ctx,
            zero_loc=zero_loc,
        )
        out = node_mech.sample(X[:, pa], rng)
        X[:, i] = np.where(int_mask[:, i], int_val[:, i], out)
        mechanisms[i] = node_mech

    final_mechs = [m for m in mechanisms if m is not None]
    assert len(final_mechs) == D
    scm = NonlinearSCM(graph, final_mechs)
    summary = {
        "families": [m.family for m in final_mechs],
        "modes": [m.mode for m in final_mechs],
        "noises": [m.noise.kind for m in final_mechs],
        "r2": [round(m.r2, 4) for m in final_mechs],
        "node_scales": [round(m.node_scale, 4) for m in final_mechs],
        "node_redraws": [m.node_redraws for m in final_mechs],
        "capped": any(m.capped for m in final_mechs),
        "zero_loc": zero_loc,
    }
    return scm, summary
