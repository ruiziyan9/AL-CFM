"""
Reference answers: the exact Bayesian oracle and known-truth linear SCMs.

Exact Bayesian oracle for small linear-Gaussian SCMs under the
linear-Gaussian NIG priors (`linearnonidentifiable`, `linear_nig_legacy`,
`linear_nig`, `linear_iw`) with normalise=False.

Prior (a `LinearGaussianPrior`; matches functions_generator.LinearNIG and
LinearNIGLegacy), per node j with p parents:
    x_j = w_j^T x_pa + e_j, e_j ~ N(0, s2),  s2 ~ IG(prior.node_shape(p), ig_scale),
               w_j | s2 ~ N(0, eta * s2 * I), eta = prior.eta
Legacy prior: shape 2.5 for roots and 3.0 for every non-root, ig_scale 0.5;
IW prior: shape alpha0 + p / 2.
This is Normal-Inverse-Gamma conjugate, so every DAG's marginal likelihood is
closed form. With weight_mean = m != 0 (signed-mean prior) the weight prior is
    w_j | s2 ~ sum_s 2^-p N(m * s, eta * s2 * I),  s in {+1, -1}^p,
a mixture of 2^p NIG components, which stays exact in closed form.
Hard interventions are handled by dropping node j's likelihood
term on rows where j was intervened (its value is set, not generated); the
intervened values still act as parents of j's children.

The posterior predictive for p(X_Y | do(X_T = t), data) is
    sum_G P(G | data) * E_{theta ~ p(theta | G, data)} N(y; mu_theta(t), v_theta)
with the inner expectation by Monte Carlo over exact conjugate posterior draws
(each draw gives a Gaussian interventional distribution in closed form).

numpy / scipy only; no torch.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

from CITNP.datasets.linear_gaussian_prior import LinearGaussianPrior

# Deprecated: the legacy prior constants. The hyperparameters now live in
# `LinearGaussianPrior`; these are kept (and re-exported by oracle_lingauss.py)
# for backward compatibility only.
ROOT_A, ROOT_B = 2.5, 0.5
NODE_A, NODE_B = 3.0, 0.5
ETA = 1.0


def _resolve_prior(
    prior: LinearGaussianPrior | None, eta: float, weight_mean: float
) -> LinearGaussianPrior:
    """`prior` if given, else the legacy prior with the given eta / weight_mean."""
    if prior is not None:
        return prior
    return LinearGaussianPrior.legacy(eta=eta, weight_mean=weight_mean)


# --------------------------------------------------------------------------- #
# DAG enumeration
# --------------------------------------------------------------------------- #
def is_acyclic(adj: np.ndarray) -> bool:
    d = adj.shape[0]
    m = adj.astype(int).copy()
    reach = m.copy()
    for _ in range(d):
        reach = ((reach + reach @ m) > 0).astype(int)
    return not np.any(np.diag(reach))


def _enumerate_dags_fast(d: int) -> list[np.ndarray]:
    """Enumerate all labelled DAGs on d nodes via reachability-pruned DFS over
    unordered pairs (visits only acyclic graphs; 29,281 DAGs for d = 5 in
    <0.1s). adj[i, j] = 1 means i -> j."""
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    n_pairs = len(pairs)
    adj = np.zeros((d, d), dtype=int)
    init_reach = tuple(1 << i for i in range(d))
    out: list[np.ndarray] = []

    def dfs(idx: int, reach: tuple[int, ...]) -> None:
        if idx == n_pairs:
            g = adj.copy()
            g.setflags(write=False)
            out.append(g)
            return
        u, v = pairs[idx]
        bit_u = 1 << u
        bit_v = 1 << v
        # 1. No edge between u and v
        dfs(idx + 1, reach)
        # 2. Directed edge u -> v (acyclic iff u is not reachable from v)
        if not (reach[v] & bit_u):
            rv = reach[v]
            new_reach = tuple(r | rv if (r & bit_u) else r for r in reach)
            adj[u, v] = 1
            dfs(idx + 1, new_reach)
            adj[u, v] = 0
        # 3. Directed edge v -> u (acyclic iff v is not reachable from u)
        if not (reach[u] & bit_v):
            ru = reach[u]
            new_reach = tuple(r | ru if (r & bit_v) else r for r in reach)
            adj[v, u] = 1
            dfs(idx + 1, new_reach)
            adj[v, u] = 0

    dfs(0, init_reach)
    return out


@functools.lru_cache(maxsize=None)
def _all_dags_cached(d: int) -> tuple[np.ndarray, ...]:
    """Cached tuple of read-only [d, d] DAG adjacency matrices.

    Preserves the exact legacy enumeration order for d <= 4 so existing RNG
    streams and golden tests remain bit-for-bit identical; uses the fast
    reachability-pruned enumerator for d >= 5.
    """
    if d <= 4:
        pairs = [(i, j) for i in range(d) for j in range(d) if i != j]
        out: list[np.ndarray] = []
        for bits in itertools.product([0, 1], repeat=len(pairs)):
            adj = np.zeros((d, d), dtype=int)
            for (i, j), b in zip(pairs, bits):
                adj[i, j] = b
            if is_acyclic(adj):
                adj.setflags(write=False)
                out.append(adj)
        return tuple(out)
    return tuple(_enumerate_dags_fast(d))


@functools.lru_cache(maxsize=None)
def _dag_index(
    d: int,
) -> tuple[
    tuple[np.ndarray, ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, tuple[int, ...]], ...],
    tuple[np.ndarray, ...],
    np.ndarray,
]:
    """Precomputed DAG table for d nodes, cached across oracle instances.

    Returns (dags, dag_keys, unique_pairs, parents_arr, keys) where:
    - dags: tuple of read-only [d, d] adjacency matrices;
    - dag_keys: tuple of `dag_key(g)` in the same order as `dags`;
    - unique_pairs: all distinct (node j, parent tuple) pairs across `dags`
      (80 pairs for d = 5 vs 29,281 * 5 = 146,405 DAG-node slots);
    - parents_arr: matching tuple of 1D int parent arrays;
    - keys: read-only [n_dags, d] int32 matrix mapping (g_i, j) to its index
      in `unique_pairs`.
    """
    dags = _all_dags_cached(d)
    dag_keys = tuple(dag_key(g) for g in dags)
    pair_to_idx: dict[tuple[int, tuple[int, ...]], int] = {}
    unique_pairs: list[tuple[int, tuple[int, ...]]] = []
    parents_arr: list[np.ndarray] = []
    keys = np.empty((len(dags), d), dtype=np.int32)
    for g_i, g in enumerate(dags):
        for j in range(d):
            pa = tuple(np.where(g[:, j])[0].tolist())
            pair = (j, pa)
            idx = pair_to_idx.get(pair)
            if idx is None:
                idx = len(unique_pairs)
                pair_to_idx[pair] = idx
                unique_pairs.append(pair)
                pa_arr = np.array(pa, dtype=int)
                pa_arr.setflags(write=False)
                parents_arr.append(pa_arr)
            keys[g_i, j] = idx
    keys.setflags(write=False)
    return dags, dag_keys, tuple(unique_pairs), tuple(parents_arr), keys


def all_dags(d: int) -> list[np.ndarray]:
    """All labelled DAGs on d nodes (25 for d = 3, 543 for d = 4, 29,281 for
    d = 5). adj[i, j] = 1 means i -> j."""
    return [g.copy() for g in _all_dags_cached(d)]


def has_path(adj: np.ndarray, i: int, j: int) -> bool:
    d = adj.shape[0]
    reach = np.linalg.matrix_power(np.eye(d, dtype=int) + adj, d)
    return bool(reach[i, j] > 0) and i != j


def dag_key(adj: np.ndarray) -> tuple:
    return tuple(adj.flatten().tolist())


def skeleton(adj: np.ndarray) -> np.ndarray:
    """Undirected skeleton of a DAG: symmetric 0/1 matrix, 1 iff i and j are adjacent."""
    a = np.asarray(adj) != 0
    return (a | a.T).astype(int)


def v_structures(adj: np.ndarray) -> set:
    """Set of (a, c, b), a < b, with a -> c <- b and a, b not adjacent."""
    a = np.asarray(adj) != 0
    skel = skeleton(adj)
    out = set()
    for c in range(a.shape[0]):
        pa = np.where(a[:, c])[0]
        for i, p in enumerate(pa):
            for q in pa[i + 1 :]:
                if not skel[p, q]:
                    out.add((int(p), int(c), int(q)))
    return out


def mec_key(adj: np.ndarray) -> tuple:
    """Hashable identifier of the Markov equivalence class (MEC) of a DAG:
    skeleton plus v-structures."""
    return (dag_key(skeleton(adj)), tuple(sorted(v_structures(adj))))


# --------------------------------------------------------------------------- #
# Conjugate node model
# --------------------------------------------------------------------------- #
@dataclass
class NodePosterior:
    root: bool
    a_n: float
    b_n: float
    m_n: np.ndarray | None  # posterior mean of weights
    V_n: np.ndarray | None  # posterior cov / s2 of weights
    log_ml: float
    # Signed-mean mixture prior only (weight_mean != 0), one entry per sign
    # pattern s; None otherwise. m_n / b_n above then hold component 0.
    comp_m: np.ndarray | None = None  # [S, p] posterior means
    comp_b: np.ndarray | None = None  # [S] posterior IG scales
    comp_logw: np.ndarray | None = None  # [S] normalised log posterior weights


def node_posterior(
    x: np.ndarray,
    int_mask: np.ndarray,
    j: int,
    parents: np.ndarray,
    eta: float = ETA,
    weight_mean: float = 0.0,
    prior: LinearGaussianPrior | None = None,
) -> NodePosterior:
    """NIG posterior and log marginal likelihood for node j given its parents,
    using only rows where j was NOT intervened.

    With weight_mean = m != 0 the weight prior is the signed-mean mixture
    sum_s 2^-p N(m * s, eta * s2 * I) over sign patterns s in {+1, -1}^p: one
    NIG component per pattern, so the posterior is a mixture of NIGs.

    `prior` gives the IG shape (`prior.node_shape(len(parents))`), IG scale, eta
    and weight_mean; without it the legacy prior with `eta` / `weight_mean` is
    used."""
    prior = _resolve_prior(prior, eta, weight_mean)
    eta, weight_mean = prior.eta, prior.weight_mean
    keep = ~int_mask[:, j]
    y = x[keep, j]
    n = y.shape[0]
    if len(parents) == 0:
        a, b = prior.node_shape(0), prior.ig_scale
        a_n = a + n / 2
        b_n = b + 0.5 * float(y @ y)
        log_ml = (
            gammaln(a_n)
            - gammaln(a)
            + a * np.log(b)
            - a_n * np.log(b_n)
            - 0.5 * n * np.log(2 * np.pi)
        )
        return NodePosterior(True, a_n, b_n, None, None, float(log_ml))

    a, b = prior.node_shape(len(parents)), prior.ig_scale
    X = x[keep][:, parents]
    p = X.shape[1]
    prec = X.T @ X + np.eye(p) / eta
    V_n = np.linalg.inv(prec)
    m_n = V_n @ X.T @ y
    a_n = a + n / 2
    b_n = b + 0.5 * float(y @ y - m_n @ prec @ m_n)
    _, logdet = np.linalg.slogdet(np.eye(p) + eta * X.T @ X)
    if weight_mean != 0.0:
        # One NIG component per sign pattern s, prior mean mu_s = m * s. All
        # components share prec, V_n, a_n and logdet; mean and b differ.
        signs = np.array(list(itertools.product([1.0, -1.0], repeat=p)))  # [S, p]
        mu = weight_mean * signs
        comp_m = (X.T @ y + mu / eta) @ V_n.T  # rows: V_n (X^T y + mu_s / eta)
        comp_b = b + 0.5 * (
            float(y @ y)
            + (mu * mu).sum(1) / eta
            - np.einsum("sp,pq,sq->s", comp_m, prec, comp_m)
        )
        log_ml_s = (
            gammaln(a_n)
            - gammaln(a)
            + a * np.log(b)
            - a_n * np.log(comp_b)
            - 0.5 * n * np.log(2 * np.pi)
            - 0.5 * logdet
        )
        lse = logsumexp(log_ml_s)
        return NodePosterior(
            False,
            a_n,
            float(comp_b[0]),
            comp_m[0],
            V_n,
            float(lse - p * np.log(2.0)),
            comp_m=comp_m,
            comp_b=comp_b,
            comp_logw=log_ml_s - lse,
        )
    log_ml = (
        gammaln(a_n)
        - gammaln(a)
        + a * np.log(b)
        - a_n * np.log(b_n)
        - 0.5 * n * np.log(2 * np.pi)
        - 0.5 * logdet
    )
    return NodePosterior(False, a_n, b_n, m_n, V_n, float(log_ml))


# --------------------------------------------------------------------------- #
# Shared NIG posterior sampling and interventional linear-Gaussian algebra
# --------------------------------------------------------------------------- #
class _NodePosteriorTable:
    """Lazy view mapping DAG index g_i -> [NodePosterior for j in range(d)].

    Avoids allocating a Python list of length n_dags * d inside `fit()` (for
    d = 5, 29,281 * 5 entries) while remaining drop-in compatible with
    `oracle.node_post[g_i]`.
    """

    def __init__(self, unique_posts: list[NodePosterior], keys: np.ndarray):
        self._posts = unique_posts
        self._keys = keys

    def __len__(self) -> int:
        return int(self._keys.shape[0])

    def __getitem__(self, g_i: int) -> list[NodePosterior]:
        return [self._posts[int(k)] for k in self._keys[g_i]]

    def __iter__(self):
        for g_i in range(len(self)):
            yield self[g_i]


def sample_node_posteriors(
    posts: list[NodePosterior],
    parents_list: list[np.ndarray],
    n_mc: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw weight matrices B [n_mc, d, d] (B[:, i, j] weight i->j) and noise
    variances s2 [n_mc, d] from conjugate per-node NIG posteriors."""
    d = len(posts)
    B = np.zeros((n_mc, d, d))
    s2 = np.zeros((n_mc, d))
    for j, (post, pa) in enumerate(zip(posts, parents_list)):
        if post.comp_m is None:  # single NIG (roots: m_n is None)
            b_n = post.b_n
            m_n = None if post.m_n is None else post.m_n[None]
        else:
            # Signed-mean mixture: one component (sign pattern) per draw.
            pk = np.exp(post.comp_logw)
            k = rng.choice(len(pk), size=n_mc, p=pk / pk.sum())
            b_n, m_n = post.comp_b[k], post.comp_m[k]  # [n_mc], [n_mc, p]
        s2_j = 1.0 / rng.gamma(post.a_n, 1.0 / b_n, size=n_mc)  # IG(a_n, b_n)
        s2[:, j] = s2_j
        if not post.root:
            L = np.linalg.cholesky(post.V_n)
            z = rng.standard_normal((n_mc, len(pa)))
            w = m_n + np.sqrt(s2_j)[:, None] * (z @ L.T)
            B[:, pa, j] = w
    return B, s2


def _do_line_batch(
    B: np.ndarray, s2: np.ndarray, T: int, Y: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slope [m] and variance [m] of X_Y | do(X_T = t) for each parameter draw
    (B [m, d, d], s2 [m, d]); the inputs are not modified."""
    d = B.shape[-1]
    B_do = B.copy()
    B_do[:, :, T] = 0.0  # cut edges into T
    s2_do = s2.copy()
    s2_do[:, T] = 0.0  # T is fixed
    # x = (I - B^T)^{-1} (e + t u_T)
    A = np.linalg.inv(np.eye(d)[None] - np.transpose(B_do, (0, 2, 1)))
    return A[:, Y, T], np.einsum("mk,mk->m", A[:, Y, :] ** 2, s2_do)


def _do_joint_batch(
    B: np.ndarray, s2: np.ndarray, T: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slopes [m, d] and covariances [m, d, d] of X | do(X_T = t) for each
    parameter draw (B [m, d, d], s2 [m, d]); the inputs are not modified.

    Matches `LinearSCM.do_joint_dist(T)`: slopes[:, T] == 1 and row/column T
    of each covariance matrix are zero.
    """
    d = B.shape[-1]
    B_do = B.copy()
    B_do[:, :, T] = 0.0
    s2_do = s2.copy()
    s2_do[:, T] = 0.0
    A = np.linalg.inv(np.eye(d)[None] - np.transpose(B_do, (0, 2, 1)))
    slopes = A[:, :, T].copy()
    covs = np.einsum("mik,mk,mjk->mij", A, s2_do, A)
    covs[:, T, :] = 0.0
    covs[:, :, T] = 0.0
    return slopes, covs


def known_graph_posterior_components(
    x: np.ndarray,
    int_mask: np.ndarray,
    adj: np.ndarray,
    T: int,
    Y: int | None = None,
    *,
    prior: LinearGaussianPrior | None = None,
    eta: float = ETA,
    weight_mean: float = 0.0,
    n_mc: int = 2000,
    seed: int = 0,
):
    """Exact conjugate NIG posterior predictive given a KNOWN DAG `adj`.

    Returns:
        - `(log_w [n_mc], slope [n_mc], var [n_mc])` if `Y is not None`
          (marginal predictive for X_Y | do(X_T = t)), or
        - `(log_w [n_mc], slopes [n_mc, d], covs [n_mc, d, d])` if `Y is None`
          (joint predictive for X | do(X_T = t)).
    """
    prior = _resolve_prior(prior, eta, weight_mean)
    adj_arr = np.asarray(adj)
    d = adj_arr.shape[0]
    parents_list = [np.where(adj_arr[:, j])[0] for j in range(d)]
    posts = [
        node_posterior(x, int_mask, j, pa, prior=prior)
        for j, pa in enumerate(parents_list)
    ]
    rng = np.random.default_rng(seed)
    B, s2 = sample_node_posteriors(posts, parents_list, n_mc, rng)
    log_w = np.full(n_mc, -np.log(n_mc), dtype=np.float64)
    if Y is None:
        slopes, covs = _do_joint_batch(B, s2, T)
        return log_w, slopes, covs
    slope, var = _do_line_batch(B, s2, T, Y)
    return log_w, slope, var


# --------------------------------------------------------------------------- #
# Oracle
# --------------------------------------------------------------------------- #
class LinGaussOracle:
    """Exact posterior over DAGs + MC posterior predictive for do-queries.

    Uses cached DAG enumeration and vectorized parent-set likelihood indexing,
    scaling cleanly to d = 5 (29,281 DAGs, 80 unique (node, parent_set) pairs).

    Args:
        log_graph_prior: dict dag_key -> log prior, 1D array aligned to
            `all_dags(d)`, or None for uniform over DAGs. Use
            `empirical_graph_prior` (d <= 4) or `rao_blackwell_graph_prior`
            (d = 5) to match the training generator.
        eta: weight-prior scale; must equal the data config's weight_scale.
        weight_mean: signed weight-prior mean; must equal the data config's
            weight_mean (0 = the original zero-mean prior).
        prior: `LinearGaussianPrior` of the data config (`LinearGaussianPrior.from_config`);
            overrides eta and weight_mean when given.
    """

    def __init__(
        self,
        d: int,
        log_graph_prior: dict | np.ndarray | None = None,
        eta: float = ETA,
        weight_mean: float = 0.0,
        prior: LinearGaussianPrior | None = None,
    ):
        self.d = d
        self.prior = _resolve_prior(prior, eta, weight_mean)
        self.eta = self.prior.eta
        self.weight_mean = self.prior.weight_mean
        (
            dags_cached,
            dag_keys,
            unique_pairs,
            parents_arr,
            keys,
        ) = _dag_index(d)
        self.dags = list(dags_cached)
        self._dag_keys = dag_keys
        self._unique_pairs = unique_pairs
        self._parents_arr = parents_arr
        self._keys = keys
        if log_graph_prior is None:
            lp = np.full(len(self.dags), -np.log(len(self.dags)))
        elif isinstance(log_graph_prior, np.ndarray):
            lp = np.asarray(log_graph_prior, dtype=np.float64)
            if lp.shape != (len(self.dags),):
                raise ValueError(
                    f"log_graph_prior array has shape {lp.shape}, "
                    f"expected ({len(self.dags)},)"
                )
        else:
            lp = np.array(
                [log_graph_prior.get(k, -np.inf) for k in dag_keys],
                dtype=np.float64,
            )
        if not np.isfinite(lp).any():
            raise ValueError(
                f"log_graph_prior assigns finite probability to no DAGs on d={d} nodes"
            )
        self.log_prior = lp

    def fit(self, x: np.ndarray, int_mask: np.ndarray):
        """x [n, d] raw (unnormalised) context, int_mask [n, d] bool."""
        posts = [
            node_posterior(x, int_mask, j, pa_arr, prior=self.prior)
            for (j, _), pa_arr in zip(self._unique_pairs, self._parents_arr)
        ]
        lml = np.array([p.log_ml for p in posts], dtype=np.float64)
        self._node_posts_unique = posts
        self.node_post = _NodePosteriorTable(posts, self._keys)
        lj = self.log_prior + lml[self._keys].sum(axis=1)
        self.log_post = lj - logsumexp(lj)
        return self

    @property
    def graph_post(self) -> np.ndarray:
        return np.exp(self.log_post)

    def prob_dag(self, adj: np.ndarray) -> float:
        """Posterior probability P(G = adj | data)."""
        key = dag_key((np.asarray(adj) != 0).astype(int))
        try:
            idx = self._dag_keys.index(key)
        except ValueError:
            return 0.0
        return float(np.exp(self.log_post[idx]))

    def prob_parents(self, node: int, parents) -> float:
        """Posterior probability P(pa(node) == set(parents) | data)."""
        pa = tuple(sorted(int(p) for p in parents))
        pair = (int(node), pa)
        try:
            pair_idx = self._unique_pairs.index(pair)
        except ValueError:
            return 0.0
        return float(self.graph_post[self._keys[:, int(node)] == pair_idx].sum())

    def prob_ancestor(self, i: int, j: int) -> float:
        """P(i is a causal ancestor of j | data)."""
        post = self.graph_post
        return float(
            sum(
                p
                for p, g in zip(post, self.dags)
                if p > 0.0 and has_path(g, i, j)
            )
        )

    def graph_entropy(self) -> float:
        p = self.graph_post
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def _sample_params(self, g_i: int, n_mc: int, rng):
        """Weight matrix B [n_mc, d, d] (B[:, i, j] weight i->j) and noise s2 [n_mc, d]."""
        row = self._keys[g_i]
        posts = [self._node_posts_unique[int(k)] for k in row]
        parents_list = [self._parents_arr[int(k)] for k in row]
        return sample_node_posteriors(posts, parents_list, n_mc, rng)

    def predictive_components(
        self,
        T: int,
        Y: int,
        n_mc: int = 2000,
        min_graph_prob: float = 1e-6,
        seed: int = 0,
        param_cache: dict | None = None,
        budget: str = "per_dag",
    ):
        """Mixture representation of p(X_Y | do(X_T = t), data):
        returns (log_w [M], slope [M], var [M]) with component mean = slope * t.
        (Zero-mean priors and linear SEM => interventional mean is linear in t.)

        Only DAGs with posterior >= min_graph_prob are used.

        budget: how the n_mc parameter draws are spent.
            "per_dag": n_mc draws for EVERY retained DAG g, weights
                post(g) / n_mc; M = (#retained DAGs) * n_mc.
            "total": n_mc draws in total. Counts n_g ~ Multinomial(n_mc,
                posterior renormalised over the retained DAGs), n_g draws
                for DAG g (DAGs with n_g = 0 are skipped), every component
                weighted 1 / n_mc. Same posterior predictive (unbiased MC
                estimate) with M = n_mc instead of ~(#DAGs) * n_mc
                components.

        param_cache: optional dict, to be used for ONE fitted context (create a
        new one after every `fit`). The parameters drawn depend on (seed, n_mc,
        min_graph_prob, budget) but not on (T, Y), because one generator is
        consumed DAG by DAG ("total": allocation first, then DAG by DAG), so
        queries sharing these values reuse them and return exactly what the
        uncached call returns. None: no caching.
        """
        if budget == "total":
            return self._predictive_total(
                T, Y, n_mc, min_graph_prob, seed, param_cache
            )
        if budget != "per_dag":
            raise ValueError(f"unknown budget {budget!r}")
        rng = np.random.default_rng(seed)
        keep = np.flatnonzero(np.exp(self.log_post) >= min_graph_prob)
        if len(keep) == 0:
            # Fallback if posterior mass is spread across many DAGs below threshold
            keep = np.array([int(np.argmax(self.log_post))])
        log_ws: list[np.ndarray] = []
        slopes: list[np.ndarray] = []
        vars_: list[np.ndarray] = []
        for g_i in keep:
            g_i = int(g_i)
            lp = float(self.log_post[g_i])
            ck = (seed, n_mc, min_graph_prob, g_i)
            if param_cache is not None and ck in param_cache:
                B, s2 = param_cache[ck]
            else:
                B, s2 = self._sample_params(g_i, n_mc, rng)
                if param_cache is not None:
                    param_cache[ck] = (B, s2)
            slope, var = self._do_line(B, s2, T, Y)
            slopes.append(slope)
            vars_.append(var)
            log_ws.append(np.full(n_mc, lp - np.log(n_mc)))
        return (
            np.concatenate(log_ws),
            np.concatenate(slopes),
            np.concatenate(vars_),
        )

    def _do_line(self, B: np.ndarray, s2: np.ndarray, T: int, Y: int):
        """Slope [m] and variance [m] of X_Y | do(X_T = t) for each parameter
        draw (B [m, d, d], s2 [m, d]); the inputs are not modified."""
        return _do_line_batch(B, s2, T, Y)

    def _draw_total(self, n_mc: int, min_graph_prob: float, seed: int):
        """Parameter draws of budget "total": [(g_i, B [n_g, d, d],
        s2 [n_g, d])] for the DAGs with n_g > 0, n_g ~ Multinomial(n_mc,
        posterior renormalised over DAGs with posterior >= min_graph_prob)."""
        rng = np.random.default_rng(seed)
        keep = np.flatnonzero(np.exp(self.log_post) >= min_graph_prob)
        if len(keep) == 0:
            # Fallback if posterior mass is spread across many DAGs below threshold
            keep = np.array([int(np.argmax(self.log_post))])
        lp = self.log_post[keep]
        p = np.exp(lp - logsumexp(lp))
        counts = rng.multinomial(n_mc, p / p.sum())
        out = []
        for g_i, n_g in zip(keep, counts):
            if n_g == 0:
                continue
            B, s2 = self._sample_params(int(g_i), int(n_g), rng)
            out.append((int(g_i), B, s2))
        return out

    def _predictive_total(self, T, Y, n_mc, min_graph_prob, seed, param_cache):
        """`predictive_components` with budget "total"."""
        ck = (seed, n_mc, min_graph_prob, "total")
        if param_cache is not None and ck in param_cache:
            draws = param_cache[ck]
        else:
            draws = self._draw_total(n_mc, min_graph_prob, seed)
            if param_cache is not None:
                param_cache[ck] = draws
        lines = [self._do_line(B, s2, T, Y) for _, B, s2 in draws]
        slope = np.concatenate([s for s, _ in lines])
        var = np.concatenate([v for _, v in lines])
        return np.full(len(slope), -np.log(n_mc)), slope, var

    def joint_components(
        self,
        T: int,
        n_mc: int = 2000,
        min_graph_prob: float = 1e-6,
        seed: int = 0,
        param_cache: dict | None = None,
        budget: str = "total",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint interventional mixture representation of p(X | do(X_T = t), data):
        returns (log_w [M], slopes [M, d], covs [M, d, d]) where each component
        is N(slopes[m] * t, covs[m]) with slopes[:, T] == 1 and row/col T of
        covs equal to 0.

        Shares `param_cache` with `predictive_components` when `budget` matches.
        """
        if budget == "total":
            ck = (seed, n_mc, min_graph_prob, "total")
            if param_cache is not None and ck in param_cache:
                draws = param_cache[ck]
            else:
                draws = self._draw_total(n_mc, min_graph_prob, seed)
                if param_cache is not None:
                    param_cache[ck] = draws
            parts = [_do_joint_batch(B, s2, T) for _, B, s2 in draws]
            slopes = np.concatenate([s for s, _ in parts], axis=0)
            covs = np.concatenate([c for _, c in parts], axis=0)
            return np.full(len(slopes), -np.log(n_mc)), slopes, covs
        if budget != "per_dag":
            raise ValueError(f"unknown budget {budget!r}")
        rng = np.random.default_rng(seed)
        keep = np.flatnonzero(np.exp(self.log_post) >= min_graph_prob)
        if len(keep) == 0:
            keep = np.array([int(np.argmax(self.log_post))])
        log_ws: list[np.ndarray] = []
        slopes_list: list[np.ndarray] = []
        covs_list: list[np.ndarray] = []
        for g_i in keep:
            g_i = int(g_i)
            lp = float(self.log_post[g_i])
            ck = (seed, n_mc, min_graph_prob, g_i)
            if param_cache is not None and ck in param_cache:
                B, s2 = param_cache[ck]
            else:
                B, s2 = self._sample_params(g_i, n_mc, rng)
                if param_cache is not None:
                    param_cache[ck] = (B, s2)
            sl, cv = _do_joint_batch(B, s2, T)
            slopes_list.append(sl)
            covs_list.append(cv)
            log_ws.append(np.full(n_mc, lp - np.log(n_mc)))
        return (
            np.concatenate(log_ws),
            np.concatenate(slopes_list, axis=0),
            np.concatenate(covs_list, axis=0),
        )

    def logpdf(
        self, T: int, Y: int, t: np.ndarray, y: np.ndarray, **kw
    ) -> np.ndarray:
        """log p(y_i | do(T = t_i), data) for paired arrays t, y."""
        log_w, slope, var = self.predictive_components(T, Y, **kw)
        log_w = log_w - logsumexp(log_w)  # normalise if low-prob DAGs dropped
        var = np.maximum(var, 1e-12)
        mu = slope[None] * t[:, None]
        lp = -0.5 * (
            np.log(2 * np.pi * var)[None] + (y[:, None] - mu) ** 2 / var[None]
        )
        return logsumexp(lp + log_w[None], axis=1)

    def joint_logpdf(
        self, T: int, t: np.ndarray, x: np.ndarray, **kw
    ) -> np.ndarray:
        """log p(x_{i, -T} | do(X_T = t_i), data) for paired arrays t [N] and
        x [N, d] (raw scale), matching JointMixtureGaussianLoss over the d - 1
        non-intervened variables."""
        log_w, slopes, covs = self.joint_components(T, **kw)
        log_w = log_w - logsumexp(log_w)
        other = [j for j in range(self.d) if j != T]
        dim = len(other)
        t_arr = np.asarray(t, dtype=np.float64)
        x_sub = np.asarray(x, dtype=np.float64)[:, other]  # [N, dim]
        sl_sub = slopes[:, other]  # [M, dim]
        cov_sub = covs[:, other, :][:, :, other].copy()  # [M, dim, dim]
        # Small diagonal floor for numerical Cholesky stability
        idx = np.arange(dim)
        cov_sub[:, idx, idx] = np.maximum(cov_sub[:, idx, idx], 1e-12)
        L = np.linalg.cholesky(cov_sub)  # [M, dim, dim]
        logdet = 2.0 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(axis=-1)  # [M]
        # Residuals: [M, dim, N] = x_sub^T [1, dim, N] - sl_sub[:, :, None] * t_arr[None, None, :]
        diff = x_sub.T[None, :, :] - sl_sub[:, :, None] * t_arr[None, None, :]
        z = np.linalg.solve(L, diff)  # [M, dim, N]
        quad = (z * z).sum(axis=1)  # [M, N]
        lp = (
            -0.5 * (dim * np.log(2.0 * np.pi) + logdet[:, None] + quad)
            + log_w[:, None]
        )
        return logsumexp(lp, axis=0)  # [N]


# --------------------------------------------------------------------------- #
# Known-truth SCMs
# --------------------------------------------------------------------------- #
@dataclass
class LinearSCM:
    """x_j = sum_i B[i, j] x_i + e_j, e_j ~ N(0, s2[j])."""

    B: np.ndarray
    s2: np.ndarray

    @property
    def adj(self):
        return (self.B != 0).astype(int)

    def sample(
        self, n: int, int_node: int | None, do_values: np.ndarray | None, rng
    ):
        d = len(self.s2)
        e = rng.standard_normal((n, d)) * np.sqrt(self.s2)
        x = np.zeros((n, d))
        mask = np.zeros((n, d), dtype=bool)
        order = topo(self.adj)
        for j in order:
            if int_node is not None and j == int_node:
                x[:, j] = do_values
                mask[:, j] = True
            else:
                x[:, j] = x @ self.B[:, j] + e[:, j]
        return x, mask

    def do_dist(self, T: int, Y: int):
        """Exact (slope, var) with Y | do(T = t) ~ N(slope * t, var)."""
        d = len(self.s2)
        B = self.B.copy()
        B[:, T] = 0.0
        s2 = self.s2.copy()
        s2[T] = 0.0
        A = np.linalg.inv(np.eye(d) - B.T)
        return A[Y, T], float((A[Y] ** 2) @ s2)

    def do_joint_dist(self, T: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact interventional joint: (slopes [D], covariance [D, D]) with
        X | do(X_T = t) ~ N(slopes * t, covariance).

        Same algebra as `do_dist` (A = inv(I - B_do^T), slopes = A[:, T],
        covariance = A diag(s2_do) A^T); slopes[T] = 1 and row and column T
        of the covariance are zero (X_T is fixed at t), so do_dist(T, Y) is
        (slopes[Y], covariance[Y, Y])."""
        d = len(self.s2)
        B = self.B.copy()
        B[:, T] = 0.0
        s2 = self.s2.copy()
        s2[T] = 0.0
        A = np.linalg.inv(np.eye(d) - B.T)
        slopes = A[:, T].copy()
        covariance = A @ np.diag(s2) @ A.T
        covariance[T, :] = 0.0
        covariance[:, T] = 0.0
        return slopes, covariance

    def do_logpdf(self, T, Y, t, y):
        slope, var = self.do_dist(T, Y)
        return -0.5 * (np.log(2 * np.pi * var) + (y - slope * t) ** 2 / var)


def topo(adj: np.ndarray) -> list[int]:
    d = adj.shape[0]
    indeg = adj.sum(0).astype(int).tolist()
    order, stack = [], [j for j in range(d) if indeg[j] == 0]
    while stack:
        i = stack.pop()
        order.append(i)
        for j in np.where(adj[i])[0]:
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(int(j))
    return order
