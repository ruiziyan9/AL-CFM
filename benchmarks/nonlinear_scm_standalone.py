"""Standalone Python 3.7+ pure-NumPy evaluator for serialized `NonlinearSCM`
models (zero CITNP or PyTorch dependencies).

Used inside the external Python 3.7+ `abci` conda environment so native ABCI-GP
can interact with the exact same nonlinear, non-additive, and non-Gaussian
ground-truth SCMs evaluated by CITNP.
"""

from __future__ import division

import json
import math

import numpy as np

_SQRT_2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _apply_activation(z, name):
    if name == "tanh":
        return np.tanh(z)
    if name == "silu":
        pos = z >= 0.0
        out = np.empty_like(z)
        out[pos] = z[pos] / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = z[~pos] * ez / (1.0 + ez)
        return out
    if name == "gelu":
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
    raise ValueError("Unknown MLP activation: {}".format(name))


def _sample_noise(noise_dict, n, rng):
    kind = str(noise_dict["kind"])
    if kind == "gaussian":
        return rng.standard_normal(n)
    if kind == "laplace":
        return rng.laplace(0.0, 1.0 / _SQRT_2, size=n)
    if kind == "student_t":
        df = float(noise_dict["df"])
        scale = math.sqrt((df - 2.0) / df)
        return scale * rng.standard_t(df, size=n)
    if kind == "skew_normal":
        alpha = float(noise_dict["alpha"])
        delta = alpha / math.sqrt(1.0 + alpha * alpha)
        mu_w = delta * _SQRT_2_OVER_PI
        sigma_w = math.sqrt(1.0 - mu_w * mu_w)
        u0 = rng.standard_normal(n)
        u1 = rng.standard_normal(n)
        w = delta * np.abs(u0) + math.sqrt(1.0 - delta * delta) * u1
        return (w - mu_w) / sigma_w
    if kind == "bimodal_mog":
        pi = float(noise_dict["pi"])
        sep = float(noise_dict["sep"])
        ratio = float(noise_dict["std_ratio"])
        s1_raw, s2_raw = 1.0, ratio
        s_bar = 0.5 * (s1_raw + s2_raw)
        m1_raw, m2_raw = 0.0, sep * s_bar
        mu_mix = pi * m1_raw + (1.0 - pi) * m2_raw
        var_mix = (
            pi * (s1_raw * s1_raw + (m1_raw - mu_mix) ** 2)
            + (1.0 - pi) * (s2_raw * s2_raw + (m2_raw - mu_mix) ** 2)
        )
        sd_mix = math.sqrt(var_mix)
        m1 = (m1_raw - mu_mix) / sd_mix
        m2 = (m2_raw - mu_mix) / sd_mix
        s1 = s1_raw / sd_mix
        s2 = s2_raw / sd_mix
        pick1 = rng.random(n) < pi
        z = rng.standard_normal(n)
        return np.where(pick1, m1 + s1 * z, m2 + s2 * z)
    raise ValueError("Unknown noise kind: {}".format(kind))


def _eval_warp_forward(warp_dict, u):
    u = np.asarray(u, dtype=np.float64)
    kind = str(warp_dict["kind"])
    if kind == "shash":
        beta = float(warp_dict["beta"])
        kappa = float(warp_dict["kappa"])
        return np.sinh(beta * np.arcsinh(u) + kappa)
    if kind == "signed_power":
        gamma = float(warp_dict["gamma"])
        alpha = float(warp_dict["alpha"])
        au = np.abs(u)
        mag = (np.power(1.0 + alpha * au, gamma) - 1.0) / (alpha * gamma)
        return np.sign(u) * mag
    raise ValueError("Unknown warp kind: {}".format(kind))


def _eval_raw_mech(mech_dict, pa):
    x = np.asarray(pa, dtype=np.float64)
    fam = str(mech_dict["family"])
    if fam == "linear":
        w = np.asarray(mech_dict["weights"], dtype=np.float64)
        return x @ w
    if fam == "rff_gp":
        omega = np.asarray(mech_dict["omega"], dtype=np.float64)
        phase = np.asarray(mech_dict["phase"], dtype=np.float64)
        alpha = np.asarray(mech_dict["alpha"], dtype=np.float64)
        structure = str(mech_dict["structure"])
        if structure == "joint":
            M = omega.shape[0]
            feat = np.cos(x @ omega.T + phase[None, :])
            rff_out = math.sqrt(2.0 / M) * (feat @ alpha)
        elif structure == "additive":
            d, M = omega.shape
            rff_out = np.zeros(x.shape[0], dtype=np.float64)
            scale = math.sqrt(2.0 / (M * d))
            for k in range(d):
                feat = np.cos(
                    x[:, k : k + 1] * omega[k : k + 1, :] + phase[k : k + 1, :]
                )
                rff_out += scale * (feat @ alpha[k])
        else:
            raise ValueError("Unknown RFF structure: {}".format(structure))
        lw = mech_dict.get("linear_weights")
        lmix = float(mech_dict.get("linear_mix", 0.0))
        if lw is not None and lmix > 0.0:
            lin = x @ np.asarray(lw, dtype=np.float64)
            return (1.0 - lmix) * rff_out + lmix * lin
        return rff_out
    if fam == "mlp":
        weights = [np.asarray(w, dtype=np.float64) for w in mech_dict["weights"]]
        biases = [np.asarray(b, dtype=np.float64) for b in mech_dict["biases"]]
        act = str(mech_dict["activation"])
        gain = np.asarray(mech_dict["input_gain"], dtype=np.float64)
        ibias = np.asarray(mech_dict["input_bias"], dtype=np.float64)
        h = x * gain[None, :] + ibias[None, :]
        for idx in range(len(weights) - 1):
            h = _apply_activation(h @ weights[idx] + biases[idx][None, :], act)
        out = (h @ weights[-1] + biases[-1][None, :]).reshape(-1)
        lw = mech_dict.get("linear_weights")
        lmix = float(mech_dict.get("linear_mix", 0.0))
        if lw is not None and lmix > 0.0:
            lin = x @ np.asarray(lw, dtype=np.float64)
            return (1.0 - lmix) * out + lmix * lin
        return out
    if fam == "tree_plateau":
        sub = str(mech_dict["subkind"])
        n = x.shape[0]
        if sub == "oblivious_tree":
            feats = np.asarray(mech_dict["tree_features"], dtype=np.int64)
            thrs = np.asarray(mech_dict["tree_thresholds"], dtype=np.float64)
            leaves = np.asarray(mech_dict["tree_leaf_values"], dtype=np.float64)
            n_trees, depth = feats.shape
            out = np.zeros(n, dtype=np.float64)
            for t in range(n_trees):
                idx = np.zeros(n, dtype=np.int64)
                for lv in range(depth):
                    f = int(feats[t, lv])
                    idx = (idx << 1) | (x[:, f] > thrs[t, lv])
                out += leaves[t, idx]
            return out / math.sqrt(n_trees)
        if sub == "em_plateau":
            centers = np.asarray(mech_dict["centers"], dtype=np.float64)
            inv_temp = float(mech_dict["inv_temp"])
            cvals = np.asarray(mech_dict["cluster_values"], dtype=np.float64)
            ps = mech_dict.get("parent_scale")
            sd = (
                np.ones(x.shape[1], dtype=np.float64)
                if ps is None
                else np.asarray(ps, dtype=np.float64)
            )
            xs = x / sd[None, :]
            cs = centers / sd[None, :]
            diff = xs[:, None, :] - cs[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            logits = -inv_temp * d2
            logits -= logits.max(axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=-1, keepdims=True)
            return probs @ cvals
        raise ValueError("Unknown TreePlateau subkind: {}".format(sub))
    if fam == "poly_product":
        sub = str(mech_dict["subkind"])
        lin_w = np.asarray(mech_dict["lin_w"], dtype=np.float64)
        c = float(mech_dict.get("cap_c", 6.0))
        c2 = c * c
        if sub == "soft_quad":
            quad_w = np.asarray(mech_dict["quad_w"], dtype=np.float64)
            out = x @ lin_w
            x2 = x * x
            out = out + (x2 / (1.0 + x2 / c2)) @ quad_w
            cw = mech_dict.get("cross_w")
            if cw is not None and x.shape[1] >= 2:
                cross_w = np.asarray(cw, dtype=np.float64)
                d = x.shape[1]
                for i in range(d):
                    for j in range(i + 1, d):
                        w_ij = cross_w[i, j]
                        if w_ij != 0.0:
                            out = out + w_ij * (
                                (x[:, i] * x[:, j])
                                / (1.0 + (x2[:, i] + x2[:, j]) / c2)
                            )
            return out
        if sub == "product":
            u = np.asarray(mech_dict["prod_u"], dtype=np.float64)
            v = np.asarray(mech_dict["prod_v"], dtype=np.float64)
            pmix = float(mech_dict.get("prod_mix", 0.65))
            p_term = np.tanh(x @ u.T) * np.tanh(x @ v.T)
            return pmix * p_term.mean(axis=-1) + (1.0 - pmix) * (x @ lin_w)
        raise ValueError("Unknown PolyProduct subkind: {}".format(sub))
    raise ValueError("Unknown raw mechanism family: {}".format(fam))


def _sample_node(node_dict, pa, rng):
    pa = np.asarray(pa, dtype=np.float64)
    n = pa.shape[0]
    mode = str(node_dict["mode"])
    eps = _sample_noise(node_dict["noise"], n, rng)
    node_loc = float(node_dict["node_loc"])
    node_scale = float(node_dict["node_scale"])
    if mode == "root":
        return node_loc + node_scale * eps

    r2 = float(node_dict["r2"])
    loc_f = float(node_dict["loc_f"])
    scale_f = float(node_dict["scale_f"])
    f_tilde = (_eval_raw_mech(node_dict["raw_mech"], pa) - loc_f) / scale_f
    if mode == "additive":
        g = node_loc + node_scale * math.sqrt(r2) * f_tilde
        sigma = node_scale * math.sqrt(1.0 - r2)
        return g + sigma * eps
    if mode == "heteroscedastic":
        g = node_loc + node_scale * math.sqrt(r2) * f_tilde
        loc_h = float(node_dict["loc_h"])
        scale_h = float(node_dict["scale_h"])
        h_tilde = (_eval_raw_mech(node_dict["scale_mech"], pa) - loc_h) / scale_h
        gamma = float(node_dict["hetero_gamma"])
        h_norm = float(node_dict["hetero_norm"])
        base_sigma = node_scale * math.sqrt(1.0 - r2)
        sigma = base_sigma * (
            np.exp(np.clip(gamma * h_tilde, -1.4, 1.4)) / h_norm
        )
        return g + sigma * eps
    if mode == "pnl":
        u = math.sqrt(r2) * f_tilde + math.sqrt(1.0 - r2) * eps
        w = _eval_warp_forward(node_dict["warp"], u)
        w_loc = float(node_dict["warp_loc"])
        w_scale = float(node_dict["warp_scale"])
        return node_loc + node_scale * ((w - w_loc) / w_scale)
    raise ValueError("Unknown node mode: {}".format(mode))


def _topological_order(graph):
    adj = np.asarray(graph) != 0
    D = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int)
    ready = sorted(np.where(indeg == 0)[0].tolist())
    order = []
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


class StandaloneNonlinearSCM(object):
    """Python 3.7+ pure-NumPy simulator matching `CITNP...NonlinearSCM`."""

    def __init__(self, graph, mechanisms):
        self.graph = (np.asarray(graph) != 0).astype(np.int8)
        self.num_variables = self.graph.shape[0]
        self.mechanisms = list(mechanisms)
        self.topo = _topological_order(self.graph)
        self.parents = [
            np.flatnonzero(self.graph[:, j]) for j in range(self.num_variables)
        ]

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["graph"], dtype=np.int8), d["mechanisms"])

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    def sample(self, num_rows, do_node, do_values, rng):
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
                x[:, t] = vals
        for j in self.topo:
            if do_node is not None and j == int(do_node):
                continue
            pa = self.parents[j]
            x[:, j] = _sample_node(self.mechanisms[j], x[:, pa], rng)
        return x, mask
