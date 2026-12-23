"""Muon + auxiliary AdamW optimizer for mixed-context causal transformers.

Muon (MomentUm Orthogonalized by Newton-Schulz, Jordan et al. 2024) updates
hidden 2D weight matrices with orthogonalised Nesterov momentum. The update
is rescaled with the Moonlight convention `0.2 * sqrt(max(rows, columns))`
(Liu et al. 2025; `adjust_lr_fn="match_rms_adamw"` in `torch.optim.Muon`),
which matches the update RMS of AdamW, so Muon and AdamW share ONE learning
rate (as in NVIDIA structured-data-models, train/kumo/tabular/optim.py).

AdamW handles everything else: 1D parameters (biases, norms), embeddings and
learned query sets, rank-1/2 scalar input projections (Linear(1, d),
Linear(2, d)), zero-initialised residual gates and prediction-head output
layers.

The math follows `torch.optim.Muon` (PyTorch >= 2.9) and NVIDIA's
`BatchedMuon` (equal-shaped matrices are orthogonalised in one batched
Newton-Schulz call), but is self-contained so it also runs on PyTorch 2.6.
Everything lives in one `torch.optim.Optimizer` (`MuonWithAuxAdam`), so the
trainer loop, `CheckpointCallback` and `--resume_full` work unchanged, and a
non-finite step skips Muon and AdamW together.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn as nn
from torch import Tensor

OPTIMIZER_CHOICES = ("adam", "adamw", "muon")

# Same coefficients and step count as torch.optim.Muon / Keller Jordan's Muon.
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-7

# Output layers of the marginal (`BasePredictor`) and joint
# (`JointMoGPredictor`) prediction heads: they directly parameterise Gaussian
# means, covariance factors, variances and logits, so they stay on AdamW
# (NVIDIA keeps its output heads on AdamW for the same reason).
_HEAD_OUTPUT_SUFFIXES = (
    "predictor.output_layer.weight",
    "predictor.mean_layer.weight",
    "predictor.factor_layer.weight",
    "predictor.diagonal_layer.weight",
    "predictor.logits_layer.weight",
)

# Zero-initialised layers designed so that a fresh model equals the model
# without them (layer-wise injection, the intervened-flag embedding, scale
# conditioning, the reg_axis flag). Newton-Schulz maps any non-zero gradient
# to singular values ~1, so on Muon they would leave zero with a full-size
# step instead of ramping up smoothly; they stay on AdamW by default.
_ZERO_INIT_GATE_FRAGMENTS = (
    ".inject_sample.",
    ".inject_node.",
    ".inject_var.",
    ".context_intervened.",
    ".scale_embedding.",
    ".flag_embed.",
)


def zeropower_via_newtonschulz5(
    G: Tensor,
    steps: int = NS_STEPS,
    eps: float = NS_EPS,
    coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Approximate the orthogonal polar factor U V^T of G = U S V^T with the
    quintic Newton-Schulz iteration of Muon.

    G is [rows, columns] or a batch [B, rows, columns] (orthogonalised
    independently). The iteration runs in `dtype`; by default bfloat16 on
    CUDA (tensor-core matmuls, as torch.optim.Muon and NVIDIA's BatchedMuon,
    which use bfloat16 on every device) and float32 on CPU (CPU is only used
    in tests, where the extra precision is free). Returns G's dtype and
    shape. The singular values of the result lie roughly in [0.7, 1.2], not
    exactly 1.
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"Newton-Schulz needs a 2D or 3D tensor, got {G.shape}")
    a, b, c = coefficients
    if dtype is None:
        dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT.contiguous()
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    fused_mm = torch.baddbmm if X.ndim == 3 else torch.addmm
    for _ in range(steps):
        A = X @ X.mT
        B = fused_mm(A, A, A, beta=b, alpha=c)
        X = fused_mm(X, B, X, beta=a)
    if transposed:
        X = X.mT
    return X.to(
        dtype=G.dtype, memory_format=torch.contiguous_format
    ).contiguous()


class MuonWithAuxAdam(torch.optim.Optimizer):
    """One optimizer combining Muon (`use_muon=True` groups) and decoupled
    AdamW (`use_muon=False` groups).

    Muon group keys (defaults as torch.optim.Muon):
        lr, momentum (0.95), nesterov (True), ns_steps (5),
        weight_decay (0.01), adjust_lr_fn ("match_rms_adamw").

    AdamW group keys (defaults as torch.optim.AdamW):
        lr, betas ((0.9, 0.999)), eps (1e-8), weight_decay (0.01).

    State per parameter: Muon "momentum_buffer"; AdamW "step", "exp_avg",
    "exp_avg_sq".
    """

    def __init__(self, param_groups: Iterable[dict[str, Any]]):
        groups = []
        for g in param_groups:
            g = dict(g)
            if "use_muon" not in g:
                raise ValueError("Every param group must set 'use_muon'")
            g["params"] = list(g["params"])
            if g["use_muon"]:
                g.setdefault("lr", 3e-4)
                g.setdefault("momentum", 0.95)
                g.setdefault("nesterov", True)
                g.setdefault("ns_steps", NS_STEPS)
                g.setdefault("weight_decay", 0.01)
                g.setdefault("adjust_lr_fn", "match_rms_adamw")
                if g["adjust_lr_fn"] not in ("original", "match_rms_adamw"):
                    raise ValueError(f"Unknown adjust_lr_fn {g['adjust_lr_fn']!r}")
                for p in g["params"]:
                    if p.ndim != 2:
                        raise ValueError(
                            f"Muon groups take 2D tensors only, got {tuple(p.shape)}"
                        )
            else:
                g.setdefault("lr", 3e-4)
                g.setdefault("betas", (0.9, 0.999))
                g.setdefault("eps", 1e-8)
                g.setdefault("weight_decay", 0.01)
            g.setdefault("initial_lr", float(g["lr"]))
            groups.append(g)
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group)
            else:
                self._step_adamw_group(group)
        return loss

    @staticmethod
    def _muon_scale(group: dict[str, Any], rows: int, columns: int) -> float:
        if group["adjust_lr_fn"] == "match_rms_adamw":
            return 0.2 * math.sqrt(max(rows, columns))
        return math.sqrt(max(1.0, rows / columns))  # "original" (Keller)

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        wd = float(group["weight_decay"])
        # Equal-shaped matrices share one batched Newton-Schulz call.
        batches: dict[tuple, list[tuple[Tensor, Tensor, Tensor]]] = defaultdict(
            list
        )
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            key = (tuple(p.shape), p.device, p.dtype)
            batches[key].append((p, p.grad, state["momentum_buffer"]))

        for (shape, _, _), entries in batches.items():
            params, grads, bufs = map(list, zip(*entries))
            torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
            # Out-of-place: neither the gradients nor the buffers are aliased.
            updates = (
                torch._foreach_lerp(grads, bufs, momentum)
                if group["nesterov"]
                else bufs
            )
            orth = zeropower_via_newtonschulz5(
                torch.stack(updates), steps=int(group["ns_steps"])
            )
            scale = self._muon_scale(group, shape[0], shape[1])
            if wd != 0.0 and lr != 0.0:
                torch._foreach_mul_(params, 1.0 - lr * wd)
            torch._foreach_add_(params, list(orth.unbind(0)), alpha=-lr * scale)

    def _step_adamw_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        buckets: dict[
            tuple[torch.device, torch.dtype],
            list[tuple[Tensor, Tensor, Tensor, Tensor, int]],
        ] = defaultdict(list)
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] = int(state["step"]) + 1
            buckets[(p.device, p.dtype)].append(
                (p, p.grad, state["exp_avg"], state["exp_avg_sq"], state["step"])
            )
        for entries in buckets.values():
            params, grads, exp_avgs, exp_avg_sqs, steps = map(list, zip(*entries))
            torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
            if wd != 0.0 and lr != 0.0:
                torch._foreach_mul_(params, 1.0 - lr * wd)
            denoms = torch._foreach_sqrt(exp_avg_sqs)
            if len(set(steps)) == 1:
                s = steps[0]
                bc2_sqrt: float | list[float] = math.sqrt(1.0 - beta2**s)
                step_sizes: float | list[float] = -lr / (1.0 - beta1**s)
            else:
                bc2_sqrt = [math.sqrt(1.0 - beta2**s) for s in steps]
                step_sizes = [-lr / (1.0 - beta1**s) for s in steps]
            torch._foreach_div_(denoms, bc2_sqrt)
            torch._foreach_add_(denoms, eps)
            torch._foreach_addcdiv_(params, exp_avgs, denoms, step_sizes)


def _is_head_output(name: str) -> bool:
    return any(
        name == suffix or name.endswith("." + suffix)
        for suffix in _HEAD_OUTPUT_SUFFIXES
    )


def _is_zero_init_gate(name: str) -> bool:
    return any(fragment in name for fragment in _ZERO_INIT_GATE_FRAGMENTS)


def partition_muon_parameters(
    model: nn.Module,
    *,
    min_muon_dim: int = 16,
    muon_zero_init_gates: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split the trainable parameters into three disjoint lists:

    - `muon`: weights of `nn.Linear` modules with min(shape) >= min_muon_dim
      (attention q/k/v/out, feed-forward, hidden MLP layers), except the
      prediction-head output layers and, by default, the zero-initialised
      gates.
    - `adamw_decay`: the other `nn.Linear` weights (rank-1/2 scalar input
      projections, head output layers, zero-initialised gates).
    - `adamw_nodecay`: 1D parameters (biases, LayerNorm weights, 1D tokens)
      and non-Linear tensors (`nn.Embedding`, learned query sets `q_mem`,
      `nn.MultiheadAttention.in_proj_weight`).

    Compared with NVIDIA's partition (every Linear weight on Muon except
    label projections, output heads and log-scales), this one also keeps
    scalar input projections and zero-initialised gates on AdamW, following
    Keller Jordan's guidance that embeddings / first layers use AdamW.
    """
    modules = dict(model.named_modules())
    muon: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_nodecay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        owner = modules[name.rpartition(".")[0]]
        is_linear_weight = (
            isinstance(owner, nn.Linear)
            and param is owner.weight
            and param.ndim == 2
        )
        if (
            is_linear_weight
            and min(param.shape) >= min_muon_dim
            and not _is_head_output(name)
            and (muon_zero_init_gates or not _is_zero_init_gate(name))
        ):
            muon.append(param)
        elif is_linear_weight:
            adamw_decay.append(param)
        else:
            adamw_nodecay.append(param)
    total = len({id(p) for p in model.parameters() if p.requires_grad})
    assigned = len(muon) + len(adamw_decay) + len(adamw_nodecay)
    if assigned != total:
        raise AssertionError(
            f"Parameter partition mismatch: assigned {assigned} of {total}"
        )
    return muon, adamw_decay, adamw_nodecay


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "adam",
    learning_rate: float = 5e-4,
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    weight_decay: float | None = None,
    adam_betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.Optimizer:
    """Adam, AdamW or Muon+AdamW for `model`.

    - "adam": torch.optim.Adam on every parameter (weight decay 0 by default),
      exactly the optimiser used before this option existed.
    - "adamw": torch.optim.AdamW, weight decay (default 0.01) on Linear
      weights only.
    - "muon": `MuonWithAuxAdam`. `muon_lr` defaults to `learning_rate`: with
      the match_rms_adamw scaling both optimisers want the same learning rate
      (as in NVIDIA structured-data-models).

    Every param group records `initial_lr` and `name`, so `CosineLRCallback`
    and `LRSchedulerCallback` scale each group by the same factor.
    """
    name = optimizer_name.lower()
    if name not in OPTIMIZER_CHOICES:
        raise ValueError(
            f"Unknown optimizer {optimizer_name!r}; choose from {OPTIMIZER_CHOICES}"
        )
    if name == "adam":
        wd = 0.0 if weight_decay is None else float(weight_decay)
        return torch.optim.Adam(
            [
                {
                    "params": [p for p in model.parameters() if p.requires_grad],
                    "lr": learning_rate,
                    "initial_lr": float(learning_rate),
                    "weight_decay": wd,
                    "name": "adam",
                }
            ],
            betas=adam_betas,
        )

    wd = 0.01 if weight_decay is None else float(weight_decay)
    muon_params, adamw_decay, adamw_nodecay = partition_muon_parameters(model)

    def adam_group(params, decay, group_name, **extra):
        return {
            "params": params,
            "lr": learning_rate,
            "initial_lr": float(learning_rate),
            "weight_decay": decay,
            "name": group_name,
            **extra,
        }

    if name == "adamw":
        groups = [
            g
            for g in (
                adam_group(muon_params + adamw_decay, wd, "adamw"),
                adam_group(adamw_nodecay, 0.0, "adamw_nodecay"),
            )
            if g["params"]
        ]
        return torch.optim.AdamW(groups, betas=adam_betas)

    resolved_muon_lr = float(learning_rate if muon_lr is None else muon_lr)
    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "lr": resolved_muon_lr,
                "initial_lr": resolved_muon_lr,
                "momentum": float(muon_momentum),
                "nesterov": True,
                "ns_steps": NS_STEPS,
                "weight_decay": wd,
                "adjust_lr_fn": "match_rms_adamw",
                "name": "muon",
            }
        )
    for params, decay, group_name in (
        (adamw_decay, wd, "adamw"),
        (adamw_nodecay, 0.0, "adamw_nodecay"),
    ):
        if params:
            groups.append(
                adam_group(
                    params, decay, group_name,
                    use_muon=False, betas=adam_betas, eps=1e-8,
                )
            )  # fmt: skip
    n_muon = sum(p.numel() for p in muon_params)
    n_adam = sum(p.numel() for p in adamw_decay + adamw_nodecay)
    total = max(1, n_muon + n_adam)
    print(
        f"Optimizer muon+adamw: Muon {len(muon_params)} tensors "
        f"({n_muon:,} params, {100.0 * n_muon / total:.1f}%, "
        f"lr={resolved_muon_lr:g}), AdamW "
        f"{len(adamw_decay) + len(adamw_nodecay)} tensors ({n_adam:,} params, "
        f"{100.0 * n_adam / total:.1f}%, lr={learning_rate:g}), "
        f"weight_decay={wd:g}"
    )
    return MuonWithAuxAdam(groups)
