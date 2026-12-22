# ------------------------------------------------------------------------------
# This code is adapted from:
# https://github.com/cambridge-mlg/tnp/blob/main/tnp/networks/attention.py
# Original license: MIT
#
# Modifications:
# - Removal of unused classes
# ------------------------------------------------------------------------------

from abc import ABC
from typing import Optional

import einops
import torch
from torch import nn

# CUDA FlashAttention-2 puts the batch dimension into gridDim.y, whose hardware
# limit is 65,535. Node attention flattens (B * G * num_samples) into the batch
# dimension, which easily exceeds 65,535; chunking keeps every launch well below
# the limit while staying on FlashAttention with identical forward & backward.
_SDPA_MAX_BATCH = 32768


def _chunked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    m = q.shape[0]
    if m <= _SDPA_MAX_BATCH:
        return nn.functional.scaled_dot_product_attention(  # pylint: disable=not-callable
            q, k, v, attn_mask=attn_mask, scale=scale
        )
    chunks = []
    for start in range(0, m, _SDPA_MAX_BATCH):
        end = start + _SDPA_MAX_BATCH
        mask_chunk = None if attn_mask is None else attn_mask[start:end]
        chunks.append(
            nn.functional.scaled_dot_product_attention(  # pylint: disable=not-callable
                q[start:end],
                k[start:end],
                v[start:end],
                attn_mask=mask_chunk,
                scale=scale,
            )
        )
    return torch.cat(chunks, dim=0)


class BaseMultiHeadAttention(nn.Module, ABC):
    def __init__(
        self,
        qk_dim: int,
        v_dim: int,
        num_heads: int,
        head_dim: int,
        p_dropout: float = 0.0,
        linear: bool = False,
        qk_norm: bool = False,
    ):
        super().__init__()

        self.qk_dim = qk_dim
        self.v_dim = v_dim
        self.num_heads = num_heads
        self.scale = head_dim**-0.5

        inner_dim = head_dim * num_heads
        project_out = not (num_heads == 1 and head_dim == v_dim)

        self.to_q = nn.Linear(qk_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(qk_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(v_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else None
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else None
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, v_dim), nn.Dropout(p_dropout))
            if project_out
            else nn.Identity()
        )

        self.linear = linear

    def propagate(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.to_q(xq)
        k = self.to_k(xk)
        v = self.to_v(xv)

        q, k, v = map(
            lambda x: einops.rearrange(
                x, "m n (h d) -> m h n d", h=self.num_heads
            ),
            (q, k, v),
        )
        if self.q_norm is not None:
            # Run RMSNorm in weight dtype (FP32 under BF16 autocast) so fused
            # RMSNorm dispatches cleanly, then cast back to v.dtype for FlashAttention.
            q = self.q_norm(q.to(self.q_norm.weight.dtype)).to(v.dtype)
            k = self.k_norm(k.to(self.k_norm.weight.dtype)).to(v.dtype)

        if mask is not None:
            if mask.is_floating_point() and mask.dtype != q.dtype:
                mask = mask.to(q.dtype)
            if mask.ndim == 2:
                mask = einops.repeat(
                    mask, "n1 n2 -> m h n1 n2", m=q.shape[0], h=self.num_heads
                )
            elif mask.ndim == 3:
                mask = einops.repeat(
                    mask, "m n1 n2 -> m h n1 n2", h=self.num_heads
                )
            else:
                raise ValueError(
                    f"Expected mask to be 2D or 3D (got shape {mask.shape} with ndim={mask.ndim})"
                )

        if self.linear:
            out = linear_attention(q, k, v, attn_mask=mask, scale=self.scale)
        else:
            out = _chunked_sdpa(q, k, v, attn_mask=mask, scale=self.scale)

        out = einops.rearrange(out, "m h n d -> m n (h d)")
        out = self.to_out(out)
        return out


class MultiHeadAttention(BaseMultiHeadAttention):
    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        return super().propagate(xq, xk, xv, mask)


class MultiHeadSelfAttention(BaseMultiHeadAttention):
    def __init__(
        self,
        *,
        embed_dim: int,
        **kwargs,
    ):
        super().__init__(qk_dim=embed_dim, v_dim=embed_dim, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return super().propagate(x, x, x, mask)


class MultiHeadCrossAttention(BaseMultiHeadAttention):
    def __init__(
        self,
        *,
        embed_dim: int,
        **kwargs,
    ):
        super().__init__(qk_dim=embed_dim, v_dim=embed_dim, **kwargs)

    def forward(
        self,
        xq: torch.Tensor,
        xkv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        return super().propagate(xq, xkv, xkv, mask)


def linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    scale: float = 1.0,
):
    if attn_mask is not None:
        # TODO: What is going on here.
        raise NotImplementedError("Not implemented yet.")

    q = q.softmax(dim=-1)
    k = k.softmax(dim=-1)
    q = q * scale

    kv = k.transpose(-1, -2) @ v
    out = q @ kv
    return out
