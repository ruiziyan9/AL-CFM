"""Layer-wise intervention encoding (intervention_encoding: layerwise, default).

Extends R1 by re-injecting the intervention flag signal before every sample-
and node-attention block of the transformer stack. With
`share_intervention_encoder=True` (the default), the injection reuses R1's
`context_intervened` MLP output; with `False`, it builds a separate `flag_code`
MLP.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from CITNP.models.causaltransformercomponents import CausalInfTransformerEncoder
from CITNP.models.encoders.base import OutcomeFreeEmbeddingMixin
from CITNP.models.encoders.r1 import (
    MixedCausalInfEncoder,
    MixedContextModel,
    MixedContextMoGModel,
)
from CITNP.models.heads.joint import JointPredictionHeadMixin
from CITNP.models.nncomponents import build_mlp
from CITNP.utils.utils import (
    reshape_back_node_attention,
    reshape_back_sample_attention,
    reshape_for_node_attention,
    reshape_for_sample_attention,
)

# Parameters that R1 (embedding-only flag) checkpoints do not have.
LAYERWISE_PARAM_PREFIXES = ("encoder.flag_code.", "encoder.encoder.inject_")
LAYERWISE_CONFIG_KEYS = ("share_intervention_encoder",)


class InjectedCausalInfTransformerEncoder(CausalInfTransformerEncoder):
    """Upstream transformer stack plus layer-wise re-injection of the flag.

    Before every sample-attention block and every node-attention block, the
    flag code (zero on non-intervened cells and on target rows) is added to
    the residual stream through its own bias-free zero-initialised Linear map:

        src <- src + inject_sample[l](flag_code)   (before sample attention)
        src <- src + inject_node[l](flag_code)     (before node attention)
    """

    def __init__(
        self,
        sample_layers: nn.ModuleList,
        node_layers: nn.ModuleList,
        d_model: int,
        sample_attn_mode: str = "MHSA",
    ) -> None:
        super().__init__(
            sample_layers=sample_layers,
            node_layers=node_layers,
            sample_attn_mode=sample_attn_mode,
        )
        n_blocks = len(self.iterator)
        self.inject_sample = nn.ModuleList(
            nn.Linear(d_model, d_model, bias=False) for _ in range(n_blocks)
        )
        self.inject_node = nn.ModuleList(
            nn.Linear(d_model, d_model, bias=False) for _ in range(n_blocks - 1)
        )
        for lin in (*self.inject_sample, *self.inject_node):
            nn.init.zeros_(lin.weight)

    def forward(  # type: ignore[override]
        self,
        src: Tensor,
        sample_mask: Tensor,
        num_target: int,
        variable_mask: Optional[Tensor] = None,
        is_causal: bool = False,
        flag_code: Optional[Tensor] = None,
    ) -> Tensor:
        batch_size, num_samples, num_nodes, d_model = src.size()

        for i, (sample_layer, node_layer) in enumerate(self.iterator):
            if flag_code is not None:
                src = src + self.inject_sample[i](flag_code)

            src = reshape_for_sample_attention(
                src, batch_size, num_samples, num_nodes, d_model
            )
            if self.sample_attn_mode == "MHSA":
                src = sample_layer(src, mask=sample_mask)
            elif self.sample_attn_mode == "MHCA":
                ctxt_src = src[:, :-num_target, :]
                tgt_src = src[:, -num_target:, :]
                ctxt_src = sample_layer[0](ctxt_src)
                tgt_src = sample_layer[1](tgt_src, ctxt_src)
                src = torch.cat([ctxt_src, tgt_src], dim=1)
            src = reshape_back_sample_attention(
                src, batch_size, num_samples, num_nodes, d_model
            )

            if flag_code is not None and i < len(self.inject_node):
                src = src + self.inject_node[i](flag_code)

            src = reshape_for_node_attention(
                src, batch_size, num_samples, num_nodes, d_model
            )
            src = node_layer(src, mask=None)
            src = reshape_back_node_attention(
                src, batch_size, num_samples, num_nodes, d_model
            )
        return src


class LayerwiseMixedCausalInfEncoder(MixedCausalInfEncoder):
    """MixedCausalInfEncoder whose flag signal is re-injected at every block."""

    def __init__(self, share_intervention_encoder: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.share_intervention_encoder = bool(share_intervention_encoder)
        d_model = kwargs["d_model"]
        if not self.share_intervention_encoder:
            self.flag_code = build_mlp(
                dim_in=1,
                dim_hid=d_model,
                dim_out=d_model,
                depth=kwargs.get("emb_depth", 1),
            )
        old = self.encoder
        self.encoder = InjectedCausalInfTransformerEncoder(
            sample_layers=old.sample_layers,
            node_layers=old.node_layers,
            d_model=d_model,
            sample_attn_mode=old.sample_attn_mode,
        )

    def _extra_encoder_inputs(
        self, context_data, context_int_mask, full_data, intervened_code=None
    ):
        if context_int_mask is None:
            return {}
        if self.share_intervention_encoder:
            code = intervened_code
        else:
            flag = context_int_mask.unsqueeze(-1).to(full_data.dtype)
            code = flag * self.flag_code(context_data)
        pad = code.new_zeros(
            code.shape[0], full_data.shape[1] - code.shape[1], *code.shape[2:]
        )
        return {"flag_code": torch.cat([code, pad], dim=1)}


class JointLayerwiseMixedCausalInfEncoder(
    OutcomeFreeEmbeddingMixin, LayerwiseMixedCausalInfEncoder
):
    """LayerwiseMixedCausalInfEncoder without the outcome role (joint head)."""


def _layerwise_encoder_kwargs(config) -> dict:
    return {
        "share_intervention_encoder": bool(
            getattr(config, "share_intervention_encoder", True)
        )
    }


class LayerwiseMixedContextModel(MixedContextModel):
    """Gaussian-predictive model with layer-wise flag re-injection."""

    encoder_cls = LayerwiseMixedCausalInfEncoder

    def _extra_encoder_kwargs(self, config) -> dict:
        return _layerwise_encoder_kwargs(config)


class LayerwiseMixedContextMoGModel(MixedContextMoGModel):
    """Mixture-of-Gaussians model with layer-wise flag re-injection."""

    encoder_cls = LayerwiseMixedCausalInfEncoder

    def _extra_encoder_kwargs(self, config) -> dict:
        return _layerwise_encoder_kwargs(config)


class JointLayerwiseMixedContextMoGModel(
    JointPredictionHeadMixin, LayerwiseMixedContextMoGModel
):
    """Layer-wise encoding with the joint prediction head."""

    encoder_cls = JointLayerwiseMixedCausalInfEncoder
