"""R1 intervention encoding (intervention_encoding: r1).

Adds a zero-initialised per-cell `context_intervened` MLP embedding on context
cells where `context_int_mask` is True. With an all-False mask, or at step 0,
the encoder is identical to upstream MACE-TNP.
"""

from typing import Optional

import torch.nn as nn
from torch import Tensor

from CITNP.models.causalinferencemodel import (
    CausalInferenceModel,
    MoGCausalInferenceModel,
)
from CITNP.models.causaltransformercomponents import CausalInfEncoder
from CITNP.models.encoders.base import (
    OutcomeFreeEmbeddingMixin,
    _MixedContextMixin,
)
from CITNP.models.heads.joint import JointPredictionHeadMixin
from CITNP.models.nncomponents import build_mlp
from CITNP.models.scale_conditioning import (
    ScaleConditioning,
    check_scale_conditioning,
)

# Parameters that upstream checkpoints do not have.
NEW_PARAM_PREFIX = "encoder.context_intervened."


class MixedCausalInfEncoder(CausalInfEncoder):
    """CausalInfEncoder plus an embedding for intervened context cells.

    `context_intervened` is added to the role-based context embedding on every
    cell with context_int_mask True. Its last Linear layer starts at zero, so
    the encoder starts out identical to upstream.
    """

    def __init__(
        self,
        d_model,
        dim_feedforward,
        nhead,
        num_layers,
        num_nodes,
        device,
        dtype,
        emb_depth: int = 1,
        dropout: Optional[float] = 0.0,
        sample_attn_mode: str = "MHSA",
        linear_attention: bool = False,
        scale_conditioning: str = "none",
        qk_norm: bool = False,
    ):
        super().__init__(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            nhead=nhead,
            num_layers=num_layers,
            num_nodes=num_nodes,
            device=device,
            dtype=dtype,
            emb_depth=emb_depth,
            dropout=dropout,
            sample_attn_mode=sample_attn_mode,
            linear_attention=linear_attention,
            qk_norm=qk_norm,
        )
        self.context_intervened = build_mlp(
            dim_in=1, dim_hid=d_model, dim_out=d_model, depth=emb_depth
        )
        last = [
            m
            for m in self.context_intervened.modules()
            if isinstance(m, nn.Linear)
        ][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        # Created last, so the random init of every other parameter is the same
        # with and without scale conditioning.
        self.scale_conditioning = check_scale_conditioning(scale_conditioning)
        if self.scale_conditioning == "stats":
            self.scale_embedding = ScaleConditioning(d_model, emb_depth)

    def encode(
        self,
        context_data: Tensor,
        target_data: Tensor,
        outcome_indices: Tensor,
        intervention_indices: Tensor,
        target_train_data: Optional[Tensor] = None,
        variable_mask: Optional[Tensor] = None,
        context_int_mask: Optional[Tensor] = None,
        context_scale: Optional[Tensor] = None,
    ):
        """Upstream CausalInfEncoder.encode plus `context_intervened` on
        intervened cells and optional `context_scale`."""
        context_embed = self.embed(
            data=context_data,
            outcome_indices=outcome_indices,
            intervention_indices=intervention_indices,
            context=True,
        )
        intervened_code = None
        if context_int_mask is not None:
            # [B, Nc, D, 1]
            flag = context_int_mask.unsqueeze(-1).to(context_embed.dtype)
            intervened_code = flag * self.context_intervened(context_data)
            context_embed = context_embed + intervened_code
        target_embed = self.embed(
            data=target_data,
            outcome_indices=outcome_indices,
            intervention_indices=intervention_indices,
            context=False,
        )
        if target_train_data is not None:
            target_train_embed = self.embed(
                data=target_train_data,
                outcome_indices=outcome_indices,
                intervention_indices=intervention_indices,
                context=False,
            )
        else:
            target_train_embed = None

        full_data = self.create_input(
            context_embed, target_embed, target_train_embed
        )
        if self.scale_conditioning == "stats":
            if context_scale is None:
                raise ValueError("scale_conditioning=stats needs context_scale")
            full_data = self.scale_embedding.add_to(full_data, context_scale)
        sample_mask, num_target = self.create_sample_mask(
            context_embed, target_embed, target_train_embed
        )
        representation = self.encoder(
            full_data,
            sample_mask=sample_mask,
            num_target=num_target,
            variable_mask=variable_mask,
            **self._extra_encoder_inputs(
                context_data, context_int_mask, full_data, intervened_code
            ),
        )
        return representation, num_target

    def _extra_encoder_inputs(
        self,
        context_data: Tensor,
        context_int_mask: Optional[Tensor],
        full_data: Tensor,
        intervened_code: Optional[Tensor] = None,
    ) -> dict:
        """Extra keyword inputs for the transformer stack; none for R1."""
        return {}


class JointMixedCausalInfEncoder(
    OutcomeFreeEmbeddingMixin, MixedCausalInfEncoder
):
    """MixedCausalInfEncoder without the outcome role (joint prediction head)."""


class _R1Mixin(_MixedContextMixin):
    encoder_cls = MixedCausalInfEncoder


class MixedContextModel(_R1Mixin, CausalInferenceModel):
    """Gaussian-predictive mixed-context model (R1 encoding, CNP loss)."""


class MixedContextMoGModel(_R1Mixin, MoGCausalInferenceModel):
    """Mixture-of-Gaussians mixed-context model (R1 encoding)."""


class JointMixedContextMoGModel(JointPredictionHeadMixin, MixedContextMoGModel):
    """R1 encoding with the joint prediction head."""

    encoder_cls = JointMixedCausalInfEncoder
