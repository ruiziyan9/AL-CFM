"""Shared base mixins for all intervention encoders.

- `OutcomeFreeEmbeddingMixin`: encoder-side companion to the joint prediction
  head (no variable receives the outcome role; `context_outcome` and
  `target_outcome` stay instantiated so encoder state-dict keys match marginal
  checkpoints).
- `_MixedContextMixin`: shared forward / `_encode_query_tokens` shell for
  encoders built on upstream `CausalInfEncoder` (`r1`, `layerwise`,
  `extra_node`).
"""

from typing import TYPE_CHECKING, Optional

import torch

from CITNP.models.causaltransformercomponents import CausalInfEncoder
from CITNP.models.heads.marginal import MarginalPredictionHeadMixin
from CITNP.models.scale_conditioning import check_scale_conditioning

if TYPE_CHECKING:
    _EncoderMixinBase = CausalInfEncoder
else:
    _EncoderMixinBase = object


class OutcomeFreeEmbeddingMixin(_EncoderMixinBase):
    """`CausalInfEncoder.embed` without the outcome role: every
    non-intervened node, in context and query rows, is embedded with the
    variable-role network; the intervened node with the intervention-role
    network. The outcome networks (`context_outcome`, `target_outcome`) stay
    in the module, unused, so encoder parameter names match marginal
    checkpoints (the computation does not).

    Must come first in the bases of an outcome-free encoder class.
    """

    def embed(self, data, outcome_indices, intervention_indices, context=True):
        """
        Args:
        -----
        - data: [batch_size, num_samples, num_nodes, 1].
        - outcome_indices: ignored ([batch_size] or None).
        - intervention_indices: [batch_size] long.

        Returns:
        --------
        embedding: [batch_size, num_samples, num_nodes, d_model].
        """
        if context:
            var_emb = self.context_variable(data)
            int_emb = self.context_intervention(data)
        else:
            var_emb = self.target_variable(data)
            int_emb = self.target_intervention(data)
        batch_idx = torch.arange(data.shape[0], device=data.device)
        mask_int = torch.zeros_like(var_emb)
        mask_int[batch_idx[:, None], :, intervention_indices[:, None], :] = 1.0
        return var_emb * (1 - mask_int) + int_emb * mask_int


class _MixedContextMixin(MarginalPredictionHeadMixin):
    """Swaps in `self.encoder_cls` and forwards `context_int_mask` /
    `context_scale` to it.

    Must come first in the bases, so its __init__ / forward wrap the upstream
    model's (predictor and loss come from the upstream class). The forward
    pass is `_encode_query_tokens` followed by the prediction head
    (`_predict_from_query_tokens`, marginal unless a joint mixin precedes).
    """

    encoder_cls: type[CausalInfEncoder] = CausalInfEncoder

    def __init__(self, config):
        super().__init__(config)  # type: ignore[call-arg]
        self.scale_conditioning = check_scale_conditioning(
            getattr(config, "scale_conditioning", "none")
        )
        self.encoder = self.encoder_cls(
            d_model=self.d_model,
            emb_depth=self.emb_depth,
            dim_feedforward=self.dim_feedforward,
            nhead=self.nhead,
            dropout=self.dropout,
            num_layers=self.num_layers_encoder,
            num_nodes=self.num_nodes,
            device=self.device,
            dtype=self.dtype,
            sample_attn_mode=self.sample_attn_mode,
            linear_attention=self.linear_attention,
            scale_conditioning=self.scale_conditioning,
            qk_norm=self.qk_norm,
            **self._extra_encoder_kwargs(config),
        )

    def _extra_encoder_kwargs(self, config) -> dict:
        """Encoder-specific constructor arguments; none by default."""
        return {}

    def forward(  # type: ignore[override]
        self,
        context_data: torch.Tensor,
        target_data: torch.Tensor,
        intervention_index: torch.Tensor,
        outcome_index: Optional[torch.Tensor] = None,
        context_int_mask: Optional[torch.Tensor] = None,
        variable_mask: Optional[torch.Tensor] = None,
        context_scale: Optional[torch.Tensor] = None,
    ):
        """CausalInferenceModel.forward, plus context_int_mask & context_scale.

        Shapes: context_data [B, Nc, D, 1], target_data [B, Nq, D, 1],
        intervention_index / outcome_index [B] (long), context_int_mask
        [B, Nc, D] (bool), context_scale [B, D, 2]. outcome_index may be None
        only for joint models.
        """
        query_tokens = self._encode_query_tokens(
            context_data=context_data,
            target_data=target_data,
            intervention_index=intervention_index,
            outcome_index=outcome_index,
            context_int_mask=context_int_mask,
            variable_mask=variable_mask,
            context_scale=context_scale,
        )
        return self._predict_from_query_tokens(
            query_tokens, intervention_index, outcome_index
        )

    def _encode_query_tokens(
        self,
        context_data: torch.Tensor,
        target_data: torch.Tensor,
        intervention_index: torch.Tensor,
        outcome_index: Optional[torch.Tensor],
        context_int_mask: Optional[torch.Tensor],
        variable_mask: Optional[torch.Tensor],
        context_scale: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The encoder half of `forward`: query tokens [B, Nq, D, d_model]."""
        if self.scale_conditioning == "stats" and context_scale is None:
            raise ValueError("scale_conditioning=stats needs context_scale")
        masked_target_data = self._mask_target_data(
            target_data=target_data, intervention_index=intervention_index
        )
        rep, num_trgt = self.encoder.encode(
            context_data=context_data,
            target_data=masked_target_data,
            target_train_data=None,
            outcome_indices=(
                intervention_index if outcome_index is None else outcome_index
            ),
            intervention_indices=intervention_index,
            variable_mask=variable_mask,
            context_int_mask=context_int_mask,
            context_scale=context_scale,
        )
        return rep[:, -num_trgt:]
