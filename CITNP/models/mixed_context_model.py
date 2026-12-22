"""
Mixed-context MACE-TNP (design R1).

The model predicts p(X_Y | do(X_T = t), C) where the context C mixes
observational rows and rows from interventional experiments. Each question
(T, Y) is exactly one upstream MACE-TNP question: the trainer flattens a task's
question groups into the batch dimension and calls this model with per-element
`intervention_index` / `outcome_index`, exactly like upstream.

The only addition to upstream is an intervened-flag embedding on context cells
that were set by an experiment (`context_int_mask`). Its last layer is
zero-initialised, so with an all-False mask, or before training, the model is
exactly upstream MACE-TNP and upstream checkpoints load directly
(`load_upstream_checkpoint`).

`LayerwiseMixedContext{,MoG}Model` additionally re-injects the flag signal
before every attention block of the encoder (see
`LayerwiseMixedCausalInfEncoder`). Its new layers are zero-initialised too, so
it starts out identical to the R1 model and R1 checkpoints load directly
(`load_r1_checkpoint`).

`ExtraNodeMixedContext{,MoG}Model` encode interventions differently: no per-cell
flag, but one extra node position per row that carries the row's intervention
set (see `ExtraNodeMixedCausalInfEncoder`). It has none of the R1 or
layer-wise parameters, adds variable-index embeddings and a metadata-type
embedding, and drops the extra position before the prediction head. Its new
parameters are not zero-initialised, so it does not reproduce upstream at
initialisation.

The regime-axis encodings live in their own packages and are only registered
here: `reg_axis` (CITNP/models/regime_axis) and `reg_axis_full`
(CITNP/models/regime_axis_full).

Default method: `layerwise` with the shared flag network
(share_intervention_encoder: true). R1 stays fully supported.

Prediction heads (CITNP/models/prediction_heads.py). Every family's forward
is `_encode_query_tokens` (query tokens [B, Nq, D, d_model]) followed by
`_predict_from_query_tokens`. The marginal head (default) reads the outcome
token. The joint head (`prediction_head: joint`, the Joint* classes, one per
encoding in `JOINT_INTERVENTION_ENCODINGS`) predicts
p(X_{-T} | do(X_T = t), context) for every query row as a mixture of
multivariate Gaussians with low-rank-plus-diagonal covariances, from the
tokens of all variables, and embeds no variable with the outcome role.
`resolve_model_class` maps (intervention_encoding, model_class,
prediction_head) to the class for both training and evaluation.
"""

from os import PathLike
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from CITNP.models.causalinferencemodel import (
    CausalInferenceModel,
    MoGCausalInferenceModel,
)
from CITNP.models.causaltransformercomponents import (
    CausalInfEncoder,
    CausalInfTransformerEncoder,
)
from CITNP.models.extra_node_encoder import (
    ExtraNodeMixedCausalInfEncoder,
    JointExtraNodeMixedCausalInfEncoder,
)
from CITNP.models.nncomponents import build_mlp
from CITNP.models.prediction_heads import (
    PREDICTION_HEADS,
    JointPredictionHeadMixin,
    MarginalPredictionHeadMixin,
    OutcomeFreeEmbeddingMixin,
)
from CITNP.models.regime_axis import (
    JointRegimeAxisMixedContextMoGModel,
    RegimeAxisMixedContextModel,  # noqa: F401  # resolvable as model_class
    RegimeAxisMixedContextMoGModel,
)
from CITNP.models.regime_axis_full import (
    JointRegimeAxisFullMixedContextMoGModel,
    RegimeAxisFullMixedContextModel,  # noqa: F401  # resolvable as model_class
    RegimeAxisFullMixedContextMoGModel,
)
from CITNP.models.scale_conditioning import (
    ScaleConditioning,
    check_scale_conditioning,
)
from CITNP.utils.utils import (
    reshape_back_node_attention,
    reshape_back_sample_attention,
    reshape_for_node_attention,
    reshape_for_sample_attention,
)

# Parameters that upstream checkpoints do not have.
NEW_PARAM_PREFIX = "encoder.context_intervened."
# Parameters that R1 (embedding-only flag) checkpoints do not have.
LAYERWISE_PARAM_PREFIXES = ("encoder.flag_code.", "encoder.encoder.inject_")
# Parameters that upstream checkpoints do not have, for the extra-node model.
EXTRA_NODE_PARAM_PREFIXES = (
    "encoder.index_embedding.",
    "encoder.int_meta_embedding",
)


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
        """
        Upstream CausalInfEncoder.encode, verbatim except for the context
        embedding, which adds `context_intervened(x)` on intervened cells.

        Args:
        -----
        - context_int_mask (torch.Tensor, optional): bool [batch_size,
            num_context, num_nodes], True where the context cell was set by an
            intervention. None behaves like an all-False mask (upstream).
        - context_scale (torch.Tensor, optional): [batch_size, num_nodes, 2]
            (log std, mean / std) of each variable; required (and only used)
            when scale_conditioning is "stats".
        """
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

        # shape [batch_size, num_context + num_target, num_nodes, d_model]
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
        # shape [batch_size, num_samples, num_nodes, d_model]
        # Encode the data
        # shape [batch_size, num_samples, num_nodes, d_model]
        representation = self.encoder(
            full_data,
            sample_mask=sample_mask,
            num_target=num_target,
            variable_mask=variable_mask,
            **self._extra_encoder_inputs(
                context_data, context_int_mask, full_data, intervened_code
            ),
        )

        # Compute the summary representation
        # shape [batch_size, num_target, num_nodes, d_model]
        return representation, num_target

    def _extra_encoder_inputs(
        self,
        context_data: Tensor,
        context_int_mask: Optional[Tensor],
        full_data: Tensor,
        intervened_code: Optional[Tensor] = None,
    ) -> dict:
        """Extra keyword inputs for the transformer stack; none for R1.

        intervened_code is the masked `context_intervened` output that was
        added to the context embedding (None without context_int_mask)."""
        return {}


class InjectedCausalInfTransformerEncoder(CausalInfTransformerEncoder):
    """Upstream transformer stack plus layer-wise re-injection of the flag.

    Before every sample-attention block and every node-attention block, the
    flag code (zero on non-intervened cells and on target rows) is added to
    the residual stream through its own Linear map:

        src <- src + inject_sample[l](flag_code)   (before sample attention)
        src <- src + inject_node[l](flag_code)     (before node attention)

    There is no node injection in the last block: after the last sample
    attention, context rows no longer reach the target rows (node attention
    mixes within a row only), so it could never affect the prediction.
    The maps have no bias, so non-intervened cells are never touched, and
    zero-initialised weights, so the stack starts out identical to upstream.
    forward() is upstream's verbatim apart from the two marked additions.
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

    def forward(  # type: ignore[override]  # adds flag_code
        self,
        src: Tensor,
        sample_mask: Tensor,
        num_target: int,
        variable_mask: Optional[Tensor] = None,
        is_causal: bool = False,
        flag_code: Optional[Tensor] = None,
    ) -> Tensor:
        """flag_code: [batch_size, num_samples, num_nodes, d_model], zero on
        every row/cell that is not an intervened context cell. None means
        no injection (upstream behaviour)."""
        batch_size, num_samples, num_nodes, d_model = src.size()

        for i, (sample_layer, node_layer) in enumerate(self.iterator):
            # --- addition 1: re-inject before sample attention ---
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

            # --- addition 2: re-inject before node attention ---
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
    """MixedCausalInfEncoder whose flag signal is re-injected at every block.

    Keeps R1's embedding-level `context_intervened` and adds
    - `flag_code`: an MLP of the context value, applied on intervened cells
      only (default init, so the injection maps get gradient from step 0);
    - the per-block injection maps inside `self.encoder`
      (InjectedCausalInfTransformerEncoder, zero-initialised).
    The upstream attention layers are reused as they are, so their parameter
    names, and therefore R1/upstream checkpoints, are unchanged.

    With share_intervention_encoder=True there is no `flag_code`: the masked
    `context_intervened` output, the same tensor that is added to the context
    embedding, is also the injection code. Both paths then train
    `context_intervened`. Its last layer and the injection maps both start at
    zero, so at step 0 only the embedding path gives it gradient and the
    injection maps get none; they start learning after the first update.
    """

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
            # the embedding's own masked code, not a copy: both paths train it
            code = intervened_code
        else:
            # [B, Nc, D, 1] -> code [B, Nc, D, d_model], zero off intervened cells
            flag = context_int_mask.unsqueeze(-1).to(full_data.dtype)
            code = flag * self.flag_code(context_data)
        # target (and target-train) rows never carry a flag
        pad = code.new_zeros(
            code.shape[0], full_data.shape[1] - code.shape[1], *code.shape[2:]
        )
        return {"flag_code": torch.cat([code, pad], dim=1)}


class JointMixedCausalInfEncoder(
    OutcomeFreeEmbeddingMixin, MixedCausalInfEncoder
):
    """MixedCausalInfEncoder without the outcome role (joint prediction head)."""


class JointLayerwiseMixedCausalInfEncoder(
    OutcomeFreeEmbeddingMixin, LayerwiseMixedCausalInfEncoder
):
    """LayerwiseMixedCausalInfEncoder without the outcome role (joint
    prediction head)."""


class _MixedContextMixin(MarginalPredictionHeadMixin):
    """Swaps in MixedCausalInfEncoder and passes context_int_mask to it.

    Must come first in the bases, so its __init__ / forward wrap the upstream
    model's (predictor and loss come from the upstream class). The forward
    pass is `_encode_query_tokens` followed by the prediction head
    (`_predict_from_query_tokens`, marginal unless a joint mixin precedes).
    """

    encoder_cls: type[CausalInfEncoder] = MixedCausalInfEncoder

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
        """Encoder-specific constructor arguments; none for R1."""
        return {}

    def forward(  # type: ignore[override]  # adds context_int_mask before variable_mask
        self,
        context_data: torch.Tensor,
        target_data: torch.Tensor,
        intervention_index: torch.Tensor,
        outcome_index: Optional[torch.Tensor] = None,
        context_int_mask: Optional[torch.Tensor] = None,
        variable_mask: Optional[torch.Tensor] = None,
        context_scale: Optional[torch.Tensor] = None,
    ):
        """CausalInferenceModel.forward, plus context_int_mask for the encoder.

        Shapes as upstream: context_data [B, Nc, D, 1], target_data
        [B, Nq, D, 1], intervention_index / outcome_index [B] (long),
        context_int_mask [B, Nc, D] (bool). B is the flattened (task, group)
        batch; the model itself knows nothing about groups.

        context_scale [B, D, 2] holds each variable's (log std, mean / std) before
        standardisation. Required when scale_conditioning == "stats", ignored
        when "none".

        outcome_index may be None only for models without an outcome role
        (the joint models); the marginal head raises without it.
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
        """The encoder part of `forward`: the tokens of every variable of
        every query row, [B, Nq, D, d_model]. Arguments as for `forward`;
        without outcome_index the encoder gets intervention_index as its
        outcome_indices (only outcome-free encoders are called that way)."""
        if self.scale_conditioning == "stats" and context_scale is None:
            raise ValueError("scale_conditioning=stats needs context_scale")
        masked_target_data = self._mask_target_data(
            target_data=target_data, intervention_index=intervention_index
        )
        # shape rep: (batch_size, num_context + num_target, num_nodes, d_model)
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


class MixedContextModel(_MixedContextMixin, CausalInferenceModel):
    """Gaussian-predictive mixed-context model (CNP loss)."""


class MixedContextMoGModel(_MixedContextMixin, MoGCausalInferenceModel):
    """Mixture-of-Gaussians mixed-context model (MoG predictor and loss)."""


def _layerwise_encoder_kwargs(config) -> dict:
    # Missing attribute means the shared flag network (the default method);
    # the separate flag_code MLP needs share_intervention_encoder=False.
    return {
        "share_intervention_encoder": bool(
            getattr(config, "share_intervention_encoder", True)
        )
    }


class LayerwiseMixedContextModel(MixedContextModel):
    """MixedContextModel with the flag re-injected before every block."""

    encoder_cls = LayerwiseMixedCausalInfEncoder

    def _extra_encoder_kwargs(self, config) -> dict:
        return _layerwise_encoder_kwargs(config)


class LayerwiseMixedContextMoGModel(MixedContextMoGModel):
    """MixedContextMoGModel with the flag re-injected before every block."""

    encoder_cls = LayerwiseMixedCausalInfEncoder

    def _extra_encoder_kwargs(self, config) -> dict:
        return _layerwise_encoder_kwargs(config)


class ExtraNodeMixedContextModel(_MixedContextMixin, CausalInferenceModel):
    """Gaussian-predictive model with the extra-node intervention encoding."""

    encoder_cls = ExtraNodeMixedCausalInfEncoder


class ExtraNodeMixedContextMoGModel(_MixedContextMixin, MoGCausalInferenceModel):
    """Mixture-of-Gaussians model with the extra-node intervention encoding."""

    encoder_cls = ExtraNodeMixedCausalInfEncoder


# ---------------------------------------------------------------------------
# Joint prediction head (CITNP/models/prediction_heads.py): one class per
# encoding, each the marginal mixture model with the joint head first in the
# bases (so the issubclass checks of the marginal class still hold) and its
# outcome-free encoder. Forgetting `encoder_cls` would silently keep the
# outcome role.
# ---------------------------------------------------------------------------


class JointMixedContextMoGModel(JointPredictionHeadMixin, MixedContextMoGModel):
    """r1 encoding with the joint prediction head."""

    encoder_cls = JointMixedCausalInfEncoder


class JointLayerwiseMixedContextMoGModel(
    JointPredictionHeadMixin, LayerwiseMixedContextMoGModel
):
    """Layer-wise encoding with the joint prediction head."""

    encoder_cls = JointLayerwiseMixedCausalInfEncoder


class JointExtraNodeMixedContextMoGModel(
    JointPredictionHeadMixin, ExtraNodeMixedContextMoGModel
):
    """Extra-node encoding with the joint prediction head. The learned
    variable-index embeddings make the model as a whole not
    node-permutation equivariant and tie it to at most num_nodes variables;
    the head itself stays equivariant."""

    encoder_cls = JointExtraNodeMixedCausalInfEncoder


# ---------------------------------------------------------------------------
# Intervention-encoding switch. The single place that maps a method name to a
# model class: mixed_train.py and evaluation/model_api.py both resolve here.
# ---------------------------------------------------------------------------

DEFAULT_INTERVENTION_ENCODING = "layerwise"
INTERVENTION_ENCODINGS: dict[str, type[CausalInferenceModel]] = {
    "r1": MixedContextMoGModel,
    "layerwise": LayerwiseMixedContextMoGModel,
    "extra_node": ExtraNodeMixedContextMoGModel,
    "reg_axis": RegimeAxisMixedContextMoGModel,
    "reg_axis_full": RegimeAxisFullMixedContextMoGModel,
}


# The joint-head class of every encoding (same keys as INTERVENTION_ENCODINGS).
JOINT_INTERVENTION_ENCODINGS: dict[str, type[CausalInferenceModel]] = {
    "r1": JointMixedContextMoGModel,
    "layerwise": JointLayerwiseMixedContextMoGModel,
    "extra_node": JointExtraNodeMixedContextMoGModel,
    "reg_axis": JointRegimeAxisMixedContextMoGModel,
    "reg_axis_full": JointRegimeAxisFullMixedContextMoGModel,
}


def resolve_model_class(
    intervention_encoding: Optional[str] = None,
    model_class: Optional[str] = None,
    prediction_head: Optional[str] = None,
) -> tuple[type[CausalInferenceModel], str]:
    """Return (model class, encoding name).

    Without prediction_head (or "marginal"):
    - Neither given: the default encoding (layerwise; with the dataclass
      default share_intervention_encoder=True it is the layer-wise model with
      the shared flag network).
    - intervention_encoding only: its registered (mixture-of-Gaussians) class.
    - model_class only (legacy configs): that class from this module; the
      returned name is its encoding if registered, else the class name.
    - Both: allowed only if they agree.

    prediction_head ("marginal" | "joint"), in this order:
    - model_class none, "joint": the joint class of the resolved encoding
      (layer-wise by default).
    - a registered marginal mixture class, "joint": its joint counterpart.
    - a joint class, None or "joint": that class; "marginal" raises (a
      contradiction).
    - a Gaussian-head or other unregistered class, "joint": raises (no joint
      counterpart).
    The returned encoding name of a joint class is the encoding of its
    marginal counterpart.
    """
    if (
        intervention_encoding is not None
        and intervention_encoding not in INTERVENTION_ENCODINGS
    ):
        raise ValueError(
            f"Unknown intervention_encoding {intervention_encoding!r}; "
            f"choose from {sorted(INTERVENTION_ENCODINGS)}"
        )
    if prediction_head is not None and prediction_head not in PREDICTION_HEADS:
        raise ValueError(
            f"Unknown prediction_head {prediction_head!r}; "
            f"choose from {list(PREDICTION_HEADS)}"
        )
    joint = prediction_head == "joint"
    if model_class is None:
        name = intervention_encoding or DEFAULT_INTERVENTION_ENCODING
        registry = (
            JOINT_INTERVENTION_ENCODINGS if joint else INTERVENTION_ENCODINGS
        )
        return registry[name], name

    cls = globals().get(model_class)
    if not (isinstance(cls, type) and issubclass(cls, CausalInferenceModel)):
        raise ValueError(
            f"Unknown model_class {model_class!r} (not a model class in {__name__})"
        )
    joint_matches = [
        k for k, v in JOINT_INTERVENTION_ENCODINGS.items() if v is cls
    ]
    marginal_matches = [k for k, v in INTERVENTION_ENCODINGS.items() if v is cls]
    matches = joint_matches or marginal_matches
    name = matches[0] if matches else cls.__name__
    if intervention_encoding is not None and intervention_encoding != name:
        raise ValueError(
            f"model_class={model_class!r} is encoding {name!r}, which "
            f"contradicts intervention_encoding={intervention_encoding!r}"
        )
    if joint_matches:
        if prediction_head == "marginal":
            raise ValueError(
                f"model_class={model_class!r} has the joint prediction head, "
                "which contradicts prediction_head='marginal'"
            )
        return cls, name
    if joint:
        if not matches:
            raise ValueError(
                f"model_class={model_class!r} has no joint counterpart: the "
                "joint prediction head extends the registered "
                f"mixture-of-Gaussians classes {sorted(INTERVENTION_ENCODINGS)}"
            )
        return JOINT_INTERVENTION_ENCODINGS[name], name
    return cls, name


def _load_with_new_params(
    model: nn.Module, path_or_state_dict, new_prefixes: tuple[str, ...]
):
    """Load a checkpoint that lacks exactly the model's parameters whose
    names start with one of `new_prefixes`; anything else is an error."""
    if isinstance(path_or_state_dict, dict):
        state = path_or_state_dict
    else:
        state = torch.load(path_or_state_dict, map_location="cpu")
    sd = state.get("model_state_dict", state)
    result = model.load_state_dict(sd, strict=False)
    expected = {
        k for k in model.state_dict() if k.startswith(tuple(new_prefixes))
    }
    if set(result.missing_keys) != expected:
        raise RuntimeError(
            "Checkpoint mismatch: missing keys "
            f"{sorted(set(result.missing_keys) ^ expected)} differ from the "
            f"expected new parameters {new_prefixes}"
        )
    if result.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys in checkpoint: {result.unexpected_keys}"
        )
    return result


def load_upstream_checkpoint(
    model: nn.Module, path_or_state_dict: str | PathLike | dict
):
    """Load upstream MACE-TNP weights into a mixed-context model.

    Accepts a checkpoint path, a CheckpointCallback dict (state dict under
    "model_state_dict"), or a raw state dict. The only parameters allowed to be
    missing are the new mixed-context ones (`encoder.context_intervened.*`,
    plus the layer-wise ones for Layerwise* models), which keep their
    zero-initialised last layers; unexpected keys are not allowed.

    For ExtraNodeMixedContext* models the missing parameters are the extra-node
    ones (`encoder.index_embedding.*`, `encoder.int_meta_embedding`). They are
    NOT zero-initialised (small random values), so a warm-started extra-node
    model does not reproduce upstream at step 0.

    Returns the `load_state_dict` result.
    """
    return _load_with_new_params(
        model,
        path_or_state_dict,
        (
            NEW_PARAM_PREFIX,
            *LAYERWISE_PARAM_PREFIXES,
            *EXTRA_NODE_PARAM_PREFIXES,
        ),
    )


def load_r1_checkpoint(
    model: nn.Module, path_or_state_dict: str | PathLike | dict
):
    """Warm-start a Layerwise* model from an R1 (MixedContext*) checkpoint.

    Only the layer-wise parameters (`encoder.flag_code.*`,
    `encoder.encoder.inject_*`) may be missing; the injection maps stay at
    zero, so the loaded model reproduces the R1 model exactly.
    """
    return _load_with_new_params(
        model, path_or_state_dict, LAYERWISE_PARAM_PREFIXES
    )
