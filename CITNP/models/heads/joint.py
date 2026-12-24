"""Joint multivariate prediction head: p(X_{-T} | do(X_T = t), context).

Reads the tokens of all variables of every query row (`JointMoGPredictor`) and
trains with exact negative log-likelihood over the non-intervened variables
(`JointMixtureGaussianLoss`).
"""

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional, cast

import torch.nn.functional as F
from torch import Tensor

from CITNP.models.nncomponents import JointMoGPredictor
from CITNP.utils.loss import JointMixtureGaussianLoss
from CITNP.utils.outputs import JointModelOutput, ModelOutput

PREDICTION_HEADS = ("marginal", "joint")
DEFAULT_PREDICTION_HEAD = "marginal"

# Defaults of the joint-head config keys (CausalInfModelConfig).
DEFAULT_JOINT_COVARIANCE_RANK = 8
DEFAULT_JOINT_MINIMUM_VARIANCE = 1.0e-4
DEFAULT_JOINT_HEAD_NODE_ATTENTION_LAYERS = 0

# Model-config keys that apply to the joint head only.
JOINT_CONFIG_KEYS = (
    "joint_covariance_rank",
    "joint_minimum_variance",
    "joint_head_node_attention_layers",
)


def _is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_joint_head_settings(
    settings: Mapping, prediction_head: str, num_mixture_components
) -> dict:
    """Validate the joint-head keys of a model config, before the dataclass
    is built (its defaults cannot tell "not given" from "given").

    Args:
    -----
    - settings: the model settings (command line and YAML); a key that is
      absent or None counts as not given.
    - prediction_head: the resolved head of the model class, "marginal" or
      "joint".
    - num_mixture_components: K of the config.

    Returns:
    --------
    {key: value} of the joint keys that were given, to pass to
    CausalInfModelConfig (absent keys keep the dataclass defaults).
    """
    given = {
        k: settings[k] for k in JOINT_CONFIG_KEYS if settings.get(k) is not None
    }
    if prediction_head not in PREDICTION_HEADS:
        raise ValueError(
            f"Unknown prediction_head {prediction_head!r}; "
            f"choose from {list(PREDICTION_HEADS)}"
        )
    if prediction_head != "joint":
        if given:
            raise ValueError(
                f"{sorted(given)} only apply to the joint prediction head "
                "(prediction_head: joint); remove them for a marginal model"
            )
        return given
    rank = given.get("joint_covariance_rank", DEFAULT_JOINT_COVARIANCE_RANK)
    if not (_is_integer(rank) and rank >= 1):
        raise ValueError(
            f"joint_covariance_rank must be an integer >= 1 (got {rank!r})"
        )
    variance = given.get("joint_minimum_variance", DEFAULT_JOINT_MINIMUM_VARIANCE)
    if not (
        isinstance(variance, (int, float))
        and not isinstance(variance, bool)
        and math.isfinite(variance)
        and variance > 0
    ):
        raise ValueError(
            "joint_minimum_variance must be a finite number > 0 "
            f"(got {variance!r})"
        )
    layers = given.get(
        "joint_head_node_attention_layers",
        DEFAULT_JOINT_HEAD_NODE_ATTENTION_LAYERS,
    )
    if not (_is_integer(layers) and layers >= 0):
        raise ValueError(
            "joint_head_node_attention_layers must be an integer >= 0 "
            f"(got {layers!r})"
        )
    if not (_is_integer(num_mixture_components) and num_mixture_components >= 1):
        raise ValueError(
            "num_mixture_components must be >= 1 for the joint head "
            f"(got {num_mixture_components!r})"
        )
    return given


if TYPE_CHECKING:
    from CITNP.models.causalinferencemodel import CausalInferenceModel

    _ModelMixinBase = CausalInferenceModel
else:
    _ModelMixinBase = object


class JointPredictionHeadMixin(_ModelMixinBase):
    """The joint head: per query row, a K-component mixture of D-variate
    Gaussians (`JointMoGPredictor`) trained with the exact negative
    log-likelihood of the non-intervened variables
    (`JointMixtureGaussianLoss`).

    Must come first in the bases of a joint model class, before the marginal
    model it extends (whose encoder, embedding and target masking it keeps).
    Replaces `self.predictor`, `self.loss` and `self.eval_loss` after the
    marginal model is built.
    """

    prediction_head: str = "joint"

    def __init__(self, config):
        super().__init__(config)  # type: ignore[call-arg]
        self.predictor = JointMoGPredictor(
            d_model=self.d_model,
            depth=self.emb_depth,
            num_mixture_components=config.num_mixture_components,
            covariance_rank=getattr(
                config, "joint_covariance_rank", DEFAULT_JOINT_COVARIANCE_RANK
            ),
            minimum_variance=getattr(
                config, "joint_minimum_variance", DEFAULT_JOINT_MINIMUM_VARIANCE
            ),
            node_attention_layers=getattr(
                config,
                "joint_head_node_attention_layers",
                DEFAULT_JOINT_HEAD_NODE_ATTENTION_LAYERS,
            ),
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            qk_norm=bool(getattr(config, "qk_norm", False)),
        )
        self.loss = JointMixtureGaussianLoss(
            mean_loss_across_samples=self.mean_loss_across_samples,
            reduce="mean",
        )
        self.eval_loss = JointMixtureGaussianLoss(
            mean_loss_across_samples=self.mean_loss_across_samples,
            reduce="mean",
        )

    def _predict_from_query_tokens(
        self,
        query_tokens: Tensor,
        intervention_index: Tensor,
        outcome_index: Optional[Tensor],
    ) -> ModelOutput | JointModelOutput:
        """
        Args:
        -----
        - query_tokens: [B, Nq, D, d_model], every variable of every row.
        - intervention_index: [B] long (T), one intervened variable per row.
        - outcome_index: ignored (the joint head has no outcome).

        Returns:
        --------
        JointModelOutput: component_mean [B, Nq, K, D], covariance_factor
        [B, Nq, K, D, R], covariance_diagonal [B, Nq, K, D], mixture_logits
        [B, Nq, K], intervened_mask [B, D] (one-hot of intervention_index).
        """
        mean, factor, diagonal, logits = self.predictor(query_tokens)
        num_nodes = query_tokens.shape[-2]
        intervened_mask = F.one_hot(intervention_index, num_nodes).bool()
        return JointModelOutput(
            component_mean=mean,
            covariance_factor=factor,
            covariance_diagonal=diagonal,
            mixture_logits=logits,
            intervened_mask=intervened_mask,
        )

    def calculate_loss(
        self,
        model_output: ModelOutput | JointModelOutput,
        target: Tensor,
        outcome_index: Optional[Tensor] = None,
        test: bool = False,
    ) -> Tensor:
        """Joint negative log-likelihood of the non-intervened variables."""
        if not isinstance(model_output, JointModelOutput):
            raise TypeError("the joint head expects a JointModelOutput")
        if target.ndim == 4:
            target = target.squeeze(-1)  # [B, Nq, D]
        if self.training:
            loss = cast(JointMixtureGaussianLoss, self.loss)
            return loss.calculate_loss(model_output, target)
        eval_loss = cast(JointMixtureGaussianLoss, self.eval_loss)
        return eval_loss.calculate_loss(model_output, target, test=test)
