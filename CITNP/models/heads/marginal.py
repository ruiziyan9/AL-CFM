"""Marginal univariate prediction head: p(X_Y | do(X_T = t), context)."""

from typing import TYPE_CHECKING, Optional

from torch import Tensor

from CITNP.utils.outputs import JointModelOutput, ModelOutput
from CITNP.utils.utils import gather_by_node

if TYPE_CHECKING:
    from CITNP.models.causalinferencemodel import CausalInferenceModel

    _ModelMixinBase = CausalInferenceModel
else:
    _ModelMixinBase = object


class MarginalPredictionHeadMixin(_ModelMixinBase):
    """The univariate head: gather the outcome node's token of every query
    row and run the model's predictor (Gaussian or mixture of Gaussians)."""

    prediction_head: str = "marginal"

    def _predict_from_query_tokens(
        self,
        query_tokens: Tensor,
        intervention_index: Tensor,
        outcome_index: Optional[Tensor],
    ) -> ModelOutput | JointModelOutput:
        """
        Args:
        -----
        - query_tokens: [B, Nq, D, d_model].
        - intervention_index: [B] long (T); unused here.
        - outcome_index: [B] long (Y); required.

        Returns:
        --------
        ModelOutput with pred_mean / pred_std (and weights for the mixture
        predictor), each [B, Nq, 1, ...].
        """
        if outcome_index is None:
            raise ValueError("the marginal prediction head needs outcome_index")
        # shape outcome_encoding: (batch_size, num_target, d_model)
        outcome_encoding = gather_by_node(query_tokens, outcome_index)
        if self.predictor.output_heads == ("mean", "std"):
            mean, std = self._predict(outcome_encoding)
            return ModelOutput(pred_mean=mean, pred_std=std)
        mean, std, weights = self._predict(outcome_encoding)
        return ModelOutput(pred_mean=mean, pred_std=std, weights=weights)
