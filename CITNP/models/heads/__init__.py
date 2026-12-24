"""Prediction heads of the mixed-context models (marginal and joint).

Both heads sit as equal peers:
- `marginal.py`: `MarginalPredictionHeadMixin` — p(X_Y | do(X_T = t), context)
- `joint.py`: `JointPredictionHeadMixin` — p(X_{-T} | do(X_T = t), context)
"""

from CITNP.models.heads.joint import (
    DEFAULT_JOINT_COVARIANCE_RANK,
    DEFAULT_JOINT_HEAD_NODE_ATTENTION_LAYERS,
    DEFAULT_JOINT_MINIMUM_VARIANCE,
    DEFAULT_PREDICTION_HEAD,
    JOINT_CONFIG_KEYS,
    PREDICTION_HEADS,
    JointPredictionHeadMixin,
    check_joint_head_settings,
)
from CITNP.models.heads.marginal import MarginalPredictionHeadMixin

__all__ = [
    "DEFAULT_JOINT_COVARIANCE_RANK",
    "DEFAULT_JOINT_HEAD_NODE_ATTENTION_LAYERS",
    "DEFAULT_JOINT_MINIMUM_VARIANCE",
    "DEFAULT_PREDICTION_HEAD",
    "JOINT_CONFIG_KEYS",
    "PREDICTION_HEADS",
    "JointPredictionHeadMixin",
    "MarginalPredictionHeadMixin",
    "check_joint_head_settings",
]
