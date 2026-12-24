"""Mixed-context causal transformer models.

All intervention encodings live under `CITNP/models/encoders/`, all prediction
heads under `CITNP/models/heads/`, and model resolution/building in
`CITNP/models/registry.py`.
"""

from CITNP.models.checkpoints import (
    load_r1_checkpoint,
    load_upstream_checkpoint,
)
from CITNP.models.heads import (
    DEFAULT_PREDICTION_HEAD,
    JOINT_CONFIG_KEYS,
    PREDICTION_HEADS,
    check_joint_head_settings,
)
from CITNP.models.registry import (
    DEFAULT_INTERVENTION_ENCODING,
    INTERVENTION_ENCODINGS,
    JOINT_INTERVENTION_ENCODINGS,
    build_model_config,
    build_model_from_settings,
    resolve_model_class,
)

__all__ = [
    "DEFAULT_INTERVENTION_ENCODING",
    "DEFAULT_PREDICTION_HEAD",
    "INTERVENTION_ENCODINGS",
    "JOINT_CONFIG_KEYS",
    "JOINT_INTERVENTION_ENCODINGS",
    "PREDICTION_HEADS",
    "build_model_config",
    "build_model_from_settings",
    "check_joint_head_settings",
    "load_r1_checkpoint",
    "load_upstream_checkpoint",
    "resolve_model_class",
]
