"""Public facade re-exporting all mixed-context encoders, models, registries
and warm-start helpers.

The implementations now live at equal levels under:
- `CITNP/models/encoders/` (`r1.py`, `layerwise.py`, `extra_node.py`,
  `regime_axis/`, `regime_axis_full/`)
- `CITNP/models/heads/` (`marginal.py`, `joint.py`)
- `CITNP/models/registry.py` (`INTERVENTION_ENCODINGS`,
  `JOINT_INTERVENTION_ENCODINGS`, `resolve_model_class`, `build_model_config`)
- `CITNP/models/checkpoints.py` (`load_upstream_checkpoint`,
  `load_r1_checkpoint`)
"""

from CITNP.models.checkpoints import (
    load_r1_checkpoint,
    load_upstream_checkpoint,
)
from CITNP.models.encoders import (
    EXTRA_NODE_PARAM_PREFIXES,
    LAYERWISE_CONFIG_KEYS,
    LAYERWISE_PARAM_PREFIXES,
    NEW_PARAM_PREFIX,
    ExtraNodeMixedCausalInfEncoder,
    ExtraNodeMixedContextModel,
    ExtraNodeMixedContextMoGModel,
    InjectedCausalInfTransformerEncoder,
    JointExtraNodeMixedCausalInfEncoder,
    JointExtraNodeMixedContextMoGModel,
    JointLayerwiseMixedCausalInfEncoder,
    JointLayerwiseMixedContextMoGModel,
    JointMixedCausalInfEncoder,
    JointMixedContextMoGModel,
    JointRegimeAxisFullMixedContextMoGModel,
    JointRegimeAxisMixedContextMoGModel,
    LayerwiseMixedCausalInfEncoder,
    LayerwiseMixedContextModel,
    LayerwiseMixedContextMoGModel,
    MixedCausalInfEncoder,
    MixedContextModel,
    MixedContextMoGModel,
    RegimeAxisFullMixedContextModel,
    RegimeAxisFullMixedContextMoGModel,
    RegimeAxisMixedContextModel,
    RegimeAxisMixedContextMoGModel,
    _MixedContextMixin,
)
from CITNP.models.registry import (
    DEFAULT_INTERVENTION_ENCODING,
    INTERVENTION_ENCODINGS,
    JOINT_INTERVENTION_ENCODINGS,
    MODEL_CLASSES,
    build_model_config,
    build_model_from_settings,
    resolve_model_class,
)

__all__ = [
    "DEFAULT_INTERVENTION_ENCODING",
    "EXTRA_NODE_PARAM_PREFIXES",
    "INTERVENTION_ENCODINGS",
    "JOINT_INTERVENTION_ENCODINGS",
    "LAYERWISE_CONFIG_KEYS",
    "LAYERWISE_PARAM_PREFIXES",
    "MODEL_CLASSES",
    "NEW_PARAM_PREFIX",
    "ExtraNodeMixedCausalInfEncoder",
    "ExtraNodeMixedContextModel",
    "ExtraNodeMixedContextMoGModel",
    "InjectedCausalInfTransformerEncoder",
    "JointExtraNodeMixedCausalInfEncoder",
    "JointExtraNodeMixedContextMoGModel",
    "JointLayerwiseMixedCausalInfEncoder",
    "JointLayerwiseMixedContextMoGModel",
    "JointMixedCausalInfEncoder",
    "JointMixedContextMoGModel",
    "JointRegimeAxisFullMixedContextMoGModel",
    "JointRegimeAxisMixedContextMoGModel",
    "LayerwiseMixedCausalInfEncoder",
    "LayerwiseMixedContextModel",
    "LayerwiseMixedContextMoGModel",
    "MixedCausalInfEncoder",
    "MixedContextModel",
    "MixedContextMoGModel",
    "RegimeAxisFullMixedContextModel",
    "RegimeAxisFullMixedContextMoGModel",
    "RegimeAxisMixedContextModel",
    "RegimeAxisMixedContextMoGModel",
    "_MixedContextMixin",
    "build_model_config",
    "build_model_from_settings",
    "load_r1_checkpoint",
    "load_upstream_checkpoint",
    "resolve_model_class",
]
