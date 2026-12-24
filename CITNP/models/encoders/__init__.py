"""Intervention encoders — all five encodings at the same level:

- `r1.py`: input-level intervened-cell flag (`MixedCausalInfEncoder`)
- `layerwise.py`: layer-wise flag re-injection (`LayerwiseMixedCausalInfEncoder`, default)
- `extra_node.py`: extra intervention-metadata node (`ExtraNodeMixedCausalInfEncoder`)
- `regime_axis/`: per-regime memory-token pooling (`RegimeAxisEncoder`)
- `regime_axis_full/`: two-stage full regime attention (`RegimeAxisFullEncoder`)

Each module pairs its marginal encoder with its outcome-free `Joint*Encoder`
companion for `CITNP/models/heads/joint.py`.
"""

from CITNP.models.encoders.base import (
    OutcomeFreeEmbeddingMixin,
    _MixedContextMixin,
)
from CITNP.models.encoders.extra_node import (
    EXTRA_NODE_PARAM_PREFIXES,
    ExtraNodeMixedCausalInfEncoder,
    ExtraNodeMixedContextModel,
    ExtraNodeMixedContextMoGModel,
    JointExtraNodeMixedCausalInfEncoder,
    JointExtraNodeMixedContextMoGModel,
)
from CITNP.models.encoders.layerwise import (
    LAYERWISE_CONFIG_KEYS,
    LAYERWISE_PARAM_PREFIXES,
    InjectedCausalInfTransformerEncoder,
    JointLayerwiseMixedCausalInfEncoder,
    JointLayerwiseMixedContextMoGModel,
    LayerwiseMixedCausalInfEncoder,
    LayerwiseMixedContextModel,
    LayerwiseMixedContextMoGModel,
)
from CITNP.models.encoders.r1 import (
    NEW_PARAM_PREFIX,
    JointMixedCausalInfEncoder,
    JointMixedContextMoGModel,
    MixedCausalInfEncoder,
    MixedContextModel,
    MixedContextMoGModel,
)
from CITNP.models.encoders.regime_axis import (
    REG_AXIS_CONFIG_KEYS,
    REG_AXIS_PARAM_PREFIXES,
    JointRegimeAxisEncoder,
    JointRegimeAxisMixedContextMoGModel,
    RegimeAxisEncoder,
    RegimeAxisMixedContextModel,
    RegimeAxisMixedContextMoGModel,
    RegimeGrouping,
    group_regimes,
)
from CITNP.models.encoders.regime_axis_full import (
    REG_AXIS_FULL_CONFIG_KEYS,
    REG_AXIS_FULL_PARAM_PREFIXES,
    JointRegimeAxisFullEncoder,
    JointRegimeAxisFullMixedContextMoGModel,
    RegimeAxisFullEncoder,
    RegimeAxisFullMixedContextModel,
    RegimeAxisFullMixedContextMoGModel,
    RegimePacking,
    gather_keys,
    pack_regimes,
)

__all__ = [
    "EXTRA_NODE_PARAM_PREFIXES",
    "LAYERWISE_CONFIG_KEYS",
    "LAYERWISE_PARAM_PREFIXES",
    "NEW_PARAM_PREFIX",
    "REG_AXIS_CONFIG_KEYS",
    "REG_AXIS_FULL_CONFIG_KEYS",
    "REG_AXIS_FULL_PARAM_PREFIXES",
    "REG_AXIS_PARAM_PREFIXES",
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
    "JointRegimeAxisEncoder",
    "JointRegimeAxisFullEncoder",
    "JointRegimeAxisFullMixedContextMoGModel",
    "JointRegimeAxisMixedContextMoGModel",
    "LayerwiseMixedCausalInfEncoder",
    "LayerwiseMixedContextModel",
    "LayerwiseMixedContextMoGModel",
    "MixedCausalInfEncoder",
    "MixedContextModel",
    "MixedContextMoGModel",
    "OutcomeFreeEmbeddingMixin",
    "RegimeAxisEncoder",
    "RegimeAxisFullEncoder",
    "RegimeAxisFullMixedContextModel",
    "RegimeAxisFullMixedContextMoGModel",
    "RegimeAxisMixedContextModel",
    "RegimeAxisMixedContextMoGModel",
    "RegimeGrouping",
    "RegimePacking",
    "_MixedContextMixin",
    "gather_keys",
    "group_regimes",
    "pack_regimes",
]
