"""Single source of truth for resolving, validating, and constructing mixed-context models.

All five intervention encodings sit at the same level under `CITNP/models/encoders/`,
and both prediction heads sit at the same level under `CITNP/models/heads/`.
Both `mixed_train.py` and `evaluation/model_api.py` build models through here.
"""

from collections.abc import Mapping
from typing import Optional

from CITNP.models.causalinferencemodel import CausalInferenceModel
from CITNP.models.encoders import (
    REG_AXIS_CONFIG_KEYS,
    REG_AXIS_FULL_CONFIG_KEYS,
    ExtraNodeMixedContextModel,
    ExtraNodeMixedContextMoGModel,
    JointExtraNodeMixedContextMoGModel,
    JointLayerwiseMixedContextMoGModel,
    JointMixedContextMoGModel,
    JointRegimeAxisFullMixedContextMoGModel,
    JointRegimeAxisMixedContextMoGModel,
    LayerwiseMixedContextModel,
    LayerwiseMixedContextMoGModel,
    MixedContextModel,
    MixedContextMoGModel,
    RegimeAxisFullMixedContextModel,
    RegimeAxisFullMixedContextMoGModel,
    RegimeAxisMixedContextModel,
    RegimeAxisMixedContextMoGModel,
)
from CITNP.models.heads import (
    PREDICTION_HEADS,
    check_joint_head_settings,
)
from CITNP.utils.configs import CausalInfModelConfig

DEFAULT_INTERVENTION_ENCODING = "layerwise"

# Marginal MoG models (one per encoding).
INTERVENTION_ENCODINGS: dict[str, type[CausalInferenceModel]] = {
    "r1": MixedContextMoGModel,
    "layerwise": LayerwiseMixedContextMoGModel,
    "extra_node": ExtraNodeMixedContextMoGModel,
    "reg_axis": RegimeAxisMixedContextMoGModel,
    "reg_axis_full": RegimeAxisFullMixedContextMoGModel,
}

# Joint MoG models (one per encoding, same keys as INTERVENTION_ENCODINGS).
JOINT_INTERVENTION_ENCODINGS: dict[str, type[CausalInferenceModel]] = {
    "r1": JointMixedContextMoGModel,
    "layerwise": JointLayerwiseMixedContextMoGModel,
    "extra_node": JointExtraNodeMixedContextMoGModel,
    "reg_axis": JointRegimeAxisMixedContextMoGModel,
    "reg_axis_full": JointRegimeAxisFullMixedContextMoGModel,
}

# All concrete model classes resolvable by legacy `model_class:` name.
MODEL_CLASSES: dict[str, type[CausalInferenceModel]] = {
    cls.__name__: cls
    for cls in (
        MixedContextModel,
        MixedContextMoGModel,
        JointMixedContextMoGModel,
        LayerwiseMixedContextModel,
        LayerwiseMixedContextMoGModel,
        JointLayerwiseMixedContextMoGModel,
        ExtraNodeMixedContextModel,
        ExtraNodeMixedContextMoGModel,
        JointExtraNodeMixedContextMoGModel,
        RegimeAxisMixedContextModel,
        RegimeAxisMixedContextMoGModel,
        JointRegimeAxisMixedContextMoGModel,
        RegimeAxisFullMixedContextModel,
        RegimeAxisFullMixedContextMoGModel,
        JointRegimeAxisFullMixedContextMoGModel,
    )
}


def resolve_model_class(
    intervention_encoding: Optional[str] = None,
    model_class: Optional[str] = None,
    prediction_head: Optional[str] = None,
) -> tuple[type[CausalInferenceModel], str]:
    """Return `(model_cls, encoding_name)` for the requested encoding & head.

    Without `prediction_head` (or `"marginal"`):
    - Neither given: `DEFAULT_INTERVENTION_ENCODING` (`"layerwise"`).
    - `intervention_encoding` only: its registered marginal MoG class.
    - `model_class` only (legacy configs): that concrete class from
      `MODEL_CLASSES`.
    - Both: allowed only if they agree.

    With `prediction_head="joint"`, resolves the encoding's joint counterpart
    in `JOINT_INTERVENTION_ENCODINGS`.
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

    cls = MODEL_CLASSES.get(model_class)
    if cls is None:
        raise ValueError(
            f"Unknown model_class {model_class!r} "
            "(not a registered mixed-context model class)"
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


def is_layerwise_class(model_cls: type[CausalInferenceModel]) -> bool:
    return issubclass(
        model_cls, (LayerwiseMixedContextModel, LayerwiseMixedContextMoGModel)
    )


def is_reg_axis_class(model_cls: type[CausalInferenceModel]) -> bool:
    return issubclass(
        model_cls, (RegimeAxisMixedContextModel, RegimeAxisMixedContextMoGModel)
    )


def is_reg_axis_full_class(model_cls: type[CausalInferenceModel]) -> bool:
    return issubclass(
        model_cls,
        (RegimeAxisFullMixedContextModel, RegimeAxisFullMixedContextMoGModel),
    )


def validate_encoding_settings(
    model_cls: type[CausalInferenceModel],
    encoding: str,
    settings: Mapping,
    *,
    init_from_upstream: Optional[str] = None,
    init_from_r1: Optional[str] = None,
) -> None:
    """Validate encoding-specific keys and warm-start options."""
    is_reg_axis = is_reg_axis_class(model_cls)
    is_reg_axis_full = is_reg_axis_full_class(model_cls)
    is_layerwise = is_layerwise_class(model_cls)
    is_joint = getattr(model_cls, "prediction_head", "marginal") == "joint"

    stray = [k for k in REG_AXIS_CONFIG_KEYS if settings.get(k) is not None]
    if stray and not (is_reg_axis or is_reg_axis_full):
        raise ValueError(
            f"{stray} only apply to the reg_axis and reg_axis_full encodings"
        )
    unsupported = [k for k in stray if k not in REG_AXIS_FULL_CONFIG_KEYS]
    if unsupported and is_reg_axis_full:
        raise ValueError(
            f"{unsupported} do not apply to the reg_axis_full encoding: it has "
            "no memory tokens (readers attend to every regime's rows); remove "
            "the key or use intervention_encoding: reg_axis"
        )
    if settings.get("share_intervention_encoder") and not is_layerwise:
        raise ValueError(
            "share_intervention_encoder only applies to the layerwise encoding"
        )
    for option, value in (
        ("--init_from_upstream", init_from_upstream),
        ("--init_from_r1", init_from_r1),
    ):
        if value and is_joint:
            raise ValueError(
                f"{option} does not apply to the joint prediction head: warm "
                "starts from a marginal checkpoint are not supported; train "
                "the joint model from scratch"
            )
    if (is_reg_axis or is_reg_axis_full) and init_from_upstream:
        raise ValueError(
            f"--init_from_upstream does not apply to {encoding}: its "
            "transformer parameters have no upstream counterpart; train from "
            "scratch"
        )
    if init_from_r1 and not is_layerwise:
        raise ValueError("--init_from_r1 only applies to the layerwise encoding")


def build_model_config(
    settings: Mapping,
    *,
    device: str,
    num_nodes: int,
    dtype: str = "float32",
    validate_encoding: bool = False,
    init_from_upstream: Optional[str] = None,
    init_from_r1: Optional[str] = None,
) -> tuple[type[CausalInferenceModel], str, CausalInfModelConfig]:
    """Resolve `(model_cls, encoding, CausalInfModelConfig)` from a model
    settings mapping (YAML dict or `vars(args)`)."""
    model_cls, encoding = resolve_model_class(
        settings.get("intervention_encoding"),
        settings.get("model_class"),
        settings.get("prediction_head"),
    )
    is_joint = getattr(model_cls, "prediction_head", "marginal") == "joint"
    joint_settings = check_joint_head_settings(
        settings,
        "joint" if is_joint else "marginal",
        settings["num_mixture_components"],
    )
    if validate_encoding:
        validate_encoding_settings(
            model_cls,
            encoding,
            settings,
            init_from_upstream=init_from_upstream,
            init_from_r1=init_from_r1,
        )
    share_flag = settings.get("share_intervention_encoder")
    cfg = CausalInfModelConfig(
        d_model=settings["d_model"],
        emb_depth=settings["emb_depth"],
        dim_feedforward=settings["dim_feedforward"],
        nhead=settings["nhead"],
        dropout=0.0,
        num_layers_encoder=settings["num_layers_encoder"],
        num_nodes=num_nodes,
        sample_attn_mode=settings["sample_attn_mode"],
        linear_attention=bool(settings.get("linear_attention", False)),
        qk_norm=bool(settings.get("qk_norm", True)),
        mean_loss_across_samples=bool(
            settings.get("mean_loss_across_samples", True)
        ),
        device=device,
        dtype=dtype,
        num_mixture_components=settings["num_mixture_components"],
        scale_conditioning=settings.get("scale_conditioning") or "none",
        **{
            k: settings[k]
            for k in REG_AXIS_CONFIG_KEYS
            if settings.get(k) is not None
        },
        share_intervention_encoder=True if share_flag is None else bool(share_flag),
        prediction_head="joint" if is_joint else "marginal",
        **joint_settings,
    )
    return model_cls, encoding, cfg


def build_model_from_settings(
    settings: Mapping,
    *,
    device: str,
    num_nodes: int = 3,
    dtype: str = "float32",
) -> CausalInferenceModel:
    """Build a randomly initialised model directly from a resolved config dict."""
    model_cls, _, cfg = build_model_config(
        settings, device=device, num_nodes=num_nodes, dtype=dtype
    )
    return model_cls(cfg)
