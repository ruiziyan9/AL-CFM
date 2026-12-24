"""Warm-start checkpoint loaders between encoding families (upstream -> R1/layerwise/extra_node, R1 -> layerwise)."""

from os import PathLike

import torch
import torch.nn as nn

from CITNP.models.encoders.extra_node import EXTRA_NODE_PARAM_PREFIXES
from CITNP.models.encoders.layerwise import LAYERWISE_PARAM_PREFIXES
from CITNP.models.encoders.r1 import NEW_PARAM_PREFIX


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
    """Load upstream MACE-TNP weights into a mixed-context model."""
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
    """Warm-start a Layerwise* model from an R1 (MixedContext*) checkpoint."""
    return _load_with_new_params(
        model, path_or_state_dict, LAYERWISE_PARAM_PREFIXES
    )
