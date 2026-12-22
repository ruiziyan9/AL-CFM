"""Tests for QK-Norm (per-head RMSNorm on Q and K before attention):
backwards compatibility, scale invariance, Muon partitioning (adamw_nodecay),
BF16 autocast compatibility across all 5 encodings, and config/model_api
round-tripping."""

from pathlib import Path

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import MixedRegimeTaskDataset
from CITNP.evaluation.model_api import build_model, load_model
from CITNP.experiments.mixed_train import build_trainer, parse_args
from CITNP.models.mixed_context_model import (
    INTERVENTION_ENCODINGS,
    JOINT_INTERVENTION_ENCODINGS,
)
from CITNP.networks.attention import MultiHeadSelfAttention
from CITNP.trainer.mixed_context_trainer import prepare_mixed_batch
from CITNP.utils.configs import CausalInfModelConfig
from CITNP.utils.muon import build_optimizer, partition_muon_parameters

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "CITNP" / "experiments" / "configs"


def _make_cfg(**overrides):
    defaults = dict(
        d_model=32,
        emb_depth=2,
        dim_feedforward=64,
        nhead=4,
        dropout=0.0,
        num_layers_encoder=2,
        num_nodes=5,
        sample_attn_mode="MHCA",
        linear_attention=False,
        mean_loss_across_samples=True,
        device="cpu",
        dtype="float32",
        num_mixture_components=3,
        scale_conditioning="stats",
        prediction_head="joint",
        joint_head_node_attention_layers=1,
        qk_norm=True,
    )
    defaults.update(overrides)
    return CausalInfModelConfig(**defaults)


def _sample_batch(draw_outcome: bool):
    data_cfg = load_config(CONFIGS / "smoke_d5.yaml")
    ds = MixedRegimeTaskDataset(
        data_cfg, batch_size=2, base_seed=0, split="train", iterations_per_epoch=1
    )
    raw = next(iter(ds))
    return prepare_mixed_batch(
        raw, torch.float32, training=True, draw_outcome=draw_outcome
    )


def test_qk_norm_is_invariant_to_qk_weight_scaling():
    """Scaling W_Q or W_K by a large factor must leave attention outputs
    unchanged when qk_norm=True (prevents attention-logit explosion)."""
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(
        embed_dim=32, num_heads=4, head_dim=8, qk_norm=True
    )
    x = torch.randn(2, 12, 32)
    y_base = attn(x)
    with torch.no_grad():
        attn.to_q.weight.mul_(100.0)
        attn.to_k.weight.mul_(50.0)
    y_scaled = attn(x)
    torch.testing.assert_close(y_scaled, y_base, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("encoding", sorted(JOINT_INTERVENTION_ENCODINGS))
def test_qk_norm_all_encodings_muon_partition_and_bf16_amp(encoding):
    """Every encoding with qk_norm=True:
    1) adds RMSNorm parameters (and default qk_norm=False adds none),
    2) routes every q_norm/k_norm weight to adamw_nodecay (wd=0.0),
    3) runs cleanly forward + backward under bf16 autocast with Muon."""
    model_off = JOINT_INTERVENTION_ENCODINGS[encoding](_make_cfg(qk_norm=False))
    assert not any(
        "q_norm" in n or "k_norm" in n for n, _ in model_off.named_parameters()
    )

    torch.manual_seed(1)
    model = JOINT_INTERVENTION_ENCODINGS[encoding](_make_cfg(qk_norm=True))
    qk_params = [
        (n, p)
        for n, p in model.named_parameters()
        if "q_norm" in n or "k_norm" in n
    ]
    assert qk_params, f"{encoding} created no qk_norm parameters"

    muon, decay, nodecay = partition_muon_parameters(model)
    nodecay_ids = {id(p) for p in nodecay}
    for name, p in qk_params:
        assert p.shape == (8,), (name, p.shape)
        assert id(p) in nodecay_ids, f"{name} must be in adamw_nodecay"

    opt = build_optimizer(model, optimizer_name="muon", learning_rate=3e-4)
    batch = _sample_batch(draw_outcome=False)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out = model(
            context_data=batch["context"],
            target_data=batch["target"],
            intervention_index=batch["intervention_index"],
            outcome_index=None,
            context_int_mask=batch["context_int_mask"],
            context_scale=batch["context_scale"],
        )
    with torch.amp.autocast(device_type="cpu", enabled=False):
        loss = model.calculate_loss(out, batch["target"], None, test=False)
    loss.backward()
    opt.step()
    assert out.component_mean.dtype == torch.float32
    assert loss.dtype == torch.float64 and torch.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_qk_norm_config_precedence_and_model_api_round_trip(tmp_path):
    """--qk_norm follows CLI > YAML > default, writes to
    resolved_model_config.yaml, and reloads identically via model_api."""
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--dtype", "float32", "--amp_bf16", "true",
            "--optimizer", "muon", "--qk_norm", "true",
            "--epochs", "1", "--iterations_per_epoch", "1",
            "--val_iterations", "1", "--test_iterations", "1",
            "--batch_size", "2", "--num_workers", "0", "--no_wandb",
            "--results_path", str(tmp_path), "--run_name", "qknorm_run",
        ]
    )
    trainer, _ = build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))
    resolved_path = (
        tmp_path / "results" / "qknorm_run" / "resolved_model_config.yaml"
    )
    resolved = yaml.safe_load(resolved_path.read_text())
    assert resolved["qk_norm"] is True

    reloaded = build_model(str(resolved_path), num_nodes=5, device="cpu")
    assert list(reloaded.state_dict()) == list(trainer.model.state_dict())
    assert any("q_norm" in k for k in reloaded.state_dict())

    # Default (no --qk_norm flag) is True; --qk_norm false overrides it.
    args_def = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
        ]
    )
    assert args_def.qk_norm is True
    args_off = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--dtype", "float32", "--qk_norm", "false",
            "--no_wandb", "--results_path", str(tmp_path), "--run_name", "no_qk",
        ]
    )
    tr_off, _ = build_trainer(args_off, load_config(CONFIGS / "smoke_d5.yaml"))
    assert not any("q_norm" in k for k in tr_off.model.state_dict())

    # Loading a pre-qk_norm checkpoint without `qk_norm: false` in its YAML
    # raises a clear error pointing to `qk_norm: false`.
    ckpt = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": tr_off.model.state_dict()}, ckpt)
    legacy_yaml = tmp_path / "legacy.yaml"
    cfg_dict = yaml.safe_load(
        (tmp_path / "results" / "no_qk" / "resolved_model_config.yaml").read_text()
    )
    cfg_dict.pop("qk_norm", None)
    legacy_yaml.write_text(yaml.safe_dump(cfg_dict))
    with pytest.raises(ValueError, match="qk_norm: false"):
        load_model(str(ckpt), str(legacy_yaml), device="cpu", num_nodes=5)
    cfg_dict["qk_norm"] = False
    legacy_yaml.write_text(yaml.safe_dump(cfg_dict))
    loaded = load_model(str(ckpt), str(legacy_yaml), device="cpu", num_nodes=5)
    assert not any("q_norm" in k for k in loaded.state_dict())


def test_apply_rms_norm_keeps_bf16_activations_and_fp32_weight_grad():
    """apply_rms_norm keeps BF16 activations in BF16 (no FP32 activation copy)
    while accumulating gradients into the FP32 master weight."""
    from CITNP.networks.attention import apply_rms_norm

    torch.manual_seed(7)
    norm_ref = torch.nn.RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm_ref.weight.uniform_(0.5, 2.0)
    norm_fast = torch.nn.RMSNorm(16, eps=1e-6)
    norm_fast.load_state_dict(norm_ref.state_dict())

    x_ref = torch.randn(4, 5, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    y_ref = norm_ref(x_ref.to(torch.float32)).to(torch.bfloat16)
    y_fast = apply_rms_norm(norm_fast, x_fast)
    assert y_fast.dtype == torch.bfloat16
    torch.testing.assert_close(y_fast, y_ref, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_fast.backward(grad_out)
    assert norm_fast.weight.grad is not None
    assert norm_fast.weight.grad.dtype == torch.float32
    torch.testing.assert_close(
        norm_fast.weight.grad, norm_ref.weight.grad, atol=5e-2, rtol=2e-2
    )
    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=5e-2, rtol=2e-2)
