"""Tests for bfloat16 AMP (`--amp_bf16`): FP32 master weights / optimiser
states / prediction-head outputs, FP64 joint Cholesky loss, FP32 evaluation,
and numerical agreement with pure FP32 across all intervention encodings."""

import sys
from pathlib import Path

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import (
    MixedRegimeConfig,
    MixedRegimeTaskDataset,
)
from CITNP.experiments.mixed_train import build_trainer, parse_args
from CITNP.models.mixed_context_model import (
    INTERVENTION_ENCODINGS,
    JOINT_INTERVENTION_ENCODINGS,
)
from CITNP.trainer.mixed_context_trainer import prepare_mixed_batch
from CITNP.utils.configs import CausalInfModelConfig
from CITNP.utils.outputs import JointModelOutput, ModelOutput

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


@pytest.mark.parametrize("head", ["marginal", "joint"])
@pytest.mark.parametrize("encoding", sorted(INTERVENTION_ENCODINGS))
def test_bf16_autocast_keeps_head_outputs_fp32_and_loss_high_precision(
    head, encoding
):
    """Every encoding (marginal and joint) runs cleanly under bf16 autocast,
    returns FP32 head outputs, computes FP64 joint / FP32 marginal loss, and
    matches pure FP32 loss closely."""
    registry = (
        JOINT_INTERVENTION_ENCODINGS if head == "joint" else INTERVENTION_ENCODINGS
    )
    cfg = _make_cfg(prediction_head=head)
    torch.manual_seed(0)
    model = registry[encoding](cfg)
    batch = _sample_batch(draw_outcome=(head == "marginal"))

    # Reference FP32 pass
    out_fp32 = model(
        context_data=batch["context"],
        target_data=batch["target"],
        intervention_index=batch["intervention_index"],
        outcome_index=batch["outcome_index"],
        context_int_mask=batch["context_int_mask"],
        context_scale=batch["context_scale"],
    )
    loss_fp32 = model.calculate_loss(
        out_fp32, batch["target"], batch["outcome_index"], test=False
    )

    # BF16 autocast pass (same pattern as MixedContextTrainer._forward_pass)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_amp = model(
            context_data=batch["context"],
            target_data=batch["target"],
            intervention_index=batch["intervention_index"],
            outcome_index=batch["outcome_index"],
            context_int_mask=batch["context_int_mask"],
            context_scale=batch["context_scale"],
        )
    with torch.amp.autocast(device_type="cpu", enabled=False):
        loss_amp = model.calculate_loss(
            out_amp, batch["target"], batch["outcome_index"], test=False
        )
    loss_amp.backward()

    if head == "joint":
        assert isinstance(out_amp, JointModelOutput)
        assert out_amp.component_mean.dtype == torch.float32
        assert out_amp.covariance_factor.dtype == torch.float32
        assert out_amp.covariance_diagonal.dtype == torch.float32
        assert out_amp.mixture_logits.dtype == torch.float32
        assert loss_amp.dtype == torch.float64
    else:
        assert isinstance(out_amp, ModelOutput)
        assert out_amp.pred_mean.dtype == torch.float32
        assert out_amp.pred_std.dtype == torch.float32
        assert out_amp.weights is not None and out_amp.weights.dtype == torch.float32
        assert loss_amp.dtype == torch.float32

    assert torch.isfinite(loss_amp)
    assert abs(loss_amp.item() - loss_fp32.item()) < 0.05 * max(
        1.0, abs(loss_fp32.item())
    )
    for p in model.parameters():
        assert p.dtype == torch.float32
        if p.grad is not None:
            assert p.grad.dtype == torch.float32
            assert torch.isfinite(p.grad).all()


def test_bf16_autocast_works_with_mhsa_float_mask():
    """MHSA creates a float32 -inf sample mask; BaseMultiHeadAttention must
    align it to q.dtype so SDPA does not fail under bf16 autocast."""
    cfg = _make_cfg(sample_attn_mode="MHSA", prediction_head="joint")
    torch.manual_seed(1)
    model = JOINT_INTERVENTION_ENCODINGS["layerwise"](cfg)
    batch = _sample_batch(draw_outcome=False)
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
    assert out.component_mean.dtype == torch.float32
    assert torch.isfinite(loss)


def test_mixed_train_amp_bf16_with_muon_matches_fp32_closely(tmp_path):
    """End-to-end trainer run with --amp_bf16 + --optimizer muon keeps FP32
    weights/states, runs validation in FP32, records amp_bf16 in
    resolved_optimizer_config.yaml, and tracks FP32 validation loss closely."""
    def run(name, amp_flag):
        torch.manual_seed(7)
        args = parse_args(
            [
                "--data_config", str(CONFIGS / "smoke_d5.yaml"),
                "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
                "--device", "cpu", "--no_wandb", "--epochs", "1",
                "--iterations_per_epoch", "3", "--val_iterations", "2",
                "--test_iterations", "1", "--batch_size", "2", "--num_workers", "0",
                "--lr_schedule", "cosine", "--optimizer", "muon",
                "--learning_rate", "3e-4", "--dtype", "float32",
                "--amp_bf16", amp_flag,
                "--seed", "7",
                "--results_path", str(tmp_path), "--run_name", name,
            ]
        )
        trainer, _ = build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))
        trainer.train()
        val = trainer.validate()
        return trainer, val["val_loss"]

    tr_fp32, val_fp32 = run("fp32", "false")
    tr_amp, val_amp = run("amp", "true")

    assert tr_amp.amp_bf16 is True
    assert tr_fp32.amp_bf16 is False
    assert abs(val_amp - val_fp32) < 0.05 * max(1.0, abs(val_fp32))

    # All master weights and optimizer state tensors remain FP32
    for p in tr_amp.model.parameters():
        assert p.dtype == torch.float32 and torch.isfinite(p).all()
    for state in tr_amp.optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                assert v.dtype == torch.float32

    record = yaml.safe_load(
        (tmp_path / "results" / "amp" / "resolved_optimizer_config.yaml").read_text()
    )
    assert record["amp_bf16"] is True


def test_amp_bf16_rejects_non_fp32_master_weights(tmp_path):
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--dtype", "bfloat16", "--amp_bf16", "true",
            "--no_wandb", "--results_path", str(tmp_path), "--run_name", "bad",
        ]
    )
    with pytest.raises(ValueError, match="amp_bf16 requires train_dtype=float32"):
        build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))


def test_amp_bf16_promotes_default_dtype_to_fp32(tmp_path):
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--amp_bf16", "--no_wandb",
            "--results_path", str(tmp_path), "--run_name", "auto_fp32",
        ]
    )
    trainer, _ = build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))
    assert trainer.amp_bf16 is True
    assert trainer.train_dtype == torch.float32


def test_chunked_sdpa_matches_unchunked_forward_and_backward(monkeypatch):
    """Chunking large SDPA batch dims (e.g. node attention with B*G*N > 65535
    under CUDA FlashAttention) must match unchunked SDPA exactly."""
    from CITNP.networks import attention as attn_mod

    torch.manual_seed(21)
    q0 = torch.randn(10, 4, 5, 8, requires_grad=True)
    k0 = torch.randn(10, 4, 5, 8, requires_grad=True)
    v0 = torch.randn(10, 4, 5, 8, requires_grad=True)
    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    v1 = v0.detach().clone().requires_grad_(True)
    mask = torch.zeros(10, 4, 5, 5)
    mask[..., -1] = float("-inf")

    ref = torch.nn.functional.scaled_dot_product_attention(
        q0, k0, v0, attn_mask=mask, scale=8**-0.5
    )
    monkeypatch.setattr(attn_mod, "_SDPA_MAX_BATCH", 3)
    got = attn_mod._chunked_sdpa(q1, k1, v1, attn_mask=mask, scale=8**-0.5)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    grad_out = torch.randn_like(ref)
    ref.backward(grad_out)
    got.backward(grad_out)
    torch.testing.assert_close(q1.grad, q0.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k1.grad, k0.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v1.grad, v0.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_short_seq_cuda_sdpa_matches_reference(dtype):
    """Short unmasked CUDA sequences (n <= _SDPA_SHORT_SEQ_LEN, e.g. node
    attention) route through EFFICIENT_ATTENTION (with MATH fallback for FP64)
    and match exact softmax attention forward & backward."""
    from CITNP.networks.attention import _chunked_sdpa

    torch.manual_seed(31)
    q = torch.randn(16, 4, 5, 32, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(16, 4, 5, 32, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(16, 4, 5, 32, device="cuda", dtype=dtype, requires_grad=True)
    scale = 32**-0.5

    out = _chunked_sdpa(q, k, v, attn_mask=None, scale=scale)
    ref = (
        torch.nn.functional.softmax((q.float() @ k.float().mT) * scale, dim=-1)
        @ v.float()
    )
    tol = 1e-5 if dtype in (torch.float64, torch.float32) else 2e-2
    torch.testing.assert_close(out.float(), ref, atol=tol, rtol=tol)
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
