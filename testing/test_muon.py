"""Tests for Muon + AdamW (`CITNP/utils/muon.py`), per-group LR scheduling
(`CosineLRCallback`), and the `mixed_train.py` wiring."""

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.experiments.mixed_train import (
    CosineLRCallback,
    build_trainer,
    parse_args,
)
from CITNP.models.mixed_context_model import (
    INTERVENTION_ENCODINGS,
    JOINT_INTERVENTION_ENCODINGS,
)
from CITNP.utils.muon import (
    NS_COEFFICIENTS,
    MuonWithAuxAdam,
    build_optimizer,
    partition_muon_parameters,
    zeropower_via_newtonschulz5,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mixed_context_model import tiny_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "CITNP" / "experiments" / "configs"


# --------------------------------------------------------------------------- #
# Newton-Schulz and the update rule against reference implementations
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(64, 16), (16, 64), (48, 48)])
def test_newton_schulz_approximates_the_polar_factor(shape):
    torch.manual_seed(0)
    G = torch.randn(*shape)
    O = zeropower_via_newtonschulz5(G)
    assert O.shape == G.shape and O.dtype == G.dtype
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    polar = U @ Vh
    cosine = (O * polar).sum() / (O.norm() * polar.norm())
    assert cosine > 0.95
    # quintic NS5 maps singular values into roughly [0.7, 1.2], not exactly 1
    assert torch.linalg.svdvals(O).max() < 1.3
    # zero input stays zero (no NaN from the normalisation)
    zero = zeropower_via_newtonschulz5(torch.zeros(*shape))
    assert torch.isfinite(zero).all() and (zero == 0).all()


def test_batched_newton_schulz_equals_per_matrix():
    torch.manual_seed(1)
    G = torch.randn(4, 32, 16)
    batched = zeropower_via_newtonschulz5(G)
    single = torch.stack([zeropower_via_newtonschulz5(g) for g in G])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)


def _reference_muon(W, grads, lr, wd, momentum=0.95):
    """Muon as in torch.optim.Muon / NVIDIA BatchedMuon (nesterov,
    match_rms_adamw), written out step by step for one matrix."""
    W = W.clone()
    buf = torch.zeros_like(W)
    a, b, c = NS_COEFFICIENTS
    for g in grads:
        buf = momentum * buf + (1 - momentum) * g
        u = (1 - momentum) * g + momentum * buf
        x = u.T if u.size(0) > u.size(1) else u
        x = x / x.norm().clamp(min=1e-7)
        for _ in range(5):
            A = x @ x.T
            x = a * x + (b * A + c * A @ A) @ x
        x = x.T if u.size(0) > u.size(1) else x
        W = W * (1 - lr * wd) - lr * 0.2 * math.sqrt(max(W.shape)) * x
    return W


def test_muon_group_matches_reference_update():
    torch.manual_seed(2)
    W0 = torch.randn(40, 24)
    grads = [torch.randn(40, 24) for _ in range(3)]
    p = torch.nn.Parameter(W0.clone())
    opt = MuonWithAuxAdam(
        [{"params": [p], "use_muon": True, "lr": 0.01, "weight_decay": 0.1}]
    )
    for g in grads:
        p.grad = g.clone()
        opt.step()
    expected = _reference_muon(W0, grads, lr=0.01, wd=0.1)
    torch.testing.assert_close(p.detach(), expected, atol=1e-5, rtol=1e-5)
    for g in grads:  # gradients are never modified in place
        assert torch.isfinite(g).all()


@pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon needs torch >= 2.9"
)
def test_muon_group_matches_torch_optim_muon():
    """Same update as torch.optim.Muon (which NVIDIA's BatchedMuon extends).
    torch runs Newton-Schulz in bfloat16 on every device and ours in float32
    on CPU, so the parameters agree up to bfloat16 rounding (~1% of one
    step); the exact float32 formula is checked by
    test_muon_group_matches_reference_update."""
    torch.manual_seed(3)
    for shape in ((40, 24), (24, 40)):
        W0 = torch.randn(*shape)
        ours = torch.nn.Parameter(W0.clone())
        theirs = torch.nn.Parameter(W0.clone())
        opt_ours = MuonWithAuxAdam(
            [{"params": [ours], "use_muon": True, "lr": 0.01,
              "weight_decay": 0.1}]
        )  # fmt: skip
        opt_theirs = torch.optim.Muon(
            [theirs], lr=0.01, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"
        )
        for _ in range(3):
            g = torch.randn(*shape)
            ours.grad, theirs.grad = g.clone(), g.clone()
            opt_ours.step()
            opt_theirs.step()
        step_size = 0.01 * 0.2 * math.sqrt(max(shape))
        diff = (ours - theirs).abs().max().item()
        assert diff < 0.05 * step_size, diff


def test_adamw_groups_match_torch_adamw():
    torch.manual_seed(4)
    shapes = [(8, 5), (5,), (3, 3)]
    ours = [torch.nn.Parameter(torch.randn(s)) for s in shapes]
    theirs = [torch.nn.Parameter(p.detach().clone()) for p in ours]
    opt_ours = MuonWithAuxAdam(
        [
            {"params": ours[:2], "use_muon": False, "lr": 1e-2,
             "weight_decay": 0.05},
            {"params": ours[2:], "use_muon": False, "lr": 1e-2,
             "weight_decay": 0.0},
        ]
    )  # fmt: skip
    opt_theirs = torch.optim.AdamW(
        [
            {"params": theirs[:2], "weight_decay": 0.05},
            {"params": theirs[2:], "weight_decay": 0.0},
        ],
        lr=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    for _ in range(4):
        for a, b in zip(ours, theirs):
            g = torch.randn(a.shape)
            a.grad, b.grad = g.clone(), g.clone()
        opt_ours.step()
        opt_theirs.step()
    for a, b in zip(ours, theirs):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


# --------------------------------------------------------------------------- #
# Parameter partition on every encoding
# --------------------------------------------------------------------------- #
def _build_all_models():
    models = []
    for name, cls in sorted(INTERVENTION_ENCODINGS.items()):
        cfg = tiny_config(5)
        cfg.scale_conditioning = "stats"
        models.append((f"marginal-{name}", cls(cfg)))
    for name, cls in sorted(JOINT_INTERVENTION_ENCODINGS.items()):
        cfg = tiny_config(5)
        cfg.scale_conditioning = "stats"
        cfg.prediction_head = "joint"
        cfg.joint_covariance_rank = 5
        models.append((f"joint-{name}", cls(cfg)))
    return models


MODELS = _build_all_models()


@pytest.mark.parametrize("label, model", MODELS, ids=[m[0] for m in MODELS])
def test_partition_covers_every_encoding_and_protects_special_layers(
    label, model
):
    muon, decay, nodecay = partition_muon_parameters(model)
    ids = [{id(p) for p in group} for group in (muon, decay, nodecay)]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    assert set().union(*ids) == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    assert muon, label
    excluded = (
        "index_embedding", "q_mem", "inject_", "context_intervened",
        "scale_embedding", "flag_embed", "output_layer", "mean_layer",
        "factor_layer", "diagonal_layer", "logits_layer",
    )  # fmt: skip
    hidden = (
        "to_q.weight", "to_k.weight", "to_v.weight", "to_out.0.weight",
        "ff_block.0.weight", "ff_block.3.weight",
    )  # fmt: skip
    for name, p in model.named_parameters():
        if id(p) in ids[0]:
            assert p.ndim == 2 and min(p.shape) >= 16, name
            assert not any(k in name for k in excluded), name
        if p.ndim < 2:
            assert id(p) in ids[2], name  # no decay on 1D params
        if any(k in name for k in hidden):
            assert id(p) in ids[0], f"{name} should be on Muon ({label})"


# --------------------------------------------------------------------------- #
# Optimizer state and LR schedule
# --------------------------------------------------------------------------- #
def _joint_model(seed=0):
    torch.manual_seed(seed)
    cfg = tiny_config(5)
    cfg.prediction_head = "joint"
    cfg.scale_conditioning = "stats"
    return JOINT_INTERVENTION_ENCODINGS["layerwise"](cfg)


def _fake_grads(model, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        # the outcome networks of a joint model never receive gradients
        p.grad = None if "outcome" in name else torch.randn(p.shape, generator=g)


def test_state_dict_roundtrip_continues_identically():
    m1 = _joint_model()
    m2 = copy.deepcopy(m1)
    opt1 = build_optimizer(m1, optimizer_name="muon", learning_rate=3e-4)
    opt2 = build_optimizer(m2, optimizer_name="muon", learning_rate=3e-4)
    assert isinstance(opt1, MuonWithAuxAdam)
    _fake_grads(m1, 1)
    opt1.step()
    m2.load_state_dict(m1.state_dict())
    opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))
    _fake_grads(m1, 2)
    _fake_grads(m2, 2)
    opt1.step()
    opt2.step()
    for (n, a), (_, b) in zip(m1.named_parameters(), m2.named_parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=n)
    # parameters without gradients are untouched and get no optimizer state
    for n, p in m1.named_parameters():
        if "outcome" in n:
            assert p not in opt1.state


def test_default_muon_lr_equals_learning_rate():
    opt = build_optimizer(_joint_model(), optimizer_name="muon", learning_rate=3e-4)
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs == {"muon": 3e-4, "adamw": 3e-4, "adamw_nodecay": 3e-4}
    wds = {g["name"]: g["weight_decay"] for g in opt.param_groups}
    assert wds == {"muon": 0.01, "adamw": 0.01, "adamw_nodecay": 0.0}


def test_cosine_lr_scales_every_group_by_the_same_factor():
    opt = build_optimizer(
        _joint_model(), optimizer_name="muon", learning_rate=3e-4,
        muon_lr=1.5e-3,
    )  # fmt: skip
    cb = CosineLRCallback(base_lr=3e-4, warmup_ratio=0.2, min_lr_ratio=0.02)

    class _Trainer:
        total_train_steps = 10
        global_step = 0
        optimizer = opt

    trainer = _Trainer()
    cb.on_train_begin(trainer)
    for step in range(10):
        trainer.global_step = step
        cb.on_batch_begin(trainer, step)
        lrs = {g["name"]: g["lr"] for g in opt.param_groups}
        assert math.isclose(lrs["muon"] / lrs["adamw"], 5.0, rel_tol=1e-12)
        assert lrs["adamw"] == lrs["adamw_nodecay"]
    trainer.global_step = 1  # last warmup step: the peak
    cb.on_batch_begin(trainer, 1)
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert math.isclose(lrs["muon"], 1.5e-3) and math.isclose(lrs["adamw"], 3e-4)


# --------------------------------------------------------------------------- #
# mixed_train wiring and --resume_full
# --------------------------------------------------------------------------- #
def _trainer(tmp_path, run_name, epochs, *extra):
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--dtype", "float32",
            "--batch_size", "2", "--iterations_per_epoch", "2",
            "--epochs", str(epochs),
            "--val_iterations", "1", "--test_iterations", "1",
            "--num_workers", "0", "--no_wandb", "--seed", "0",
            "--optimizer", "muon", "--learning_rate", "3e-4",
            "--muon_lr", "1.5e-3", "--lr_schedule", "cosine",
            "--lr_warmup_ratio", "0.25",
            "--save_checkpoint_every_n_steps", "1000",
            "--results_path", str(tmp_path), "--run_name", run_name, *extra,
        ]
    )  # fmt: skip
    return build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))[0]


def test_mixed_train_muon_resume_full(tmp_path):
    full = _trainer(tmp_path, "full", 2)
    assert isinstance(full.optimizer, MuonWithAuxAdam)
    full.train()
    assert full.global_step == 4

    part = _trainer(tmp_path, "resumed", 1)
    part.train()
    ckpt = tmp_path / "results" / "resumed" / "last_model.pt"
    saved = torch.load(ckpt, map_location="cpu")
    resumed = _trainer(tmp_path, "resumed", 2, "--resume_full", str(ckpt))
    state = resumed.optimizer.state_dict()
    # momentum buffers and AdamW moments are restored, base LRs kept per group
    assert state["state"] and len(state["state"]) == len(saved["optimizer_state_dict"]["state"])
    for k, v in state["state"].items():
        for key, value in v.items():
            ref = saved["optimizer_state_dict"]["state"][k][key]
            if torch.is_tensor(value):
                assert torch.equal(value, ref), (k, key)
            else:
                assert value == ref, (k, key)
    assert {g["name"]: g["initial_lr"] for g in resumed.optimizer.param_groups} == {
        "muon": 1.5e-3, "adamw": 3e-4, "adamw_nodecay": 3e-4,
    }  # fmt: skip
    resumed.train()
    assert resumed.global_step == 4
    # the LR schedule depends on the step only: both runs end at the same LRs
    end_full = [g["lr"] for g in full.optimizer.param_groups]
    end_resumed = [g["lr"] for g in resumed.optimizer.param_groups]
    assert end_full == pytest.approx(end_resumed)
    for p in resumed.model.parameters():
        assert torch.isfinite(p).all()

    record = yaml.safe_load(
        (tmp_path / "results" / "full" / "resolved_optimizer_config.yaml").read_text()
    )
    assert record["optimizer"] == "muon"
    groups = {g["name"]: g for g in record["groups"]}
    assert groups["muon"]["initial_lr"] == pytest.approx(1.5e-3)
    assert groups["muon"]["adjust_lr_fn"] == "match_rms_adamw"
    assert groups["adamw"]["initial_lr"] == pytest.approx(3e-4)
    assert groups["adamw_nodecay"]["weight_decay"] == 0.0


def test_muon_lr_without_muon_optimizer_raises(tmp_path):
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--device", "cpu", "--no_wandb", "--muon_lr", "1e-3",
            "--results_path", str(tmp_path), "--run_name", "x",
        ]
    )  # fmt: skip
    with pytest.raises(ValueError, match="--muon_lr only applies"):
        build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))


def test_newton_schulz_output_is_always_contiguous():
    torch.manual_seed(11)
    for shape in ((64, 16), (16, 64), (1, 64, 16), (4, 64, 16), (4, 16, 64), (4, 32, 32)):
        G = torch.randn(*shape)
        for dt in (torch.float32, torch.bfloat16):
            O = zeropower_via_newtonschulz5(G, dtype=dt)
            assert O.shape == G.shape and O.dtype == G.dtype
            assert O.is_contiguous(), (shape, dt, O.stride())


def test_muon_generator_params_heterogeneous_steps_and_zero_lr():
    torch.manual_seed(12)
    w_muon = torch.nn.Parameter(torch.randn(32, 16))
    a1 = torch.nn.Parameter(torch.randn(16))
    a2 = torch.nn.Parameter(torch.randn(16))
    opt = MuonWithAuxAdam(
        [
            {"params": (p for p in [w_muon]), "use_muon": True, "lr": 1e-3},
            {"params": (p for p in [a1, a2]), "use_muon": False, "lr": 1e-3, "weight_decay": 0.01},
        ]
    )
    ref1 = torch.nn.Parameter(a1.detach().clone())
    ref2 = torch.nn.Parameter(a2.detach().clone())
    ref_opt = torch.optim.AdamW([ref1, ref2], lr=1e-3, weight_decay=0.01)

    # Step 1: only a1 and w_muon receive grads (a2 has grad=None)
    g_w, g1 = torch.randn_like(w_muon), torch.randn_like(a1)
    w_muon.grad, a1.grad, ref1.grad = g_w.clone(), g1.clone(), g1.clone()
    opt.step()
    ref_opt.step()
    assert opt.state[a1]["step"] == 1 and a2 not in opt.state

    # Step 2: both a1 (step 2) and a2 (step 1) receive grads -> mixed step counts
    g1b, g2b = torch.randn_like(a1), torch.randn_like(a2)
    w_muon.grad = torch.randn_like(w_muon)
    a1.grad, ref1.grad = g1b.clone(), g1b.clone()
    a2.grad, ref2.grad = g2b.clone(), g2b.clone()
    opt.step()
    ref_opt.step()
    torch.testing.assert_close(a1.detach(), ref1.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a2.detach(), ref2.detach(), atol=1e-6, rtol=1e-6)

    # Step 3: lr == 0 leaves weights unchanged while advancing optimizer state
    w_before, a1_before = w_muon.detach().clone(), a1.detach().clone()
    for g in opt.param_groups:
        g["lr"] = 0.0
    w_muon.grad = torch.randn_like(w_muon)
    a1.grad = torch.randn_like(a1)
    a2.grad = None
    opt.step()
    assert torch.equal(w_muon.detach(), w_before)
    assert torch.equal(a1.detach(), a1_before)
    assert opt.state[a1]["step"] == 3
