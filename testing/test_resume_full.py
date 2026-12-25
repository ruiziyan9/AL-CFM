"""--resume_full continues a run from an epoch-boundary checkpoint."""

from pathlib import Path

import pytest
import torch

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.experiments.mixed_train import build_trainer, parse_args

CONFIGS = (
    Path(__file__).resolve().parents[1] / "CITNP" / "experiments" / "configs"
)


def _args(tmp_path, epochs, *extra):
    return parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d3.yaml"),
            "--model_config", str(CONFIGS / "smoke_d3_model_extra_node_stats.yaml"),
            "--device", "cpu", "--dtype", "float32",
            "--batch_size", "4", "--iterations_per_epoch", "3",
            "--epochs", str(epochs), "--val_iterations", "1", "--test_iterations", "1",
            "--num_workers", "0", "--no_wandb", "--seed", "0",
            "--save_checkpoint_every_n_steps", "1000",
            "--results_path", str(tmp_path), "--run_name", "r", *extra,
        ]
    )  # fmt: skip


def test_resume_full_restores_state_and_continues(tmp_path):
    cfg = load_config(CONFIGS / "smoke_d3.yaml")
    trainer, _ = build_trainer(_args(tmp_path, 1), cfg)
    trainer.train()
    ckpt = tmp_path / "results" / "r" / "last_model.pt"
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["global_step"] == 3 and "best_val_loss" in saved

    # a fresh launch of the same run name is still refused
    with pytest.raises(FileExistsError):
        build_trainer(_args(tmp_path, 2), cfg)

    t2, _ = build_trainer(_args(tmp_path, 2, "--resume_full", str(ckpt)), cfg)
    assert t2.global_step == 3 and t2.current_epoch == 1
    for k, v in t2.model.state_dict().items():
        assert torch.equal(v.cpu(), saved["model_state_dict"][k]), k
    assert t2.optimizer.state_dict()["state"], "Adam state not restored"
    t2.train()
    assert t2.global_step == 6
    assert torch.load(ckpt, map_location="cpu")["global_step"] == 6


def test_resume_full_rejects_mid_epoch_checkpoint(tmp_path):
    cfg = load_config(CONFIGS / "smoke_d3.yaml")
    trainer, _ = build_trainer(_args(tmp_path, 1), cfg)
    trainer.train()
    ckpt = tmp_path / "results" / "r" / "last_model.pt"
    state = torch.load(ckpt, map_location="cpu")
    state["global_step"] = 2
    torch.save(state, ckpt)
    with pytest.raises(ValueError, match="mid-epoch"):
        build_trainer(_args(tmp_path, 2, "--resume_full", str(ckpt)), cfg)


def test_resume_full_and_fine_tune_from_exclusive(tmp_path):
    cfg = load_config(CONFIGS / "smoke_d3.yaml")
    with pytest.raises(ValueError, match="exclusive"):
        build_trainer(
            _args(
                tmp_path, 1, "--resume_full", "x.pt", "--fine_tune_from", "y.pt"
            ),
            cfg,
        )


def test_fine_tune_from_and_auto_resume_resubmission(tmp_path):
    """--fine_tune_from loads weights strictly with a fresh Muon/CosineLR state,
    records provenance, survives Slurm-style --auto_resume resubmission, and
    rejects a mismatched --fine_tune_from under the same --run_name."""
    from CITNP.experiments.mixed_train import main as train_main

    # 1. Base run (1 epoch, Muon + cosine)
    base_args = _args(
        tmp_path, 1, "--optimizer", "muon", "--lr_schedule", "cosine"
    )
    train_main(base_args)
    base_ckpt = tmp_path / "results" / "r" / "last_model.pt"
    base_state = torch.load(base_ckpt, map_location="cpu", weights_only=False)

    # 2. First fine-tune submission with --auto_resume (epochs=2)
    ft_argv = [
        "--data_config", str(CONFIGS / "smoke_d3.yaml"),
        "--model_config", str(CONFIGS / "smoke_d3_model_extra_node_stats.yaml"),
        "--device", "cpu", "--dtype", "float32",
        "--batch_size", "4", "--iterations_per_epoch", "3",
        "--epochs", "2", "--val_iterations", "1", "--test_iterations", "1",
        "--num_workers", "0", "--no_wandb", "--seed", "1",
        "--optimizer", "muon", "--learning_rate", "1e-4",
        "--lr_schedule", "cosine", "--lr_warmup_ratio", "0.1",
        "--save_checkpoint_every_n_steps", "1000",
        "--results_path", str(tmp_path), "--run_name", "ft",
        "--auto_resume", "--fine_tune_from", str(base_ckpt),
    ]
    ft_trainer, _ = train_main(parse_args(ft_argv))
    assert ft_trainer.global_step == 6
    ft_ckpt = tmp_path / "results" / "ft" / "last_model.pt"
    ft_state = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    assert ft_state["fine_tune_from"] == str(base_ckpt)
    assert any(
        not torch.equal(ft_state["model_state_dict"][k], base_state["model_state_dict"][k])
        for k in ft_state["model_state_dict"]
    )

    # 3. Simulate Slurm wall-time preemption after epoch 1 (global_step=3), then
    #    resubmit the EXACT same command (still passing --fine_tune_from and
    #    --auto_resume): must resume cleanly from ft/last_model.pt to step 6.
    ft_state["global_step"] = 3
    ft_state["epoch"] = 0
    torch.save(ft_state, ft_ckpt)
    ft_trainer2, _ = train_main(parse_args(ft_argv))
    assert ft_trainer2.global_step == 6
    ft_state2 = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    assert ft_state2["global_step"] == 6
    assert ft_state2["fine_tune_from"] == str(base_ckpt)

    # 4. Resubmitting with a DIFFERENT --fine_tune_from under the same run_name
    #    must be caught by the resume guard.
    other_ckpt = tmp_path / "results" / "r" / "best_model.pt"
    bad_argv = list(ft_argv)
    bad_argv[bad_argv.index("--fine_tune_from") + 1] = str(other_ckpt)
    with pytest.raises(ValueError, match="different configs"):
        train_main(parse_args(bad_argv))
