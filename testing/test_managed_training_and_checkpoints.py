"""Tests for self-describing checkpoints, --train_config recipes, and
Python-side --auto_resume / --force_resume management."""

from pathlib import Path

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.evaluation.model_api import load_checkpoint, load_model
from CITNP.experiments.mixed_train import (
    RESOLVED_TRAIN_CONFIG_FILE,
    apply_train_config,
    build_trainer,
    main,
    parse_args,
)
from CITNP.trainer.callbacks import CHECKPOINT_SCHEMA_VERSION

CONFIGS = (
    Path(__file__).resolve().parents[1] / "CITNP" / "experiments" / "configs"
)
TRAIN_CONFIGS = CONFIGS / "train"


def test_self_describing_checkpoint_loads_without_model_config(tmp_path):
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d5.yaml"),
            "--model_config", str(CONFIGS / "smoke_d5_model_joint.yaml"),
            "--train_config", str(TRAIN_CONFIGS / "smoke.yaml"),
            "--no_wandb",
            "--results_path", str(tmp_path),
            "--run_name", "self_desc",
        ]
    )
    trainer, _ = build_trainer(args, load_config(CONFIGS / "smoke_d5.yaml"))
    trainer.train()

    ckpt = tmp_path / "results" / "self_desc" / "last_model.pt"
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert saved["num_nodes"] == 5
    assert saved["model_config"]["prediction_head"] == "joint"
    assert "train_config" in saved and "data_config" in saved

    # Load without passing model_config or num_nodes.
    loaded = load_checkpoint(str(ckpt), device="cpu")
    assert type(loaded) is type(trainer.model)
    assert loaded.num_nodes == 5
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v.cpu()), k

    # load_model(ckpt, device="cpu") also works without model_config.
    loaded2 = load_model(str(ckpt), device="cpu")
    assert type(loaded2) is type(trainer.model)

    # Legacy checkpoint without model_config raises a clear ValueError when
    # model_config is omitted, and still loads when model_config is passed.
    legacy = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": saved["model_state_dict"]}, legacy)
    with pytest.raises(ValueError, match="no embedded model_config"):
        load_checkpoint(str(legacy), device="cpu")
    loaded_legacy = load_model(
        str(legacy),
        str(tmp_path / "results" / "self_desc" / "resolved_model_config.yaml"),
        device="cpu",
        num_nodes=5,
    )
    assert type(loaded_legacy) is type(trainer.model)


def test_train_config_precedence_and_resolved_file(tmp_path):
    # bs64_muon.yaml extends default.yaml and overrides batch_size/lr/optimizer.
    args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d3.yaml"),
            "--model_config", str(CONFIGS / "smoke_d3_model.yaml"),
            "--train_config", str(TRAIN_CONFIGS / "bs64_muon.yaml"),
            "--learning_rate", "1e-4",
            "--no_wandb",
        ]
    )
    apply_train_config(args)
    assert args.batch_size == 64
    assert args.iterations_per_epoch == 400
    assert args.optimizer == "muon"
    assert args.lr_schedule == "cosine"  # inherited from default.yaml
    assert args.learning_rate == pytest.approx(1e-4)  # CLI wins over YAML

    # Unknown key in train_config raises ValueError.
    bad = tmp_path / "bad_train.yaml"
    bad.write_text("not_a_train_key: 123\n")
    bad_args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d3.yaml"),
            "--train_config", str(bad),
        ]
    )
    with pytest.raises(ValueError, match="not_a_train_key"):
        apply_train_config(bad_args)

    # resolved_train_config.yaml is saved in the run directory.
    smoke_args = parse_args(
        [
            "--data_config", str(CONFIGS / "smoke_d3.yaml"),
            "--model_config", str(CONFIGS / "smoke_d3_model.yaml"),
            "--train_config", str(TRAIN_CONFIGS / "smoke.yaml"),
            "--no_wandb",
            "--results_path", str(tmp_path),
            "--run_name", "smoke_run",
        ]
    )
    build_trainer(smoke_args, load_config(CONFIGS / "smoke_d3.yaml"))
    resolved = yaml.safe_load(
        (tmp_path / "results" / "smoke_run" / RESOLVED_TRAIN_CONFIG_FILE).read_text()
    )
    assert resolved["batch_size"] == 4
    assert resolved["epochs"] == 1
    assert resolved["amp_bf16"] is False


def test_auto_resume_verifies_hashes_and_force_resume(tmp_path):
    base = [
        "--data_config", str(CONFIGS / "smoke_d3.yaml"),
        "--model_config", str(CONFIGS / "smoke_d3_model.yaml"),
        "--train_config", str(TRAIN_CONFIGS / "smoke.yaml"),
        "--no_wandb",
        "--results_path", str(tmp_path),
        "--run_name", "managed",
        "--auto_resume",
    ]
    trainer1, _ = main(parse_args(base))
    assert trainer1.global_step == 2
    hashes_file = tmp_path / "run_hashes" / "managed.txt"
    assert hashes_file.is_file()

    # Re-running with different CLI override aborts on hash mismatch.
    with pytest.raises(ValueError, match="different configs"):
        main(parse_args([*base, "--learning_rate", "1e-5"]))

    # Re-running with matching configs resumes cleanly (2 -> 2 steps if epochs=1,
    # so bump epochs in a copy of train_config? No, hash tracks train_config;
    # here epochs=1 is already finished so step stays 2 without FileExistsError).
    trainer2, _ = main(parse_args(base))
    assert trainer2.global_step == 2

    # Missing hash file aborts unless --force_resume is passed.
    hashes_file.unlink()
    with pytest.raises(ValueError, match="--force_resume"):
        main(parse_args(base))
    trainer3, _ = main(parse_args([*base, "--force_resume"]))
    assert trainer3.global_step == 2
    assert hashes_file.is_file()
