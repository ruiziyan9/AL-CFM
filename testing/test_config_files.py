"""Config inheritance with `extends` (CITNP/utils/config_files.py), Python
managed-run dry-run / fingerprinting (mixed_train.py), and the unified Slurm
wrappers under scripts/slurm/{bmrc,arc}/."""

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from CITNP.datasets.create_mixed_regime_chunks import load_config
from CITNP.datasets.mixed_regime_generator import MixedRegimeConfig
from CITNP.experiments.mixed_train import MODEL_KEYS, main, parse_args
from CITNP.utils.config_files import (
    config_file_chain,
    config_fingerprint,
    load_config_mapping,
)

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "CITNP" / "experiments" / "configs"
TRAIN_SCRIPTS = {
    "bmrc": REPO / "scripts" / "slurm" / "bmrc" / "train.sh",
    "arc": REPO / "scripts" / "slurm" / "arc" / "train.sh",
}
SHIPPED_CONFIGS = sorted(CONFIGS.glob("*.yaml"))
SHIPPED_TRAIN_CONFIGS = sorted((CONFIGS / "train").glob("*.yaml"))
CHILD = CONFIGS / "oracle_d5_iw_a15.yaml"
PARENT = CONFIGS / "oracle_d3_iw_a15.yaml"
MODEL_CONFIG = CONFIGS / "smoke_d3_model.yaml"

needs_bash = pytest.mark.skipif(
    shutil.which("bash") is None,
    reason="bash is needed to run Slurm wrapper scripts",
)


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _is_model_config(path: Path) -> bool:
    return set(load_config_mapping(path)) <= set(MODEL_KEYS)


def _train_script_dry_run(
    tmp_path: Path,
    cluster: str,
    data_config: Path,
    model_config: Path,
    extra_environment: dict[str, str] | None = None,
):
    """Run scripts/slurm/<cluster>/train.sh with DRY_RUN=1; returns the
    completed process (not checked)."""
    environment = {
        "PATH": os.environ["PATH"],
        "USER": "tester",
        "DRY_RUN": "1",
        "REPO": str(tmp_path / "no_such_checkout"),
        "OUT": str(tmp_path / "out"),
        "DATA_CFG": str(data_config),
        "MODEL_CFG": str(model_config),
        **(extra_environment or {}),
    }
    return subprocess.run(
        ["bash", str(TRAIN_SCRIPTS[cluster])],
        env=environment,
        capture_output=True,
        text=True,
    )


def _python_dry_run(
    tmp_path: Path,
    capsys,
    data_config: Path,
    model_config: Path,
    extra_args: list[str] | None = None,
) -> str:
    argv = [
        "--data_config", str(data_config),
        "--model_config", str(model_config),
        "--results_path", str(tmp_path / "out"),
        "--auto_resume",
        "--auto_oracle_bank",
        "--dry_run",
        *(extra_args or []),
    ]
    main(parse_args(argv))
    return capsys.readouterr().out


# ------------------------------------------------------------- merge rules


def test_child_key_overrides_parent_and_other_parent_keys_survive(tmp_path):
    _write(tmp_path, "parent.yaml", "alpha: 1\nbeta: [1, 2]\ngamma: kept\n")
    child = _write(tmp_path, "child.yaml", "extends: parent.yaml\nbeta: [3]\n")
    assert load_config_mapping(child) == {
        "alpha": 1,
        "beta": [3],
        "gamma": "kept",
    }
    assert config_file_chain(child) == [tmp_path / "parent.yaml", child]


def test_later_parent_wins_and_child_wins_over_both(tmp_path):
    _write(tmp_path, "first.yaml", "alpha: first\nbeta: first\ngamma: first\n")
    _write(tmp_path, "second.yaml", "beta: second\ngamma: second\n")
    child = _write(
        tmp_path,
        "child.yaml",
        "extends: [first.yaml, second.yaml]  # two parents\ngamma: child\n",
    )
    assert load_config_mapping(child) == {
        "alpha": "first",
        "beta": "second",
        "gamma": "child",
    }
    assert config_file_chain(child) == [
        tmp_path / "first.yaml",
        tmp_path / "second.yaml",
        child,
    ]


def test_dictionary_value_is_replaced_whole_not_merged(tmp_path):
    _write(tmp_path, "parent.yaml", "graph_degrees: {3: [1, 2, 3], 4: [2]}\n")
    child = _write(
        tmp_path,
        "child.yaml",
        "extends: parent.yaml\ngraph_degrees: {5: [2, 4]}\n",
    )
    assert load_config_mapping(child) == {"graph_degrees": {5: [2, 4]}}


def test_parents_are_resolved_recursively_relative_to_the_naming_file(tmp_path):
    _write(tmp_path, "shared/grandparent.yaml", "alpha: 1\nbeta: 1\ngamma: 1\n")
    _write(tmp_path, "shared/parent.yaml", "extends: grandparent.yaml\nbeta: 2\n")
    child = _write(
        tmp_path, "child.yaml", "extends: shared/parent.yaml\ngamma: 3\n"
    )
    assert load_config_mapping(child) == {"alpha": 1, "beta": 2, "gamma": 3}
    assert "extends" not in load_config_mapping(child)
    assert [file.name for file in config_file_chain(child)] == [
        "grandparent.yaml",
        "parent.yaml",
        "child.yaml",
    ]


def test_extends_in_a_json_config_is_rejected(tmp_path):
    # train.sh cannot read `extends` from JSON, so its fingerprint would
    # silently miss the parents.
    _write(tmp_path, "parent.yaml", "alpha: 1\n")
    child = _write(
        tmp_path, "child.json", '{"extends": "parent.yaml", "beta": 2}'
    )
    with pytest.raises(ValueError, match=r"child\.json.*only supported in YAML"):
        load_config_mapping(child)
    with pytest.raises(ValueError, match=r"child\.json"):
        config_file_chain(child)
    # A JSON config without extends still loads, also as a YAML file's parent.
    plain = _write(tmp_path, "plain.json", '{"alpha": 1, "beta": 1}')
    assert load_config_mapping(plain) == {"alpha": 1, "beta": 1}
    yaml_child = _write(
        tmp_path, "yaml_child.yaml", "extends: plain.json\nbeta: 2\n"
    )
    assert load_config_mapping(yaml_child) == {"alpha": 1, "beta": 2}


def test_cycle_raises_value_error_naming_the_file(tmp_path):
    first = _write(tmp_path, "first.yaml", "extends: nested/second.yaml\n")
    _write(tmp_path, "nested/second.yaml", "extends: ../first.yaml\n")
    with pytest.raises(ValueError, match=r"first\.yaml.*cycle"):
        load_config_mapping(first)
    with pytest.raises(ValueError, match="cycle"):
        config_file_chain(first)
    own_parent = _write(tmp_path, "own_parent.yaml", "extends: own_parent.yaml\n")
    with pytest.raises(ValueError, match=r"own_parent\.yaml"):
        load_config_mapping(own_parent)


def test_file_that_is_not_a_mapping_raises_value_error_naming_the_file(tmp_path):
    path = _write(tmp_path, "a_list.yaml", "- 1\n- 2\n")
    with pytest.raises(ValueError, match=r"a_list\.yaml"):
        load_config_mapping(path)


def test_extends_written_over_several_lines_is_rejected(tmp_path):
    # train.sh reads the `extends:` line as text, so a form it cannot read
    # must fail in Python instead of giving a fingerprint that misses parents.
    _write(tmp_path, "parent.yaml", "alpha: 1\n")
    child = _write(tmp_path, "child.yaml", "extends:\n  - parent.yaml\n")
    with pytest.raises(ValueError, match="single line"):
        load_config_mapping(child)
    not_a_path = _write(tmp_path, "not_a_path.yaml", "extends: 3\n")
    with pytest.raises(ValueError, match=r"not_a_path\.yaml"):
        load_config_mapping(not_a_path)


# ----------------------------------------------------- the shipped configs


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_file_without_extends_resolves_to_plain_yaml(path):
    raw = yaml.safe_load(path.read_text())
    if "extends" in raw:
        pytest.skip("this config uses extends")
    resolved = load_config_mapping(path)
    assert resolved == raw
    assert list(resolved) == list(raw)  # same key order
    assert config_file_chain(path) == [path]


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_every_shipped_config_loads_and_data_configs_are_unchanged(path):
    resolved = load_config_mapping(path)
    assert isinstance(resolved, dict) and resolved
    raw = yaml.safe_load(path.read_text())
    if _is_model_config(path) or "extends" in raw:
        return
    # A data config without extends: the same prior as before inheritance
    # existed, when the file's own contents were passed to MixedRegimeConfig.
    assert load_config(path) == MixedRegimeConfig(**raw)


def test_five_variable_config_differs_from_its_parent_in_stated_fields_only():
    child = dataclasses.asdict(load_config(CHILD))  # passes validation
    parent = dataclasses.asdict(load_config(PARENT))
    assert yaml.safe_load(CHILD.read_text()) == {
        "extends": "oracle_d3_iw_a15.yaml",
        "num_variables": [5],
        "graph_type": ["ER", "ER", "SF", "FC"],
        "graph_degrees": {5: [3, 5, 8, 9]},
        "k_max": 5,
        "p_k0": 0.25,
        "p_geom": 0.3,
        "n_ctx_range": [64, 360],
        "n_qry": 60,
        "qry_mode": "grouped",
        "qry_groups": [1, 2, 3, 4, 5],
        "n_obs_min": 32,
    }
    # qry_mode and n_obs_min restate the parent's values.
    differing = {key for key in child if child[key] != parent[key]}
    assert differing == {
        "num_variables",
        "graph_type",
        "graph_degrees",
        "k_max",
        "p_k0",
        "p_geom",
        "n_ctx_range",
        "n_qry",
        "qry_groups",
    }
    assert list(child["num_variables"]) == [5]
    assert {int(d): list(v) for d, v in child["graph_degrees"].items()} == {
        5: [3, 5, 8, 9]
    }
    assert config_file_chain(CHILD) == [PARENT, CHILD]


# ------------------------------ managed dry-run & unified Slurm train wrappers


@pytest.mark.parametrize(
    "path", SHIPPED_TRAIN_CONFIGS, ids=lambda path: path.name
)
def test_every_shipped_train_config_loads(path):
    from CITNP.experiments.mixed_train import TRAIN_KEYS

    resolved = load_config_mapping(path)
    assert isinstance(resolved, dict) and resolved
    assert set(resolved) <= set(TRAIN_KEYS)


def test_python_dry_run_reports_chain_and_fingerprint(tmp_path, capsys):
    out = _python_dry_run(tmp_path, capsys, CHILD, MODEL_CONFIG)
    fp = config_fingerprint(CHILD)
    assert f"DATA_CFG={CHILD} (fingerprint {fp})" in out
    data_section = out.split("DATA_CFG=", 1)[1].split("MODEL_CFG=")[0]
    listed = [Path(line) for line in re.findall(r"^#     (.+)$", data_section, re.M)]
    assert listed == config_file_chain(CHILD)

    # Editing a parent changes the child's fingerprint.
    parent = _write(tmp_path, "parent.yaml", "alpha: 1\n")
    child = _write(tmp_path, "child.yaml", "extends: parent.yaml\nbeta: 2\n")
    before = config_fingerprint(child)
    joined = b"".join(file.read_bytes() for file in config_file_chain(child))
    assert before == hashlib.sha1(joined).hexdigest()[:10]
    parent.write_text("alpha: 5\n")
    assert config_fingerprint(child) != before


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_fingerprint_of_file_without_extends_is_unchanged(path):
    if "extends" in yaml.safe_load(path.read_text()):
        pytest.skip("this config uses extends")
    expected = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    assert config_fingerprint(path) == expected
    assert config_file_chain(path) == [path]


def test_python_dry_run_aborts_on_cycle_and_missing_parent(tmp_path, capsys):
    first = _write(tmp_path, "first.yaml", "extends: nested/second.yaml\n")
    _write(tmp_path, "nested/second.yaml", "extends: ../first.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        _python_dry_run(tmp_path, capsys, first, MODEL_CONFIG)

    orphan = _write(tmp_path, "orphan.yaml", "extends: no_such_parent.yaml\n")
    with pytest.raises(FileNotFoundError, match="no_such_parent.yaml"):
        _python_dry_run(tmp_path, capsys, orphan, MODEL_CONFIG)


@needs_bash
@pytest.mark.parametrize("cluster", ["bmrc", "arc"])
def test_skip_oracle_bank_trains_without_a_bank(tmp_path, cluster):
    result = _train_script_dry_run(
        tmp_path, cluster, CHILD, MODEL_CONFIG, {"SKIP_ORACLE_BANK": "1"}
    )
    assert result.returncode == 0, result.stderr
    assert "--auto_oracle_bank" not in result.stdout
    assert "--train_config CITNP/experiments/configs/train/default.yaml" in result.stdout
    assert "CITNP.experiments.mixed_train" in result.stdout


@needs_bash
@pytest.mark.parametrize("cluster", ["bmrc", "arc"])
def test_oracle_bank_is_used_unless_skipped(tmp_path, cluster):
    unset = _train_script_dry_run(tmp_path, cluster, PARENT, MODEL_CONFIG)
    assert unset.returncode == 0, unset.stderr
    assert "--auto_oracle_bank" in unset.stdout
    assert "--auto_resume" in unset.stdout

    zero = _train_script_dry_run(
        tmp_path, cluster, PARENT, MODEL_CONFIG, {"SKIP_ORACLE_BANK": "0"}
    )
    assert zero.returncode == 0 and zero.stdout == unset.stdout


@needs_bash
def test_bmrc_and_arc_train_wrappers_emit_same_hyperparameters(tmp_path):
    """BMRC and ARC share the exact same default train_config (no drift)."""
    bmrc = _train_script_dry_run(tmp_path, "bmrc", CHILD, MODEL_CONFIG)
    arc = _train_script_dry_run(tmp_path, "arc", CHILD, MODEL_CONFIG)
    assert bmrc.returncode == 0 and arc.returncode == 0
    # Drop the first header line (which names cluster=bmrc vs cluster=arc)
    bmrc_body = bmrc.stdout.splitlines()[1:]
    arc_body = arc.stdout.splitlines()[1:]
    assert bmrc_body == arc_body


# ------------------------------------------------------ readers use extends


def test_model_config_with_extends_is_checked_on_the_resolved_keys(tmp_path):
    from CITNP.experiments.mixed_train import apply_model_config, parse_args

    child = _write(
        tmp_path,
        "wider_model.yaml",
        f"extends: {MODEL_CONFIG}\nd_model: 128\n",
    )
    base = yaml.safe_load(MODEL_CONFIG.read_text())
    data_config = ["--data_config", str(CONFIGS / "smoke_d3.yaml")]
    args = parse_args([*data_config, "--model_config", str(child), "--no_wandb"])
    apply_model_config(args)
    assert args.d_model == 128
    assert args.nhead == base["nhead"]

    _write(tmp_path, "bad_parent.yaml", "not_a_model_key: 1\n")
    bad_child = _write(
        tmp_path, "bad_child.yaml", "extends: bad_parent.yaml\nd_model: 64\n"
    )
    args = parse_args(
        [*data_config, "--model_config", str(bad_child), "--no_wandb"]
    )
    with pytest.raises(ValueError, match="not_a_model_key"):
        apply_model_config(args)


def test_run_directory_records_the_resolved_data_config(tmp_path):
    from CITNP.experiments.mixed_train import build_trainer, parse_args

    _write(
        tmp_path,
        "smaller_queries.yaml",
        f"extends: {CONFIGS / 'smoke_d3.yaml'}\nn_qry: 12\n",
    )
    data_config_path = tmp_path / "smaller_queries.yaml"
    args = parse_args(
        [
            "--data_config", str(data_config_path),
            "--model_config", str(MODEL_CONFIG),
            "--device", "cpu", "--dtype", "float32",
            "--batch_size", "4", "--iterations_per_epoch", "1", "--epochs", "1",
            "--val_iterations", "1", "--test_iterations", "1",
            "--num_workers", "0", "--no_wandb", "--seed", "0",
            "--results_path", str(tmp_path), "--run_name", "r",
        ]
    )  # fmt: skip
    data_config = load_config(data_config_path)
    build_trainer(args, data_config)
    recorded = yaml.safe_load(
        (tmp_path / "results" / "r" / "resolved_data_config.yaml").read_text()
    )
    assert recorded["n_qry"] == 12
    # The record alone rebuilds the prior the run was trained on.
    assert MixedRegimeConfig(**recorded) == data_config


def test_data_directory_records_the_fingerprint_of_the_whole_chain(tmp_path):
    from CITNP.datasets.create_mixed_regime_chunks import write_config
    from CITNP.datasets.dataset_config import file_fingerprint

    parent = _write(
        tmp_path, "parent.yaml", (CONFIGS / "smoke_d3.yaml").read_text()
    )
    child = _write(tmp_path, "child.yaml", "extends: parent.yaml\nn_qry: 12\n")
    data_directory = tmp_path / "data"
    data_directory.mkdir()

    def recorded_fingerprint() -> str:
        write_config(
            load_config(child),
            data_directory,
            num_tasks=8,
            chunk_size=4,
            base_seed=0,
            split="train",
            prior_config_file=child,
        )
        info = json.loads((data_directory / "config.json").read_text())
        return info["prior_config_fingerprint"]

    before = recorded_fingerprint()
    assert before == config_fingerprint(child)
    assert before != file_fingerprint(child)  # not the child file alone

    # Editing only a comment of the parent changes the fingerprint, but the
    # prior is the same, so the existing directory is still accepted.
    parent.write_text("# a new comment\n" + parent.read_text())
    after = recorded_fingerprint()
    assert after == config_fingerprint(child) != before

    # A parent edit that changes the prior is still refused, as before.
    changed_prior = parent.read_text().replace(
        "n_ctx_range: [64, 256]", "n_ctx_range: [64, 128]"
    )
    assert changed_prior != parent.read_text()
    parent.write_text(changed_prior)
    with pytest.raises(ValueError, match="different generation settings"):
        recorded_fingerprint()
