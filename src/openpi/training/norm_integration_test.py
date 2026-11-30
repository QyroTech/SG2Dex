"""Norm bundles across robot config, checkpoints, and standard policy loading."""

import dataclasses
import json
import sys
from types import SimpleNamespace

import etils.epath as epath
import numpy as np
import pytest
import tyro

from openpi.models import model
from openpi.models import pi0_config
from openpi.models import tokenizer
from openpi.policies import policy as policy_module
from openpi.policies import policy_config
from openpi.shared import normalize
from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import data_loader
from openpi.training import norm_assets
import openpi.transforms as transforms
from scripts import compute_norm_stats
from scripts import serve_policy


@pytest.fixture(autouse=True)
def local_tokenizer(monkeypatch):
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda *args, **kwargs: object())


def _config_for(name, tmp_path):
    return dataclasses.replace(_config.get_config(name), assets_base_dir=str(tmp_path / "assets"))


def _save_bundle(cfg):
    layout = cfg.data.norm_layout(cfg.model)
    directory = cfg.data.norm_stats_dir(cfg.assets_dirs, cfg.model)
    stats = {
        key: normalize.NormStats(
            mean=np.arange(dim, dtype=np.float32),
            std=np.ones(dim),
            q01=np.full(dim, -100.0),
            q99=np.full(dim, 100.0),
        )
        for key, dim in (("state", len(layout.state_idx)), ("actions", layout.action_stats_dim))
    }
    norm_assets.save_bundle(
        directory,
        stats,
        layout,
        config_name=cfg.name,
        computation=norm_assets.ComputationMetadata(
            script="fixture",
            max_frames=None,
            batch_size=2,
            num_workers=0,
            num_batches=1,
            drop_last=False,
            num_frames=2,
        ),
    )
    return directory, stats


@pytest.mark.parametrize("name", ["pi05_a2d_10411", "pi05_franka_arrange_flowers"])
def test_shared_layout_reuses_norm_across_config_names_and_horizons(name, tmp_path):
    cfg = _config_for(name, tmp_path)
    directory, expected = _save_bundle(cfg)
    other = dataclasses.replace(
        cfg, name="another_model_experiment", model=dataclasses.replace(cfg.model, action_horizon=32)
    )
    assert other.data.norm_stats_dir(other.assets_dirs, other.model) == directory
    loaded = other.data.create(other.assets_dirs, other.model)
    assert loaded.norm_manifest is not None
    np.testing.assert_array_equal(loaded.norm_stats["state"].mean, expected["state"].mean)


@pytest.mark.parametrize("name", ["pi05_a2d_10411", "pi05_franka_arrange_flowers"])
def test_same_size_reordered_state_rejected_and_explicit_skip_allowed(name, tmp_path):
    cfg = _config_for(name, tmp_path)
    directory, _ = _save_bundle(cfg)
    assets = _config.AssetsConfig(assets_dir=str(directory.parent), asset_id=directory.name)
    field = "state_idx" if name == "pi05_a2d_10411" else "state_indices"
    data = dataclasses.replace(cfg.data, assets=assets, **{field: tuple(reversed(getattr(cfg.data, field)))})
    with pytest.raises(ValueError, match="parameters mismatch"):
        data.create(cfg.assets_dirs, cfg.model)
    data = dataclasses.replace(data, assets=dataclasses.replace(assets, skip_validation=True))
    loaded = data.create(cfg.assets_dirs, cfg.model)
    assert loaded.norm_stats is not None
    assert loaded.norm_manifest is None


def test_plain_json_requires_explicit_skip_and_missing_file_always_fails(tmp_path):
    cfg = _config_for("pi05_a2d_10411", tmp_path)
    directory, _ = _save_bundle(cfg)
    (directory / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        cfg.data.create(cfg.assets_dirs, cfg.model)
    skipped = dataclasses.replace(cfg.data, assets=dataclasses.replace(cfg.data.assets, skip_validation=True))
    assert skipped.create(cfg.assets_dirs, cfg.model).norm_stats is not None
    (directory / "norm_stats.json").unlink()
    with pytest.raises(FileNotFoundError):
        skipped.create(cfg.assets_dirs, cfg.model)


def test_compute_reuses_compatible_robot_bundle_without_dataset_scan(tmp_path, monkeypatch):
    cfg = _config_for("pi05_a2d_10411", tmp_path)
    _, expected = _save_bundle(cfg)
    other = dataclasses.replace(cfg, name="another_experiment")
    monkeypatch.setattr(
        data_loader, "create_torch_dataset", lambda *args: pytest.fail("compatible existing norm should not read data")
    )
    actual = compute_norm_stats.main(other, skip_existing=True)
    np.testing.assert_array_equal(actual["actions"].mean, expected["actions"].mean)


def test_training_and_serving_cli_expose_explicit_validation_bypass(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "pi05_a2d_10411",
            "--exp-name",
            "fixture",
            "--data.assets.skip-validation",
        ],
    )
    cfg = _config.cli()
    assert cfg.data.assets.skip_validation
    args = tyro.cli(
        serve_policy.Args,
        args=[
            "policy:checkpoint",
            "--policy.config",
            cfg.name,
            "--policy.dir",
            "unused",
            "--policy.skip-norm-validation",
        ],
    )
    assert args.policy.skip_norm_validation


def test_checkpoint_saves_active_stats_and_manifest_then_loads_without_training_assets(tmp_path, monkeypatch):
    cfg = _config_for("pi05_franka_arrange_flowers", tmp_path)
    source, expected = _save_bundle(cfg)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    checkpoint = tmp_path / "checkpoint"

    class Manager:
        def save(self, step, items):
            assert step == 7
            items["assets"](epath.Path(checkpoint / "assets"))

    monkeypatch.setattr(checkpoints, "_split_params", lambda state: (state, {}))
    checkpoints.save_state(Manager(), object(), SimpleNamespace(data_config=lambda: data_config), 7)
    norm_dir = checkpoint / "assets" / data_config.asset_id
    manifest = norm_assets.validate_bundle(norm_dir, cfg.data.norm_layout(cfg.model))
    assert manifest["config_name"] == cfg.name
    assert json.loads((norm_dir / "norm_stats.json").read_text())["norm_stats"]

    # Inference must not depend on external assets still being available.
    (source / "norm_stats.json").unlink()
    calls = []
    monkeypatch.setattr(model, "restore_params", lambda *args, **kwargs: {})
    monkeypatch.setattr(pi0_config.Pi0Config, "load", lambda *args, **kwargs: object())
    monkeypatch.setattr(policy_module, "Policy", lambda *args, **kwargs: calls.append(kwargs))
    policy_config.create_trained_policy(cfg, checkpoint)
    assert calls
    normalize_input = next(t for t in calls[0]["transforms"] if isinstance(t, transforms.Normalize))
    np.testing.assert_array_equal(normalize_input.norm_stats["state"].mean, expected["state"].mean)
    (norm_dir / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        policy_config.create_trained_policy(cfg, checkpoint)
    skipped = dataclasses.replace(
        cfg, data=dataclasses.replace(cfg.data, assets=dataclasses.replace(cfg.data.assets, skip_validation=True))
    )
    policy_config.create_trained_policy(skipped, checkpoint)
