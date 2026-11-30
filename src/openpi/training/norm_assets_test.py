import dataclasses
import hashlib
import json
import logging

import numpy as np
import pytest

from openpi.shared import normalize
from openpi.training import norm_assets


def _layout(*, state_idx=(4, 2), action_idx=(2, 3, 0, 1)) -> norm_assets.NormLayout:
    return norm_assets.NormLayout(
        profile="franka_leaphand",
        repo_id="task_repo",
        state_idx=tuple(state_idx),
        action_idx=tuple(action_idx),
        action_arm_idx=(2, 3),
        action_hand_idx=(0, 1),
        action_sequence_keys=("action",),
        action_stats_dim=8,
        use_quantile_norm=True,
    )


def _metadata(**overrides) -> norm_assets.ComputationMetadata:
    values = {
        "script": "scripts/compute_norm_stats.py",
        "max_frames": 100,
        "batch_size": 16,
        "num_workers": 2,
        "num_batches": 7,
        "drop_last": False,
        "num_frames": 100,
        "action_horizon": 8,
        "model_type": "pi05",
    }
    values.update(overrides)
    return norm_assets.ComputationMetadata(**values)


def _stats(state_dim=2, action_dim=8):
    def make(dim):
        return normalize.NormStats(
            mean=np.zeros(dim),
            std=np.ones(dim),
            q01=-np.ones(dim),
            q99=np.ones(dim),
        )

    return {"state": make(state_dim), "actions": make(action_dim)}


def _save(norm_dir, *, layout=None, stats=None, config_name="test_config", computation=None):
    norm_assets.save_bundle(
        norm_dir,
        stats if stats is not None else _stats(),
        layout or _layout(),
        config_name=config_name,
        computation=computation or _metadata(),
    )


def _rewrite_stats_and_manifest_hash(norm_dir, serialized_stats):
    stats_path = norm_dir / norm_assets.NORM_STATS_FILENAME
    stats_path.write_text(serialized_stats, encoding="utf-8")
    manifest_path = norm_dir / norm_assets.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["norm_stats"]["sha256"] = hashlib.sha256(serialized_stats.encode("utf-8")).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_bundle_reuses_layout_across_configs_and_model_provenance(tmp_path):
    layout = _layout()
    _save(tmp_path, layout=layout, config_name="pi05_train", computation=_metadata(model_type="pi05"))

    first_manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert first_manifest["schema_version"] == norm_assets.SCHEMA_VERSION == 3
    assert first_manifest["parameters"] == layout.to_manifest_parameters()
    assert "model_type" not in first_manifest["parameters"]
    assert "action_horizon" not in first_manifest["parameters"]
    assert first_manifest["computation"]["model_type"] == "pi05"
    first_fingerprint = layout.fingerprint

    # Model/config provenance can change while the selected normalized layout stays reusable.
    _save(
        tmp_path,
        layout=layout,
        config_name="pi0_eval",
        computation=_metadata(model_type="pi0", action_horizon=16),
    )
    second_manifest = norm_assets.validate_bundle(tmp_path, layout)
    assert second_manifest["config_name"] == "pi0_eval"
    assert second_manifest["computation"]["model_type"] == "pi0"
    assert layout.fingerprint == first_fingerprint
    np.testing.assert_array_equal(norm_assets.load_and_validate(tmp_path, layout)["state"].mean, np.zeros(2))


def test_reordered_indices_with_same_dimensions_are_rejected(tmp_path):
    _save(tmp_path)
    reordered_layout = dataclasses.replace(_layout(), state_idx=(2, 4))
    assert reordered_layout.fingerprint != _layout().fingerprint

    with pytest.raises(ValueError, match="parameters mismatch"):
        norm_assets.validate_bundle(tmp_path, reordered_layout)
    with pytest.raises(ValueError, match="parameters mismatch"):
        _save(tmp_path, layout=reordered_layout, stats=_stats())


def test_action_stats_dimension_is_independent_of_selected_action_count(tmp_path):
    layout = dataclasses.replace(_layout(), action_idx=tuple(range(22)), action_stats_dim=32)
    _save(tmp_path, layout=layout, stats=_stats(action_dim=32))

    manifest = norm_assets.validate_bundle(tmp_path, layout)
    assert manifest["norm_stats"]["dimensions"]["actions"] == 32


def test_missing_manifest_is_rejected(tmp_path):
    normalize.save(tmp_path, _stats())

    with pytest.raises(FileNotFoundError, match="manifest"):
        norm_assets.validate_bundle(tmp_path, _layout())
    with pytest.raises(FileNotFoundError, match="manifest"):
        norm_assets.load_and_validate(tmp_path, _layout())


def test_old_schema_is_rejected_unless_validation_is_skipped(tmp_path, caplog):
    _save(tmp_path)
    manifest_path = tmp_path / norm_assets.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = 2
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Unsupported.*schema_version"):
        norm_assets.load_and_validate(tmp_path, _layout())
    with caplog.at_level(logging.WARNING):
        stats = norm_assets.load_and_validate(tmp_path, _layout(), skip_validation=True)
    assert set(stats) == {"state", "actions"}
    assert "Skipping normalization bundle" in caplog.text


def test_tampered_stats_hash_is_rejected(tmp_path):
    _save(tmp_path)
    stats_path = tmp_path / norm_assets.NORM_STATS_FILENAME
    stats_path.write_text(stats_path.read_text() + "\n")

    with pytest.raises(ValueError, match="hash mismatch"):
        norm_assets.validate_bundle(tmp_path, _layout())


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        ({"state": _stats()["state"]}, "exactly"),
        (
            {
                "state": normalize.NormStats(mean=np.zeros(2), std=np.ones(2)),
                "actions": _stats()["actions"],
            },
            "requires q01 and q99",
        ),
        (_stats(state_dim=3), "dimensions mismatch"),
    ],
)
def test_invalid_stat_keys_quantiles_and_dimensions_are_rejected(tmp_path, stats, message):
    with pytest.raises(ValueError, match=message):
        _save(tmp_path, stats=stats)


def test_rank_two_and_non_finite_arrays_are_rejected(tmp_path):
    rank_two = _stats()
    rank_two["state"] = normalize.NormStats(
        mean=np.zeros((1, 2)), std=np.ones((1, 2)), q01=-np.ones((1, 2)), q99=np.ones((1, 2))
    )
    with pytest.raises(ValueError, match="rank 1"):
        _save(tmp_path / "rank_two", stats=rank_two)

    non_finite = _stats()
    non_finite["state"].mean[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        _save(tmp_path / "non_finite", stats=non_finite)


def test_negative_std_and_reversed_quantiles_are_rejected(tmp_path):
    negative_std = _stats()
    negative_std["state"].std[0] = -1
    with pytest.raises(ValueError, match="negative"):
        _save(tmp_path / "negative_std", stats=negative_std)

    reversed_quantiles = _stats()
    reversed_quantiles["state"].q99[0] = reversed_quantiles["state"].q01[0] - 1
    with pytest.raises(ValueError, match="q99 values smaller"):
        _save(tmp_path / "reversed_quantiles", stats=reversed_quantiles)


def test_malformed_computation_metadata_is_rejected(tmp_path):
    _save(tmp_path)
    manifest_path = tmp_path / norm_assets.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["computation"]["num_frames"] = 80
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="inconsistent computation metadata"):
        norm_assets.validate_bundle(tmp_path, _layout())


def test_skip_validation_accepts_manifest_free_stats_but_requires_valid_stats_json(tmp_path):
    normalize.save(tmp_path, _stats())
    stats = norm_assets.load_and_validate(tmp_path, _layout(), skip_validation=True)
    assert set(stats) == {"state", "actions"}

    # Parsing still produces NormStats objects, but skip mode does not enforce layout dimensions.
    normalize.save(tmp_path, _stats(state_dim=1))
    mismatched_stats = norm_assets.load_and_validate(tmp_path, _layout(), skip_validation=True)
    assert mismatched_stats["state"].mean.shape == (1,)

    (tmp_path / norm_assets.NORM_STATS_FILENAME).write_text("{")
    with pytest.raises(ValueError, match="Invalid norm stats JSON"):
        norm_assets.load_and_validate(tmp_path, _layout(), skip_validation=True)

    empty_dir = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="norm_stats.json"):
        norm_assets.load_and_validate(empty_dir, _layout(), skip_validation=True)


def test_incomplete_or_incompatible_bundle_cannot_be_overwritten(tmp_path):
    incomplete_dir = tmp_path / "incomplete"
    normalize.save(incomplete_dir, _stats())
    with pytest.raises(FileExistsError, match="incomplete"):
        _save(incomplete_dir)

    incompatible_dir = tmp_path / "incompatible"
    _save(incompatible_dir)
    with pytest.raises(ValueError, match="parameters mismatch"):
        _save(incompatible_dir, layout=dataclasses.replace(_layout(), action_idx=(3, 2, 0, 1)))
