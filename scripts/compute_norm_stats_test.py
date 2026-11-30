import dataclasses
import json
import pathlib

import numpy as np
import pytest
import torch

from openpi import transforms as _transforms
from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import norm_assets as _norm_assets
from scripts import compute_norm_stats as _compute


class _SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, num_frames: int, action_dim: int = 32):
        self.num_frames = num_frames
        self.action_dim = action_dim

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        return {
            "state": np.asarray([index, index * index], dtype=np.float32),
            "actions": np.full((3, self.action_dim), index, dtype=np.float32),
            "prompt": f"frame {index}",
        }


class _A2DSyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, num_frames: int, action_horizon: int):
        self.num_frames = num_frames
        self.action_horizon = action_horizon

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        image = np.full((2, 2, 3), index, dtype=np.uint8)
        return {
            "observation.images.top_head": image,
            "observation.images.hand_left": image,
            "observation.images.hand_right": image,
            "observation.state": np.arange(52, dtype=np.float32) + index,
            "action": np.broadcast_to(
                np.arange(40, dtype=np.float32) + index,
                (self.action_horizon, 40),
            ).copy(),
        }


class _FakeLeRobotTable:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, index):
        return self.rows[index]


class _FakeLeRobotMeta:
    def __init__(self, video_keys):
        self.video_keys = tuple(video_keys)
        self.tasks = {0: "synthetic task"}


class _FakeLeRobotDataset(torch.utils.data.Dataset):
    """Small LeRobot-shaped fixture that fails if a video query is attempted."""

    def __init__(self, state_dim, action_dim, video_keys):
        self.rows = [
            {
                "observation.state": torch.arange(state_dim, dtype=torch.float32) + frame,
                "action": torch.arange(action_dim, dtype=torch.float32) + frame * 100,
                "episode_index": torch.tensor(0),
                "frame_index": torch.tensor(frame),
                "index": torch.tensor(frame),
                "task_index": torch.tensor(0),
                "timestamp": torch.tensor(frame / 30, dtype=torch.float32),
            }
            for frame in range(5)
        ]
        self.hf_dataset = _FakeLeRobotTable(self.rows)
        self.meta = _FakeLeRobotMeta(video_keys)
        self.delta_indices = {"action": [0, 1, 2]}

    def __len__(self):
        return len(self.rows)

    def _get_query_indices(self, index, episode_index):
        del episode_index
        query = [min(max(index + delta, 0), len(self.rows) - 1) for delta in self.delta_indices["action"]]
        padding = {"action_is_pad": torch.tensor([index + delta >= len(self.rows) for delta in range(3)])}
        return {"action": query}, padding

    def _query_hf_dataset(self, query_indices):
        return {
            key: torch.stack([self.rows[index][key] for index in indices]) for key, indices in query_indices.items()
        }

    def _query_videos(self, *_args, **_kwargs):
        pytest.fail("norm computation must not decode video frames")


@pytest.mark.parametrize(
    ("config_name", "state_dim", "action_dim", "video_keys"),
    [
        (
            "pi05_a2d_10411",
            173,
            40,
            (
                "observation.images.top_head",
                "observation.images.hand_left",
                "observation.images.hand_right",
            ),
        ),
        ("pi05_franka_arrange_flowers", 23, 22, ("observation.images.side_camera_256",)),
    ],
)
def test_video_free_lerobot_path_preserves_transformed_state_and_actions(
    tmp_path, monkeypatch, config_name, state_dim, action_dim, video_keys
):
    config = _config.get_config(config_name)
    factory = config.data
    data_config = dataclasses.replace(factory, load_norm_stats=False).create(tmp_path, config.model)
    raw_dataset = _FakeLeRobotDataset(state_dim, action_dim, video_keys)
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", _FakeLeRobotDataset)

    # Match create_torch_dataset's optional prompt wrapper and ensure replacing
    # the leaf dataset leaves its outer transform intact.
    dataset = _data_loader.TransformedDataset(
        raw_dataset,
        [_transforms.PromptFromLeRobotTask(raw_dataset.meta.tasks)],
    )
    dataset = _compute._replace_lerobot_with_video_free(dataset)  # noqa: SLF001
    actual_item = dataset[1]

    # Reference LeRobot's normal row/delta-query behavior while supplying a
    # regular decoded image. The profile transforms must produce identical
    # statistics inputs from either version of the sample.
    reference_item = dict(raw_dataset.hf_dataset[1])
    query_indices, padding = raw_dataset._get_query_indices(1, 0)  # noqa: SLF001
    reference_item.update(padding)
    reference_item.update(raw_dataset._query_hf_dataset(query_indices))  # noqa: SLF001
    for camera_index, key in enumerate(video_keys):
        # Deliberately use nonzero, camera-dependent pixels so this checks that
        # image content and resolution cannot affect either normalized field.
        reference_item[key] = np.full((8, 8, 3), 37 + camera_index, dtype=np.uint8)
    reference_item = _transforms.PromptFromLeRobotTask(raw_dataset.meta.tasks)(reference_item)

    transform = _transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
    actual = transform(actual_item)
    expected = transform(reference_item)
    np.testing.assert_array_equal(actual["state"], expected["state"])
    np.testing.assert_array_equal(actual["actions"], expected["actions"])
    assert actual["prompt"] == expected["prompt"]
    for key in video_keys:
        assert actual_item[key].shape == (1, 1, 3)


@dataclasses.dataclass(frozen=True)
class _SyntheticFactory(_config.DataConfigFactory):
    repo_id: str = "synthetic"

    def create(self, assets_dirs: pathlib.Path, model_config) -> _config.DataConfig:
        return _config.DataConfig(
            repo_id=self.repo_id,
            asset_id=self.assets.asset_id or self.repo_id,
        )


def _generic_train_config(tmp_path, *, batch_size: int, num_workers: int = 0, num_frames: int = 10):
    factory = _SyntheticFactory(assets=_config.AssetsConfig(assets_dir=str(tmp_path / "shared"), asset_id="alias"))
    return dataclasses.replace(
        _config.get_config("debug"),
        name="synthetic",
        data=factory,
        batch_size=batch_size,
        num_workers=num_workers,
        assets_base_dir=str(tmp_path / "train-assets"),
    )


def test_batch_plan_keeps_non_divisible_frame_budget():
    plan = _compute._create_batch_plan(20, 4, 7, drop_last=False)  # noqa: SLF001

    assert plan.num_frames == 7
    assert plan.num_batches == 2
    assert plan.shuffle


@pytest.mark.parametrize(
    ("dataset_size", "batch_size", "max_frames", "drop_last", "error_message"),
    [
        (1, 1, None, False, "At least 2 dataset frames"),
        (5, 0, None, False, "batch_size must be positive"),
        (5, 2, 0, False, "max_frames must be positive"),
        (8, 4, 3, True, "Batch settings leave only"),
    ],
)
def test_batch_plan_rejects_invalid_or_too_small_frame_budgets(
    dataset_size, batch_size, max_frames, drop_last, error_message
):
    with pytest.raises(ValueError, match=error_message):
        _compute._create_batch_plan(dataset_size, batch_size, max_frames, drop_last=drop_last)  # noqa: SLF001


def test_max_frames_non_divisible_computes_exact_subset_and_shared_generic_path(tmp_path, monkeypatch):
    config = _generic_train_config(tmp_path, batch_size=4)
    dataset_size = 10
    monkeypatch.setattr(
        _data_loader,
        "create_torch_dataset",
        lambda *_args: _SyntheticDataset(dataset_size),
    )

    computed = _compute.main(config, max_frames=5)

    output_dir = tmp_path / "shared" / "alias"
    saved = normalize.load(output_dir)
    selected_indices = _compute._selected_indices(dataset_size, 5)  # noqa: SLF001
    expected_mean = np.asarray([np.mean(selected_indices), np.mean(np.square(selected_indices))])
    np.testing.assert_allclose(saved["state"].mean, expected_mean)
    np.testing.assert_allclose(computed["state"].mean, expected_mean)
    np.testing.assert_allclose(saved["actions"].mean, np.full(32, np.mean(selected_indices)))
    assert (output_dir / "norm_stats.json").is_file()
    assert not (output_dir / "manifest.json").exists()


def test_small_dataset_with_batch_larger_than_dataset_keeps_partial_batch(tmp_path, monkeypatch):
    config = _generic_train_config(tmp_path, batch_size=8)
    monkeypatch.setattr(
        _data_loader,
        "create_torch_dataset",
        lambda *_args: _SyntheticDataset(3),
    )

    computed = _compute.main(config)

    np.testing.assert_allclose(computed["state"].mean, np.asarray([1.0, 5.0 / 3]))


def test_generic_skip_existing_accepts_unpadded_actions_without_dataset_scan(tmp_path, monkeypatch):
    config = _generic_train_config(tmp_path, batch_size=4)
    assert config.model.action_dim == 32
    monkeypatch.setattr(_data_loader, "create_torch_dataset", lambda *args: _SyntheticDataset(3, action_dim=14))
    _compute.main(config)
    monkeypatch.setattr(
        _data_loader, "create_torch_dataset", lambda *args: pytest.fail("existing stats should not scan the dataset")
    )
    loaded = _compute.main(config, skip_existing=True)
    assert loaded["actions"].mean.shape == (14,)


@pytest.mark.parametrize(
    "config_selector",
    [
        ["pi05_a2d_10411"],
        ["--config-name", "pi05_a2d_10411"],
    ],
)
def test_cli_new_and_legacy_config_selection_keep_train_config_overrides(config_selector):
    config, options = _compute._parse_cli(  # noqa: SLF001
        [
            *config_selector,
            "--batch-size",
            "7",
            "--num-workers",
            "0",
            "--data.assets.asset-id",
            "shared-alias",
            "--data.assets.assets-dir",
            "/tmp/shared-norms",
            "--max-frames",
            "9",
            "--drop-last",
            "--skip-existing",
        ]
    )

    assert config.name == "pi05_a2d_10411"
    assert config.batch_size == 7
    assert config.num_workers == 0
    assert config.exp_name == "norm_stats"
    assert config.data.assets.asset_id == "shared-alias"
    assert config.data.assets.assets_dir == "/tmp/shared-norms"
    assert options.max_frames == 9
    assert options.drop_last
    assert options.skip_existing


def test_robot_bundle_writes_under_shared_norm_path_with_partial_final_batch(tmp_path, monkeypatch):
    config = dataclasses.replace(
        _config.get_config("pi05_a2d_10411"),
        assets_base_dir=str(tmp_path / "training-assets"),
        batch_size=2,
        num_workers=0,
    )
    monkeypatch.setattr(
        _data_loader,
        "create_torch_dataset",
        lambda data_config, action_horizon, _model: _A2DSyntheticDataset(5, action_horizon),
    )

    _compute.main(config, max_frames=3)

    layout = config.data.norm_layout(config.model)
    expected_dir = tmp_path / "training-assets" / "norms" / "a2d" / "task_8647" / layout.fingerprint
    stats = _norm_assets.load_and_validate(expected_dir, layout)
    manifest = json.loads((expected_dir / "manifest.json").read_text())
    assert manifest["computation"]["num_frames"] == 3
    assert manifest["computation"]["num_batches"] == 2
    assert stats["state"].mean.shape == (len(layout.state_idx),)
    assert stats["actions"].mean.shape == (layout.action_stats_dim,)


def test_skip_existing_rejects_incompatible_robot_bundle_before_dataset_scan(tmp_path, monkeypatch):
    base = _config.get_config("pi05_a2d_10411")
    factory = dataclasses.replace(
        base.data,
        assets=_config.AssetsConfig(assets_dir=str(tmp_path / "shared"), asset_id="alias", skip_validation=True),
    )
    config = dataclasses.replace(base, data=factory, batch_size=2, num_workers=0)
    expected_layout = factory.norm_layout(config.model)
    incompatible_layout = dataclasses.replace(expected_layout, profile="different-profile")
    stats = {
        "state": normalize.NormStats(
            mean=np.zeros(len(incompatible_layout.state_idx)),
            std=np.ones(len(incompatible_layout.state_idx)),
            q01=np.zeros(len(incompatible_layout.state_idx)),
            q99=np.ones(len(incompatible_layout.state_idx)),
        ),
        "actions": normalize.NormStats(
            mean=np.zeros(incompatible_layout.action_stats_dim),
            std=np.ones(incompatible_layout.action_stats_dim),
            q01=np.zeros(incompatible_layout.action_stats_dim),
            q99=np.ones(incompatible_layout.action_stats_dim),
        ),
    }
    output_dir = tmp_path / "shared" / "alias"
    _norm_assets.save_bundle(
        output_dir,
        stats,
        incompatible_layout,
        config_name=config.name,
        computation=_norm_assets.ComputationMetadata(
            script="test",
            max_frames=None,
            batch_size=2,
            num_workers=0,
            num_batches=1,
            drop_last=False,
            num_frames=2,
        ),
    )
    monkeypatch.setattr(
        _data_loader,
        "create_torch_dataset",
        lambda *_args: pytest.fail("skip-existing should not scan the dataset"),
    )

    with pytest.raises(ValueError, match="parameters mismatch"):
        _compute.main(config, skip_existing=True)


def test_config_selection_rejects_both_cli_forms():
    with pytest.raises(ValueError, match="either positional config selection or --config-name"):
        _compute._parse_compute_options(  # noqa: SLF001
            ["pi05_a2d_10411", "--config-name", "pi05_a2d_10411"]
        )


@pytest.mark.parametrize(
    ("max_frames", "drop_last", "expected_frames", "expected_batches"),
    [(33, False, 33, 2), (33, True, 32, 1)],
)
def test_rlds_batch_plan_bounds_max_frames_without_real_dataset(
    max_frames, drop_last, expected_frames, expected_batches, monkeypatch
):
    class _FakeRLDS:
        def __len__(self):
            return 100

        def __iter__(self):
            return iter(())

    monkeypatch.setattr(_data_loader, "create_rlds_dataset", lambda *_args, **_kwargs: _FakeRLDS())
    monkeypatch.setattr(_data_loader, "RLDSDataLoader", lambda dataset, *, num_batches: (dataset, num_batches))

    _loader, plan = _compute.create_rlds_dataloader(
        _config.DataConfig(repo_id="synthetic", rlds_data_dir="synthetic"),
        action_horizon=2,
        batch_size=32,
        max_frames=max_frames,
        drop_last=drop_last,
    )

    assert plan.num_frames == expected_frames
    assert plan.num_batches == expected_batches
