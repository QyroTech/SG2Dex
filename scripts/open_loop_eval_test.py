import dataclasses
import json
import pathlib

import numpy as np
import pytest

from openpi import transforms
from openpi.models import tokenizer
from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training import data_loader
from openpi.training import norm_assets
from scripts import open_loop_eval


def test_parse_episode_selection_is_deterministic_and_validates_ids():
    available = [4, 1, 9, 2]
    assert open_loop_eval.parse_episode_selection("all", available) == [1, 2, 4, 9]
    assert open_loop_eval.parse_episode_selection("9,1", available) == [9, 1]
    assert open_loop_eval.parse_episode_selection(
        "", available, seed=17, count=2
    ) == open_loop_eval.parse_episode_selection("", available, seed=17, count=2)
    with pytest.raises(ValueError, match="not available"):
        open_loop_eval.parse_episode_selection("3", available)
    with pytest.raises(ValueError, match="duplicates"):
        open_loop_eval.parse_episode_selection("1,1", available)


def test_metric_accumulator_reports_overall_arm_hand_and_samples():
    accumulator = open_loop_eval.MetricAccumulator(
        {
            "overall": np.arange(4),
            "arm": np.arange(2),
            "hand": np.arange(2, 4),
        }
    )
    accumulator.add(np.zeros((2, 4)), np.ones((2, 4)))
    metrics = accumulator.as_dict()

    assert accumulator.samples == 1
    assert metrics["overall"]["samples"] == 1
    assert metrics["arm"]["samples"] == 1
    assert metrics["hand"]["samples"] == 1
    assert metrics["overall"]["mse"] == pytest.approx(1.0)
    assert metrics["overall"]["mae"] == pytest.approx(1.0)
    assert metrics["arm"]["mean_l2"] == pytest.approx(2**0.5)
    assert metrics["hand"]["mean_l2"] == pytest.approx(2**0.5)


def test_metric_accumulator_rejects_mismatched_chunks():
    accumulator = open_loop_eval.MetricAccumulator({"overall": np.arange(2)})
    with pytest.raises(ValueError, match="matching"):
        accumulator.add(np.zeros((2, 2)), np.zeros((3, 2)))


def test_metric_accumulator_rejects_nonfinite_values():
    accumulator = open_loop_eval.MetricAccumulator({"overall": np.arange(2)})
    with pytest.raises(ValueError, match="finite"):
        accumulator.add(np.full((2, 2), np.nan), np.zeros((2, 2)))


def test_episode_ranges_use_metadata_through_prompt_wrapper():
    class Dataset:
        def __init__(self):
            self.episode_data_index = {"from": np.array([0, 4]), "to": np.array([4, 9])}

        def __len__(self):
            return 9

        def __getitem__(self, index):
            pytest.fail(f"Reading frame {index} would decode video just to locate an episode")

    dataset = data_loader.TransformedDataset(Dataset(), [transforms.PromptFromLeRobotTask({0: "task"})])

    assert open_loop_eval._episode_ranges(dataset) == {0: (0, 4), 1: (4, 9)}  # noqa: SLF001


@pytest.mark.parametrize("profile", ["a2d", "franka_leap"])
def test_evaluate_uses_checkpoint_norm_and_same_sample_targets(profile, monkeypatch, tmp_path):
    """Exercise the real target pipeline with checkpoint stats and a stub model."""
    cfg = _config.get_config(f"pi05_{profile}")
    factory = dataclasses.replace(cfg.data, repo_id="fixture/robot", default_prompt="fallback")
    if profile == "a2d":
        factory = dataclasses.replace(factory, action_arm_idx=(3, 0), action_hand_idx=(2,))
        action_order = [0, 2, 3]
        raw_dim = 4
        norm_dim = cfg.model.action_dim
        state_dim = 30
        cameras = factory.camera_keys
    else:
        action_order = list(range(22))
        raw_dim = norm_dim = 22
        state_dim = 23
        cameras = (factory.camera_key,)
    factory = dataclasses.replace(
        factory, assets=_config.AssetsConfig(assets_dir=str(tmp_path / "stale"), asset_id=factory.repo_id)
    )
    cfg = dataclasses.replace(cfg, data=factory, model=dataclasses.replace(cfg.model, action_horizon=3))

    def stats(dim, offset):
        return normalize.NormStats(
            mean=np.full(dim, offset),
            std=np.full(dim, 2.0),
            q01=np.full(dim, offset - 100),
            q99=np.full(dim, offset + 100),
        )

    checkpoint = tmp_path / "checkpoint"
    norm_dir = checkpoint / "assets" / factory.repo_id
    checkpoint_stats = {"state": stats(state_dim, 17.0), "actions": stats(norm_dim, 29.0)}
    norm_assets.save_bundle(
        norm_dir,
        checkpoint_stats,
        factory.norm_layout(cfg.model),
        config_name=cfg.name,
        computation=norm_assets.ComputationMetadata(
            script="fixture",
            max_frames=None,
            batch_size=1,
            num_workers=0,
            num_batches=4,
            drop_last=False,
            num_frames=4,
        ),
    )
    normalize.save(
        tmp_path / "stale" / factory.repo_id, {"state": stats(state_dim, -200), "actions": stats(norm_dim, -300)}
    )

    class Tokenizer:
        def __init__(self, *args, **kwargs):
            pass

        def tokenize(self, prompt, state=None):
            return np.zeros(4, dtype=np.int32), np.ones(4, dtype=np.bool_)

    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", Tokenizer)
    samples = []
    for index in range(4):
        sample = {
            "observation.state": np.arange(state_dim, dtype=np.float32),
            "action": np.arange(3 * raw_dim, dtype=np.float32).reshape(3, raw_dim) + 10 * index,
            "episode_index": np.int64(index // 2),
            "frame_index": np.int64(index % 2),
        }
        sample.update({camera: np.zeros((4, 4, 3), dtype=np.uint8) for camera in cameras})
        samples.append(sample)
    monkeypatch.setattr(data_loader, "create_torch_dataset", lambda *args: samples)
    calls = []
    loaded_stats = []

    class Policy:
        def infer(self, sample, *, noise):
            calls.append((int(sample["episode_index"]), int(sample["frame_index"]), noise.copy()))
            return {"actions": sample["action"][:, action_order] + 2.0}

    def create_policy(config, checkpoint_dir, *, norm_stats, repack_transforms, sample_kwargs):
        assert pathlib.Path(config.data.assets.assets_dir) == checkpoint / "assets"
        np.testing.assert_array_equal(norm_stats["actions"].mean, checkpoint_stats["actions"].mean)
        assert sample_kwargs == {"num_steps": 7}
        loaded_stats.append(norm_stats)
        return Policy()

    monkeypatch.setattr(open_loop_eval.policy_config, "create_trained_policy", create_policy)
    chunk_lengths = []
    add = open_loop_eval.MetricAccumulator.add

    def record_chunk(accumulator, prediction, target):
        chunk_lengths.append(target.shape[0])
        return add(accumulator, prediction, target)

    monkeypatch.setattr(open_loop_eval.MetricAccumulator, "add", record_chunk)
    result = open_loop_eval.evaluate(cfg, checkpoint, seed=19, diffusion_steps=7)
    assert result["samples"] == 4
    assert result["episodes"] == [0, 1]
    assert result["norm_source"] == str(norm_dir)
    assert chunk_lengths == [2, 1, 2, 1]
    if profile == "a2d":
        assert result["action_groups"] == {"overall": [0, 1, 2], "arm": [0, 2], "hand": [1]}
    for group in ("overall", "arm", "hand"):
        assert result["metrics"][group]["mse"] == pytest.approx(4.0, abs=1e-4)
        assert result["metrics"][group]["mae"] == pytest.approx(2.0, abs=1e-4)
    assert loaded_stats
    json.dumps(result, allow_nan=False)
    original_noise = {(ep, frame): noise for ep, frame, noise in calls}
    calls.clear()
    subset = open_loop_eval.evaluate(
        cfg, checkpoint, episodes="1", seed=19, diffusion_steps=7, max_frames_per_episode=1
    )
    assert subset["samples"] == 1
    np.testing.assert_array_equal(calls[0][2], original_noise[(1, 0)])
    (norm_dir / "norm_stats.json").unlink()
    with pytest.raises(FileNotFoundError):
        open_loop_eval.evaluate(cfg, checkpoint, diffusion_steps=7)


@pytest.mark.parametrize(
    "options", [{"horizon": 0}, {"stride": 0}, {"diffusion_steps": 0}, {"max_frames_per_episode": 0}]
)
def test_invalid_eval_options_fail_before_loading_checkpoint(options):
    with pytest.raises(ValueError, match="positive"):
        open_loop_eval.evaluate(_config.get_config("pi05_a2d"), "unused", **options)


@pytest.mark.parametrize(("options", "message"), [({"horizon": 51}, "exceed"), ({"seed": -1}, "non-negative")])
def test_invalid_horizon_and_seed_fail_before_loading_checkpoint(options, message):
    with pytest.raises(ValueError, match=message):
        open_loop_eval.evaluate(_config.get_config("pi05_a2d"), "unused", **options)
