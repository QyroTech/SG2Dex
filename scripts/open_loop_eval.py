"""Model-independent open-loop evaluation for LeRobot policy checkpoints.

The evaluator deliberately uses the same ``TrainConfig`` and profile transforms
as training. It compares predicted action chunks with the action chunk returned
by the dataset and reports open-loop errors only; it does not execute a robot.
"""

import argparse
from collections.abc import Sequence
import dataclasses
import json
import pathlib
import subprocess
from typing import Any

import numpy as np

from openpi.policies import franka_leaphand_policy
from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.transforms as transforms


def parse_episode_selection(
    spec: str, available: Sequence[int], *, seed: int = 0, count: int | None = None
) -> list[int]:
    """Parse ``all`` or a deterministic comma-separated/random episode selection."""
    available = sorted({int(episode) for episode in available})
    if not available:
        raise ValueError("No episodes are available for evaluation")
    if spec.strip().lower() == "all":
        return available
    if spec.strip():
        selected = [int(part.strip()) for part in spec.split(",") if part.strip()]
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Episode selection must be nonempty and must not contain duplicates")
        missing = [episode for episode in selected if episode not in available]
        if missing:
            raise ValueError(f"Requested episodes are not available: {missing}")
        return selected
    if count is None or count <= 0:
        raise ValueError("count must be positive when episode selection is empty")
    if count > len(available):
        raise ValueError(f"Cannot sample {count} episodes from {len(available)} available episodes")
    return np.random.default_rng(seed).choice(available, size=count, replace=False).astype(int).tolist()


def _safe_float(value: Any) -> float:
    return float(np.asarray(value).item())


@dataclasses.dataclass
class MetricAccumulator:
    """Accumulate chunk errors while retaining frame/sample counts."""

    group_indices: dict[str, np.ndarray]
    _sum_squared_error: dict[str, float] = dataclasses.field(init=False)
    _sum_absolute_error: dict[str, float] = dataclasses.field(init=False)
    _sum_l2: dict[str, float] = dataclasses.field(init=False)
    _element_count: dict[str, int] = dataclasses.field(init=False)
    _chunk_count: int = 0

    def __post_init__(self) -> None:
        self.group_indices = {name: np.asarray(indices, dtype=np.int64) for name, indices in self.group_indices.items()}
        self._sum_squared_error = dict.fromkeys(self.group_indices, 0.0)
        self._sum_absolute_error = dict.fromkeys(self.group_indices, 0.0)
        self._sum_l2 = dict.fromkeys(self.group_indices, 0.0)
        self._element_count = dict.fromkeys(self.group_indices, 0)

    def add(self, prediction: np.ndarray, target: np.ndarray) -> None:
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if prediction.shape != target.shape or prediction.ndim != 2:
            raise ValueError(
                f"Expected matching [horizon, action_dim] arrays, got {prediction.shape} and {target.shape}"
            )
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError("Prediction and target must contain only finite values")
        self._chunk_count += 1
        error = prediction - target
        for name, indices in self.group_indices.items():
            if indices.size == 0:
                continue
            group_error = error[:, indices]
            self._sum_squared_error[name] += _safe_float(np.square(group_error).sum())
            self._sum_absolute_error[name] += _safe_float(np.abs(group_error).sum())
            self._sum_l2[name] += _safe_float(np.linalg.norm(group_error, axis=-1).sum())
            self._element_count[name] += int(group_error.size)

    def as_dict(self) -> dict[str, dict[str, float | int | None]]:
        return {
            name: {
                "mse": self._sum_squared_error[name] / self._element_count[name] if self._element_count[name] else None,
                "mae": self._sum_absolute_error[name] / self._element_count[name]
                if self._element_count[name]
                else None,
                "mean_l2": self._sum_l2[name] / (self._element_count[name] // max(1, len(indices)))
                if self._element_count[name]
                else None,
                "samples": self._chunk_count,
            }
            for name, indices in self.group_indices.items()
        }

    @property
    def samples(self) -> int:
        return self._chunk_count


def _episode_ranges(dataset: Any) -> dict[int, tuple[int, int]]:
    """Get ``[start, end)`` frame ranges from LeRobot metadata or samples."""
    # PromptFromLeRobotTask wraps LeRobot in an index-preserving transform.
    # Read the underlying metadata to avoid decoding every video frame.
    source = dataset
    while isinstance(source, _data_loader.TransformedDataset):
        source = source._dataset  # noqa: SLF001
    meta = getattr(source, "meta", None)
    episode_data_index = getattr(source, "episode_data_index", getattr(meta, "episode_data_index", None))
    if isinstance(episode_data_index, dict) and "from" in episode_data_index and "to" in episode_data_index:
        starts = np.asarray(episode_data_index["from"])
        ends = np.asarray(episode_data_index["to"])
        return {episode: (int(starts[episode]), int(ends[episode])) for episode in range(len(starts))}

    ranges: dict[int, list[int]] = {}
    for index in range(len(dataset)):
        sample = dataset[index]
        episode = int(np.asarray(sample["episode_index"]).item())
        if episode not in ranges:
            ranges[episode] = [index, index + 1]
        else:
            ranges[episode][1] = index + 1
    return {episode: (bounds[0], bounds[1]) for episode, bounds in ranges.items()}


def _profile_groups(data_config: _config.DataConfig, action_dim: int) -> dict[str, np.ndarray]:
    """Derive arm/hand output positions from the profile, not from a path or dataset."""
    inputs = data_config.data_transforms.inputs
    transform = inputs[0] if inputs else None
    if hasattr(transform, "action_arm_indices") and hasattr(transform, "action_indices"):
        raw_action_indices = list(transform.action_indices)
        arm_raw = set(transform.action_arm_indices)
        hand_raw = set(transform.action_hand_indices)
        output_order = sorted(raw_action_indices)
        return {
            "overall": np.arange(len(output_order)),
            "arm": np.asarray([i for i, raw in enumerate(output_order) if raw in arm_raw], dtype=np.int64),
            "hand": np.asarray([i for i, raw in enumerate(output_order) if raw in hand_raw], dtype=np.int64),
        }
    if isinstance(transform, franka_leaphand_policy.FrankaLeapInputs):
        return {
            "overall": np.arange(franka_leaphand_policy.ACTION_DIM),
            "arm": np.arange(franka_leaphand_policy.ARM_ACTION_DIM),
            "hand": np.arange(franka_leaphand_policy.ARM_ACTION_DIM, franka_leaphand_policy.ACTION_DIM),
        }
    return {"overall": np.arange(action_dim)}


def _code_state() -> dict[str, str | bool | None]:
    """Record the evaluated checkout without requiring Git in exported archives."""
    repo_dir = pathlib.Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True, check=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def evaluate(
    config: _config.TrainConfig,
    checkpoint_dir: str | pathlib.Path,
    *,
    episodes: str = "all",
    episode_count: int | None = None,
    seed: int = 0,
    horizon: int | None = None,
    stride: int = 1,
    diffusion_steps: int = 10,
    max_frames_per_episode: int | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint using the configured LeRobot dataset and profile."""
    eval_horizon = config.model.action_horizon if horizon is None else horizon
    if eval_horizon <= 0 or stride <= 0 or diffusion_steps <= 0:
        raise ValueError("horizon, stride and diffusion_steps must be positive")
    if eval_horizon > config.model.action_horizon:
        raise ValueError("horizon must not exceed model.action_horizon")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if max_frames_per_episode is not None and max_frames_per_episode <= 0:
        raise ValueError("max_frames_per_episode must be positive")

    checkpoint_dir = pathlib.Path(download.maybe_download(str(checkpoint_dir)))
    # Build both sides from checkpoint assets, including the DataConfig factory's
    # own norm lookup. Local training assets must never affect evaluation.
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data,
            assets=dataclasses.replace(config.data.assets, assets_dir=str(checkpoint_dir / "assets")),
        ),
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.asset_id is None:
        raise ValueError("Asset id is required to load checkpoint norm stats")
    layout = (
        config.data.norm_layout(config.model)
        if isinstance(config.data, _config.LeRobotA2DDataConfig | _config.LeRobotFrankaLeapDataConfig)
        else None
    )
    norm_stats = checkpoints.load_norm_stats(
        checkpoint_dir / "assets",
        data_config.asset_id,
        layout=layout,
        skip_validation=config.data.assets.skip_validation,
    )
    data_config = dataclasses.replace(data_config, norm_stats=norm_stats)
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    transformed_dataset = _data_loader.transform_dataset(dataset, data_config)
    # The evaluator receives raw LeRobot samples, so include the profile repack
    # stage explicitly. Standard serving still receives the profile's client
    # contract and is untouched.
    policy = policy_config.create_trained_policy(
        config,
        checkpoint_dir,
        repack_transforms=data_config.repack_transforms,
        norm_stats=norm_stats,
        sample_kwargs={"num_steps": diffusion_steps},
    )
    output_transform = transforms.compose(
        [
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *data_config.repack_transforms.outputs,
        ]
    )

    ranges = _episode_ranges(dataset)
    selected = parse_episode_selection(episodes, list(ranges), seed=seed, count=episode_count)
    group_indices = _profile_groups(data_config, config.model.action_dim)
    metrics = MetricAccumulator(group_indices)
    for episode in selected:
        start, end = ranges[episode]
        for frame_count, index in enumerate(range(start, end, stride)):
            if max_frames_per_episode is not None and frame_count >= max_frames_per_episode:
                break
            raw_sample = dataset[index]
            # Key noise to the dataset frame so selecting/reordering episodes
            # never changes the noise used for a shared sample.
            noise = np.random.default_rng(np.random.SeedSequence([seed, index])).standard_normal(
                (config.model.action_horizon, config.model.action_dim), dtype=np.float32
            )
            prediction = np.asarray(policy.infer(raw_sample, noise=noise)["actions"])
            target_sample = transformed_dataset[index]
            target = np.asarray(
                output_transform({"state": target_sample["state"], "actions": target_sample["actions"]})["actions"]
            )
            if prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape:
                raise ValueError(f"Expected matching action chunks, got {prediction.shape} and {target.shape}")
            chunk_horizon = min(eval_horizon, prediction.shape[0], end - index)
            if chunk_horizon:
                metrics.add(prediction[:chunk_horizon], target[:chunk_horizon])

    return {
        "evaluation_type": "open_loop",
        "note": "Action-prediction metrics only; closed-loop success is not evaluated.",
        "profile": type(config.data).__name__,
        "config": config.name,
        "checkpoint": str(checkpoint_dir),
        "dataset": {"repo_id": data_config.repo_id, "asset_id": data_config.asset_id},
        "episodes": selected,
        "samples": metrics.samples,
        "seed": seed,
        "diffusion_steps": diffusion_steps,
        "stride": stride,
        "horizon": eval_horizon,
        "max_frames_per_episode": max_frames_per_episode,
        "action_groups": {name: indices.tolist() for name, indices in group_indices.items()},
        "norm_source": str(checkpoint_dir / "assets" / data_config.asset_id),
        "code": _code_state(),
        "metrics": metrics.as_dict(),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_name", help="Registered TrainConfig name")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--repo-id", help="Override the LeRobot repo id from TrainConfig")
    parser.add_argument("--default-prompt", help="Prompt fallback when the dataset has no prompt")
    parser.add_argument("--asset-id", help="Checkpoint norm asset id (defaults to the layout-derived id)")
    parser.add_argument(
        "--skip-norm-validation", action="store_true", help="Load checkpoint norm JSON without bundle checks"
    )
    parser.add_argument("--episodes", default="all", help="all, or comma-separated episode indices")
    parser.add_argument("--episode-count", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--max-frames-per-episode", type=int)
    parser.add_argument("--output", type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = _config.get_config(args.config_name)
    data = config.data
    replacements = {}
    if args.repo_id is not None:
        replacements["repo_id"] = args.repo_id
    if args.default_prompt is not None:
        replacements["default_prompt"] = args.default_prompt
    if replacements:
        config = dataclasses.replace(config, data=dataclasses.replace(data, **replacements))
    if args.asset_id is not None or args.skip_norm_validation:
        assets = dataclasses.replace(
            config.data.assets,
            asset_id=args.asset_id or config.data.assets.asset_id,
            skip_validation=args.skip_norm_validation,
        )
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, assets=assets))
    result = evaluate(
        config,
        args.checkpoint_dir,
        episodes=args.episodes,
        episode_count=args.episode_count,
        seed=args.seed,
        horizon=args.horizon,
        stride=args.stride,
        diffusion_steps=args.diffusion_steps,
        max_frames_per_episode=args.max_frames_per_episode,
    )
    serialized = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(serialized)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
