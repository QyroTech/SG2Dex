"""Compute reusable normalization statistics for a training configuration."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import dataclasses
import pathlib
import sys
from typing import Any

import numpy as np
import torch
import tqdm

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.norm_assets as _norm_assets
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {key: value for key, value in x.items() if not np.issubdtype(np.asarray(value).dtype, np.str_)}


class _VideoFreeLeRobotDataset(torch.utils.data.Dataset):
    """Read LeRobot proprioception/action rows without decoding camera videos.

    Norm statistics only depend on state and action values. LeRobot's normal
    ``__getitem__`` decodes every camera frame before the profile transforms run,
    which is both unnecessary here and expensive for multi-camera datasets.
    This mirrors the non-image parts of ``LeRobotDataset.__getitem__`` and fills
    camera fields with tiny RGB placeholders for transforms that require them.
    """

    def __init__(self, dataset: Any):
        self._dataset = dataset
        self._video_keys = tuple(dataset.meta.video_keys)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset = self._dataset
        index = int(index)
        item = dict(dataset.hf_dataset[index])
        episode_index = int(item["episode_index"].item())

        query_indices = None
        if dataset.delta_indices is not None:
            query_indices, padding = dataset._get_query_indices(index, episode_index)  # noqa: SLF001
            query_result = dataset._query_hf_dataset(query_indices)  # noqa: SLF001
            item.update(padding)
            item.update(query_result)

        # A2D and Franka profile transforms inspect/convert images even though
        # the norm accumulator later discards them. Keep those transforms on the
        # same path while avoiding full-resolution video allocations.
        dummy_image = np.zeros((1, 1, 3), dtype=np.uint8)
        for key in self._video_keys:
            item[key] = dummy_image

        task_index = int(item["task_index"].item())
        item["task"] = dataset.meta.tasks[task_index]
        return item


def _replace_lerobot_with_video_free(dataset: Any) -> Any:
    """Replace a nested LeRobot dataset while preserving outer transforms."""
    if isinstance(dataset, _data_loader.lerobot_dataset.LeRobotDataset):
        if dataset.meta.video_keys:
            return _VideoFreeLeRobotDataset(dataset)
        return dataset

    child = getattr(dataset, "_dataset", None)
    if child is not None:
        replacement = _replace_lerobot_with_video_free(child)
        if replacement is not child:
            dataset._dataset = replacement  # noqa: SLF001
    return dataset


@dataclasses.dataclass(frozen=True)
class BatchPlan:
    num_batches: int
    num_frames: int
    shuffle: bool


@dataclasses.dataclass(frozen=True)
class ComputeOptions:
    max_frames: int | None = None
    drop_last: bool = False
    skip_existing: bool = False


def _validate_options(batch_size: int, num_workers: int, max_frames: int | None) -> None:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")


def _create_batch_plan(
    dataset_size: int,
    batch_size: int,
    max_frames: int | None,
    *,
    drop_last: bool,
) -> BatchPlan:
    _validate_options(batch_size, 0, max_frames)
    if dataset_size < 2:
        raise ValueError(f"At least 2 dataset frames are required to compute norm stats, got {dataset_size}")

    requested_frames = dataset_size if max_frames is None else min(dataset_size, max_frames)
    if drop_last:
        num_batches = requested_frames // batch_size
        num_frames = num_batches * batch_size
    else:
        num_batches = (requested_frames + batch_size - 1) // batch_size
        num_frames = requested_frames

    if num_frames < 2:
        reason = "disable drop_last or increase max_frames" if drop_last else "increase max_frames"
        raise ValueError(f"Batch settings leave only {num_frames} frames for norm stats; {reason}")

    return BatchPlan(
        num_batches=num_batches,
        num_frames=num_frames,
        shuffle=max_frames is not None and max_frames < dataset_size,
    )


def _selected_indices(dataset_size: int, max_frames: int | None) -> Sequence[int]:
    """Choose a stable, non-repeating frame subset before any transforms run."""
    requested_frames = dataset_size if max_frames is None else min(dataset_size, max_frames)
    if requested_frames == dataset_size:
        return range(dataset_size)

    generator = torch.Generator()
    generator.manual_seed(0)
    return torch.randperm(dataset_size, generator=generator)[:requested_frames].tolist()


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
    *,
    drop_last: bool = False,
) -> tuple[Iterable[dict[str, Any]], BatchPlan]:
    """Create a bounded PyTorch loader for exactly the planned number of frames."""
    _validate_options(batch_size, num_workers, max_frames)
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")

    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    # This helper is only used by norm computation. Keep training's standard
    # LeRobot path untouched, and preserve prompt/task wrappers around the base
    # dataset by replacing the leaf in place.
    dataset = _replace_lerobot_with_video_free(dataset)
    plan = _create_batch_plan(len(dataset), batch_size, max_frames, drop_last=drop_last)

    # Restrict the dataset before transforms so max_frames cannot trigger extra reads
    # or data-dependent transform work. The sampler and subset are both seeded.
    dataset = torch.utils.data.Subset(dataset, _selected_indices(len(dataset), max_frames))
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Text fields do not contribute to statistics and may not be collatable.
            RemoveStrings(),
        ],
    )
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=plan.shuffle,
        num_batches=plan.num_batches,
        framework="pytorch",
        drop_last=drop_last,
    )
    return data_loader, plan


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
    *,
    drop_last: bool = False,
) -> tuple[Iterable[dict[str, Any]], BatchPlan]:
    """Create the standard RLDS loader, which emits complete source batches."""
    _validate_options(batch_size, 0, max_frames)
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    plan = _create_batch_plan(len(dataset), batch_size, max_frames, drop_last=drop_last)
    transformed = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
        is_batched=True,
    )
    data_loader = _data_loader.RLDSDataLoader(transformed, num_batches=plan.num_batches)
    return data_loader, dataclasses.replace(plan, shuffle=False)


def _compute_stats(data_loader: Iterable[dict[str, Any]], plan: BatchPlan) -> dict[str, normalize.NormStats]:
    keys = ("state", "actions")
    stats = {key: normalize.RunningStats() for key in keys}
    processed_frames = 0

    for batch in tqdm.tqdm(data_loader, total=plan.num_batches, desc="Computing stats"):
        remaining_frames = plan.num_frames - processed_frames
        if remaining_frames <= 0:
            break
        arrays = {key: np.asarray(batch[key]) for key in keys}
        state_frames = int(arrays["state"].shape[0])
        actions_frames = int(arrays["actions"].shape[0])
        if actions_frames != state_frames:
            raise ValueError(f"Batch state/actions frame counts differ: state={state_frames}, actions={actions_frames}")
        take_frames = min(state_frames, remaining_frames)
        for key in keys:
            stats[key].update(arrays[key][:take_frames])
        processed_frames += take_frames

    if processed_frames != plan.num_frames:
        raise RuntimeError(f"Norm computation planned {plan.num_frames} frames but processed {processed_frames}")
    return {key: running_stats.get_statistics() for key, running_stats in stats.items()}


def _is_robot_norm_factory(data_factory: Any) -> bool:
    return callable(getattr(data_factory, "norm_layout", None)) and callable(
        getattr(data_factory, "norm_stats_dir", None)
    )


def _local_assets_root(data_factory: Any, config: _config.TrainConfig) -> pathlib.Path:
    assets = getattr(data_factory, "assets", None)
    custom_root = getattr(assets, "assets_dir", None)
    if custom_root is not None and "://" in str(custom_root):
        raise ValueError(
            "Norm stats must be written to a local directory; data.assets.assets_dir points to a remote URI: "
            f"{custom_root}"
        )
    return pathlib.Path(custom_root or config.assets_dirs).expanduser().resolve()


def _generic_output_path(
    data_factory: Any, data_config: _config.DataConfig, config: _config.TrainConfig
) -> pathlib.Path:
    assets = getattr(data_factory, "assets", None)
    asset_id = getattr(assets, "asset_id", None) or data_config.asset_id or data_config.repo_id
    if not asset_id or not isinstance(asset_id, str):
        raise ValueError("Cannot resolve a generic norm output directory: configure data.assets.asset_id or repo_id")
    return _local_assets_root(data_factory, config) / asset_id


def _validate_generic_stats(norm_stats: dict[str, normalize.NormStats], config: _config.TrainConfig) -> None:
    if set(norm_stats) != {"state", "actions"}:
        raise ValueError(f"Existing norm stats must contain exactly ['actions', 'state'], got {sorted(norm_stats)}")
    expected_quantiles = config.model.model_type != _model.ModelType.PI0
    for key, stats in norm_stats.items():
        arrays = {name: getattr(stats, name, None) for name in ("mean", "std", "q01", "q99")}
        if arrays["mean"] is None or arrays["std"] is None:
            raise ValueError(f"Existing norm stats for {key!r} require mean and std arrays")
        if expected_quantiles and (arrays["q01"] is None or arrays["q99"] is None):
            raise ValueError(f"Existing norm stats for {key!r} require q01 and q99 for quantile normalization")
        converted: dict[str, np.ndarray] = {}
        for name, value in arrays.items():
            if value is None:
                continue
            array = np.asarray(value)
            if array.ndim != 1 or not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
                raise ValueError(f"Existing norm stat {key}.{name} must be a finite rank-1 numeric array")
            converted[name] = array
        if len({array.shape for array in converted.values()}) != 1:
            raise ValueError(f"Existing norm arrays for {key!r} have inconsistent dimensions")
        if np.any(converted["std"] < 0):
            raise ValueError(f"Existing norm stat {key}.std contains negative values")
        if "q01" in converted and "q99" in converted and np.any(converted["q99"] < converted["q01"]):
            raise ValueError(f"Existing norm stat {key} has q99 smaller than q01")


def _skip_existing_stats(
    output_path: pathlib.Path,
    *,
    robot_factory: bool,
    layout: _norm_assets.NormLayout | None,
    config: _config.TrainConfig,
) -> dict[str, normalize.NormStats] | None:
    stats_path = output_path / _norm_assets.NORM_STATS_FILENAME
    manifest_path = output_path / _norm_assets.MANIFEST_FILENAME
    if not stats_path.exists() and not manifest_path.exists():
        return None

    if robot_factory:
        assert layout is not None
        # Always validate here, even when training was explicitly configured to
        # bypass bundle checks. Skip-existing may only reuse a compatible bundle.
        return _norm_assets.load_and_validate(output_path, layout, skip_validation=False)

    if not stats_path.is_file():
        raise ValueError(f"Existing norm stats are incomplete: expected {stats_path}")
    norm_stats = normalize.load(output_path)
    _validate_generic_stats(norm_stats, config)
    return norm_stats


def _resolve_output(
    config: _config.TrainConfig,
    *,
    robot_factory: bool,
    data_config: _config.DataConfig | None = None,
) -> tuple[pathlib.Path, _norm_assets.NormLayout | None]:
    if robot_factory:
        assets = getattr(config.data, "assets", None)
        custom_root = getattr(assets, "assets_dir", None)
        if custom_root is not None and "://" in str(custom_root):
            raise ValueError(
                "Norm stats must be written to a local directory; data.assets.assets_dir points to a remote URI: "
                f"{custom_root}"
            )
        layout = config.data.norm_layout(config.model)
        return pathlib.Path(config.data.norm_stats_dir(config.assets_dirs, config.model)), layout

    if data_config is None:
        raise ValueError("A generic data config is required to resolve the norm output directory")
    return _generic_output_path(config.data, data_config, config), None


def main(
    config: _config.TrainConfig | str,
    max_frames: int | None = None,
    *,
    drop_last: bool = False,
    skip_existing: bool = False,
) -> dict[str, normalize.NormStats] | None:
    if isinstance(config, str):
        config = _config.get_config(config)
    _validate_options(config.batch_size, config.num_workers, max_frames)

    robot_factory = _is_robot_norm_factory(config.data)
    layout = config.data.norm_layout(config.model) if robot_factory else None

    # Build configs without loading pre-existing norms. The repository data source
    # is not opened until after --skip-existing has had a chance to validate/reuse.
    data_config = dataclasses.replace(config.data, load_norm_stats=False).create(config.assets_dirs, config.model)
    output_path, resolved_layout = _resolve_output(config, robot_factory=robot_factory, data_config=data_config)
    layout = resolved_layout or layout

    if skip_existing:
        existing = _skip_existing_stats(
            output_path,
            robot_factory=robot_factory,
            layout=layout,
            config=config,
        )
        if existing is not None:
            print(f"Using existing compatible norm stats: {output_path}")
            return existing

    if data_config.rlds_data_dir is not None:
        data_loader, plan = create_rlds_dataloader(
            data_config,
            config.model.action_horizon,
            config.batch_size,
            max_frames,
            drop_last=drop_last,
        )
    else:
        data_loader, plan = create_torch_dataloader(
            data_config,
            config.model.action_horizon,
            config.batch_size,
            config.model,
            config.num_workers,
            max_frames,
            drop_last=drop_last,
        )

    print(
        f"Computing norm stats from {plan.num_frames} frames in {plan.num_batches} batches "
        f"(drop_last={drop_last}, max_frames={max_frames})"
    )
    norm_stats = _compute_stats(data_loader, plan)

    print(f"Writing stats to: {output_path}")
    if robot_factory:
        _norm_assets.save_bundle(
            output_path,
            norm_stats,
            layout,
            config_name=config.name,
            computation=_norm_assets.ComputationMetadata(
                script="scripts/compute_norm_stats.py",
                max_frames=max_frames,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                num_batches=plan.num_batches,
                drop_last=drop_last,
                num_frames=plan.num_frames,
                action_horizon=config.model.action_horizon,
                model_type=str(getattr(config.model.model_type, "value", config.model.model_type)),
            ),
        )
    else:
        normalize.save(output_path, norm_stats)
    return norm_stats


def _parse_compute_options(args: list[str] | None = None) -> tuple[ComputeOptions, list[str]]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--max-frames", "--max_frames", dest="max_frames", type=int, default=None)
    parser.add_argument(
        "--drop-last",
        "--drop_last",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--config-name", dest="config_name", default=None)
    options, config_args = parser.parse_known_args(args)

    if options.config_name is not None:
        if config_args and not config_args[0].startswith("-"):
            raise ValueError("Use either positional config selection or --config-name, not both")
        config_args.insert(0, options.config_name)

    return (
        ComputeOptions(
            max_frames=options.max_frames,
            drop_last=options.drop_last,
            skip_existing=options.skip_existing,
        ),
        config_args,
    )


def _parse_cli(argv: list[str] | None = None) -> tuple[_config.TrainConfig, ComputeOptions]:
    """Parse compute-specific flags, then delegate every config option to tyro."""
    options, config_args = _parse_compute_options(argv)
    if config_args and not config_args[0].startswith("-"):
        has_exp_name = any(
            argument in {"--exp-name", "--exp_name"} or argument.startswith(("--exp-name=", "--exp_name="))
            for argument in config_args
        )
        if not has_exp_name:
            # exp_name is a required TrainConfig field but does not affect the
            # shared norm output path. Keep the CLI usable without an experiment.
            config_args.extend(("--exp-name", "norm_stats"))
    previous_argv = sys.argv
    program = previous_argv[0] if previous_argv else "scripts/compute_norm_stats.py"
    try:
        sys.argv = [program, *config_args]
        return _config.cli(), options
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    parsed_config, compute_options = _parse_cli()
    main(
        parsed_config,
        max_frames=compute_options.max_frames,
        drop_last=compute_options.drop_last,
        skip_existing=compute_options.skip_existing,
    )
