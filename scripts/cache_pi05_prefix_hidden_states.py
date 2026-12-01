"""Cache clean Pi0.5 prefix features for SRD training.

The cache is intentionally a tool-only path.  It uses the ordinary Pi0.5
teacher extractor, applies the same clean (``train=False``) observation
transforms used by training, and writes current layer-only sidecars.  No
distillation model is constructed by this command.

Examples::

    python -m scripts.cache_pi05_prefix_hidden_states \
        --config-name pisepv1_distill_a2d_10411 \
        --teacher-params-path /path/to/pi05/params \
        --sidecar-dir ./assets/sidecars/a2d \
        --output-dtype bfloat16

``--dry-run`` only builds the dataset/transform and reports the clean input
shapes; it does not load the teacher checkpoint or write an artifact.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import pathlib
import shutil
import tempfile
from typing import Any, Literal

import filelock
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch
import tqdm
import tyro

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import prefix_sidecar as _sidecar
import openpi.transforms as _transforms


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str
    """TrainConfig used for the dataset/profile transforms."""

    sidecar_dir: pathlib.Path
    """Output directory containing manifest.json and current sidecar arrays."""

    teacher_params_path: str | None = None
    """Ordinary Pi0.5 ``params`` checkpoint. Defaults to config.weight_loader when local/remote."""

    norm_assets_dir: pathlib.Path | None = None
    """Explicit norm bundle root. The profile asset id is appended by DataConfig."""

    norm_asset_id: str | None = None
    """Explicit norm bundle id, useful when reading checkpoint-copied assets."""

    feature_layers: tuple[int, ...] | None = None
    """Integer teacher layers. 1..18 are post-block; 19 is final_norm."""

    storage_format: Literal["memmap", "npz"] = "memmap"
    output_dtype: Literal["float16", "bfloat16", "float32"] = "float32"
    compress: bool = False
    batch_size: int | None = None
    num_workers: int | None = None
    max_samples: int | None = None
    dry_run: bool = False
    overwrite: bool = False


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _make_transform(
    data_config: _config.DataConfig,
) -> _transforms.DataTransformFn:
    if data_config.norm_stats is None:
        raise FileNotFoundError(
            "No norm_stats were found for this cache config. Prefix features must use the exact normalization "
            "used by training; provide --norm-assets-dir/--norm-asset-id or a configured norm bundle."
        )
    return _transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )


class _CacheDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, transform: _transforms.DataTransformFn):
        self._dataset = dataset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._dataset[index]
        return {"metadata": _sidecar.metadata_from_sample(sample), "data": self._transform(sample)}


def _collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    return jax.tree.map(lambda *values: np.stack([np.asarray(value) for value in values], axis=0), *items)


def _create_cache_loader(
    data_config: _config.DataConfig,
    config: _config.TrainConfig,
    transform: _transforms.DataTransformFn,
    *,
    batch_size: int,
    num_workers: int,
    max_samples: int | None,
) -> tuple[torch.utils.data.DataLoader, int]:
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("--max-samples must be positive when provided.")
        dataset = torch.utils.data.Subset(dataset, range(min(len(dataset), max_samples)))
    cache_dataset = _CacheDataset(dataset, transform)
    if num_workers < 0:
        raise ValueError("--num-workers must be non-negative.")
    # Spawn workers only when requested.  The cache dataset is pure and can be
    # safely pickled, while a zero-worker path is useful for dry runs and small
    # real-data checks.
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "drop_last": False,
        "collate_fn": _collate_batch,
    }
    if num_workers:
        import multiprocessing

        kwargs["multiprocessing_context"] = multiprocessing.get_context("spawn")
        kwargs["persistent_workers"] = True
    return torch.utils.data.DataLoader(cache_dataset, **kwargs), len(cache_dataset)


def _as_observation(batch: dict[str, Any]) -> _model.Observation:
    batch = jax.tree.map(jnp.asarray, batch)
    return _model.Observation.from_dict(batch)


def _teacher_config(model_config: _model.BaseModelConfig) -> pi0_config.Pi0Config:
    """Build ordinary Pi0.5 config matching a distillation/student profile."""

    if not getattr(model_config, "pi05", False):
        raise ValueError("SRD teacher extraction requires a Pi0.5 profile (model.pi05=True).")
    return pi0_config.Pi0Config(
        dtype=model_config.dtype,
        paligemma_variant=model_config.paligemma_variant,
        action_expert_variant=model_config.action_expert_variant,
        action_dim=model_config.action_dim,
        action_horizon=model_config.action_horizon,
        max_token_len=model_config.max_token_len,
        pi05=True,
        discrete_state_input=True,
    )


def _params_path(config: _config.TrainConfig, explicit: pathlib.Path | str | None) -> pathlib.Path | str:
    if explicit is not None:
        return explicit
    candidate = getattr(config.weight_loader, "params_path", None)
    if candidate is None:
        raise ValueError(
            "No teacher checkpoint was provided. Pass --teacher-params-path or use a config with a "
            "CheckpointWeightLoader."
        )
    return candidate


def _override_data_factory(config: _config.TrainConfig, args: Args) -> _config.DataConfigFactory:
    factory = config.data
    assets = getattr(factory, "assets", None)
    requested_root = args.norm_assets_dir
    requested_id = args.norm_asset_id
    if requested_root is None and requested_id is None:
        return factory
    if assets is None:
        raise ValueError("This config does not expose profile norm assets; use its configured assets directly.")
    return dataclasses.replace(
        factory,
        assets=dataclasses.replace(
            assets,
            assets_dir=str(requested_root) if requested_root is not None else assets.assets_dir,
            asset_id=requested_id if requested_id is not None else assets.asset_id,
        ),
    )


def _array_storage_dtype(kind: str, output_dtype: str) -> tuple[str, np.dtype, str | None]:
    if kind == "hidden":
        if output_dtype == "bfloat16":
            return "bfloat16", np.dtype(np.uint16), "bfloat16_bits"
        dtype = np.dtype(output_dtype)
        return output_dtype, dtype, "native"
    if kind == "mask":
        return "bool", np.dtype(np.bool_), "native"
    if kind == "position":
        return "int64", np.dtype(np.int64), "native"
    raise ValueError(kind)


def _encode_array(kind: str, value: np.ndarray, output_dtype: str) -> np.ndarray:
    value = np.asarray(value)
    if kind == "hidden" and output_dtype == "bfloat16":
        return value.astype(ml_dtypes.bfloat16, copy=False).view(np.uint16)
    _dtype = _array_storage_dtype(kind, output_dtype)[1]
    return value.astype(_dtype, copy=False)


def _array_specs(
    feature_layers: tuple[int, ...],
    first_rows: dict[str, np.ndarray],
    output_dtype: Literal["float16", "bfloat16", "float32"],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    layers: dict[str, dict[str, Any]] = {}
    features: dict[str, dict[str, Any]] = {}
    for layer in feature_layers:
        base = _sidecar.layer_storage_key(layer)
        arrays = {kind: f"{base}.{kind}" for kind in ("hidden", "mask", "position") if f"{base}.{kind}" in first_rows}
        missing = [kind for kind in ("hidden", "mask", "position") if kind not in arrays]
        if missing:
            raise ValueError(f"Teacher extractor did not return required arrays for layer {layer}: {missing}.")
        layers[str(layer)] = {"storage_key": base, "arrays": arrays}
        for kind, key in arrays.items():
            declared, storage_dtype, encoding = _array_storage_dtype(kind, output_dtype)
            value = np.asarray(first_rows[key])
            features[key] = {
                "layer": layer,
                "kind": kind,
                "shape": [int(dim) for dim in value.shape[1:]],
                "dtype": declared,
                "storage_dtype": str(storage_dtype),
                "encoding": encoding,
            }
    return layers, features


def _manifest(
    *,
    args: Args,
    config: _config.TrainConfig,
    data_config: _config.DataConfig,
    num_samples: int,
    layers: dict[str, dict[str, Any]],
    features: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    teacher = _teacher_config(config.model)
    norm_sha = None
    if data_config.norm_manifest is not None:
        norm_sha = data_config.norm_manifest.get("norm_stats", {}).get("sha256")
    return {
        "format_version": _sidecar.SIDECAR_FORMAT_VERSION,
        "kind": _sidecar.SIDECAR_KIND,
        "created_at": _utc_now(),
        "repo_id": data_config.repo_id,
        "norm_stats_sha256": norm_sha,
        "config_name": config.name,
        "storage_format": args.storage_format,
        "feature_layers": list(args.feature_layers),
        "layers": layers,
        "features": features,
        "num_samples": num_samples,
        "dtype": args.output_dtype,
        "compress": args.compress if args.storage_format == "npz" else False,
        "teacher": {
            "params_path": str(_params_path(config, args.teacher_params_path)),
            "model": {
                "type": f"{type(teacher).__module__}.{type(teacher).__qualname__}",
                **dataclasses.asdict(teacher),
            },
            "clean_observation": True,
        },
        "data": {
            "asset_id": data_config.asset_id,
            "use_quantile_norm": data_config.use_quantile_norm,
        },
    }


class _MemmapWriter:
    """Incremental, atomic writer for a row-addressable sidecar."""

    def __init__(
        self,
        out_dir: pathlib.Path,
        *,
        total_rows: int,
        feature_layers: tuple[int, ...],
        output_dtype: Literal["float16", "bfloat16", "float32"],
    ):
        self._out_dir = out_dir
        self._total_rows = total_rows
        self._feature_layers = feature_layers
        self._output_dtype = output_dtype
        self._arrays: dict[str, np.memmap] = {}
        self.layers: dict[str, dict[str, Any]] = {}
        self.features: dict[str, dict[str, Any]] = {}
        self.offset = 0
        self._closed = False

    def _open(self, first_rows: list[dict[str, Any]]) -> None:
        first = {
            key: np.stack([row[key] for row in first_rows[:1]], axis=0)
            for key in first_rows[0]
            if key not in _sidecar.METADATA_KEYS
        }
        self.layers, self.features = _array_specs(self._feature_layers, first, self._output_dtype)
        for key in _sidecar.METADATA_KEYS:
            path = self._out_dir / f".{key}.npy.tmp"
            self._arrays[key] = np.lib.format.open_memmap(
                path, mode="w+", dtype=_sidecar.METADATA_DTYPES[key], shape=(self._total_rows,)
            )
        for key, metadata in self.features.items():
            path = self._out_dir / f".{key}.npy.tmp"
            self._arrays[key] = np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=np.dtype(metadata["storage_dtype"]),
                shape=(self._total_rows, *tuple(metadata["shape"])),
            )

    def write(self, rows: list[dict[str, Any]]) -> None:
        if self._closed:
            raise RuntimeError("Cannot write after closing memmap sidecar.")
        if not rows:
            return
        if not self._arrays:
            self._open(rows)
        stop = self.offset + len(rows)
        if stop > self._total_rows:
            raise ValueError(f"Memmap writer received {stop} rows, expected at most {self._total_rows}.")
        for key in _sidecar.METADATA_KEYS:
            self._arrays[key][self.offset : stop] = np.asarray(
                [row[key] for row in rows], dtype=_sidecar.METADATA_DTYPES[key]
            )
        for key, metadata in self.features.items():
            value = np.stack([row[key] for row in rows], axis=0)
            self._arrays[key][self.offset : stop] = _encode_array(metadata["kind"], value, self._output_dtype)
        self.offset = stop

    def close(self, *, commit: bool) -> None:
        if self._closed:
            return
        try:
            for array in self._arrays.values():
                array.flush()
            self._arrays.clear()
            if self.offset != self._total_rows:
                raise ValueError(f"Memmap writer wrote {self.offset} rows, expected {self._total_rows}.")
            if commit:
                for key in (*_sidecar.METADATA_KEYS, *self.features):
                    (self._out_dir / f".{key}.npy.tmp").replace(self._out_dir / f"{key}.npy")
        finally:
            self._closed = True


def _write_episode_npz(
    out_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    feature_layers: tuple[int, ...],
    output_dtype: Literal["float16", "bfloat16", "float32"],
    compress: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], int]:
    if not rows:
        raise ValueError("Cannot write an empty sidecar.")
    first = {
        key: np.stack([row[key] for row in rows[:1]], axis=0) for key in rows[0] if key not in _sidecar.METADATA_KEYS
    }
    layers, features = _array_specs(feature_layers, first, output_dtype)
    arrays: dict[str, np.ndarray] = {
        key: np.asarray([row[key] for row in rows], dtype=_sidecar.METADATA_DTYPES[key])
        for key in _sidecar.METADATA_KEYS
    }
    for key, metadata in features.items():
        kind = metadata["kind"]
        arrays[key] = _encode_array(kind, np.stack([row[key] for row in rows], axis=0), output_dtype)
    episode_ids = {int(row["episode_index"]) for row in rows}
    if len(episode_ids) != 1:
        raise ValueError(f"Episode shard contains multiple episode_index values: {sorted(episode_ids)}")
    shard_path = out_dir / f"shard_episode_{episode_ids.pop():06d}.npz"
    save_fn = np.savez_compressed if compress else np.savez
    temp_path = out_dir / f".{shard_path.name}.tmp"
    with temp_path.open("wb") as output:
        save_fn(output, **arrays)
    temp_path.replace(shard_path)
    return layers, features, 1


def _feature_rows_from_batch(
    metadata: dict[str, np.ndarray],
    feature_bundle: dict[int, dict[str, np.ndarray]],
    *,
    feature_layers: tuple[int, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch_size = int(np.asarray(metadata["index"]).shape[0])
    for row_id in range(batch_size):
        row: dict[str, Any] = {key: np.asarray(metadata[key])[row_id].item() for key in _sidecar.METADATA_KEYS}
        for layer in feature_layers:
            base = _sidecar.layer_storage_key(layer)
            feature = feature_bundle.get(layer)
            if feature is None:
                raise ValueError(f"Teacher extractor did not return requested layer {layer}.")
            for kind in ("hidden", "mask", "position"):
                if kind not in feature:
                    raise ValueError(f"Teacher extractor did not return {kind!r} for layer {layer}.")
            row[f"{base}.hidden"] = np.asarray(feature["hidden"])[row_id]
            row[f"{base}.mask"] = np.asarray(feature["mask"])[row_id].astype(np.bool_, copy=False)
            row[f"{base}.position"] = np.asarray(feature["position"])[row_id].astype(np.int64, copy=False)
        rows.append(row)
    return rows


def _prepare_output(out_dir: pathlib.Path, *, overwrite: bool) -> pathlib.Path:
    """Create an owned sibling staging directory without touching old output."""

    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"Sidecar output is not a directory: {out_dir}")
    if out_dir.is_dir() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} is not empty; pass --overwrite to regenerate the sidecar.")
        if not _is_owned_sidecar_dir(out_dir):
            raise ValueError(
                f"Refusing to overwrite unrelated files in {out_dir}; expected a complete current SRD sidecar."
            )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-", dir=out_dir.parent))


def _is_owned_sidecar_dir(out_dir: pathlib.Path) -> bool:
    """Return whether ``out_dir`` contains only a recognizable current sidecar.

    The cache writer may replace an earlier generated artifact, but it must not
    turn an arbitrary user directory into a backup and later recursively
    delete it.  The manifest is the ownership marker; the file set check also
    rejects a valid-looking sidecar with unrelated entries mixed in.
    """

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            return False
        _sidecar._manifest_version(manifest)  # noqa: SLF001 - ownership check uses the current schema gate
        if manifest.get("kind") != _sidecar.SIDECAR_KIND:
            return False
        storage = manifest.get("storage_format")
        if storage not in ("memmap", "npz"):
            return False
        features = manifest.get("features")
        if not isinstance(features, dict) or not features:
            return False
        expected = {"manifest.json"}
        if storage == "memmap":
            expected.update(f"{key}.npy" for key in _sidecar.METADATA_KEYS)
            expected.update(f"{key}.npy" for key in features)
            if not all((out_dir / name).is_file() for name in expected):
                return False
        if storage == "npz" or manifest.get("converted_from_storage_format") == "npz":
            shards = list(out_dir.glob("shard_episode_[0-9]*.npz"))
            if not shards or any(not path.is_file() or path.suffix != ".npz" for path in shards):
                return False
            expected.update(path.name for path in shards)
        entries = {path.name for path in out_dir.iterdir()}
        return entries == expected
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _publish_output(staging_dir: pathlib.Path, out_dir: pathlib.Path, *, overwrite: bool) -> None:
    """Publish a complete staged sidecar and preserve it on failed refresh."""

    backup_dir: pathlib.Path | None = None
    if out_dir.exists():
        if not out_dir.is_dir():
            raise NotADirectoryError(f"Sidecar output appeared as a non-directory: {out_dir}")
        if any(out_dir.iterdir()) and not overwrite:
            raise FileExistsError(f"Sidecar output appeared while building: {out_dir}")
        if any(out_dir.iterdir()) and not _is_owned_sidecar_dir(out_dir):
            raise ValueError(
                f"Refusing to overwrite unrelated files in {out_dir}; expected a complete current SRD sidecar."
            )
        if any(out_dir.iterdir()):
            backup_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.backup-", dir=out_dir.parent))
            backup_dir.rmdir()
            out_dir.replace(backup_dir)
        else:
            out_dir.rmdir()
    try:
        staging_dir.replace(out_dir)
    except Exception:
        if backup_dir is not None and not out_dir.exists():
            backup_dir.replace(out_dir)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir)


def _build_data_config(config: _config.TrainConfig, args: Args) -> _config.DataConfig:
    assets_root = config.assets_dirs
    factory = _override_data_factory(config, args)
    return factory.create(assets_root, config.model)


def _dry_run(config: _config.TrainConfig, data_config: _config.DataConfig, args: Args) -> None:
    transform = _make_transform(data_config)
    loader, total = _create_cache_loader(
        data_config,
        config,
        transform,
        batch_size=args.batch_size or config.batch_size,
        num_workers=args.num_workers if args.num_workers is not None else config.num_workers,
        max_samples=min(args.max_samples, 1) if args.max_samples is not None else 1,
    )
    batch = next(iter(loader))
    observation = _as_observation(batch["data"])
    print(f"[dry-run] repo_id={data_config.repo_id}")
    print(f"[dry-run] rows={total} sidecar={args.sidecar_dir}")
    print(f"[dry-run] feature_layers={args.feature_layers}")
    print(f"[dry-run] state_shape={tuple(observation.state.shape)}")
    print(f"[dry-run] tokenized_prompt_shape={tuple(observation.tokenized_prompt.shape)}")
    print(f"[dry-run] image_shapes={jax.tree.map(lambda value: tuple(value.shape), observation.images)}")


def main(args: Args) -> None:
    config = _config.get_config(args.config_name)
    configured_layers = (
        getattr(config.distillation, "feature_layers", None) if config.distillation is not None else None
    )
    feature_layers = _sidecar.validate_feature_layers(args.feature_layers or configured_layers or (3,))
    args = dataclasses.replace(args, feature_layers=feature_layers)
    if not getattr(config.model, "pi05", False):
        raise ValueError(f"{args.config_name} is not a Pi0.5 profile; SRD cache requires pi05=True.")
    data_config = _build_data_config(config, args)
    if data_config.repo_id is None:
        raise ValueError("SRD cache requires a concrete LeRobot repo_id; fake/RLDS configs are unsupported.")
    if args.dry_run:
        _dry_run(config, data_config, args)
        return

    staging_dir = _prepare_output(args.sidecar_dir, overwrite=args.overwrite)
    try:
        transform = _make_transform(data_config)
        loader, total_rows = _create_cache_loader(
            data_config,
            config,
            transform,
            batch_size=args.batch_size or config.batch_size,
            num_workers=args.num_workers if args.num_workers is not None else config.num_workers,
            max_samples=args.max_samples,
        )
        params_path = _params_path(config, args.teacher_params_path)
        from openpi.training.prefix_teacher import Pi05PrefixFeatureExtractor

        teacher = Pi05PrefixFeatureExtractor.from_checkpoint(_teacher_config(config.model), params_path)
        extract = nnx.jit(
            lambda module, observation: module.extract_prefix_features(observation, feature_layers=feature_layers)
        )
    except Exception:
        shutil.rmtree(staging_dir)
        raise

    memmap_writer = (
        _MemmapWriter(
            staging_dir,
            total_rows=total_rows,
            feature_layers=feature_layers,
            output_dtype=args.output_dtype,
        )
        if args.storage_format == "memmap"
        else None
    )
    pending_episode_rows: list[dict[str, Any]] = []
    layers: dict[str, dict[str, Any]] = {}
    feature_specs: dict[str, dict[str, Any]] = {}
    rows_written = 0
    num_shards = 0
    extraction_succeeded = False
    progress = tqdm.tqdm(total=total_rows, desc="Caching clean prefix features", dynamic_ncols=True)
    try:
        for batch in loader:
            observation = _as_observation(batch["data"])
            feature_bundle = extract(teacher, observation)
            rows = _feature_rows_from_batch(
                batch["metadata"],
                {
                    int(layer): {kind: np.asarray(value) for kind, value in feature.items()}
                    for layer, feature in feature_bundle.items()
                },
                feature_layers=feature_layers,
            )
            if memmap_writer is not None:
                memmap_writer.write(rows)
                layers, feature_specs = memmap_writer.layers, memmap_writer.features
                rows_written += len(rows)
            else:
                pending_episode_rows.extend(rows)
                # Dataset rows are episode ordered.  Flush only complete
                # episodes, retaining at most one episode's rows in memory.
                while pending_episode_rows:
                    episode = pending_episode_rows[0]["episode_index"]
                    boundary = next(
                        (row_id for row_id, row in enumerate(pending_episode_rows) if row["episode_index"] != episode),
                        None,
                    )
                    if boundary is None:
                        break
                    group = pending_episode_rows[:boundary]
                    del pending_episode_rows[:boundary]
                    layers, feature_specs, written = _write_episode_npz(
                        staging_dir,
                        group,
                        feature_layers=feature_layers,
                        output_dtype=args.output_dtype,
                        compress=args.compress,
                    )
                    rows_written += len(group)
                    num_shards += written
            progress.update(len(rows))
        if memmap_writer is not None:
            memmap_writer.close(commit=True)
        elif pending_episode_rows:
            layers, feature_specs, written = _write_episode_npz(
                staging_dir,
                pending_episode_rows,
                feature_layers=feature_layers,
                output_dtype=args.output_dtype,
                compress=args.compress,
            )
            rows_written += len(pending_episode_rows)
            num_shards += written
        extraction_succeeded = True
    finally:
        progress.close()
        if not extraction_succeeded and memmap_writer is not None:
            try:
                memmap_writer.close(commit=False)
            finally:
                # If extraction failed, temporary arrays must never look like
                # a complete current sidecar on a retry.
                for path in staging_dir.glob(".*.npy.tmp"):
                    path.unlink(missing_ok=True)
        elif not extraction_succeeded:
            pending_episode_rows.clear()
        if not extraction_succeeded and staging_dir.exists():
            shutil.rmtree(staging_dir)

    if rows_written == 0:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise ValueError("Dataset produced no rows; cannot write a sidecar.")

    try:
        manifest = _manifest(
            args=args,
            config=config,
            data_config=data_config,
            num_samples=rows_written,
            layers=layers,
            features=feature_specs,
        )
        manifest["num_shards"] = num_shards
        (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        out_dir = args.sidecar_dir.resolve()
        with filelock.FileLock(out_dir.parent / f".{out_dir.name}.lock"):
            _publish_output(staging_dir, out_dir, overwrite=args.overwrite)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise
    print(f"Wrote {rows_written} clean teacher rows ({args.storage_format}) to {args.sidecar_dir}")


if __name__ == "__main__":
    main(tyro.cli(Args))
