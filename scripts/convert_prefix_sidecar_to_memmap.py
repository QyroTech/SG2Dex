"""Convert current episode NPZ prefix sidecars to row-addressable memmaps."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import tempfile
from typing import Literal

import filelock
import ml_dtypes
import numpy as np
import tqdm
import tyro

from openpi.training.prefix_sidecar import METADATA_KEYS
from openpi.training.prefix_sidecar import PrefixSidecar


@dataclasses.dataclass(frozen=True)
class Args:
    sidecar_dir: pathlib.Path
    """Directory containing a current v3 manifest and episode NPZ shards."""

    output_dtype: Literal["preserve", "float16", "bfloat16", "float32"] = "preserve"
    """Hidden-state dtype for the converted memmap. Masks/positions keep their current dtype."""

    overwrite: bool = False


def _encode_hidden(array: np.ndarray, output_dtype: str) -> tuple[np.ndarray, str, str, str]:
    if output_dtype == "bfloat16":
        encoded = np.asarray(array).astype(ml_dtypes.bfloat16, copy=False).view(np.uint16)
        return encoded, "bfloat16", "uint16", "bfloat16_bits"
    dtype = np.dtype(output_dtype)
    encoded = np.asarray(array).astype(dtype, copy=False)
    return encoded, output_dtype, str(dtype), "native"


def _decode_source(array: np.ndarray, metadata: dict) -> np.ndarray:
    if metadata.get("encoding") == "bfloat16_bits":
        if np.asarray(array).dtype != np.uint16:
            raise ValueError(f"BF16 source array must use uint16 storage, got {np.asarray(array).dtype}.")
        return np.asarray(array).view(ml_dtypes.bfloat16)
    return np.asarray(array)


def _output_spec(key: str, metadata: dict, output_dtype: str) -> tuple[np.dtype, str, str, str | None]:
    kind = metadata["kind"]
    if kind == "hidden":
        source_dtype = metadata["dtype"]
        target_dtype = source_dtype if output_dtype == "preserve" else output_dtype
        if target_dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"Unsupported hidden output dtype {target_dtype!r} for {key}.")
        if target_dtype == "bfloat16":
            return np.dtype(np.uint16), target_dtype, "uint16", "bfloat16_bits"
        return np.dtype(target_dtype), target_dtype, target_dtype, "native"
    if kind == "mask":
        return np.dtype(np.bool_), "bool", "bool", "native"
    if kind == "position":
        return np.dtype(np.int64), "int64", "int64", "native"
    raise ValueError(f"Unsupported current feature kind {kind!r} for {key!r}.")


def _shard_paths(sidecar_dir: pathlib.Path) -> list[pathlib.Path]:
    fixed = sorted(path for path in sidecar_dir.glob("shard_*.npz") if not path.name.startswith("shard_episode_"))
    if fixed:
        raise ValueError("Fixed-size shards are legacy and cannot be converted; regenerate episode NPZ shards.")
    paths = sorted(sidecar_dir.glob("shard_episode_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No shard_episode_*.npz files found in {sidecar_dir}.")
    return paths


def _metadata_and_features(manifest: dict, sidecar: PrefixSidecar) -> tuple[tuple[str, ...], dict[str, dict]]:
    keys = tuple(sidecar.feature_keys)
    features = manifest.get("features")
    if not isinstance(features, dict):
        raise ValueError("Current manifest features must be a JSON object.")
    metadata: dict[str, dict] = {}
    for key in keys:
        value = features.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"Current manifest is missing metadata for {key!r}.")
        metadata[key] = value
    return keys, metadata


def _inspect(
    paths: list[pathlib.Path],
    *,
    metadata_keys: tuple[str, ...],
    feature_keys: tuple[str, ...],
    sidecar: PrefixSidecar,
) -> tuple[int, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    total_rows = 0
    specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    required = (*metadata_keys, *feature_keys)
    for path in tqdm.tqdm(paths, desc="Inspecting episode shards", dynamic_ncols=True):
        shard = sidecar._npz_shards[path]  # noqa: SLF001 - validated current header index
        rows = int(shard.specs["index"].shape[0])
        for key in required:
            array_spec = shard.specs[key]
            spec = (tuple(int(dim) for dim in array_spec.shape[1:]), np.dtype(array_spec.dtype))
            existing = specs.get(key)
            if existing is not None and existing != spec:
                raise ValueError(f"Incompatible {key!r} spec in {path}: {spec} vs {existing}.")
            specs[key] = spec
        total_rows += rows
    return total_rows, specs


def _open_temp(path: pathlib.Path, *, shape: tuple[int, ...], dtype: np.dtype) -> np.memmap:
    path.unlink(missing_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _validate_previous_outputs(
    output_paths: list[pathlib.Path],
    *,
    overwrite: bool,
    total_rows: int,
    source_specs: dict[str, tuple[tuple[int, ...], np.dtype]],
    feature_metadata: dict[str, dict],
) -> None:
    """Recognize complete files left by an interrupted earlier conversion."""
    for path in output_paths:
        if path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink {path}")
        if not path.exists():
            continue
        if not overwrite:
            raise FileExistsError(f"{path} exists. Pass --overwrite to retry a partial conversion.")
        key = path.name[:-4]
        tail_shape, source_dtype = source_specs[key]
        expected_shape = (total_rows, *tail_shape)
        if key in feature_metadata:
            kind = feature_metadata[key]["kind"]
            allowed_dtypes = {
                "hidden": {np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.uint16)},
                "mask": {np.dtype(np.bool_)},
                "position": {np.dtype(np.int64)},
            }[kind]
        else:
            allowed_dtypes = {source_dtype}
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            actual_shape = tuple(int(dim) for dim in array.shape)
            actual_dtype = np.dtype(array.dtype)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Refusing to overwrite unrelated conversion output {path}.") from exc
        if actual_shape != expected_shape or actual_dtype not in allowed_dtypes:
            raise ValueError(
                f"Refusing to overwrite unrelated conversion output {path}: "
                f"shape={actual_shape}, dtype={actual_dtype}, expected shape={expected_shape}."
            )


def main(args: Args) -> None:
    directory = args.sidecar_dir.resolve(strict=True)
    # Serialize publication with both other converters and the cache writer.
    with filelock.FileLock(directory.parent / f".{directory.name}.lock"):
        _convert(directory, args)


def _convert(sidecar_dir: pathlib.Path, args: Args) -> None:
    manifest_path = sidecar_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("storage_format") != "npz":
        raise ValueError("NPZ→memmap conversion requires manifest storage_format='npz'.")
    sidecar = PrefixSidecar(sidecar_dir, feature_layers=manifest["feature_layers"])
    paths = _shard_paths(sidecar_dir)
    feature_keys, feature_metadata = _metadata_and_features(manifest, sidecar)
    total_rows, source_specs = _inspect(paths, metadata_keys=METADATA_KEYS, feature_keys=feature_keys, sidecar=sidecar)
    output_specs = {key: _output_spec(key, feature_metadata[key], args.output_dtype) for key in feature_keys}
    output_paths = [sidecar_dir / f"{key}.npy" for key in (*METADATA_KEYS, *feature_keys)]
    _validate_previous_outputs(
        output_paths,
        overwrite=args.overwrite,
        total_rows=total_rows,
        source_specs=source_specs,
        feature_metadata=feature_metadata,
    )
    staging = pathlib.Path(tempfile.mkdtemp(prefix=f".{sidecar_dir.name}.convert-", dir=sidecar_dir.parent))
    outputs: dict[str, np.memmap] = {}
    try:
        for key in METADATA_KEYS:
            tail_shape, dtype = source_specs[key]
            outputs[key] = _open_temp(staging / f"{key}.npy", shape=(total_rows, *tail_shape), dtype=dtype)
        for key in feature_keys:
            tail_shape, _source_dtype = source_specs[key]
            dtype = output_specs[key][0]
            outputs[key] = _open_temp(staging / f"{key}.npy", shape=(total_rows, *tail_shape), dtype=dtype)

        offset = 0
        for path in tqdm.tqdm(paths, desc="Writing memmaps", dynamic_ncols=True):
            shard = sidecar._npz_shards[path]  # noqa: SLF001 - shared bounded NPZ reader
            rows = int(shard.specs["index"].shape[0])
            for key in (*METADATA_KEYS, *feature_keys):
                metadata = feature_metadata.get(key)
                for start, stop, chunk in shard.iter_rows(key, chunk_rows=64):
                    value = chunk
                    if metadata is not None:
                        value = _decode_source(chunk, metadata)
                        if metadata["kind"] == "hidden":
                            value, _declared, _storage, _encoding = _encode_hidden(
                                value, metadata["dtype"] if args.output_dtype == "preserve" else args.output_dtype
                            )
                        else:
                            value = np.asarray(value, dtype=output_specs[key][0])
                    outputs[key][offset + start : offset + stop] = value
            offset += rows
        if offset != total_rows:
            raise ValueError(f"Wrote {offset} rows, expected {total_rows}.")
        for output in outputs.values():
            output.flush()
        outputs.clear()

        new_manifest = dict(manifest)
        new_manifest["storage_format"] = "memmap"
        new_manifest["num_samples"] = total_rows
        if args.output_dtype != "preserve":
            new_manifest["dtype"] = args.output_dtype
        new_manifest["converted_from_storage_format"] = "npz"
        for key, metadata in feature_metadata.items():
            updated = dict(metadata)
            _dtype, declared, storage_dtype, encoding = output_specs[key]
            updated.update(dtype=declared, storage_dtype=storage_dtype, encoding=encoding)
            new_manifest["features"][key] = updated
        (staging / "manifest.json").write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n")
        # Readers follow the manifest. If interrupted between array renames,
        # the old NPZ shards remain readable and --overwrite can retry.
        for path in output_paths:
            (staging / path.name).replace(path)
        (staging / "manifest.json").replace(manifest_path)
    finally:
        outputs.clear()
        sidecar.close()
        shutil.rmtree(staging)

    print(f"Converted {len(paths)} episode shards ({total_rows} rows) to memmaps in {sidecar_dir}")


if __name__ == "__main__":
    main(tyro.cli(Args))
