"""Strict, reusable normalization-stat bundles for training and evaluation."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import pathlib
import uuid

import numpy as np

from openpi.shared import normalize as _normalize
from openpi.shared.normalize import NormStats

SCHEMA_VERSION = 3
NORM_STATS_FILENAME = "norm_stats.json"
MANIFEST_FILENAME = "manifest.json"


@dataclasses.dataclass(frozen=True)
class NormLayout:
    """Data and tensor layout that determines whether a norm bundle is reusable."""

    profile: str
    repo_id: str | None
    state_idx: tuple[int, ...]
    action_idx: tuple[int, ...]
    action_arm_idx: tuple[int, ...]
    action_hand_idx: tuple[int, ...]
    action_sequence_keys: tuple[str, ...]
    action_stats_dim: int
    use_quantile_norm: bool
    state_transform: str = "select_only"
    action_transform: str = "select_only"
    dataset_id: str | None = None

    def to_manifest_parameters(self) -> dict[str, object]:
        """Return the stable JSON representation of this normalization layout."""
        parameters = dataclasses.asdict(self)
        for field in (
            "state_idx",
            "action_idx",
            "action_arm_idx",
            "action_hand_idx",
            "action_sequence_keys",
        ):
            parameters[field] = list(parameters[field])
        return parameters

    @property
    def fingerprint(self) -> str:
        """A short stable identifier for a normalized layout's asset directory."""
        canonical = json.dumps(self.to_manifest_parameters(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclasses.dataclass(frozen=True)
class ComputationMetadata:
    """Provenance about how a norm bundle was computed, not a layout invariant."""

    script: str
    max_frames: int | None
    batch_size: int
    num_workers: int
    num_batches: int
    drop_last: bool
    num_frames: int
    action_horizon: int | None = None
    model_type: str | None = None

    def to_manifest(self) -> dict[str, object]:
        return dataclasses.asdict(self)


_COMPUTATION_REQUIRED_KEYS = {
    "script",
    "max_frames",
    "batch_size",
    "num_workers",
    "num_batches",
    "drop_last",
    "num_frames",
}
_COMPUTATION_OPTIONAL_KEYS = {"action_horizon", "model_type"}


def _validate_computation_metadata(computation: object, *, context: str) -> None:
    allowed_keys = _COMPUTATION_REQUIRED_KEYS | _COMPUTATION_OPTIONAL_KEYS
    if not isinstance(computation, dict):
        raise ValueError(f"Norm manifest {context} has invalid computation metadata")
    computation_keys = set(computation)
    if not computation_keys.issuperset(_COMPUTATION_REQUIRED_KEYS) or not allowed_keys.issuperset(computation_keys):
        raise ValueError(f"Norm manifest {context} has invalid computation metadata")

    integer_fields = ("batch_size", "num_workers", "num_batches", "num_frames")
    max_frames = computation["max_frames"]
    action_horizon = computation.get("action_horizon")
    model_type = computation.get("model_type")
    if (
        not isinstance(computation["script"], str)
        or not computation["script"]
        or type(computation["drop_last"]) is not bool
        or (max_frames is not None and type(max_frames) is not int)
        or any(type(computation[field]) is not int for field in integer_fields)
        or (action_horizon is not None and type(action_horizon) is not int)
        or (model_type is not None and (not isinstance(model_type, str) or not model_type))
    ):
        raise ValueError(f"Norm manifest {context} has invalid computation metadata")

    batch_size = computation["batch_size"]
    num_workers = computation["num_workers"]
    num_batches = computation["num_batches"]
    num_frames = computation["num_frames"]
    if (
        batch_size <= 0
        or num_workers < 0
        or num_batches <= 0
        or num_frames <= 0
        or (max_frames is not None and (max_frames <= 0 or num_frames > max_frames))
        or (action_horizon is not None and action_horizon <= 0)
    ):
        raise ValueError(f"Norm manifest {context} has invalid computation metadata")

    expected_batches = (num_frames + batch_size - 1) // batch_size
    if computation["drop_last"]:
        is_consistent = num_frames == num_batches * batch_size
    else:
        is_consistent = num_batches == expected_batches
    if not is_consistent:
        raise ValueError(f"Norm manifest {context} has inconsistent computation metadata")


def _validate_norm_stat_arrays(norm_stats: dict[str, NormStats], layout: NormLayout) -> dict[str, int]:
    expected_keys = {"state", "actions"}
    if not isinstance(norm_stats, dict) or set(norm_stats) != expected_keys:
        actual_keys = sorted(norm_stats) if isinstance(norm_stats, dict) else type(norm_stats).__name__
        raise ValueError(f"Norm stats must contain exactly {sorted(expected_keys)}, got {actual_keys}")

    dimensions: dict[str, int] = {}
    for key, stats in norm_stats.items():
        try:
            arrays = {name: getattr(stats, name) for name in ("mean", "std", "q01", "q99")}
        except AttributeError as error:
            raise ValueError(f"Norm stats for {key!r} are missing a required array") from error

        if arrays["mean"] is None or arrays["std"] is None:
            raise ValueError(f"Norm stats for {key!r} require mean and std arrays")
        if layout.use_quantile_norm and (arrays["q01"] is None or arrays["q99"] is None):
            raise ValueError(f"Quantile normalization requires q01 and q99 for {key!r}")

        lengths: dict[str, int] = {}
        converted: dict[str, np.ndarray] = {}
        for name, value in arrays.items():
            if value is None:
                continue
            try:
                array = np.asarray(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Norm stat {key}.{name} is not a valid array") from error
            if array.ndim != 1:
                raise ValueError(f"Norm stat {key}.{name} must be rank 1, got rank {array.ndim}")
            if not np.issubdtype(array.dtype, np.number) or not np.isrealobj(array):
                raise ValueError(f"Norm stat {key}.{name} must contain real numeric values")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"Norm stat {key}.{name} contains NaN or Inf")
            lengths[name] = int(array.shape[0])
            converted[name] = array

        if len(set(lengths.values())) != 1:
            raise ValueError(f"Norm stat arrays for {key!r} have inconsistent dimensions: {lengths}")
        dimensions[key] = next(iter(lengths.values()))

        if np.any(converted["std"] < 0):
            raise ValueError(f"Norm stat {key}.std contains negative values")
        if "q01" in converted and "q99" in converted and np.any(converted["q99"] < converted["q01"]):
            raise ValueError(f"Norm stat {key} contains q99 values smaller than q01")

    expected_dimensions = {"state": len(layout.state_idx), "actions": layout.action_stats_dim}
    if dimensions != expected_dimensions:
        raise ValueError(f"Norm stat dimensions mismatch: expected={expected_dimensions}, actual={dimensions}")
    return dimensions


def _same_json_value(first: object, second: object) -> bool:
    """Compare JSON values without Python's bool/int equality coercion."""
    return json.dumps(first, sort_keys=True, separators=(",", ":")) == json.dumps(
        second, sort_keys=True, separators=(",", ":")
    )


def _same_norm_stats(first: dict[str, NormStats], second: dict[str, NormStats]) -> bool:
    if set(first) != set(second):
        return False
    for key, first_stats in first.items():
        second_stats = second[key]
        for name in ("mean", "std", "q01", "q99"):
            first_value = getattr(first_stats, name)
            second_value = getattr(second_stats, name)
            if first_value is None or second_value is None:
                if first_value is not second_value:
                    return False
            elif not np.array_equal(np.asarray(first_value), np.asarray(second_value)):
                return False
    return True


def _deserialize_norm_stats(serialized_stats: str, norm_stats_path: pathlib.Path) -> dict[str, NormStats]:
    try:
        return _normalize.deserialize_json(serialized_stats)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid norm stats JSON at {norm_stats_path}: {error}") from error


def validate_bundle(
    norm_stats_dir: pathlib.Path,
    layout: NormLayout,
    norm_stats: dict[str, NormStats] | None = None,
) -> dict[str, object]:
    """Validate a bundle's schema, layout, computation provenance, and stats."""
    norm_stats_dir = pathlib.Path(norm_stats_dir)
    norm_stats_path = norm_stats_dir / NORM_STATS_FILENAME
    manifest_path = norm_stats_dir / MANIFEST_FILENAME
    if not norm_stats_path.is_file():
        raise FileNotFoundError(f"Norm stats file not found: {norm_stats_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Norm manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"Invalid norm manifest JSON at {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"Norm manifest at {manifest_path} must be a JSON object")

    actual_schema_version = manifest.get("schema_version")
    if type(actual_schema_version) is not int or actual_schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported norm manifest schema_version={actual_schema_version!r}; expected {SCHEMA_VERSION}"
        )

    if not isinstance(manifest.get("config_name"), str) or not manifest["config_name"]:
        raise ValueError(f"Norm manifest at {manifest_path} has an invalid config_name")
    created_at_utc = manifest.get("created_at_utc")
    if not isinstance(created_at_utc, str):
        raise ValueError(f"Norm manifest at {manifest_path} has an invalid created_at_utc")
    try:
        dt.datetime.fromisoformat(created_at_utc)
    except ValueError as error:
        raise ValueError(f"Norm manifest at {manifest_path} has an invalid created_at_utc") from error

    computation = manifest.get("computation")
    _validate_computation_metadata(computation, context=f"at {manifest_path}")

    expected_parameters = layout.to_manifest_parameters()
    actual_parameters = manifest.get("parameters")
    if not _same_json_value(actual_parameters, expected_parameters):
        raise ValueError(
            f"Norm manifest parameters mismatch at {manifest_path}: "
            f"expected={expected_parameters!r}, actual={actual_parameters!r}"
        )
    if manifest.get("layout_fingerprint") != layout.fingerprint:
        raise ValueError(
            f"Norm manifest layout fingerprint mismatch at {manifest_path}: "
            f"expected={layout.fingerprint!r}, actual={manifest.get('layout_fingerprint')!r}"
        )

    try:
        serialized_stats = norm_stats_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Cannot read norm stats at {norm_stats_path}: {error}") from error
    actual_hash = hashlib.sha256(serialized_stats.encode("utf-8")).hexdigest()
    norm_metadata = manifest.get("norm_stats")
    if not isinstance(norm_metadata, dict):
        raise ValueError(f"Norm manifest at {manifest_path} is missing the norm_stats object")
    if norm_metadata.get("filename") != NORM_STATS_FILENAME:
        raise ValueError(f"Norm manifest at {manifest_path} has an invalid norm_stats filename")
    expected_hash = norm_metadata.get("sha256")
    if expected_hash != actual_hash:
        raise ValueError(
            f"Norm stats hash mismatch at {norm_stats_path}: manifest={expected_hash!r}, actual={actual_hash!r}"
        )

    stats_from_file = _deserialize_norm_stats(serialized_stats, norm_stats_path)
    dimensions = _validate_norm_stat_arrays(stats_from_file, layout)
    if norm_stats is not None:
        provided_dimensions = _validate_norm_stat_arrays(norm_stats, layout)
        if provided_dimensions != dimensions or not _same_norm_stats(norm_stats, stats_from_file):
            raise ValueError(f"Provided norm stats do not match the serialized bundle at {norm_stats_path}")

    manifest_dimensions = norm_metadata.get("dimensions")
    if not _same_json_value(manifest_dimensions, dimensions):
        raise ValueError(
            f"Norm manifest dimensions mismatch at {manifest_path}: "
            f"manifest={manifest_dimensions!r}, actual={dimensions!r}"
        )
    return manifest


def load_and_validate(
    norm_stats_dir: pathlib.Path,
    layout: NormLayout,
    *,
    skip_validation: bool = False,
) -> dict[str, NormStats]:
    """Load a norm bundle, optionally bypassing all bundle validation."""
    norm_stats_dir = pathlib.Path(norm_stats_dir)
    norm_stats_path = norm_stats_dir / NORM_STATS_FILENAME
    if not norm_stats_path.is_file():
        raise FileNotFoundError(f"Norm stats file not found: {norm_stats_path}")
    try:
        serialized_stats = norm_stats_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Cannot read norm stats at {norm_stats_path}: {error}") from error
    norm_stats = _deserialize_norm_stats(serialized_stats, norm_stats_path)

    if skip_validation:
        logging.warning(
            "Skipping normalization bundle manifest, hash, layout, and array validation; loading stats from %s",
            norm_stats_path,
        )
    else:
        validate_bundle(norm_stats_dir, layout, norm_stats)
        logging.info("Loaded validated norm stats from %s", norm_stats_dir)
    return norm_stats


def save_bundle(
    norm_stats_dir: pathlib.Path,
    norm_stats: dict[str, NormStats],
    layout: NormLayout,
    *,
    config_name: str,
    computation: ComputationMetadata,
) -> None:
    """Write stats and provenance, refusing to replace incompatible bundles."""
    norm_stats_dir = pathlib.Path(norm_stats_dir)
    norm_stats_path = norm_stats_dir / NORM_STATS_FILENAME
    manifest_path = norm_stats_dir / MANIFEST_FILENAME
    if norm_stats_path.exists() or manifest_path.exists():
        if not norm_stats_path.is_file() or not manifest_path.is_file():
            raise FileExistsError(
                f"Refusing to overwrite incomplete norm bundle at {norm_stats_dir}; use a new data_assets_dir"
            )
        load_and_validate(norm_stats_dir, layout)

    if not isinstance(config_name, str) or not config_name:
        raise ValueError("config_name must be a non-empty string")
    dimensions = _validate_norm_stat_arrays(norm_stats, layout)
    computation_metadata = computation.to_manifest()
    _validate_computation_metadata(computation_metadata, context="being written")
    serialized_stats = _normalize.serialize_json(norm_stats)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "config_name": config_name,
        "parameters": layout.to_manifest_parameters(),
        "layout_fingerprint": layout.fingerprint,
        "computation": computation_metadata,
        "norm_stats": {
            "filename": NORM_STATS_FILENAME,
            "sha256": hashlib.sha256(serialized_stats.encode("utf-8")).hexdigest(),
            "dimensions": dimensions,
        },
    }

    norm_stats_dir.mkdir(parents=True, exist_ok=True)
    temp_token = uuid.uuid4().hex
    stats_tmp = norm_stats_dir / f".{NORM_STATS_FILENAME}.{temp_token}.tmp"
    manifest_tmp = norm_stats_dir / f".{MANIFEST_FILENAME}.{temp_token}.tmp"
    try:
        stats_tmp.write_text(serialized_stats, encoding="utf-8")
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stats_tmp.replace(norm_stats_path)
        manifest_tmp.replace(manifest_path)
    finally:
        stats_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    logging.info("Saved norm stats and manifest to %s", norm_stats_dir)
