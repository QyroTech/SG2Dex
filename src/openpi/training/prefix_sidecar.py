"""Current prefix-feature sidecar reader.

The sidecar format is deliberately small and boring.  A caller selects integer
Gemma layers, never a physical feature name.  The manifest maps those layers to
the files in the artifact and records the metadata needed to validate every
row.  Both episode ``.npz`` shards and row-addressable ``.npy`` memmaps use the
same logical layout.

This module is intentionally independent of the distillation model.  It is
used by the Torch/LeRobot training path and by the cache/conversion tools.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import json
import pathlib
from typing import Any
import zipfile

import ml_dtypes
import numpy as np

MIN_FEATURE_LAYER = 1
POST_BLOCK_LAST_LAYER = 18
FINAL_NORM_LAYER = 19
MAX_FEATURE_LAYER = FINAL_NORM_LAYER

# ``format_version=3`` is the first public, layer-only format.  In particular,
# format 2 from the research tree is not a compatibility format for this
# reader: it selected features using source/site/name fields.
SIDECAR_FORMAT_VERSION = 3
SIDECAR_KIND = "pi05_prefix_sidecar"

METADATA_KEYS = ("index", "episode_index", "frame_index", "task_index", "timestamp")
INT_METADATA_KEYS = ("index", "episode_index", "frame_index", "task_index")
FLOAT_METADATA_KEYS = ("timestamp",)
METADATA_DTYPES: dict[str, np.dtype] = {
    "index": np.dtype(np.int64),
    "episode_index": np.dtype(np.int64),
    "frame_index": np.dtype(np.int64),
    "task_index": np.dtype(np.int64),
    "timestamp": np.dtype(np.float32),
}
TIMESTAMP_ATOL = 1e-4
TIMESTAMP_RTOL = 1e-5

_HIDDEN_SUFFIX = ".hidden"
_MASK_SUFFIX = ".mask"
_POSITION_SUFFIX = ".position"
_FEATURE_KINDS = ("hidden", "mask", "position")


def validate_feature_layer(layer: object) -> int:
    """Validate and return one public feature layer.

    ``bool`` is rejected explicitly even though it is an ``int`` subclass.
    Keeping this check here makes configuration, cache, and loader failures
    deterministic and avoids a surprising layer ``True`` becoming layer 1.
    """

    if type(layer) is not int:
        raise ValueError(f"Feature layer must be a Python int in [1, 19], got {layer!r}.")
    if not MIN_FEATURE_LAYER <= layer <= MAX_FEATURE_LAYER:
        raise ValueError(f"Feature layer must be in [1, 19], got {layer}.")
    return layer


def validate_feature_layers(
    feature_layers: int | Sequence[int], *, allow_empty: bool = False, max_layer: int = MAX_FEATURE_LAYER
) -> tuple[int, ...]:
    """Normalize and validate the layer-only public contract.

    A scalar is accepted as a convenience for CLI/tool callers and is
    immediately normalized to a tuple.  Configurations should store the tuple
    form.  Duplicate layers are always an error; silently deduplicating them
    can otherwise make a requested loss and a cached array disagree.
    """

    if type(max_layer) is not int:
        raise ValueError(f"max_layer must be an integer, got {max_layer!r}.")
    if not MIN_FEATURE_LAYER <= max_layer <= MAX_FEATURE_LAYER:
        raise ValueError(f"max_layer must be in [{MIN_FEATURE_LAYER}, {MAX_FEATURE_LAYER}], got {max_layer}.")
    if isinstance(feature_layers, str | bytes):
        raise ValueError(f"feature_layers must contain integers, got {feature_layers!r}.")
    if type(feature_layers) is int:
        layers = (int(feature_layers),)
    else:
        try:
            layers = tuple(feature_layers)
        except TypeError as exc:
            raise ValueError(
                f"feature_layers must be an integer or a sequence of integers, got {feature_layers!r}."
            ) from exc

    if not layers and not allow_empty:
        raise ValueError("feature_layers must contain at least one layer.")
    normalized = tuple(validate_feature_layer(layer) for layer in layers)
    if any(layer > max_layer for layer in normalized):
        raise ValueError(f"feature_layers must be in [{MIN_FEATURE_LAYER}, {max_layer}], got {normalized}.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"feature_layers contains duplicate layers: {normalized}.")
    return normalized


def layer_feature_name(layer: int) -> str:
    """Return the canonical logical feature name for ``layer``."""

    layer = validate_feature_layer(layer)
    if layer == FINAL_NORM_LAYER:
        return "prefix.final_norm.l19"
    return f"prefix.post_block.l{layer}"


def layer_storage_key(layer: int) -> str:
    """Return the default physical storage base key for ``layer``."""

    return layer_feature_name(layer)


def feature_array_key(storage_key: str, kind: str) -> str:
    """Return a physical array key for one storage base and feature kind."""

    if kind not in _FEATURE_KINDS:
        raise ValueError(f"Unknown prefix feature kind {kind!r}; expected {_FEATURE_KINDS}.")
    return f"{storage_key}.{kind}"


def _json_read(path: pathlib.Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Feature sidecar manifest must be a JSON object: {path}")
    return value


def _manifest_version(manifest: Mapping[str, Any]) -> int:
    """Read the current schema version while rejecting old manifests."""

    values: list[tuple[str, int]] = []
    if "format_version" in manifest:
        value = manifest["format_version"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Feature sidecar format_version must be integer 3.")
        values.append(("format_version", value))
    if "schema_version" in manifest:
        value = manifest["schema_version"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Feature sidecar schema_version must be integer 3.")
        values.append(("schema_version", value))
    if not values:
        raise ValueError("Feature sidecar manifest is missing current format_version=3.")
    if any(value != SIDECAR_FORMAT_VERSION for _name, value in values):
        rendered = ", ".join(f"{name}={value}" for name, value in values)
        raise ValueError(
            f"Unsupported feature sidecar schema ({rendered}); only current format_version={SIDECAR_FORMAT_VERSION} "
            "is accepted. Regenerate the sidecar."
        )
    if len({value for _name, value in values}) != 1:
        raise ValueError("Feature sidecar format_version and schema_version disagree.")
    return SIDECAR_FORMAT_VERSION


def _metadata_scalar(sample: Mapping[str, Any], key: str) -> Any:
    if key not in sample:
        raise KeyError(f"Cannot align feature sidecar sample without '{key}' in the LeRobot sample.")
    value = np.asarray(sample[key])
    if value.size != 1:
        raise ValueError(f"Expected scalar LeRobot metadata field '{key}', got shape {value.shape}.")
    return value.item()


def metadata_from_sample(sample: Mapping[str, Any]) -> dict[str, int | float]:
    """Extract the five raw LeRobot alignment fields from one sample."""

    return {key: int(_metadata_scalar(sample, key)) for key in INT_METADATA_KEYS} | {
        key: float(_metadata_scalar(sample, key)) for key in FLOAT_METADATA_KEYS
    }


def _normalize_storage_key(layer: int, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Manifest storage key for layer {layer} must be a non-empty string.")
    # A mapping to ``foo.hidden`` is unambiguous and convenient in hand-written
    # fixtures; internally all kinds use the same base key.
    value = value.removesuffix(_HIDDEN_SUFFIX)
    value = value.removesuffix(_MASK_SUFFIX)
    value = value.removesuffix(_POSITION_SUFFIX)
    if pathlib.Path(value).name != value or not value.startswith("prefix."):
        raise ValueError(f"Manifest storage key for layer {layer} must be a current prefix key, got {value!r}.")
    if ".source." in value or ".site." in value or value.startswith("source."):
        raise ValueError(f"Manifest storage key for layer {layer} uses a legacy feature selector: {value!r}.")
    if value.startswith(("prefix.final_norm.", "prefix.post_block.")) and value != layer_storage_key(layer):
        raise ValueError(f"Storage key {value!r} conflicts with the current mapping for layer {layer}.")
    return value


def _layer_mapping(manifest: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Parse the current layer mapping into normalized per-layer specs."""

    raw = manifest.get("layers")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Current feature sidecar manifest must contain a non-empty 'layers' mapping.")

    result: dict[int, dict[str, Any]] = {}
    for raw_layer, raw_spec in raw.items():
        try:
            # JSON object keys are strings.  Do not accept values such as 1.5
            # merely because int(1.5) happens to work.
            if isinstance(raw_layer, bool):
                raise ValueError
            layer = int(raw_layer)
            if str(layer) != str(raw_layer) and not isinstance(raw_layer, int):
                raise ValueError
            layer = validate_feature_layer(layer)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid feature layer mapping key {raw_layer!r}.") from exc
        if layer in result:
            raise ValueError(f"Duplicate feature layer mapping for layer {layer}.")

        if isinstance(raw_spec, Mapping):
            spec = dict(raw_spec)
        else:
            raise ValueError(f"Feature layer {layer} mapping must be a JSON object.")
        if any(name in spec for name in ("source", "site", "name", "feature")):
            raise ValueError(
                f"Feature layer {layer} mapping uses legacy source/site/name selectors; current sidecars are layer-only."
            )
        if "storage_key" not in spec:
            raise ValueError(f"Feature layer {layer} mapping is missing storage_key.")
        spec["storage_key"] = _normalize_storage_key(layer, spec["storage_key"])
        if not isinstance(spec.get("arrays"), Mapping):
            raise ValueError(f"Feature layer {layer} mapping must contain an arrays object.")
        result[layer] = spec
    return result


def _kind_array_keys(layer: int, spec: Mapping[str, Any]) -> dict[str, str]:
    storage_key = str(spec["storage_key"])
    arrays = spec["arrays"]
    keys: dict[str, str] = {}
    if any(kind not in _FEATURE_KINDS for kind in arrays):
        raise ValueError(f"Feature layer {layer} arrays may only contain {_FEATURE_KINDS}.")
    for kind, explicit in arrays.items():
        if not isinstance(explicit, str) or not explicit:
            raise ValueError(f"Feature layer {layer} {kind}_key must be a non-empty string.")
        keys[kind] = explicit
    missing = [kind for kind in _FEATURE_KINDS if kind not in keys]
    if missing:
        raise ValueError(f"Feature layer {layer} mapping is missing required arrays: {missing}.")
    for key in keys.values():
        if pathlib.Path(key).name != key or not key.startswith(f"{storage_key}."):
            raise ValueError(f"Feature layer {layer} array key {key!r} must be rooted at storage_key {storage_key!r}.")
    return keys


def _manifest_feature_metadata(manifest: Mapping[str, Any], array_key: str) -> Mapping[str, Any]:
    features = manifest.get("features", {})
    if features is None:
        features = {}
    if not isinstance(features, Mapping):
        raise ValueError("Feature sidecar manifest 'features' must be a JSON object.")
    value = features.get(array_key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Current feature sidecar manifest is missing metadata for {array_key!r}.")
    if any(name in value for name in ("source", "site", "name", "feature")):
        raise ValueError(
            f"Feature metadata for {array_key!r} uses legacy source/site/name fields; regenerate the sidecar."
        )
    return value


def _dtype_from_metadata(
    metadata: Mapping[str, Any],
    *,
    key: str,
    kind: str,
) -> tuple[np.dtype, str | None]:
    declared = metadata.get("dtype")
    encoding = metadata.get("encoding")
    if kind == "hidden":
        if declared is None:
            # A hand-written current manifest may omit optional shape metadata;
            # infer regular NumPy dtypes, but never infer BF16 bits silently.
            return np.dtype(metadata.get("storage_dtype", "float32")), None
        if declared not in ("float16", "float32", "bfloat16"):
            raise ValueError(f"Unsupported hidden dtype for {key!r}: {declared!r}.")
        if declared == "bfloat16":
            if encoding != "bfloat16_bits" or metadata.get("storage_dtype") not in (None, "uint16"):
                raise ValueError(f"Bfloat16 feature {key!r} must use encoding='bfloat16_bits' and uint16 storage.")
            return np.dtype(np.uint16), "bfloat16_bits"
        if encoding not in (None, "native"):
            raise ValueError(f"Unexpected encoding {encoding!r} for {declared} feature {key!r}.")
        if metadata.get("storage_dtype") not in (None, declared):
            raise ValueError(
                f"Feature {key!r} declares storage_dtype={metadata.get('storage_dtype')!r}, expected {declared!r}."
            )
        return np.dtype(declared), None
    if kind == "mask":
        if declared not in (None, "bool"):
            raise ValueError(f"Mask feature {key!r} must declare dtype='bool', got {declared!r}.")
        if metadata.get("storage_dtype") not in (None, "bool"):
            raise ValueError(f"Mask feature {key!r} must use bool storage.")
        return np.dtype(np.bool_), None
    if kind == "position":
        if declared not in (None, "int64"):
            raise ValueError(f"Position feature {key!r} must declare dtype='int64', got {declared!r}.")
        if metadata.get("storage_dtype") not in (None, "int64"):
            raise ValueError(f"Position feature {key!r} must use int64 storage.")
        return np.dtype(np.int64), None
    raise AssertionError(kind)


def _shape_from_metadata(metadata: Mapping[str, Any], *, key: str) -> tuple[int, ...] | None:
    shape = metadata.get("shape")
    if shape is None:
        return None
    if not isinstance(shape, list) or any(isinstance(value, bool) or not isinstance(value, int) for value in shape):
        raise ValueError(f"Feature shape for {key!r} must be a JSON list of integers.")
    if any(value < 0 for value in shape):
        raise ValueError(f"Feature shape for {key!r} contains a negative dimension: {shape}.")
    return tuple(int(value) for value in shape)


@dataclasses.dataclass(frozen=True)
class _NpzArraySpec:
    shape: tuple[int, ...]
    dtype: np.dtype
    data_offset: int
    zip_name: str

    @property
    def row_bytes(self) -> int:
        if len(self.shape) == 0:
            return self.dtype.itemsize
        return int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize


class _NpzShard:
    """Header-indexed NPZ reader with bounded row/chunk reads.

    ``numpy.load`` on a compressed NPZ materializes a complete member array on
    first access.  Prefix hidden states are hundreds of MiB, so the sidecar
    reader instead parses NPY headers and reads only requested contiguous rows
    from the ZIP member.  The current cache writes C-order arrays; Fortran
    members are rejected rather than silently returning a wrong row stride.
    """

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.specs: dict[str, _NpzArraySpec] = {}
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir() or not info.filename.endswith(".npy"):
                    continue
                key = info.filename[:-4]
                if key in self.specs:
                    raise ValueError(f"{path} contains duplicate NPZ array key {key!r}.")
                with archive.open(info) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f"Unsupported NPY header version {version} in {path}:{key}")
                    if fortran_order:
                        raise ValueError(f"Current NPZ sidecar array {path}:{key} must use C order.")
                    self.specs[key] = _NpzArraySpec(
                        shape=tuple(int(dim) for dim in shape),
                        dtype=np.dtype(dtype),
                        data_offset=int(stream.tell()),
                        zip_name=info.filename,
                    )

    @contextlib.contextmanager
    def _stream(self, spec: _NpzArraySpec):
        # Datasets can contain more episodes than the process file-descriptor limit.
        with zipfile.ZipFile(self.path) as archive, archive.open(spec.zip_name) as stream:
            stream.seek(spec.data_offset)
            yield stream

    def read_rows(self, key: str, start: int, stop: int) -> np.ndarray:
        spec = self.specs[key]
        if len(spec.shape) == 0 or not 0 <= start <= stop <= spec.shape[0]:
            raise ValueError(f"Invalid row range [{start}, {stop}) for {self.path}:{key} shape={spec.shape}.")
        count = stop - start
        if count == 0:
            return np.empty((0, *spec.shape[1:]), dtype=spec.dtype)
        with self._stream(spec) as stream:
            stream.seek(spec.data_offset + start * spec.row_bytes)
            raw = stream.read(count * spec.row_bytes)
        if len(raw) != count * spec.row_bytes:
            raise ValueError(f"Truncated NPZ array {self.path}:{key} while reading rows [{start}, {stop}).")
        return np.frombuffer(raw, dtype=spec.dtype).reshape((count, *spec.shape[1:])).copy()

    def iter_rows(self, key: str, chunk_rows: int = 64):
        if chunk_rows <= 0:
            raise ValueError(f"chunk_rows must be positive, got {chunk_rows}.")
        spec = self.specs[key]
        chunk_rows = min(chunk_rows, max(1, (32 << 20) // max(spec.row_bytes, 1)))
        with self._stream(spec) as stream:
            for start in range(0, spec.shape[0], chunk_rows):
                stop = min(start + chunk_rows, spec.shape[0])
                count = stop - start
                raw = stream.read(count * spec.row_bytes)
                if len(raw) != count * spec.row_bytes:
                    raise ValueError(f"Truncated NPZ array {self.path}:{key} while reading rows [{start}, {stop}).")
                yield start, stop, np.frombuffer(raw, dtype=spec.dtype).reshape((count, *spec.shape[1:])).copy()

    def read_full(self, key: str) -> np.ndarray:
        spec = self.specs[key]
        return self.read_rows(key, 0, spec.shape[0])


class PrefixSidecar:
    """Random-access reader for current, layer-indexed prefix sidecars.

    Parameters
    ----------
    sidecar_dir:
        Directory containing ``manifest.json`` and either episode NPZ shards or
        all metadata/feature NPY files.
    feature_layers:
        Integer layers to load.  Every requested layer must be present in the
        current manifest.  The returned mapping is ``{layer: {kind: array}}``.
    repo_id:
        Optional dataset identifier expected by the caller.  If supplied, it
        must match ``manifest.repo_id`` when that field is present.
    """

    def __init__(
        self,
        sidecar_dir: str | pathlib.Path,
        *,
        feature_layers: int | Sequence[int],
        repo_id: str | None = None,
        norm_stats_sha256: str | None = None,
    ):
        self.sidecar_dir = pathlib.Path(sidecar_dir)
        self.feature_layers = validate_feature_layers(feature_layers)
        self._index: dict[int, tuple[pathlib.Path, int] | int] = {}
        self._npz_shards: dict[pathlib.Path, _NpzShard] = {}
        self._metadata_arrays: dict[str, np.ndarray] = {}
        self._feature_arrays: dict[str, np.ndarray] = {}

        manifest_path = self.sidecar_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Feature sidecar manifest not found: {manifest_path}")
        self.manifest = _json_read(manifest_path)
        _manifest_version(self.manifest)
        if self.manifest.get("kind") != SIDECAR_KIND:
            raise ValueError(
                f"Unsupported feature sidecar kind {self.manifest.get('kind')!r}; expected {SIDECAR_KIND!r}."
            )
        manifest_repo_id = self.manifest.get("repo_id")
        if manifest_repo_id is not None and not isinstance(manifest_repo_id, str):
            raise ValueError("Feature sidecar manifest repo_id must be a string when present.")
        if repo_id is not None and manifest_repo_id is None:
            raise ValueError("Feature sidecar manifest is missing repo_id required by the training data contract.")
        if repo_id is not None and manifest_repo_id is not None and repo_id != manifest_repo_id:
            raise ValueError(
                f"Feature sidecar repo_id mismatch: requested {repo_id!r}, manifest has {manifest_repo_id!r}."
            )
        self.repo_id = manifest_repo_id
        manifest_norm_sha = self.manifest.get("norm_stats_sha256")
        if manifest_norm_sha is not None and not isinstance(manifest_norm_sha, str):
            raise ValueError("Feature sidecar norm_stats_sha256 must be a string when present.")
        if norm_stats_sha256 is not None and manifest_norm_sha is None:
            raise ValueError(
                "Feature sidecar manifest is missing norm_stats_sha256 required by the training data contract."
            )
        if norm_stats_sha256 is not None and manifest_norm_sha is not None and norm_stats_sha256 != manifest_norm_sha:
            raise ValueError(
                "Feature sidecar norm statistics mismatch: "
                f"requested {norm_stats_sha256!r}, manifest has {manifest_norm_sha!r}."
            )
        self.norm_stats_sha256 = manifest_norm_sha

        self._layer_specs = _layer_mapping(self.manifest)
        manifest_layers = self.manifest.get("feature_layers")
        if not isinstance(manifest_layers, list):
            raise ValueError("Current feature sidecar manifest must contain a feature_layers list.")
        normalized_manifest_layers = validate_feature_layers(manifest_layers)
        if set(normalized_manifest_layers) != set(self._layer_specs):
            raise ValueError(
                "Feature sidecar feature_layers does not match its layers mapping: "
                f"{normalized_manifest_layers} vs {tuple(sorted(self._layer_specs))}."
            )
        missing_layers = [layer for layer in self.feature_layers if layer not in self._layer_specs]
        if missing_layers:
            raise ValueError(
                f"Feature sidecar {self.sidecar_dir} is missing requested feature layers {missing_layers}."
            )
        self._array_specs: dict[int, dict[str, tuple[str, np.dtype, str | None, tuple[int, ...] | None]]] = {}
        for layer in self.feature_layers:
            spec = self._layer_specs[layer]
            kind_specs: dict[str, tuple[str, np.dtype, str | None, tuple[int, ...] | None]] = {}
            for kind, key in _kind_array_keys(layer, spec).items():
                metadata = _manifest_feature_metadata(self.manifest, key)
                if metadata.get("layer") != layer:
                    raise ValueError(
                        f"Feature metadata for {key!r} has layer={metadata.get('layer')!r}; expected {layer}."
                    )
                if metadata.get("kind") != kind:
                    raise ValueError(
                        f"Feature metadata for {key!r} has kind={metadata.get('kind')!r}; expected {kind}."
                    )
                dtype, encoding = _dtype_from_metadata(metadata, key=key, kind=kind)
                shape = _shape_from_metadata(metadata, key=key)
                kind_specs[kind] = (key, dtype, encoding, shape)
            hidden_shape = kind_specs["hidden"][3]
            if (
                not hidden_shape
                or len(hidden_shape) != 2
                or kind_specs["mask"][3] != hidden_shape[:1]
                or kind_specs["position"][3] != hidden_shape[:1]
            ):
                raise ValueError(
                    f"Layer {layer} requires hidden shape [tokens, width] and matching mask/position shape [tokens]."
                )
            self._array_specs[layer] = kind_specs

        self._storage = self._detect_storage()
        if self._storage == "memmap":
            self._init_memmap_sidecar()
        else:
            self._init_npz_sidecar()
        if "num_samples" in self.manifest and self.manifest["num_samples"] != len(self._index):
            raise ValueError("Sidecar manifest num_samples differs from the number of stored rows.")

    @property
    def layers(self) -> tuple[int, ...]:
        """Alias used by callers that prefer the shorter name."""

        return self.feature_layers

    @property
    def storage_format(self) -> str:
        return self._storage

    @property
    def feature_keys(self) -> tuple[str, ...]:
        """Physical array keys loaded for the requested layers."""

        return tuple(
            key for layer in self.feature_layers for key, _dtype, _encoding, _shape in self._array_specs[layer].values()
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # NPZ headers are small. Workers reopen memmaps from paths instead of
        # copying the feature arrays into the spawned process.
        state["_metadata_arrays"] = {}
        state["_feature_arrays"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._storage == "memmap":
            metadata = {
                key: np.asarray(np.load(self.sidecar_dir / f"{key}.npy", mmap_mode="r")) for key in METADATA_KEYS
            }
            self._metadata_arrays = metadata
            self._feature_arrays = {
                key: np.load(self.sidecar_dir / f"{key}.npy", mmap_mode="r") for key in self.feature_keys
            }

    def _detect_storage(self) -> str:
        metadata_paths = [self.sidecar_dir / f"{key}.npy" for key in METADATA_KEYS]
        feature_paths = [
            self.sidecar_dir / f"{key}.npy"
            for layer in self.feature_layers
            for key, _dtype, _encoding, _shape in self._array_specs[layer].values()
        ]
        storage = self.manifest.get("storage_format")
        if storage not in ("memmap", "npz"):
            raise ValueError(
                "Current feature sidecar manifest must declare storage_format='memmap' or storage_format='npz'."
            )
        has_any_memmap = any(path.exists() for path in (*metadata_paths, *feature_paths))
        has_all_memmap = all(path.is_file() for path in (*metadata_paths, *feature_paths))
        episode_shards = sorted(self.sidecar_dir.glob("shard_episode_*.npz"))
        fixed_shards = sorted(
            path for path in self.sidecar_dir.glob("shard_*.npz") if not path.name.startswith("shard_episode_")
        )
        if fixed_shards:
            raise ValueError(
                "Fixed-size feature sidecar shards are not part of the current schema; regenerate episode shards."
            )
        if storage == "memmap" and has_any_memmap and not has_all_memmap:
            missing = [str(path.name) for path in (*metadata_paths, *feature_paths) if not path.is_file()]
            raise FileNotFoundError(f"Incomplete current memmap sidecar; missing files: {missing}")
        if storage == "memmap" and has_all_memmap:
            return "memmap"
        if storage == "npz" and episode_shards:
            return "npz"
        if storage == "memmap":
            raise FileNotFoundError(
                f"Manifest declares memmap storage but current .npy files are absent in {self.sidecar_dir}."
            )
        raise FileNotFoundError(f"No current feature arrays or shard_episode_*.npz shards found in {self.sidecar_dir}.")

    @staticmethod
    def _decode_array(array: np.ndarray, *, encoding: str | None, key: str) -> np.ndarray:
        array = np.asarray(array)
        if encoding == "bfloat16_bits":
            if array.dtype != np.uint16:
                raise ValueError(f"BF16 bit-encoded feature {key!r} must use uint16 storage, got {array.dtype}.")
            return array.view(ml_dtypes.bfloat16)
        return array

    def _validate_array(
        self,
        array: np.ndarray,
        *,
        key: str,
        expected_dtype: np.dtype,
        encoding: str | None,
        expected_shape: tuple[int, ...] | None,
        rows: int,
    ) -> None:
        if array.ndim < 1 or int(array.shape[0]) != rows:
            raise ValueError(
                f"Feature sidecar array {key!r} has invalid first dimension {array.shape}; expected {rows}."
            )
        if np.dtype(array.dtype) != expected_dtype:
            raise ValueError(
                f"Feature sidecar array {key!r} has dtype {array.dtype}; expected {expected_dtype}"
                + (" storage for BF16." if encoding == "bfloat16_bits" else ".")
            )
        if expected_shape is not None and tuple(int(dim) for dim in array.shape[1:]) != expected_shape:
            raise ValueError(
                f"Feature sidecar array {key!r} has shape tail {array.shape[1:]}; expected {expected_shape}."
            )

    def _validate_metadata_arrays(self, arrays: Mapping[str, np.ndarray]) -> int:
        missing = [key for key in METADATA_KEYS if key not in arrays]
        if missing:
            raise ValueError(f"Feature sidecar is missing required metadata arrays: {missing}")
        if np.asarray(arrays["index"]).ndim != 1:
            raise ValueError("Feature sidecar index metadata must be one-dimensional.")
        rows = len(arrays["index"])
        for key in METADATA_KEYS:
            array = np.asarray(arrays[key])
            if array.ndim != 1 or int(array.shape[0]) != rows:
                raise ValueError(f"Feature sidecar metadata {key!r} must have shape [{rows}], got {array.shape}.")
            if np.dtype(array.dtype) != METADATA_DTYPES[key]:
                raise ValueError(
                    f"Feature sidecar metadata {key!r} has dtype {array.dtype}; expected {METADATA_DTYPES[key]}"
                )
        return rows

    def _validate_and_index(self, metadata: Mapping[str, np.ndarray]) -> None:
        for row_id, raw_index in enumerate(np.asarray(metadata["index"]).tolist()):
            index = int(raw_index)
            if index in self._index:
                raise ValueError(f"Duplicate LeRobot index {index} in sidecar {self.sidecar_dir}.")
            self._index[index] = row_id

    def _init_memmap_sidecar(self) -> None:
        metadata = {key: np.asarray(np.load(self.sidecar_dir / f"{key}.npy", mmap_mode="r")) for key in METADATA_KEYS}
        rows = self._validate_metadata_arrays(metadata)
        features: dict[str, np.ndarray] = {}
        for layer in self.feature_layers:
            for key, expected_dtype, encoding, expected_shape in self._array_specs[layer].values():
                array = np.load(self.sidecar_dir / f"{key}.npy", mmap_mode="r")
                self._validate_array(
                    array,
                    key=key,
                    expected_dtype=expected_dtype,
                    encoding=encoding,
                    expected_shape=expected_shape,
                    rows=rows,
                )
                features[key] = array
        self._metadata_arrays = metadata
        self._feature_arrays = features
        self._validate_and_index(metadata)

    def _init_npz_sidecar(self) -> None:
        for path in sorted(self.sidecar_dir.glob("shard_episode_*.npz")):
            shard = _NpzShard(path)
            self._npz_shards[path] = shard
            indices = self._validated_npz_indices(path, shard)
            for row_id, raw_index in enumerate(indices.tolist()):
                index = int(raw_index)
                if index in self._index:
                    raise ValueError(f"Duplicate LeRobot index {index} in sidecar {self.sidecar_dir}.")
                self._index[index] = (path, row_id)

    def _validated_npz_indices(self, path: pathlib.Path, shard: _NpzShard) -> np.ndarray:
        required = list(METADATA_KEYS)
        for layer in self.feature_layers:
            required.extend(key for key, _dtype, _encoding, _shape in self._array_specs[layer].values())
        missing = [key for key in required if key not in shard.specs]
        if missing:
            raise ValueError(f"{path} is missing current sidecar keys: {missing}")
        metadata = {key: shard.read_full(key) for key in METADATA_KEYS}
        rows = self._validate_metadata_arrays(metadata)
        episode_indices = metadata["episode_index"]
        if episode_indices.size and np.unique(episode_indices).size != 1:
            raise ValueError(f"{path} contains multiple episode_index values; episode shards must be pure.")
        for layer in self.feature_layers:
            for key, expected_dtype, encoding, expected_shape in self._array_specs[layer].values():
                spec = shard.specs[key]
                if not spec.shape or spec.shape[0] != rows:
                    raise ValueError(
                        f"Feature sidecar array {key!r} has shape {spec.shape}; expected first dimension {rows}."
                    )
                if spec.dtype != expected_dtype:
                    raise ValueError(
                        f"Feature sidecar array {key!r} has dtype {spec.dtype}; expected {expected_dtype}"
                        + (" storage for BF16." if encoding == "bfloat16_bits" else ".")
                    )
                if expected_shape is not None and spec.shape[1:] != expected_shape:
                    raise ValueError(
                        f"Feature sidecar array {key!r} has shape tail {spec.shape[1:]}; expected {expected_shape}."
                    )
        return metadata["index"]

    def close(self) -> None:
        self._metadata_arrays.clear()
        self._npz_shards.clear()
        self._feature_arrays = {}

    def _validate_metadata(self, source: Mapping[str, Any], row_id: int, expected: Mapping[str, int | float]) -> None:
        mismatches: list[str] = []
        for key in INT_METADATA_KEYS:
            actual = int(np.asarray(source[key][row_id]).item())
            if actual != int(expected[key]):
                mismatches.append(f"{key}: sample={expected[key]} sidecar={actual}")
        actual_timestamp = float(np.asarray(source["timestamp"][row_id]).item())
        expected_timestamp = float(expected["timestamp"])
        if not np.isclose(actual_timestamp, expected_timestamp, rtol=TIMESTAMP_RTOL, atol=TIMESTAMP_ATOL):
            mismatches.append(f"timestamp: sample={expected_timestamp} sidecar={actual_timestamp}")
        if mismatches:
            raise ValueError(
                "Feature sidecar row does not match the LeRobot sample metadata: "
                + "; ".join(mismatches)
                + f" (sidecar={self.sidecar_dir})"
            )

    def _feature_row(self, source: Mapping[str, Any] | _NpzShard, row_id: int) -> dict[int, dict[str, np.ndarray]]:
        result: dict[int, dict[str, np.ndarray]] = {}
        for layer in self.feature_layers:
            values: dict[str, np.ndarray] = {}
            for kind, (key, _dtype, encoding, _shape) in self._array_specs[layer].items():
                if isinstance(source, _NpzShard):
                    raw = source.read_rows(key, row_id, row_id + 1)[0]
                else:
                    raw = source[key][row_id]
                values[kind] = self._decode_array(raw, encoding=encoding, key=key)
            result[layer] = values
        return result

    def iter_hidden_chunks(self, layer: int, *, indices: np.ndarray | None, chunk_rows: int) -> Iterator[np.ndarray]:
        """Yield decoded hidden rows in storage order, optionally selecting sorted row offsets."""
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        key, _dtype, encoding, _shape = self._array_specs[layer]["hidden"]
        if self._storage == "memmap":
            hidden = self._decode_array(self._feature_arrays[key], encoding=encoding, key=key)
            count = len(hidden) if indices is None else len(indices)
            for start in range(0, count, chunk_rows):
                rows = slice(start, start + chunk_rows) if indices is None else indices[start : start + chunk_rows]
                yield hidden[rows]
            return

        offset = 0
        for shard in self._npz_shards.values():
            rows = shard.specs[key].shape[0]
            if indices is None:
                for _, _, chunk in shard.iter_rows(key, chunk_rows=chunk_rows):
                    yield self._decode_array(chunk, encoding=encoding, key=key)
            else:
                lo, hi = np.searchsorted(indices, [offset, offset + rows])
                selected = indices[lo:hi] - offset
                for start in range(0, len(selected), chunk_rows):
                    chunk = np.stack(
                        [shard.read_rows(key, int(i), int(i) + 1)[0] for i in selected[start : start + chunk_rows]]
                    )
                    yield self._decode_array(chunk, encoding=encoding, key=key)
            offset += rows

    def get(self, index: int) -> dict[int, dict[str, np.ndarray]]:
        """Return all requested feature kinds for one LeRobot ``index``."""

        try:
            row_ref = self._index[int(index)]
        except KeyError as exc:
            raise KeyError(f"LeRobot index {index} not found in feature sidecar {self.sidecar_dir}") from exc
        if self._storage == "memmap":
            return self._feature_row(self._feature_arrays, int(row_ref))
        path, row_id = row_ref
        return self._feature_row(self._npz_shards[path], row_id)

    def get_aligned(self, sample: Mapping[str, Any]) -> dict[int, dict[str, np.ndarray]]:
        """Return features after checking all five sample alignment fields."""

        metadata = metadata_from_sample(sample)
        if self.repo_id is not None:
            sample_repo_id = sample.get("repo_id", sample.get("dataset_repo_id"))
            if sample_repo_id is not None:
                sample_repo_id = str(np.asarray(sample_repo_id).item())
                if sample_repo_id != self.repo_id:
                    raise ValueError(
                        f"Feature sidecar repo_id mismatch: sample has {sample_repo_id!r}, manifest has {self.repo_id!r}."
                    )
        try:
            row_ref = self._index[int(metadata["index"])]
        except KeyError as exc:
            raise KeyError(
                f"LeRobot index {metadata['index']} not found in feature sidecar {self.sidecar_dir}"
            ) from exc
        if self._storage == "memmap":
            row_id = int(row_ref)
            self._validate_metadata(self._metadata_arrays, row_id, metadata)
            return self._feature_row(self._feature_arrays, row_id)
        path, row_id = row_ref
        shard = self._npz_shards[path]
        shard_metadata = {key: shard.read_rows(key, row_id, row_id + 1) for key in METADATA_KEYS}
        self._validate_metadata(shard_metadata, 0, metadata)
        return self._feature_row(shard, row_id)

    def get_layer(self, index: int, layer: int) -> dict[str, np.ndarray]:
        """Return one layer from a row, useful for single-layer loss code."""

        layer = validate_feature_layer(layer)
        if layer not in self.feature_layers:
            raise KeyError(f"Layer {layer} was not requested when opening this sidecar.")
        return self.get(index)[layer]

    def get_aligned_layer(self, sample: Mapping[str, Any], layer: int) -> dict[str, np.ndarray]:
        layer = validate_feature_layer(layer)
        if layer not in self.feature_layers:
            raise KeyError(f"Layer {layer} was not requested when opening this sidecar.")
        return self.get_aligned(sample)[layer]

    def __del__(self):
        if hasattr(self, "_npz_shards"):
            self.close()


__all__ = [
    "FINAL_NORM_LAYER",
    "INT_METADATA_KEYS",
    "MAX_FEATURE_LAYER",
    "METADATA_DTYPES",
    "METADATA_KEYS",
    "MIN_FEATURE_LAYER",
    "POST_BLOCK_LAST_LAYER",
    "SIDECAR_FORMAT_VERSION",
    "SIDECAR_KIND",
    "PrefixSidecar",
    "feature_array_key",
    "layer_feature_name",
    "layer_storage_key",
    "metadata_from_sample",
    "validate_feature_layer",
    "validate_feature_layers",
]
