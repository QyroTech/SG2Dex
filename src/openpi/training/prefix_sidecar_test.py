import json
import pickle

import ml_dtypes
import numpy as np
import pytest

from openpi.training.prefix_sidecar import PrefixSidecar
from openpi.training.prefix_sidecar import validate_feature_layers


def _manifest(*, storage_format: str, dtype: str = "float16") -> dict:
    features = {}
    for kind, feature_dtype, storage_dtype in (
        ("hidden", dtype, "uint16" if dtype == "bfloat16" else dtype),
        ("mask", "bool", "bool"),
        ("position", "int64", "int64"),
    ):
        key = f"prefix.post_block.l1.{kind}"
        features[key] = {
            "layer": 1,
            "kind": kind,
            "shape": [2, 1] if kind == "hidden" else [2],
            "dtype": feature_dtype,
            "storage_dtype": storage_dtype,
            "encoding": "bfloat16_bits" if dtype == "bfloat16" and kind == "hidden" else "native",
        }
    return {
        "format_version": 3,
        "kind": "pi05_prefix_sidecar",
        "storage_format": storage_format,
        "feature_layers": [1],
        "layers": {
            "1": {
                "storage_key": "prefix.post_block.l1",
                "arrays": {
                    "hidden": "prefix.post_block.l1.hidden",
                    "mask": "prefix.post_block.l1.mask",
                    "position": "prefix.post_block.l1.position",
                },
            }
        },
        "features": features,
        "repo_id": "dataset",
        "norm_stats_sha256": "norm-hash",
    }


def _arrays():
    metadata = {
        "index": np.array([7, 8], dtype=np.int64),
        "episode_index": np.array([3, 3], dtype=np.int64),
        "frame_index": np.array([0, 1], dtype=np.int64),
        "task_index": np.array([4, 4], dtype=np.int64),
        "timestamp": np.array([0.0, 0.1], dtype=np.float32),
    }
    return {
        **metadata,
        "prefix.post_block.l1.hidden": np.array([[1.0, -2.0], [3.5, 0.25]], dtype=np.float16)[:, :, None],
        "prefix.post_block.l1.mask": np.array([[True, True], [True, False]], dtype=bool),
        "prefix.post_block.l1.position": np.array([[0, 1], [0, 1]], dtype=np.int64),
    }, metadata


@pytest.mark.parametrize("storage_format", ["memmap", "npz"])
def test_current_sidecar_returns_nested_features_and_checks_metadata(tmp_path, storage_format):
    arrays, metadata = _arrays()
    if storage_format == "memmap":
        for key, value in arrays.items():
            np.save(tmp_path / f"{key}.npy", value)
    else:
        np.savez(tmp_path / "shard_episode_000003.npz", **arrays)
    (tmp_path / "manifest.json").write_text(json.dumps(_manifest(storage_format=storage_format)))

    sidecar = PrefixSidecar(tmp_path, feature_layers=(1,), repo_id="dataset", norm_stats_sha256="norm-hash")
    aligned = sidecar.get_aligned({key: value[0] for key, value in metadata.items()})
    assert set(aligned) == {1}
    np.testing.assert_array_equal(aligned[1]["mask"], [True, True])
    with pytest.raises(ValueError, match="metadata"):
        sidecar.get_aligned({**{key: value[0] for key, value in metadata.items()}, "frame_index": 9})


def test_bfloat16_bits_and_pickle_reopen(tmp_path):
    arrays, _metadata = _arrays()
    hidden = arrays["prefix.post_block.l1.hidden"].astype(ml_dtypes.bfloat16).view(np.uint16)
    arrays["prefix.post_block.l1.hidden"] = hidden
    for key, value in arrays.items():
        np.save(tmp_path / f"{key}.npy", value)
    (tmp_path / "manifest.json").write_text(json.dumps(_manifest(storage_format="memmap", dtype="bfloat16")))

    sidecar = PrefixSidecar(tmp_path, feature_layers=(1,))
    restored = pickle.loads(pickle.dumps(sidecar))
    assert restored.get(7)[1]["hidden"].dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(
        restored.get(7)[1]["hidden"].astype(np.float32),
        arrays["prefix.post_block.l1.hidden"].view(ml_dtypes.bfloat16).astype(np.float32)[0],
    )


@pytest.mark.parametrize("layers", [(0,), (-1,), (20,), (1, 1), (True,)])
def test_feature_layers_fail_fast(layers):
    with pytest.raises(ValueError, match="[Ff]eature layer|feature_layers"):
        validate_feature_layers(layers)


def test_legacy_manifest_is_rejected(tmp_path):
    manifest = _manifest(storage_format="memmap")
    manifest["format_version"] = 2
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="format_version=3"):
        PrefixSidecar(tmp_path, feature_layers=(1,))


def test_rejects_mismatched_mask_shape_before_opening_data(tmp_path):
    manifest = _manifest(storage_format="npz")
    manifest["features"]["prefix.post_block.l1.mask"]["shape"] = [1]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matching mask/position"):
        PrefixSidecar(tmp_path, feature_layers=(1,))


def test_rejects_old_final_norm_layer_even_in_a_new_manifest(tmp_path):
    manifest = _manifest(storage_format="npz")
    manifest["layers"]["1"]["storage_key"] = "prefix.final_norm.l18"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="conflicts with the current mapping"):
        PrefixSidecar(tmp_path, feature_layers=(1,))
