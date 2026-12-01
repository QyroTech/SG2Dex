import json

import numpy as np
import pytest

from scripts import cache_pi05_prefix_hidden_states as cache


def test_feature_rows_preserve_metadata_and_nested_teacher_bundle():
    metadata = {
        "index": np.array([7], dtype=np.int64),
        "episode_index": np.array([2], dtype=np.int64),
        "frame_index": np.array([3], dtype=np.int64),
        "task_index": np.array([4], dtype=np.int64),
        "timestamp": np.array([0.5], dtype=np.float32),
    }
    bundle = {
        19: {
            "hidden": np.ones((1, 2, 3), dtype=np.float32),
            "mask": np.ones((1, 2), dtype=bool),
            "position": np.array([[0, 1]], dtype=np.int32),
        }
    }
    rows = cache._feature_rows_from_batch(metadata, bundle, feature_layers=(19,))  # noqa: SLF001
    assert rows[0]["index"] == 7
    np.testing.assert_array_equal(rows[0]["prefix.final_norm.l19.mask"], [True, True])
    assert rows[0]["prefix.final_norm.l19.position"].dtype == np.int64


def test_feature_array_specs_encode_bfloat16_bits():
    rows = {
        "prefix.post_block.l3.hidden": np.ones((1, 2, 4), dtype=np.float32),
        "prefix.post_block.l3.mask": np.ones((1, 2), dtype=bool),
        "prefix.post_block.l3.position": np.zeros((1, 2), dtype=np.int64),
    }
    layers, features = cache._array_specs((3,), rows, "bfloat16")  # noqa: SLF001
    assert layers["3"]["arrays"]["hidden"] == "prefix.post_block.l3.hidden"
    assert features["prefix.post_block.l3.hidden"]["encoding"] == "bfloat16_bits"
    assert features["prefix.post_block.l3.hidden"]["storage_dtype"] == "uint16"


def test_staged_publish_preserves_previous_sidecar_on_publish_failure(tmp_path):
    output = tmp_path / "sidecar"
    output.mkdir()
    feature_key = "prefix.post_block.l3.hidden"
    old_manifest = json.dumps(
        {
            "format_version": 3,
            "kind": "pi05_prefix_sidecar",
            "storage_format": "memmap",
            "features": {feature_key: {}},
        }
    )
    (output / "manifest.json").write_text(old_manifest)
    for key in ("index", "episode_index", "frame_index", "task_index", "timestamp", feature_key):
        (output / f"{key}.npy").touch()
    staging = cache._prepare_output(output, overwrite=True)  # noqa: SLF001
    (staging / "manifest.json").write_text("new")
    with pytest.raises(FileNotFoundError):
        cache._publish_output(staging / "missing", output, overwrite=True)  # noqa: SLF001
    assert (output / "manifest.json").read_text() == old_manifest
    cache._publish_output(staging, output, overwrite=True)  # noqa: SLF001
    assert (output / "manifest.json").read_text() == "new"


def test_staged_publish_rejects_unrelated_directory(tmp_path):
    output = tmp_path / "sidecar"
    output.mkdir()
    (output / "notes.txt").write_text("user data")
    with pytest.raises(ValueError, match="unrelated"):
        cache._prepare_output(output, overwrite=True)  # noqa: SLF001
