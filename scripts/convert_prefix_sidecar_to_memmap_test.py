import json
import pathlib

import numpy as np
import pytest

from openpi.training.prefix_sidecar import PrefixSidecar
from scripts.convert_prefix_sidecar_to_memmap import Args
from scripts.convert_prefix_sidecar_to_memmap import main


def test_converts_compressed_episode_shard_and_reencodes_bfloat16(tmp_path, monkeypatch):
    rows = 3
    metadata = {
        "index": np.array([7, 8, 9], dtype=np.int64),
        "episode_index": np.array([2, 2, 2], dtype=np.int64),
        "frame_index": np.array([0, 1, 2], dtype=np.int64),
        "task_index": np.array([4, 4, 4], dtype=np.int64),
        "timestamp": np.array([0.0, 0.1, 0.2], dtype=np.float32),
    }
    arrays = {
        **metadata,
        "prefix.post_block.l1.hidden": np.arange(rows * 2, dtype=np.float32).reshape(rows, 2, 1),
        "prefix.post_block.l1.mask": np.ones((rows, 2), dtype=bool),
        "prefix.post_block.l1.position": np.tile(np.array([0, 1], dtype=np.int64), (rows, 1)),
    }
    np.savez_compressed(tmp_path / "shard_episode_000002.npz", **arrays)
    features = {
        "prefix.post_block.l1.hidden": {
            "layer": 1,
            "kind": "hidden",
            "shape": [2, 1],
            "dtype": "float32",
            "storage_dtype": "float32",
            "encoding": "native",
        },
        "prefix.post_block.l1.mask": {
            "layer": 1,
            "kind": "mask",
            "shape": [2],
            "dtype": "bool",
            "storage_dtype": "bool",
            "encoding": "native",
        },
        "prefix.post_block.l1.position": {
            "layer": 1,
            "kind": "position",
            "shape": [2],
            "dtype": "int64",
            "storage_dtype": "int64",
            "encoding": "native",
        },
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 3,
                "kind": "pi05_prefix_sidecar",
                "storage_format": "npz",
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
            }
        )
    )

    original_replace = pathlib.Path.replace

    def interrupt_after_first_array(source, target):
        if target.name == "episode_index.npy":
            raise OSError("simulated interrupted conversion")
        return original_replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "replace", interrupt_after_first_array)
        with pytest.raises(OSError, match="interrupted conversion"):
            main(Args(tmp_path, output_dtype="bfloat16"))
    assert (tmp_path / "index.npy").exists()
    original = PrefixSidecar(tmp_path, feature_layers=(1,))
    assert original.storage_format == "npz"
    np.testing.assert_array_equal(original.get(8)[1]["hidden"], [[2.0], [3.0]])

    main(Args(tmp_path, output_dtype="bfloat16", overwrite=True))
    sidecar = PrefixSidecar(tmp_path, feature_layers=(1,))
    assert sidecar.storage_format == "memmap"
    assert sidecar.get(8)[1]["hidden"].dtype.name == "bfloat16"
    np.testing.assert_allclose(sidecar.get(8)[1]["hidden"].astype(np.float32), [[2.0], [3.0]])


def test_rejects_unrelated_partial_output_and_restores_it(tmp_path):
    rows = 2
    arrays = {
        "index": np.array([1, 2], dtype=np.int64),
        "episode_index": np.array([0, 0], dtype=np.int64),
        "frame_index": np.array([0, 1], dtype=np.int64),
        "task_index": np.array([0, 0], dtype=np.int64),
        "timestamp": np.array([0.0, 0.1], dtype=np.float32),
        "prefix.post_block.l1.hidden": np.ones((rows, 1, 2), dtype=np.float32),
        "prefix.post_block.l1.mask": np.ones((rows, 1), dtype=bool),
        "prefix.post_block.l1.position": np.zeros((rows, 1), dtype=np.int64),
    }
    np.savez(tmp_path / "shard_episode_000000.npz", **arrays)
    features = {
        key: {
            "layer": 1,
            "kind": kind,
            "shape": [1, 2] if kind == "hidden" else [1],
            "dtype": dtype,
            "storage_dtype": dtype,
            "encoding": "native",
        }
        for key, kind, dtype in (
            ("prefix.post_block.l1.hidden", "hidden", "float32"),
            ("prefix.post_block.l1.mask", "mask", "bool"),
            ("prefix.post_block.l1.position", "position", "int64"),
        )
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 3,
                "kind": "pi05_prefix_sidecar",
                "storage_format": "npz",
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
            }
        )
    )
    unrelated = np.array([123], dtype=np.int64)
    np.save(tmp_path / "index.npy", unrelated)

    with pytest.raises(ValueError, match="unrelated conversion output"):
        main(Args(tmp_path, overwrite=True))
    np.testing.assert_array_equal(np.load(tmp_path / "index.npy"), unrelated)
    assert json.loads((tmp_path / "manifest.json").read_text())["storage_format"] == "npz"
    assert not list(tmp_path.glob(".*.convert*"))
