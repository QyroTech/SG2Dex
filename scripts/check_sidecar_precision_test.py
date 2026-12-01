import json
import pathlib

import ml_dtypes
import numpy as np
import pytest

from scripts import cache_pi05_prefix_hidden_states as cache
from scripts import check_sidecar_precision as precision
from scripts.check_sidecar_precision import Args
from scripts.check_sidecar_precision import PrecisionStats
from scripts.check_sidecar_precision import _row_indices


def test_precision_stats_passes_exact_values():
    args = Args(sidecar_path=pathlib.Path("unused"))
    stats = PrecisionStats("float16")
    values = np.array([[[1.0, -2.0], [3.0, 4.0]]], dtype=np.float32)
    stats.update(values, values.astype(np.float16), low_cosine_threshold=args.low_cosine_threshold)
    assert stats.report(args)["verdict"] == "PASS"


def test_row_indices_are_uniform_and_deterministic():
    assert _row_indices(5, 0) is None
    np.testing.assert_array_equal(_row_indices(10, 3), [0, 4, 9])


@pytest.mark.parametrize("max_rows", [0, 3])
def test_bfloat16_npz_matches_decoded_reference_across_episode_shards(tmp_path, max_rows):
    # The sign bit of a negative BF16 value would look like a large positive integer.
    hidden = np.array([-2.5, 0.125, 1.25, -4, -0.5, 2, 16, -1], dtype=ml_dtypes.bfloat16).reshape(4, 1, 2)
    key = "prefix.post_block.l3"
    directory = tmp_path / "cache"
    directory.mkdir()
    for episode in range(2):
        rows = [
            {
                "index": i,
                "episode_index": episode,
                "frame_index": i % 2,
                "task_index": 0,
                "timestamp": (i % 2) / 10,
                f"{key}.hidden": hidden[i],
                f"{key}.mask": np.array([True]),
                f"{key}.position": np.array([0]),
            }
            for i in range(episode * 2, episode * 2 + 2)
        ]
        layers, features, _ = cache._write_episode_npz(  # noqa: SLF001
            directory, rows, feature_layers=(3,), output_dtype="bfloat16", compress=True
        )
    manifest = {
        "format_version": 3,
        "kind": "pi05_prefix_sidecar",
        "storage_format": "npz",
        "feature_layers": [3],
        "layers": layers,
        "features": features,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    reference = tmp_path / "reference.npy"
    np.save(reference, hidden.astype(np.float32))
    output = tmp_path / "report.json"

    def report(path):
        precision.main(Args(sidecar_path=path, max_rows=max_rows, chunk_rows=2, output_json=output))
        return json.loads(output.read_text())

    actual, expected = report(directory), report(reference)
    assert actual["results"] == expected["results"]
    assert actual["rows_checked"] == expected["rows_checked"] == (max_rows or len(hidden))
