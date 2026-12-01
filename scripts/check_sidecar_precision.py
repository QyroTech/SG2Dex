"""Measure FP16/BF16 quantization error for a current prefix sidecar layer."""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import json
import pathlib
from typing import Any

import ml_dtypes
import numpy as np
import tyro

from openpi.training.prefix_sidecar import PrefixSidecar


@dataclasses.dataclass(frozen=True)
class Args:
    sidecar_path: pathlib.Path
    """Current sidecar directory or a standalone floating-point .npy source array."""

    feature_layer: int | None = None
    """Layer to inspect when sidecar_path is a directory; required if it has multiple layers."""

    max_rows: int = 256
    """Uniformly sample this many rows; use 0 to scan every row."""

    chunk_rows: int = 1
    low_cosine_threshold: float = 0.999
    min_mean_cosine: float = 0.9999
    max_low_cosine_fraction: float = 1e-4
    max_underflow_fraction: float = 1e-6
    max_normalized_rmse: float = 5e-3
    output_json: pathlib.Path | None = None


@dataclasses.dataclass
class PrecisionStats:
    name: str
    values: int = 0
    source_nonfinite: int = 0
    quantized_nonfinite: int = 0
    overflow: int = 0
    source_nonzero: int = 0
    underflow_to_zero: int = 0
    exact_roundtrip: int = 0
    sum_source_square: float = 0.0
    sum_abs_error: float = 0.0
    sum_square_error: float = 0.0
    max_abs_error: float = 0.0
    token_vectors: int = 0
    zero_norm_vectors: int = 0
    low_cosine_vectors: int = 0
    sum_cosine: float = 0.0
    min_cosine: float = 1.0

    def update(self, source: np.ndarray, quantized: np.ndarray, *, low_cosine_threshold: float) -> None:
        source = np.asarray(source, dtype=np.float32)
        restored = np.asarray(quantized).astype(np.float32)
        source_finite = np.isfinite(source)
        restored_finite = np.isfinite(restored)
        comparable = source_finite & restored_finite

        self.values += int(source.size)
        self.source_nonfinite += int(np.count_nonzero(~source_finite))
        self.quantized_nonfinite += int(np.count_nonzero(~restored_finite))
        self.overflow += int(np.count_nonzero(source_finite & ~restored_finite))

        source_nonzero = source_finite & (source != 0)
        self.source_nonzero += int(np.count_nonzero(source_nonzero))
        self.underflow_to_zero += int(np.count_nonzero(source_nonzero & (restored == 0)))
        self.exact_roundtrip += int(np.count_nonzero(comparable & (source == restored)))

        finite_source = source[source_finite].astype(np.float64)
        self.sum_source_square += float(np.dot(finite_source, finite_source))
        if np.any(comparable):
            error = restored[comparable].astype(np.float64) - source[comparable].astype(np.float64)
            self.sum_abs_error += float(np.sum(np.abs(error)))
            self.sum_square_error += float(np.dot(error, error))
            self.max_abs_error = max(self.max_abs_error, float(np.max(np.abs(error))))

        vector_dim = int(source.shape[-1])
        source_vectors = source.reshape(-1, vector_dim)
        restored_vectors = restored.reshape(-1, vector_dim)
        finite_vectors = np.all(np.isfinite(source_vectors), axis=-1) & np.all(np.isfinite(restored_vectors), axis=-1)
        if not np.any(finite_vectors):
            return
        source_vectors = source_vectors[finite_vectors]
        restored_vectors = restored_vectors[finite_vectors]
        source_norm = np.linalg.norm(source_vectors, axis=-1)
        restored_norm = np.linalg.norm(restored_vectors, axis=-1)
        valid_norm = (source_norm > 0) & (restored_norm > 0)
        self.zero_norm_vectors += int(np.count_nonzero(~valid_norm))
        if not np.any(valid_norm):
            return
        cosine = np.einsum("ij,ij->i", source_vectors[valid_norm], restored_vectors[valid_norm], optimize=True) / (
            source_norm[valid_norm] * restored_norm[valid_norm]
        )
        cosine = np.clip(cosine, -1.0, 1.0)
        self.token_vectors += int(cosine.size)
        self.low_cosine_vectors += int(np.count_nonzero(cosine < low_cosine_threshold))
        self.sum_cosine += float(np.sum(cosine, dtype=np.float64))
        self.min_cosine = min(self.min_cosine, float(np.min(cosine)))

    def report(self, args: Args) -> dict[str, Any]:
        comparable_values = max(self.values - self.source_nonfinite - self.overflow, 1)
        mean_abs_error = self.sum_abs_error / comparable_values
        rmse = (self.sum_square_error / comparable_values) ** 0.5
        source_rms = (self.sum_source_square / max(self.values - self.source_nonfinite, 1)) ** 0.5
        normalized_rmse = rmse / max(source_rms, np.finfo(np.float64).tiny)
        underflow_fraction = self.underflow_to_zero / max(self.source_nonzero, 1)
        mean_cosine = self.sum_cosine / max(self.token_vectors, 1)
        low_cosine_fraction = self.low_cosine_vectors / max(self.token_vectors, 1)
        passed = (
            self.source_nonfinite == 0
            and self.overflow == 0
            and underflow_fraction <= args.max_underflow_fraction
            and normalized_rmse <= args.max_normalized_rmse
            and mean_cosine >= args.min_mean_cosine
            and low_cosine_fraction <= args.max_low_cosine_fraction
        )
        return {
            "precision": self.name,
            "verdict": "PASS" if passed else "FAIL",
            "values": self.values,
            "source_nonfinite": self.source_nonfinite,
            "quantized_nonfinite": self.quantized_nonfinite,
            "overflow": self.overflow,
            "underflow_to_zero": self.underflow_to_zero,
            "underflow_fraction_of_nonzero": underflow_fraction,
            "exact_roundtrip_fraction": self.exact_roundtrip / max(comparable_values, 1),
            "mean_abs_error": mean_abs_error,
            "max_abs_error": self.max_abs_error,
            "rmse": rmse,
            "source_rms": source_rms,
            "normalized_rmse": normalized_rmse,
            "token_vectors": self.token_vectors,
            "zero_norm_vectors": self.zero_norm_vectors,
            "mean_cosine": mean_cosine,
            "min_cosine": self.min_cosine if self.token_vectors else None,
            "low_cosine_threshold": args.low_cosine_threshold,
            "low_cosine_vectors": self.low_cosine_vectors,
            "low_cosine_fraction": low_cosine_fraction,
        }


def _row_indices(num_rows: int, max_rows: int) -> np.ndarray | None:
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")
    if max_rows == 0 or max_rows >= num_rows:
        return None
    return np.unique(np.linspace(0, num_rows - 1, num=max_rows, dtype=np.int64))


def _array_chunks(array: np.ndarray, indices: np.ndarray | None, chunk_rows: int) -> Iterator[np.ndarray]:
    count = len(array) if indices is None else len(indices)
    for start in range(0, count, chunk_rows):
        rows = slice(start, start + chunk_rows) if indices is None else indices[start : start + chunk_rows]
        yield array[rows]


def _format_report(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[{report['precision']}] {report['verdict']}",
            f"  overflow:             {report['overflow']}",
            f"  underflow-to-zero:    {report['underflow_to_zero']} ({report['underflow_fraction_of_nonzero']:.3e})",
            f"  exact roundtrip:       {report['exact_roundtrip_fraction']:.8%}",
            f"  normalized RMSE:       {report['normalized_rmse']:.3e}",
            f"  mean/max abs error:    {report['mean_abs_error']:.3e} / {report['max_abs_error']:.3e}",
            f"  mean/min token cosine: {report['mean_cosine']:.9f} / {report['min_cosine']}",
            "  low-cosine vectors:   "
            f"{report['low_cosine_vectors']} ({report['low_cosine_fraction']:.3e}, "
            f"threshold={report['low_cosine_threshold']})",
        ]
    )


def main(args: Args) -> None:
    if args.chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {args.chunk_rows}")
    layer = args.feature_layer
    if args.sidecar_path.is_file():
        source = np.load(args.sidecar_path, mmap_mode="r")
        key, dtype_name = args.sidecar_path.name, str(source.dtype)
        total_rows = len(source)
        indices = _row_indices(total_rows, args.max_rows)
        chunks = _array_chunks(source, indices, args.chunk_rows)
    else:
        if layer is None:
            layers = json.loads((args.sidecar_path / "manifest.json").read_text())["feature_layers"]
            if len(layers) != 1:
                raise ValueError("Pass --feature-layer when a sidecar contains multiple layers.")
            layer = layers[0]
        sidecar = PrefixSidecar(args.sidecar_path, feature_layers=(layer,))
        key = sidecar.manifest["layers"][str(layer)]["arrays"]["hidden"]
        dtype_name = sidecar.manifest["features"][key]["dtype"]
        total_rows = len(sidecar)
        indices = _row_indices(total_rows, args.max_rows)
        chunks = sidecar.iter_hidden_chunks(layer, indices=indices, chunk_rows=args.chunk_rows)

    checked_rows = total_rows if indices is None else len(indices)
    full_scan = indices is None
    stats = {name: PrecisionStats(name) for name in ("float16", "bfloat16")}
    stop = 0
    for chunk in chunks:
        source_chunk = np.asarray(chunk, dtype=np.float32)
        stop += len(source_chunk)
        for name, dtype in (("float16", np.dtype(np.float16)), ("bfloat16", np.dtype(ml_dtypes.bfloat16))):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                quantized = source_chunk.astype(dtype)
            stats[name].update(source_chunk, quantized, low_cosine_threshold=args.low_cosine_threshold)
        if stop == checked_rows or stop % max(1, 32 * args.chunk_rows) == 0:
            print(f"Checked rows: {stop}/{checked_rows}", flush=True)

    reports = [stats[name].report(args) for name in ("float16", "bfloat16")]
    print(f"Input: {args.sidecar_path} layer={layer} key={key}")
    print(
        f"Source dtype: {dtype_name}; rows checked: {checked_rows}/{total_rows} ({'full scan' if full_scan else 'uniform sample'})"
    )
    print()
    for report in reports:
        print(_format_report(report))
    output = {
        "input": str(args.sidecar_path),
        "feature_layer": layer,
        "feature_key": key,
        "source_dtype": dtype_name,
        "rows_checked": checked_rows,
        "total_rows": total_rows,
        "full_scan": full_scan,
        "results": reports,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(output, indent=2) + "\n")
        print(f"\nWrote report: {args.output_json}")


if __name__ == "__main__":
    main(tyro.cli(Args))
