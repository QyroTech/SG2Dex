"""Current-only SG2Dex SRD feature distillation.

The public selector is an integer Gemma layer. Layers 1--18 denote the
prefix residual stream after the corresponding block and layer 19 denotes the
same stream after final normalization. Teacher and student payloads use the
same small shape contract::

    {layer: {"hidden": [B, T, D], "mask": [B, T], "position": [B, T]}}

Sidecar storage names are deliberately not part of this module's training
API. The validator below is shared by model and sidecar code so malformed
layers fail before data loading or JIT compilation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, TypeAlias

import jax
from jax.experimental import checkify
import jax.numpy as jnp

import openpi.shared.array_typing as at
import openpi.training.prefix_sidecar as _prefix_sidecar

validate_feature_layer = _prefix_sidecar.validate_feature_layer
validate_feature_layers = _prefix_sidecar.validate_feature_layers

DEFAULT_GEMMA_DEPTH = 18
FINAL_NORM_LAYER = DEFAULT_GEMMA_DEPTH + 1
SUPPORTED_FEATURE_LAYERS = tuple(range(1, FINAL_NORM_LAYER + 1))
DEFAULT_FEATURE_LAYERS = (3,)
DEFAULT_FEATURE_LOSS_WEIGHT = 0.01

FeatureLossType = Literal["masked_mse", "masked_cosine"]
AlignmentMode = Literal["raw", "unit_rms", "learned_rms"]
Array: TypeAlias = Any

_COSINE_EPS = 1e-6
_RMS_EPS = 1e-6
DEFAULT_ADAPTER_REGULARIZATION_WEIGHT = 0.1


@dataclasses.dataclass(frozen=True)
class DistillationConfig:
    """SRD configuration with one validated default recipe.

    The release default is layer 3, raw token-masked MSE, weighted by 0.01.
    Other supported layers are a direct ``feature_layers`` override; they do
    not require adding config registrations.
    """

    sidecar_dir: str | None = None
    feature_layers: tuple[int, ...] = DEFAULT_FEATURE_LAYERS
    loss_type: FeatureLossType = "masked_mse"
    loss_weight: float = DEFAULT_FEATURE_LOSS_WEIGHT
    alignment_mode: AlignmentMode = "raw"
    adapter_regularization_weight: float = DEFAULT_ADAPTER_REGULARIZATION_WEIGHT
    start_step: int = 0
    end_step: int | None = None
    interval: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_layers", validate_feature_layers(self.feature_layers))
        validate_distillation_config(self)

    def is_active(self, step: int) -> bool:
        """Python-side schedule query for the trainer loop."""

        if type(step) is not int:
            raise ValueError(f"step must be a Python int, got {step!r}.")
        if step < self.start_step:
            return False
        if self.end_step is not None and step > self.end_step:
            return False
        return (step - self.start_step) % self.interval == 0


def validate_distillation_config(config: DistillationConfig) -> None:
    """Fail-fast validation hook for config, model, and sidecar setup."""

    if not isinstance(config, DistillationConfig):
        raise TypeError(f"Expected DistillationConfig, got {type(config).__name__}.")
    validate_feature_layers(config.feature_layers)
    _validate_loss_type(config.loss_type)
    _validate_alignment_mode(config.alignment_mode)
    _validate_nonnegative_finite(config.loss_weight, "loss_weight")
    _validate_nonnegative_finite(config.adapter_regularization_weight, "adapter_regularization_weight")
    if config.alignment_mode == "learned_rms" and FINAL_NORM_LAYER in config.feature_layers:
        raise ValueError("learned_rms alignment does not support feature layer 19; use layers 1-18.")
    _validate_schedule(config.start_step, config.end_step, config.interval)


def is_distillation_step(
    config: DistillationConfig,
    step: int | at.Int[at.ArrayLike, ""],
) -> at.Bool[at.Array, ""]:
    """JAX-safe version of :meth:`DistillationConfig.is_active`.

    The end step is inclusive and interval is relative to ``start_step``.
    """

    validate_distillation_config(config)
    step = jnp.asarray(step)
    active = step >= config.start_step
    if config.end_step is not None:
        active = active & (step <= config.end_step)
    return active & ((step - config.start_step) % config.interval == 0)


FeatureEntry: TypeAlias = Mapping[str, Array]
FeaturePayload: TypeAlias = Mapping[int, FeatureEntry]


def validate_feature_payload(
    payload: FeaturePayload,
    *,
    layers: Sequence[int],
    label: str,
) -> None:
    """Validate the shared teacher/student payload shape contract.

    The check is intentionally strict about integer layer keys and the three
    fields. Shape checks are static and therefore safe inside JIT; value-level
    mask/position equality is checked by :class:`Distiller` when concrete host
    arrays are available and represented as diagnostics under a JAX trace.
    """

    if not isinstance(payload, Mapping):
        raise TypeError(f"{label} must be a mapping keyed by integer layer.")
    expected = validate_feature_layers(layers)
    for layer in expected:
        if layer not in payload:
            raise ValueError(f"{label} is missing requested layer {layer}.")
    unknown = tuple(key for key in payload if type(key) is not int or key not in expected)
    if unknown:
        raise ValueError(f"{label} contains unsupported layer keys {unknown}; expected {expected}.")

    for layer in expected:
        entry = payload[layer]
        if not isinstance(entry, Mapping):
            raise TypeError(f"{label}[{layer}] must be a mapping with hidden, mask, and position fields.")
        missing = tuple(key for key in ("hidden", "mask", "position") if key not in entry)
        if missing:
            raise ValueError(f"{label}[{layer}] is missing fields {missing}.")
        hidden = jnp.asarray(entry["hidden"])
        mask = jnp.asarray(entry["mask"])
        position = jnp.asarray(entry["position"])
        if hidden.ndim < 2:
            raise ValueError(f"{label}[{layer}].hidden must have shape [..., tokens, width], got {hidden.shape}.")
        if mask.shape != hidden.shape[:-1]:
            raise ValueError(
                f"{label}[{layer}].mask shape {mask.shape} does not match hidden shape {hidden.shape[:-1]}."
            )
        if position.shape != hidden.shape[:-1]:
            raise ValueError(
                f"{label}[{layer}].position shape {position.shape} does not match hidden shape {hidden.shape[:-1]}."
            )


def _validate_payload_alignment(
    student: FeatureEntry,
    teacher: FeatureEntry,
    *,
    layer: int,
) -> tuple[Array, dict[str, Array]]:
    """Validate static alignment and return the teacher token mask."""

    student_hidden = jnp.asarray(student["hidden"])
    teacher_hidden = jnp.asarray(teacher["hidden"])
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError(
            f"layer {layer}: teacher/student feature shapes differ: {teacher_hidden.shape} vs {student_hidden.shape}"
        )

    student_mask = jnp.asarray(student["mask"]).astype(bool)
    teacher_mask = jnp.asarray(teacher["mask"]).astype(bool)
    student_position = jnp.asarray(student["position"])
    teacher_position = jnp.asarray(teacher["position"])
    if student_mask.shape != teacher_mask.shape:
        raise ValueError(f"layer {layer}: teacher/student mask shapes differ.")
    if student_position.shape != teacher_position.shape:
        raise ValueError(f"layer {layer}: teacher/student position shapes differ.")

    metrics: dict[str, Array] = {
        "mask_match": jnp.mean((student_mask == teacher_mask).astype(jnp.float32)),
        "position_match": jnp.mean((student_position == teacher_position).astype(jnp.float32)),
    }
    # These are part of the data contract, not optional diagnostics. Under a
    # JIT trace checkify records a device-local error; the caller throws it on
    # the host after all replicas return.
    _raise_if_concrete_mismatch(student_mask, teacher_mask, layer=layer, what="mask")
    _raise_if_concrete_mismatch(student_position, teacher_position, layer=layer, what="position")
    return teacher_mask, metrics


def _raise_if_concrete_mismatch(left: Array, right: Array, *, layer: int, what: str) -> None:
    """Raise on concrete arrays and on the mismatch branch of a JIT trace."""

    match = jnp.all(left == right)
    if isinstance(match, jax.core.Tracer):
        checkify.check(match, f"layer {layer}: teacher/student {what} values do not match.")
        return
    if not bool(match):
        raise ValueError(f"layer {layer}: teacher/student {what} values do not match.")


def _compute_feature_loss(
    loss_type: FeatureLossType,
    student_hidden: Array,
    teacher_hidden: Array,
    token_mask: Array,
) -> tuple[Array, Array, Array]:
    """Return masked loss, valid token count, and valid token fraction."""

    student_hidden = jnp.asarray(student_hidden).astype(jnp.float32)
    teacher_hidden = jax.lax.stop_gradient(jnp.asarray(teacher_hidden).astype(jnp.float32))
    token_mask = jnp.asarray(token_mask).astype(bool)

    if loss_type == "masked_mse":
        error = jnp.square(student_hidden - teacher_hidden)
        error_per_token = jnp.mean(error, axis=-1)
    elif loss_type == "masked_cosine":
        student_norm = student_hidden / jnp.maximum(
            jnp.linalg.norm(student_hidden, axis=-1, keepdims=True), _COSINE_EPS
        )
        teacher_norm = teacher_hidden / jnp.maximum(
            jnp.linalg.norm(teacher_hidden, axis=-1, keepdims=True), _COSINE_EPS
        )
        error_per_token = 1.0 - jnp.sum(student_norm * teacher_norm, axis=-1)
    else:  # Defensive for callers bypassing dataclass validation.
        raise ValueError(f"Unsupported feature loss type: {loss_type!r}.")

    valid_count = jnp.sum(token_mask.astype(jnp.float32))
    denominator = jnp.maximum(valid_count, 1.0)
    feature_loss = jnp.sum(jnp.where(token_mask, error_per_token, 0.0)) / denominator
    total_count = jnp.asarray(token_mask.size, dtype=jnp.float32)
    fraction = valid_count / jnp.maximum(total_count, 1.0)
    return feature_loss, valid_count, fraction


def _unit_rms(hidden: Array) -> Array:
    """Apply dexpi's parameter-free token-wise RMS normalization in FP32."""

    hidden = jnp.asarray(hidden).astype(jnp.float32)
    return hidden * jax.lax.rsqrt(jnp.mean(jnp.square(hidden), axis=-1, keepdims=True) + _RMS_EPS)


def _normalized_log_gain(log_gain: Array) -> Array:
    """Normalize log gains so each layer's channel gain has unit RMS."""

    log_gain = jnp.asarray(log_gain).astype(jnp.float32)
    log_mean_exp_2a = jax.scipy.special.logsumexp(
        2.0 * log_gain,
        axis=-1,
        keepdims=True,
    ) - jnp.log(jnp.asarray(log_gain.shape[-1], dtype=jnp.float32))
    return log_gain - 0.5 * log_mean_exp_2a


def _learned_rms_alignment(hidden: Array, log_gain: Array) -> tuple[Array, Array, dict[str, Array]]:
    """Return dexpi learned-RMS features, regularizer, and gain diagnostics."""

    log_gamma = _normalized_log_gain(log_gain)
    gain = jnp.exp(log_gamma)
    aligned = _unit_rms(hidden) * gain
    regularizer = jnp.mean(jnp.square(log_gamma))
    metrics = {
        "gain_min": jnp.min(gain),
        "gain_max": jnp.max(gain),
        "gain_rms": jnp.sqrt(jnp.mean(jnp.square(gain))),
        "mean_log_gain_sq": regularizer,
    }
    return aligned, regularizer, metrics


def _zero_gain_metrics() -> dict[str, Array]:
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    return {
        "gain_min": zero,
        "gain_max": zero,
        "gain_rms": zero,
        "mean_log_gain_sq": zero,
    }


class Distiller:
    """Add token-masked feature loss to an already-mean flow loss."""

    def __init__(self, config: DistillationConfig, *, dev: bool = False):
        validate_distillation_config(config)
        self.config = config
        self.dev = dev
        self.feature_layers = config.feature_layers

    def inactive_metrics(self, flow_loss: Array) -> dict[str, Array]:
        """Metrics for a schedule-disabled step (flow path remains unchanged)."""

        flow_loss = jnp.asarray(flow_loss)
        if flow_loss.ndim != 0:
            raise ValueError(f"flow_loss must be a scalar mean, got shape {flow_loss.shape}.")
        zero = jnp.asarray(0.0, dtype=jnp.result_type(flow_loss, jnp.float32))
        info = {
            "flow_loss": flow_loss,
            "distill/step_enabled": jnp.asarray(0.0, dtype=jnp.float32),
            "distill/raw_loss": zero,
            "distill/total_weighted_loss": zero,
            "distill/weighted_loss": zero,
            "distill/adapter_regularizer": zero,
            "distill/adapter_regularizer_weighted": zero,
            "distill/valid_token_count": zero,
            "distill/valid_layer_count": zero,
            "total_loss": flow_loss,
        }
        for layer in self.feature_layers:
            prefix = f"distill/layer_{layer}"
            info[prefix] = zero
            info[f"{prefix}/raw"] = zero
            info[f"{prefix}/weighted"] = zero
            info[f"{prefix}/adapter_regularizer"] = zero
            info[f"{prefix}/adapter_regularizer_weighted"] = zero
            info[f"{prefix}/gain_min"] = zero
            info[f"{prefix}/gain_max"] = zero
            info[f"{prefix}/gain_rms"] = zero
            info[f"{prefix}/mean_log_gain_sq"] = zero
            info[f"{prefix}/valid_token_count"] = zero
            info[f"{prefix}/valid_token_fraction"] = zero
            if self.dev:
                info[f"{prefix}/mask_match"] = zero
                info[f"{prefix}/position_match"] = zero
        return info

    def compute(
        self,
        *,
        flow_loss: Array,
        student_features: FeaturePayload,
        teacher_features: FeaturePayload,
        prefix_log_gain: Array | None = None,
        dev: bool | None = None,
    ) -> tuple[Array, dict[str, Array]]:
        """Compute total loss and metrics for an enabled distillation step.

        Teacher values are stop-gradient targets. The teacher token mask is
        the objective mask after strict student/teacher alignment checks, and
        every layer is reduced independently before the global weighted sum.
        """

        flow_loss = jnp.asarray(flow_loss)
        if flow_loss.ndim != 0:
            raise ValueError(f"flow_loss must be a scalar mean, got shape {flow_loss.shape}.")
        if dev is None:
            dev = self.dev
        if self.config.alignment_mode == "learned_rms":
            if prefix_log_gain is None:
                raise ValueError("learned_rms alignment requires prefix_log_gain.")
            prefix_log_gain = jnp.asarray(prefix_log_gain)
            if prefix_log_gain.ndim != 2:
                raise ValueError(f"prefix_log_gain must have shape [layers, width], got {prefix_log_gain.shape}.")
        validate_feature_payload(student_features, layers=self.feature_layers, label="student_features")
        validate_feature_payload(teacher_features, layers=self.feature_layers, label="teacher_features")

        total_raw = jnp.asarray(0.0, dtype=jnp.float32)
        total_weighted = jnp.asarray(0.0, dtype=jnp.result_type(flow_loss, jnp.float32))
        total_valid_tokens = jnp.asarray(0.0, dtype=jnp.float32)
        total_valid_layers = jnp.asarray(0.0, dtype=jnp.float32)
        total_regularizer = jnp.asarray(0.0, dtype=jnp.float32)
        total_regularizer_weighted = jnp.asarray(0.0, dtype=jnp.result_type(flow_loss, jnp.float32))
        info: dict[str, Array] = {
            "flow_loss": flow_loss,
            "distill/step_enabled": jnp.asarray(1.0, dtype=jnp.float32),
        }

        for layer in self.feature_layers:
            student_entry = student_features[layer]
            teacher_entry = teacher_features[layer]
            token_mask, alignment_metrics = _validate_payload_alignment(
                student_entry,
                teacher_entry,
                layer=layer,
            )
            student_hidden = jnp.asarray(student_entry["hidden"])
            teacher_hidden = jnp.asarray(teacher_entry["hidden"])
            if self.config.alignment_mode == "raw":
                aligned_student = student_hidden
                aligned_teacher = teacher_hidden
                adapter_regularizer = jnp.asarray(0.0, dtype=jnp.float32)
                gain_metrics = _zero_gain_metrics()
            elif self.config.alignment_mode == "unit_rms":
                aligned_student = _unit_rms(student_hidden)
                aligned_teacher = _unit_rms(teacher_hidden)
                adapter_regularizer = jnp.asarray(0.0, dtype=jnp.float32)
                gain_metrics = _zero_gain_metrics()
            else:
                assert prefix_log_gain is not None
                gain = prefix_log_gain[layer - 1]
                if gain.shape[0] != student_hidden.shape[-1]:
                    raise ValueError(
                        f"layer {layer}: prefix_log_gain width {gain.shape[0]} does not match "
                        f"feature width {student_hidden.shape[-1]}."
                    )
                aligned_student, adapter_regularizer, gain_metrics = _learned_rms_alignment(student_hidden, gain)
                aligned_teacher = _unit_rms(teacher_hidden)
            feature_loss, valid_tokens, valid_fraction = _compute_feature_loss(
                self.config.loss_type,
                aligned_student,
                aligned_teacher,
                token_mask,
            )
            # Match dexpi: an all-padding layer must not optimize its gain
            # adapter, even though gain diagnostics remain available.
            adapter_regularizer = jnp.where(valid_tokens > 0, adapter_regularizer, 0.0)
            adapter_regularizer_weighted = (
                self.config.loss_weight * self.config.adapter_regularization_weight * adapter_regularizer
            )
            weighted_loss = self.config.loss_weight * feature_loss + adapter_regularizer_weighted
            total_raw = total_raw + feature_loss
            total_weighted = total_weighted + weighted_loss
            total_valid_tokens = total_valid_tokens + valid_tokens
            total_valid_layers = total_valid_layers + jnp.where(valid_tokens > 0, 1.0, 0.0)
            total_regularizer = total_regularizer + adapter_regularizer
            total_regularizer_weighted = total_regularizer_weighted + adapter_regularizer_weighted

            prefix = f"distill/layer_{layer}"
            info[prefix] = feature_loss
            info[f"{prefix}/raw"] = feature_loss
            info[f"{prefix}/weighted"] = weighted_loss
            info[f"{prefix}/adapter_regularizer"] = adapter_regularizer
            info[f"{prefix}/adapter_regularizer_weighted"] = adapter_regularizer_weighted
            info[f"{prefix}/gain_min"] = gain_metrics["gain_min"]
            info[f"{prefix}/gain_max"] = gain_metrics["gain_max"]
            info[f"{prefix}/gain_rms"] = gain_metrics["gain_rms"]
            info[f"{prefix}/mean_log_gain_sq"] = gain_metrics["mean_log_gain_sq"]
            info[f"{prefix}/valid_token_count"] = valid_tokens
            info[f"{prefix}/valid_token_fraction"] = valid_fraction
            if dev:
                info[f"{prefix}/mask_match"] = alignment_metrics["mask_match"]
                info[f"{prefix}/position_match"] = alignment_metrics["position_match"]

        total_loss = flow_loss + total_weighted
        info["distill/raw_loss"] = total_raw
        info["distill/total_weighted_loss"] = total_weighted
        info["distill/weighted_loss"] = total_weighted
        info["distill/adapter_regularizer"] = total_regularizer
        info["distill/adapter_regularizer_weighted"] = total_regularizer_weighted
        info["distill/valid_token_count"] = total_valid_tokens
        info["distill/valid_layer_count"] = total_valid_layers
        info["total_loss"] = total_loss
        return total_loss, info


def _validate_loss_type(loss_type: object) -> None:
    if loss_type not in ("masked_mse", "masked_cosine"):
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected masked_mse or masked_cosine.")


def _validate_alignment_mode(alignment_mode: object) -> None:
    if alignment_mode not in ("raw", "unit_rms", "learned_rms"):
        raise ValueError(f"Unsupported alignment_mode {alignment_mode!r}; expected raw, unit_rms, or learned_rms.")


def _validate_nonnegative_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")


def _validate_schedule(start_step: object, end_step: object, interval: object) -> None:
    if type(start_step) is not int or start_step < 0:
        raise ValueError("start_step must be a non-negative Python int.")
    if end_step is not None:
        if type(end_step) is not int or end_step < 0:
            raise ValueError("end_step must be None or a non-negative Python int.")
        if end_step < start_step:
            raise ValueError("end_step must be greater than or equal to start_step.")
    if type(interval) is not int or interval <= 0:
        raise ValueError("interval must be a positive Python int.")
