"""Input and output transforms for A2D policy data."""

from collections.abc import Sequence
import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def _validate_indices(name: str, indices: Sequence[int], *, allow_empty: bool = False) -> tuple[int, ...]:
    result = tuple(int(index) for index in indices)
    if not result and not allow_empty:
        raise ValueError(f"{name} must select at least one dimension")
    if any(index < 0 for index in result):
        raise ValueError(f"{name} must contain only non-negative indices, got {result}")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate indices, got {result}")
    return result


def _parse_image(image: np.ndarray, name: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected {name} to be a rank-3 image, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"Expected {name} to have three RGB channels, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _validate_raw_vector(name: str, value: np.ndarray, indices: Sequence[int], *, min_ndim: int) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim < min_ndim:
        raise ValueError(f"Expected raw {name} to have at least {min_ndim} dimensions, got shape {value.shape}")
    required_dim = max(indices) + 1
    if value.shape[-1] < required_dim:
        raise ValueError(
            f"Expected raw {name} last dimension to be at least {required_dim} for indices {tuple(indices)}, "
            f"got shape {value.shape}"
        )
    return value


@dataclasses.dataclass(frozen=True)
class A2DInputs(transforms.DataTransformFn):
    """Map A2D camera and proprioception samples into the pi0 policy schema."""

    action_dim: int
    state_indices: Sequence[int]
    action_indices: Sequence[int]
    action_arm_indices: Sequence[int] | None = None
    action_hand_indices: Sequence[int] | None = None
    model_type: _model.ModelType = _model.ModelType.PI0
    # Singular aliases retained for compatibility with the original DEXPI
    # transform. They describe the same raw action index partitions.
    action_arm_indice: Sequence[int] | None = None
    action_hand_indice: Sequence[int] | None = None

    def __post_init__(self) -> None:
        state_indices = _validate_indices("state_indices", self.state_indices)
        action_indices = _validate_indices("action_indices", self.action_indices)
        action_arm_indices = self.action_arm_indices or self.action_arm_indice
        action_hand_indices = self.action_hand_indices or self.action_hand_indice
        if action_arm_indices is None or action_hand_indices is None:
            raise ValueError("action arm and hand index partitions are required")
        action_arm_indices = _validate_indices("action_arm_indices", action_arm_indices)
        action_hand_indices = _validate_indices("action_hand_indices", action_hand_indices)
        if set(action_arm_indices) & set(action_hand_indices):
            raise ValueError("action_arm_indices and action_hand_indices must not overlap")
        if set(action_arm_indices) | set(action_hand_indices) != set(action_indices):
            raise ValueError("action_arm_indices and action_hand_indices must partition action_indices")
        if self.action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {self.action_dim}")
        if len(state_indices) > self.action_dim:
            raise ValueError(
                f"state_indices select {len(state_indices)} dimensions, more than action_dim={self.action_dim}"
            )
        if len(action_indices) > self.action_dim:
            raise ValueError(
                f"action_indices select {len(action_indices)} dimensions, more than action_dim={self.action_dim}"
            )

        object.__setattr__(self, "state_indices", state_indices)
        object.__setattr__(self, "action_indices", action_indices)
        object.__setattr__(self, "action_arm_indices", action_arm_indices)
        object.__setattr__(self, "action_hand_indices", action_hand_indices)

    def _model_positions(self, raw_indices: Sequence[int]) -> np.ndarray:
        positions = {raw_index: position for position, raw_index in enumerate(self.action_indices)}
        return np.asarray([positions[index] for index in raw_indices], dtype=np.int32)

    def __call__(self, data: dict) -> dict:
        images = {
            "base_0_rgb": _parse_image(data["image_front"], "image_front"),
            "left_wrist_0_rgb": _parse_image(data["image_left"], "image_left"),
            "right_wrist_0_rgb": _parse_image(data["image_right"], "image_right"),
        }
        state = _validate_raw_vector("state", data["state"], self.state_indices, min_ndim=1)
        inputs = {
            "state": state[..., self.state_indices],
            "image": images,
            "image_mask": dict.fromkeys(images, np.True_),
            # These indices address the reordered, unpadded action vector used by the model.
            "arm_indice": self._model_positions(self.action_arm_indices),
            "hand_indice": self._model_positions(self.action_hand_indices),
        }

        if "actions" in data:
            raw_actions = _validate_raw_vector("actions", data["actions"], self.action_indices, min_ndim=2)
            selected_actions = raw_actions[..., self.action_indices]
            inputs["actions"] = transforms.pad_to_dim(selected_actions, self.action_dim)

        for key in ("episode_index", "frame_index"):
            if key in data:
                inputs[key] = data[key]
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class A2DOutputs(transforms.DataTransformFn):
    """Remove action padding and restore the selected dimensions' raw robot order."""

    action_dim: int | None = None
    action_indices: Sequence[int] | None = None
    actual_action_dim: int | None = None

    def __post_init__(self) -> None:
        if self.action_indices is None:
            if self.actual_action_dim is None:
                raise ValueError("action_indices or actual_action_dim is required")
            action_indices = tuple(range(self.actual_action_dim))
        else:
            action_indices = _validate_indices("action_indices", self.action_indices)
        action_dim = self.action_dim or self.actual_action_dim
        if action_dim is None:
            raise ValueError("action_dim or actual_action_dim is required")
        if action_dim < len(action_indices):
            raise ValueError(f"action_dim={self.action_dim} is smaller than {len(action_indices)} selected actions")
        if self.actual_action_dim is not None and self.actual_action_dim != len(action_indices):
            raise ValueError("actual_action_dim must match the number of selected action indices")
        object.__setattr__(self, "action_dim", action_dim)
        object.__setattr__(self, "action_indices", action_indices)

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        legacy_output = self.actual_action_dim is not None and self.action_dim == self.actual_action_dim
        if actions.ndim < 2 or (
            actions.shape[-1] < self.action_dim if legacy_output else actions.shape[-1] != self.action_dim
        ):
            expected = f"at least {self.action_dim}" if legacy_output else str(self.action_dim)
            raise ValueError(f"Expected model actions with last dimension {expected}, got shape {actions.shape}")
        # Input features follow action_indices. Sorting by raw index reverses that gathering
        # operation, so the returned chunk follows the original robot vector order.
        raw_order = np.argsort(self.action_indices)
        return {"actions": actions[..., : len(self.action_indices)][..., raw_order]}
