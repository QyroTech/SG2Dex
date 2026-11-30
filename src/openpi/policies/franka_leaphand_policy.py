"""Input and output transforms for Franka + LEAP Hand policy data."""

from collections.abc import Sequence
import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

STATE_DIM = 23
ACTION_DIM = 22
ARM_ACTION_DIM = 6
HAND_ACTION_DIM = ACTION_DIM - ARM_ACTION_DIM


def _parse_image(image: np.ndarray) -> np.ndarray:
    """Convert a LeRobot image to uint8 HWC while preserving pixel order."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected a rank-3 image, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _validate_last_dim(name: str, value: np.ndarray, expected: int) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim == 0 or value.shape[-1] != expected:
        raise ValueError(f"Expected {name} last dimension to be {expected}, got shape {value.shape}")
    return value


@dataclasses.dataclass(frozen=True)
class FrankaLeapInputs(transforms.DataTransformFn):
    """Map the side camera and Franka + LEAP state/action vectors to pi0 inputs."""

    model_type: _model.ModelType
    split_actions: bool = False
    state_indices: Sequence[int] = tuple(range(STATE_DIM))

    def __post_init__(self) -> None:
        state_indices = tuple(int(index) for index in self.state_indices)
        if not state_indices:
            raise ValueError("state_indices must select at least one state dimension")
        if any(index < 0 or index >= STATE_DIM for index in state_indices):
            raise ValueError(f"state_indices must be in [0, {STATE_DIM}), got {state_indices}")
        if len(set(state_indices)) != len(state_indices):
            raise ValueError(f"state_indices must not contain duplicates, got {state_indices}")
        object.__setattr__(self, "state_indices", state_indices)

    def __call__(self, data: dict) -> dict:
        if self.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
            raise ValueError(f"Unsupported model type for Franka + LEAP: {self.model_type}")

        side_image = _parse_image(data["image"])
        state = _validate_last_dim("state", data["state"], STATE_DIM)[..., self.state_indices]
        zero_wrist = np.zeros_like(side_image)
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": side_image,
                "left_wrist_0_rgb": zero_wrist,
                "right_wrist_0_rgb": zero_wrist.copy(),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.False_,
            },
        }

        if self.split_actions:
            inputs["arm_indice"] = np.arange(ARM_ACTION_DIM, dtype=np.int32)
            inputs["hand_indice"] = np.arange(ARM_ACTION_DIM, ACTION_DIM, dtype=np.int32)

        if "actions" in data:
            # The dataset's physical ordering is [6 arm, 16 hand] and is preserved.
            inputs["actions"] = _validate_last_dim("actions", data["actions"], ACTION_DIM)

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class FrankaLeapOutputs(transforms.DataTransformFn):
    """Remove model padding and return the original 6D arm + 16D hand layout."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim < 2 or actions.shape[-1] < ACTION_DIM:
            raise ValueError(f"Expected actions with at least {ACTION_DIM} dimensions, got shape {actions.shape}")
        return {"actions": actions[..., :ACTION_DIM]}
