"""Shape and inverse-transform contracts for robot-profile LeRobot pipelines."""

from collections.abc import Sequence
import importlib
import pathlib
from typing import ClassVar

import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import tokenizer as _tokenizer
from openpi.shared import normalize as _normalize
from openpi.training import config as _config
import openpi.transforms as _transforms

_ACTION_DIM = 32
_ACTION_HORIZON = 4
_PROMPT = "synthetic shape-contract task"
_DEFAULT_PROMPT = "configured fallback task"
_TASK_PROMPT = "task metadata instruction"


class _FixtureTokenizer:
    """Keeps the model-transform pipeline local and independent of tokenizer assets."""

    seen_prompts: ClassVar[list[str]] = []

    def __init__(self, max_token_len: int, **_kwargs):
        self._max_token_len = max_token_len

    def tokenize(self, prompt: str, _state=None):
        type(self).seen_prompts.append(prompt)
        tokens = np.zeros((self._max_token_len,), dtype=np.int32)
        mask = np.ones((self._max_token_len,), dtype=np.bool_)
        return tokens, mask


def _require_profile(profile_name: str):
    class_name = {
        "a2d": "LeRobotA2DDataConfig",
        "franka_leap": "LeRobotFrankaLeapDataConfig",
    }[profile_name]
    profile_class = getattr(_config, class_name, None)
    assert profile_class is not None, (
        f"{class_name} is required for the {profile_name} shape-contract test; "
        "the robot-profile integration is not present in this checkout."
    )

    policy_module_name = {
        "a2d": "openpi.policies.a2d_policy",
        "franka_leap": "openpi.policies.franka_leaphand_policy",
    }[profile_name]
    return profile_class, importlib.import_module(policy_module_name)


def _fixture_norm_stats(state_dim: int, action_dim: int) -> dict[str, _normalize.NormStats]:
    result = {}
    for key, dim in (("state", state_dim), ("actions", action_dim)):
        mean = np.linspace(-0.25, 0.25, dim, dtype=np.float32)
        std = np.linspace(0.5, 1.5, dim, dtype=np.float32)
        result[key] = _normalize.NormStats(
            mean=mean,
            std=std,
            q01=mean - 256.0 * std,
            q99=mean + 256.0 * std,
        )
    return result


def _apply(transforms: Sequence[_transforms.DataTransformFn], data: dict) -> dict:
    for transform in transforms:
        data = transform(data)
    return data


def _assert_quantile_normalized(actual: np.ndarray, raw: np.ndarray, stats: _normalize.NormStats) -> None:
    expected = (raw - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2.0 - 1.0
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def _run_profile_contract(
    profile_name: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    *,
    sample_prompt: str | None = _PROMPT,
    default_prompt: str | None = _DEFAULT_PROMPT,
    task_prompt: str | None = None,
) -> None:
    profile_class, _ = _require_profile(profile_name)

    # No dataset, checkpoint, tokenizer asset, or working-directory task file is used.
    monkeypatch.setattr(_config.DataConfigFactory, "_load_norm_stats", lambda *_args: None)
    monkeypatch.setattr(_tokenizer, "PaligemmaTokenizer", _FixtureTokenizer)
    _FixtureTokenizer.seen_prompts.clear()
    model_config = pi0_config.Pi0Config(
        action_dim=_ACTION_DIM,
        action_horizon=_ACTION_HORIZON,
        pi05=True,
    )
    base_config = _config.DataConfig(prompt_from_task=task_prompt is not None)

    if profile_name == "a2d":
        state_indices = [7, 2, 10, 0]
        action_arm_indices = list(range(0, 28, 2))
        action_hand_indices = list(range(1, 24, 2))
        profile = profile_class(
            repo_id="synthetic/a2d",
            state_idx=state_indices,
            action_arm_idx=action_arm_indices,
            action_hand_idx=action_hand_indices,
            default_prompt=default_prompt,
            base_config=base_config,
        )
        raw_state_dim = 40
        raw_action_dim = 30
        input_action_dim = _ACTION_DIM  # A2D selects then pads its action vector in the profile transform.
        selected_action_indices = action_arm_indices + action_hand_indices
    else:
        state_indices = [22, 5, 0, 1]
        profile = profile_class(
            repo_id="synthetic/franka-leap",
            state_indices=state_indices,
            default_prompt=default_prompt,
            base_config=base_config,
        )
        raw_state_dim = 23
        raw_action_dim = 22
        input_action_dim = raw_action_dim
        selected_action_indices = list(range(raw_action_dim))

    data_config = _config.dataclasses.replace(profile, load_norm_stats=False).create(tmp_path, model_config)
    norm_stats = _fixture_norm_stats(len(state_indices), input_action_dim)
    data_config = _config.dataclasses.replace(data_config, norm_stats=norm_stats)

    image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    state = np.arange(raw_state_dim, dtype=np.float32)
    raw_actions = np.arange(_ACTION_HORIZON * raw_action_dim, dtype=np.float32).reshape(_ACTION_HORIZON, raw_action_dim)
    if profile_name == "a2d":
        raw_sample = {
            "observation.images.top_head": image,
            "observation.images.hand_left": image.copy(),
            "observation.images.hand_right": image.copy(),
            "observation.state": state,
            "action": raw_actions,
            "episode_index": np.int64(2),
            "frame_index": np.int64(3),
            "index": np.int64(11),
            "timestamp": np.float64(1.25),
        }
    else:
        raw_sample = {
            "observation.images.side_camera_256": image,
            "observation.state": state,
            "action": raw_actions,
            "index": np.int64(11),
            "timestamp": np.float64(1.25),
        }
    if sample_prompt is not None:
        raw_sample["prompt"] = sample_prompt
    if task_prompt is not None:
        raw_sample["task_index"] = np.int64(5)
        raw_sample = _transforms.PromptFromLeRobotTask({5: task_prompt})(raw_sample)

    # Raw sample -> profile-specific repack.
    repacked = _apply(data_config.repack_transforms.inputs, raw_sample)
    assert repacked["state"].shape == (raw_state_dim,)
    assert repacked["actions"].shape == (_ACTION_HORIZON, raw_action_dim)
    for field in ("prompt", "index", "episode_index", "frame_index", "task_index", "timestamp"):
        if field in raw_sample:
            assert repacked[field] == raw_sample[field]

    # Repack -> robot policy transforms (camera mapping, state/action selection and ordering).
    robot_inputs = _apply(data_config.data_transforms.inputs, repacked)
    assert robot_inputs["state"].shape == (len(state_indices),)
    assert robot_inputs["actions"].shape == (_ACTION_HORIZON, input_action_dim)
    assert set(robot_inputs["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(camera.shape == image.shape for camera in robot_inputs["image"].values())
    if profile_name == "franka_leap":
        assert not bool(robot_inputs["image_mask"]["left_wrist_0_rgb"])
        assert not bool(robot_inputs["image_mask"]["right_wrist_0_rgb"])

    expected_selected_state = state[state_indices]
    expected_selected_actions = raw_actions[:, selected_action_indices]
    if profile_name == "a2d":
        expected_selected_actions = _transforms.pad_to_dim(expected_selected_actions, _ACTION_DIM)
    np.testing.assert_array_equal(robot_inputs["state"], expected_selected_state)
    np.testing.assert_array_equal(robot_inputs["actions"], expected_selected_actions)

    # Training order: normalize selected robot vectors, then apply PI0.5 model transforms,
    # including model-dimension padding, image resizing, and prompt tokenization.
    normalized = _transforms.Normalize(norm_stats, use_quantiles=True)(robot_inputs)
    _assert_quantile_normalized(normalized["state"], expected_selected_state, norm_stats["state"])
    _assert_quantile_normalized(normalized["actions"], expected_selected_actions, norm_stats["actions"])
    if sample_prompt is not None:
        expected_prompt = sample_prompt
    elif task_prompt is not None:
        expected_prompt = task_prompt
    else:
        expected_prompt = default_prompt
    if expected_prompt is None:
        with pytest.raises(ValueError, match="Prompt is required"):
            _apply(data_config.model_transforms.inputs, normalized)
        return
    model_inputs = _apply(data_config.model_transforms.inputs, normalized)
    assert _FixtureTokenizer.seen_prompts[-1] == expected_prompt

    assert model_inputs["state"].shape == (_ACTION_DIM,)
    assert model_inputs["actions"].shape == (_ACTION_HORIZON, _ACTION_DIM)
    assert model_inputs["tokenized_prompt"].shape == (model_config.max_token_len,)
    assert model_inputs["tokenized_prompt_mask"].shape == (model_config.max_token_len,)
    assert all(image.shape == (224, 224, 3) for image in model_inputs["image"].values())

    # The data loader collates scalar masks into a batch dimension. Mirror that
    # boundary here before constructing the typed Observation.
    model_inputs["image_mask"] = {
        key: np.asarray(value, dtype=np.bool_) for key, value in model_inputs["image_mask"].items()
    }
    observation = _model.Observation.from_dict(model_inputs)
    assert observation.state.shape == (_ACTION_DIM,)
    assert set(observation.images) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(image.shape == (224, 224, 3) for image in observation.images.values())
    assert observation.tokenized_prompt.shape == (model_config.max_token_len,)
    assert model_inputs["actions"].shape == (_ACTION_HORIZON, _ACTION_DIM)

    # Inverse policy output: Unnormalize -> robot output transform must restore physical ordering.
    prediction = {
        "state": model_inputs["state"],
        "actions": model_inputs["actions"],
    }
    restored = _transforms.Unnormalize(norm_stats, use_quantiles=True)(prediction)
    restored = _apply(data_config.data_transforms.outputs, restored)
    assert restored["actions"].shape == (_ACTION_HORIZON, len(selected_action_indices))
    expected_robot_order = raw_actions[:, sorted(selected_action_indices)]
    np.testing.assert_allclose(restored["actions"], expected_robot_order, atol=2e-4)


def test_a2d_pipeline_shapes_and_inverse_action_order(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    _run_profile_contract("a2d", monkeypatch, tmp_path)


def test_franka_leap_pipeline_shapes_and_inverse_action_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    _run_profile_contract("franka_leap", monkeypatch, tmp_path)


@pytest.mark.parametrize("profile_name", ["a2d", "franka_leap"])
def test_profile_pipeline_falls_back_when_sample_prompt_is_missing(
    profile_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    _run_profile_contract(profile_name, monkeypatch, tmp_path, sample_prompt=None)


@pytest.mark.parametrize("profile_name", ["a2d", "franka_leap"])
def test_profile_pipeline_uses_le_robot_task_prompt_when_available(
    profile_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    _run_profile_contract(profile_name, monkeypatch, tmp_path, sample_prompt=None, task_prompt=_TASK_PROMPT)


@pytest.mark.parametrize("profile_name", ["a2d", "franka_leap"])
def test_profile_pipeline_keeps_standard_missing_prompt_error(
    profile_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    _run_profile_contract(profile_name, monkeypatch, tmp_path, sample_prompt=None, default_prompt=None)
