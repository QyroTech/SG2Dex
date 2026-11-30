import numpy as np
import pytest

from openpi.policies import a2d_policy


def _inputs(**kwargs):
    defaults = {
        "action_dim": 8,
        "state_indices": (4, 2),
        "action_indices": (4, 1, 3, 0),
        "action_arm_indices": (4, 3),
        "action_hand_indices": (1, 0),
    }
    return a2d_policy.A2DInputs(**(defaults | kwargs))


def _images():
    return {
        "image_front": np.full((5, 6, 3), 10, dtype=np.uint8),
        "image_left": np.full((3, 5, 6), 0.5, dtype=np.float32),
        "image_right": np.full((5, 6, 3), 30, dtype=np.uint8),
    }


def test_inputs_select_state_reorder_and_pad_actions_and_map_cameras():
    raw_actions = np.arange(3 * 6, dtype=np.float32).reshape(3, 6)
    output = _inputs()(
        _images() | {"state": np.arange(6, dtype=np.float32), "actions": raw_actions, "prompt": "move the blocks"}
    )

    np.testing.assert_array_equal(output["state"], [4, 2])
    np.testing.assert_array_equal(output["actions"][:, :4], raw_actions[:, [4, 1, 3, 0]])
    np.testing.assert_array_equal(output["actions"][:, 4:], 0)
    assert output["actions"].shape == (3, 8)
    assert output["image"]["base_0_rgb"].shape == (5, 6, 3)
    assert output["image"]["left_wrist_0_rgb"].shape == (5, 6, 3)
    assert output["image"]["left_wrist_0_rgb"].dtype == np.uint8
    assert np.all(output["image"]["left_wrist_0_rgb"] == 127)
    assert output["image"]["right_wrist_0_rgb"][0, 0, 0] == 30
    assert output["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.True_,
    }
    assert output["prompt"] == "move the blocks"
    np.testing.assert_array_equal(output["arm_indice"], [0, 2])
    np.testing.assert_array_equal(output["hand_indice"], [1, 3])


def test_outputs_remove_padding_and_restore_raw_action_order():
    raw_actions = np.arange(3 * 6, dtype=np.float32).reshape(3, 6)
    selected_in_model_order = raw_actions[:, [4, 1, 3, 0]]
    model_actions = np.pad(selected_in_model_order, ((0, 0), (0, 4)), constant_values=-100)
    output = a2d_policy.A2DOutputs(action_dim=8, action_indices=(4, 1, 3, 0))({"actions": model_actions})

    np.testing.assert_array_equal(output["actions"], raw_actions[:, [0, 1, 3, 4]])


def test_inputs_leave_prompt_absent_for_default_prompt_fallback():
    output = _inputs()(_images() | {"state": np.arange(6, dtype=np.float32)})
    assert "prompt" not in output


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("state_indices", (1, 1), "state_indices"),
        ("action_indices", (4, 1, 1, 0), "action_indices"),
        ("action_arm_indices", (4,), "partition"),
        ("action_hand_indices", (4, 1), "overlap"),
    ],
)
def test_inputs_reject_invalid_indices(field, value, message):
    with pytest.raises(ValueError, match=message):
        _inputs(**{field: value})


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("state", np.asarray(1.0), "raw state"),
        ("state", np.zeros(4), "raw state"),
        ("actions", np.zeros(6), "raw actions"),
        ("actions", np.zeros((2, 4)), "raw actions"),
    ],
)
def test_inputs_reject_invalid_raw_shapes(key, value, message):
    sample = _images() | {"state": np.zeros(6), "actions": np.zeros((2, 6))}
    sample[key] = value

    with pytest.raises(ValueError, match=message):
        _inputs()(sample)


def test_outputs_validate_model_action_shape():
    transform = a2d_policy.A2DOutputs(action_dim=8, action_indices=(0, 1))
    with pytest.raises(ValueError, match="model actions"):
        transform({"actions": np.zeros((4, 7))})
