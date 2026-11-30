import numpy as np
import pytest

from openpi.models import model as _model
from openpi.policies import franka_leaphand_policy


def test_inputs_map_single_side_camera_mask_wrists_and_preserve_action_layout():
    transform = franka_leaphand_policy.FrankaLeapInputs(
        _model.ModelType.PI05,
        split_actions=True,
        state_indices=(22, 0, 4),
    )
    image = np.linspace(0, 1, 3 * 8 * 9, dtype=np.float32).reshape(3, 8, 9)
    actions = np.arange(5 * franka_leaphand_policy.ACTION_DIM, dtype=np.float32).reshape(5, 22)
    result = transform(
        {
            "image": image,
            "state": np.arange(franka_leaphand_policy.STATE_DIM, dtype=np.float32),
            "actions": actions,
            "prompt": b"pick up the object",
        }
    )

    assert result["image"]["base_0_rgb"].shape == (8, 9, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    assert np.all(result["image"]["left_wrist_0_rgb"] == 0)
    assert np.all(result["image"]["right_wrist_0_rgb"] == 0)
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.False_,
        "right_wrist_0_rgb": np.False_,
    }
    np.testing.assert_array_equal(result["state"], [22, 0, 4])
    np.testing.assert_array_equal(result["actions"], actions)
    np.testing.assert_array_equal(result["arm_indice"], np.arange(6))
    np.testing.assert_array_equal(result["hand_indice"], np.arange(6, 22))
    assert result["prompt"] == "pick up the object"


@pytest.mark.parametrize(("key", "shape"), [("state", (22,)), ("actions", (4, 21)), ("actions", (4, 23))])
def test_inputs_reject_wrong_raw_dimensions(key, shape):
    data = {
        "image": np.zeros((8, 9, 3), dtype=np.uint8),
        "state": np.zeros(23, dtype=np.float32),
        "actions": np.zeros((4, 22), dtype=np.float32),
    }
    data[key] = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError, match=key):
        franka_leaphand_policy.FrankaLeapInputs(_model.ModelType.PI05)(data)


@pytest.mark.parametrize("state_indices", [(), (0, 0), (-1,), (23,)])
def test_inputs_reject_invalid_state_indices(state_indices):
    with pytest.raises(ValueError, match="state_indices"):
        franka_leaphand_policy.FrankaLeapInputs(_model.ModelType.PI05, state_indices=state_indices)


def test_outputs_strip_padding_without_changing_arm_hand_order():
    actions = np.arange(5 * 32, dtype=np.float32).reshape(5, 32)
    result = franka_leaphand_policy.FrankaLeapOutputs()({"actions": actions})

    np.testing.assert_array_equal(result["actions"], actions[:, :22])
    assert result["actions"].shape == (5, 6 + 16)


@pytest.mark.parametrize("shape", [(22,), (5, 21)])
def test_outputs_reject_incomplete_action_chunk(shape):
    with pytest.raises(ValueError, match="Expected actions"):
        franka_leaphand_policy.FrankaLeapOutputs()({"actions": np.zeros(shape)})
