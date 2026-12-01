from flax import traverse_util
import flax.nnx as nnx
import jax
import numpy as np
import pytest

from openpi.models import pi0_config


def _config(**kwargs):
    return pi0_config.Pi05SEPV1DisV1Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=2,
        arm_indices=(0, 2),
        hand_indices=(4, 6),
        **kwargs,
    )


@pytest.fixture(scope="module")
def student():
    return _config().create(jax.random.key(0))


def test_clean_prefix_features_are_layer_indexed_and_include_final_norm(student):
    config = _config()
    features = student.extract_prefix_features(config.fake_obs(batch_size=1), feature_layers=(1, 4, 19))

    assert tuple(features) == (1, 4, 19)
    for layer in features:
        assert set(features[layer]) == {"hidden", "mask", "position"}
        assert features[layer]["hidden"].shape[:2] == features[layer]["mask"].shape
        assert features[layer]["position"].shape == features[layer]["mask"].shape


@pytest.mark.parametrize("layers", [(0,), (-1,), (20,), (1, 1), (5,)])
def test_clean_prefix_feature_layers_fail_fast(student, layers):
    config = _config()
    with pytest.raises(ValueError, match="[Ll]ayer"):
        student.extract_prefix_features(config.fake_obs(batch_size=1), feature_layers=layers)


def test_distill_student_common_parameters_match_dam(student):
    dam = pi0_config.Pi05SEPV1Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=2,
        arm_indices=(0, 2),
        hand_indices=(4, 6),
    ).create(jax.random.key(0))

    dam_params = traverse_util.flatten_dict(nnx.state(dam).to_pure_dict(), sep="/")
    student_params = traverse_util.flatten_dict(nnx.state(student).to_pure_dict(), sep="/")
    assert student_params.keys() - dam_params.keys() == {"prefix_log_gain"}
    assert dam_params.keys() <= student_params.keys()
    for key, value in dam_params.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(student_params[key]))
