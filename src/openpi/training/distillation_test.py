import jax
from jax.experimental import checkify
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.training import distillation


def _entry(hidden, mask=None, position=None):
    hidden = jnp.asarray(hidden, dtype=jnp.float32)
    if mask is None:
        mask = jnp.ones(hidden.shape[:-1], dtype=jnp.bool_)
    if position is None:
        position = jnp.broadcast_to(jnp.arange(hidden.shape[-2]), hidden.shape[:-1])
    return {"hidden": hidden, "mask": jnp.asarray(mask), "position": jnp.asarray(position)}


def _payload(hidden, mask=None, position=None, layer=3):
    return {layer: _entry(hidden, mask=mask, position=position)}


def test_default_config_is_single_validated_release_recipe():
    config = distillation.DistillationConfig()

    assert config.feature_layers == (3,)
    assert config.loss_type == "masked_mse"
    assert config.loss_weight == pytest.approx(0.01)
    assert config.is_active(0)
    assert config.is_active(100)


@pytest.mark.parametrize("layers", [(0,), (-1,), (20,), (3, 3), (True,), (3.0,), "3"])
def test_feature_layers_fail_fast(layers):
    with pytest.raises(ValueError, match="[Ff]eature layer|feature_layers"):
        distillation.DistillationConfig(feature_layers=layers)


def test_layer_19_is_final_norm_selector():
    assert distillation.validate_feature_layer(19) == 19
    assert distillation.validate_feature_layers((1, 4, 5)) == (1, 4, 5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"start_step": -1}, "start_step"),
        ({"start_step": True}, "start_step"),
        ({"end_step": -1}, "end_step"),
        ({"start_step": 5, "end_step": 4}, "end_step"),
        ({"interval": 0}, "interval"),
        ({"interval": True}, "interval"),
    ],
)
def test_schedule_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        distillation.DistillationConfig(**kwargs)


def test_schedule_is_inclusive_and_relative_to_start():
    config = distillation.DistillationConfig(start_step=3, end_step=9, interval=2)

    assert [config.is_active(step) for step in range(12)] == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    np.testing.assert_array_equal(
        distillation.is_distillation_step(config, jnp.arange(12)),
        jnp.array([False, False, False, True, False, True, False, True, False, True, False, False]),
    )


def test_masked_mse_reduces_per_valid_token_and_applies_weight():
    config = distillation.DistillationConfig()
    student = _payload([[[1.0, 2.0], [100.0, 100.0]]], mask=[[True, False]])
    teacher = _payload([[[0.0, 0.0], [0.0, 0.0]]], mask=[[True, False]])

    total, info = distillation.Distiller(config).compute(
        flow_loss=jnp.asarray(2.0),
        student_features=student,
        teacher_features=teacher,
    )

    np.testing.assert_allclose(info["distill/layer_3"], 2.5)
    np.testing.assert_allclose(info["distill/layer_3/weighted"], 0.025)
    np.testing.assert_allclose(info["distill/total_weighted_loss"], 0.025)
    np.testing.assert_allclose(info["distill/valid_token_count"], 1.0)
    np.testing.assert_allclose(total, 2.025)


def test_multiple_layers_reduce_independently_and_empty_masks_are_finite():
    config = distillation.DistillationConfig(feature_layers=(3, 19), loss_weight=1.0)
    student = {
        3: _entry([[[2.0], [100.0]]], mask=[[True, False]]),
        19: _entry([[[7.0], [9.0]]], mask=[[False, False]]),
    }
    teacher = {
        3: _entry([[[0.0], [0.0]]], mask=[[True, False]]),
        19: _entry([[[0.0], [0.0]]], mask=[[False, False]]),
    }

    total, info = distillation.Distiller(config).compute(
        flow_loss=jnp.asarray(1.0), student_features=student, teacher_features=teacher
    )

    np.testing.assert_allclose(info["distill/layer_3"], 4.0)
    np.testing.assert_allclose(info["distill/layer_19"], 0.0)
    np.testing.assert_allclose(info["distill/valid_layer_count"], 1.0)
    np.testing.assert_allclose(total, 5.0)
    assert np.isfinite(np.asarray(total))


def test_masked_cosine_reduces_by_valid_tokens():
    config = distillation.DistillationConfig(loss_type="masked_cosine", loss_weight=1.0)
    student = _payload([[[0.0, 1.0], [1.0, 0.0]]], mask=[[True, False]])
    teacher = _payload([[[1.0, 0.0], [1.0, 0.0]]], mask=[[True, False]])

    _, info = distillation.Distiller(config).compute(
        flow_loss=jnp.asarray(0.0), student_features=student, teacher_features=teacher
    )

    np.testing.assert_allclose(info["distill/layer_3"], 1.0)
    np.testing.assert_allclose(info["distill/layer_3/valid_token_count"], 1.0)


def test_unit_rms_alignment_matches_dexpi_reference():
    config = distillation.DistillationConfig(alignment_mode="unit_rms", loss_weight=1.0)
    student_hidden = jnp.array([[[3.0, 4.0]]])
    teacher_hidden = jnp.array([[[1.0, 0.0]]])
    _, info = distillation.Distiller(config).compute(
        flow_loss=jnp.asarray(0.0),
        student_features=_payload(student_hidden),
        teacher_features=_payload(teacher_hidden),
    )

    student_unit = student_hidden / jnp.sqrt(jnp.mean(jnp.square(student_hidden), axis=-1, keepdims=True) + 1e-6)
    teacher_unit = teacher_hidden / jnp.sqrt(jnp.mean(jnp.square(teacher_hidden), axis=-1, keepdims=True) + 1e-6)
    expected = jnp.mean(jnp.square(student_unit - teacher_unit))
    np.testing.assert_allclose(info["distill/layer_3"], expected, rtol=1e-6)


def test_learned_rms_alignment_matches_dexpi_formula_and_has_gain_gradient():
    config = distillation.DistillationConfig(
        alignment_mode="learned_rms",
        loss_weight=1.0,
        adapter_regularization_weight=0.1,
    )
    distiller = distillation.Distiller(config)
    student = _payload([[[3.0, 4.0]]])
    teacher = _payload([[[1.0, 0.0]]])
    gain = jnp.zeros((18, 2), dtype=jnp.float32).at[2].set(jnp.log(jnp.array([2.0, 0.5])))
    total, info = distiller.compute(
        flow_loss=jnp.asarray(0.0),
        student_features=student,
        teacher_features=teacher,
        prefix_log_gain=gain,
    )

    raw_gain = jnp.array([2.0, 0.5])
    normalized_gain = raw_gain / jnp.sqrt(jnp.mean(jnp.square(raw_gain)))
    log_gamma = jnp.log(normalized_gain)
    student_unit = student[3]["hidden"] / jnp.sqrt(
        jnp.mean(jnp.square(student[3]["hidden"]), axis=-1, keepdims=True) + 1e-6
    )
    expected_feature = jnp.mean(
        jnp.square(student_unit * normalized_gain - teacher[3]["hidden"] / jnp.sqrt(0.5 + 1e-6))
    )
    expected_regularizer = jnp.mean(jnp.square(log_gamma))
    expected_total = expected_feature + 0.1 * expected_regularizer
    np.testing.assert_allclose(info["distill/layer_3"], expected_feature, rtol=1e-6)
    np.testing.assert_allclose(info["distill/layer_3/adapter_regularizer"], expected_regularizer, rtol=1e-6)
    np.testing.assert_allclose(total, expected_total, rtol=1e-6)

    def objective(log_gain):
        return distiller.compute(
            flow_loss=jnp.asarray(0.0),
            student_features=student,
            teacher_features=teacher,
            prefix_log_gain=log_gain,
        )[0]

    gain_grad = jax.grad(objective)(gain)
    assert np.any(np.abs(np.asarray(gain_grad[2])) > 1e-6)


def test_learned_rms_rejects_final_norm_layer_and_missing_gain():
    with pytest.raises(ValueError, match="layer 19"):
        distillation.DistillationConfig(feature_layers=(19,), alignment_mode="learned_rms")

    distiller = distillation.Distiller(distillation.DistillationConfig(alignment_mode="learned_rms"))
    with pytest.raises(ValueError, match="prefix_log_gain"):
        distiller.compute(
            flow_loss=jnp.asarray(0.0),
            student_features=_payload([[[1.0, 0.0]]]),
            teacher_features=_payload([[[0.0, 1.0]]]),
        )


def test_teacher_gradient_is_stopped_but_student_gradient_is_present():
    config = distillation.DistillationConfig(loss_weight=1.0)
    teacher = _payload([[[1.0, 2.0]]])

    def objective(student_hidden, teacher_hidden):
        student = _payload(student_hidden)
        teacher_payload = _payload(teacher_hidden)
        return distillation.Distiller(config).compute(
            flow_loss=jnp.asarray(0.0), student_features=student, teacher_features=teacher_payload
        )[0]

    student_grad, teacher_grad = jax.grad(objective, argnums=(0, 1))(jnp.array([[[0.0, 0.0]]]), teacher[3]["hidden"])
    assert np.any(np.asarray(student_grad) != 0)
    np.testing.assert_array_equal(teacher_grad, jnp.zeros_like(teacher_grad))


def test_mask_and_position_mismatch_fails_strictly():
    student = _payload([[[1.0, 2.0]]], mask=[[True]], position=[[0]])
    teacher = _payload([[[1.0, 2.0]]], mask=[[False]], position=[[1]])

    with pytest.raises(ValueError, match="mask values"):
        distillation.Distiller(distillation.DistillationConfig()).compute(
            flow_loss=jnp.asarray(0.0), student_features=student, teacher_features=teacher
        )


def test_jitted_matching_payload_has_no_checkify_failure():
    config = distillation.DistillationConfig(loss_weight=1.0)
    distiller = distillation.Distiller(config)

    def loss(student_hidden, teacher_hidden):
        student = _payload(student_hidden, mask=[[True, False]], position=[[0, 1]])
        teacher = _payload(teacher_hidden, mask=[[True, False]], position=[[0, 1]])
        return distiller.compute(flow_loss=jnp.asarray(0.0), student_features=student, teacher_features=teacher)[0]

    checked_loss = jax.jit(checkify.checkify(loss))
    err, result = checked_loss(jnp.ones((1, 2, 2)), jnp.zeros((1, 2, 2)))
    err.throw()
    np.testing.assert_allclose(result, 1.0)


def test_jitted_mismatch_reports_from_checkify():
    config = distillation.DistillationConfig(loss_weight=1.0)
    distiller = distillation.Distiller(config)

    def loss(student_mask):
        student = _payload(jnp.ones((1, 1, 2)), mask=student_mask, position=[[0]])
        teacher = _payload(jnp.zeros((1, 1, 2)), mask=[[True]], position=[[0]])
        return distiller.compute(flow_loss=jnp.asarray(0.0), student_features=student, teacher_features=teacher)[0]

    checked_loss = jax.jit(checkify.checkify(loss))
    err, result = checked_loss(jnp.array([[False]]))
    del result
    with pytest.raises(Exception, match="teacher/student mask values"):
        err.throw()


def test_inactive_metrics_preserve_flow_and_zero_distillation():
    distiller = distillation.Distiller(distillation.DistillationConfig(start_step=3))
    info = distiller.inactive_metrics(jnp.asarray(4.0))

    np.testing.assert_allclose(info["flow_loss"], 4.0)
    np.testing.assert_allclose(info["total_loss"], 4.0)
    np.testing.assert_allclose(info["distill/total_weighted_loss"], 0.0)
    np.testing.assert_allclose(info["distill/step_enabled"], 0.0)


def test_active_and_inactive_metric_trees_match():
    distiller = distillation.Distiller(distillation.DistillationConfig())
    active = distiller.compute(
        flow_loss=jnp.asarray(1.0),
        student_features=_payload([[[1.0, 0.0]]]),
        teacher_features=_payload([[[0.0, 0.0]]]),
    )[1]
    inactive = distiller.inactive_metrics(jnp.asarray(1.0))

    assert set(active) == set(inactive)
