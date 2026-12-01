import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0_sep_v1 import make_suffix_ar_mask
from openpi.shared import nnx_utils


def _config(**kwargs) -> pi0_config.Pi05SEPV1Config:
    return pi0_config.Pi05SEPV1Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=2,
        arm_indices=(0, 2),
        hand_indices=(4, 6),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("arm_to_hand", [True, False, True, False]),
        ("bidirectional", [True, False, False, False]),
    ],
)
def test_suffix_attention_patterns(pattern, expected):
    np.testing.assert_array_equal(
        make_suffix_ar_mask(2, pattern=pattern),
        np.asarray(expected, dtype=np.bool_),
    )


def test_suffix_attention_pattern_visibility_and_kv_cache_parity():
    prefix_mask = jnp.asarray([[True, True, False]])
    suffix_mask = jnp.ones((1, 4), dtype=jnp.bool_)
    prefix_ar_mask = jnp.zeros((3,), dtype=jnp.bool_)

    for pattern in ("arm_to_hand", "bidirectional"):
        suffix_ar_mask = make_suffix_ar_mask(2, pattern=pattern)
        full_mask = make_attn_mask(
            jnp.concatenate([prefix_mask, suffix_mask], axis=1),
            jnp.concatenate([prefix_ar_mask, suffix_ar_mask]),
        )
        expected = np.ones((7, 7), dtype=bool)
        expected[:3, 3:] = False  # Prefix queries cannot read actions.
        expected[2, :] = expected[:, 2] = False  # Padded prompt token.
        if pattern == "arm_to_hand":
            expected[3:5, 5:] = False
        np.testing.assert_array_equal(full_mask[0], expected)
        suffix_only = make_attn_mask(suffix_mask, suffix_ar_mask)
        kv_mask = jnp.concatenate(
            [
                jnp.repeat(prefix_mask[:, None, :], suffix_mask.shape[1], axis=1),
                suffix_only,
            ],
            axis=-1,
        )
        np.testing.assert_array_equal(full_mask[:, -4:], kv_mask)

    # The revised RoPE places arm_t and hand_t at the same position, while a
    # conventional concatenated position sequence would shift hand by H.
    config = _config()
    model = config.create(jax.random.key(0))
    positions = model.revised_rope(prefix_mask, suffix_mask)
    np.testing.assert_array_equal(positions, np.asarray([[0, 1, 1, 2, 3, 2, 3]]))


@pytest.mark.parametrize("pattern", ["arm_to_hand", "bidirectional"])
def test_one_step_full_forward_matches_kv_cache_forward(pattern):
    """The sampling cache must use the same masks, positions, and parameters."""
    config = _config(suffix_attention_pattern=pattern)
    model = config.create(jax.random.key(0))
    # The fresh expert initializes its attention gate to zero. Open the gate
    # so a mask or position error can change the suffix used in this check.
    state = nnx.state(model)
    params = state.to_pure_dict()
    modulation = params["PaliGemma"]["llm"]["layers"]["pre_attention_norm_1"]["Dense_0"]
    bias = modulation["bias"]
    modulation["bias"] = bias.at[..., 2 * (bias.shape[-1] // 3) :].set(0.5)
    state.replace_by_pure_dict(params)
    nnx.update(model, state)
    obs = config.fake_obs(batch_size=1)
    noise = jax.random.normal(jax.random.key(1), (1, config.action_horizon, config.action_dim))
    timestep = jnp.asarray([0.5], dtype=jnp.float32)

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(obs, noise, timestep)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    full_mask = make_attn_mask(input_mask, ar_mask)
    full_positions = model.revised_rope(prefix_mask, suffix_mask)
    (_, full_suffix), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=full_mask,
        positions=full_positions,
        adarms_cond=[None, adarms_cond],
    )

    prefix_mask_3d = make_attn_mask(prefix_mask, prefix_ar_mask)
    prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_mask_3d, positions=prefix_positions)
    suffix_prefix_mask = jnp.repeat(prefix_mask[:, None, :], suffix_tokens.shape[1], axis=1)
    suffix_only_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
    kv_full_mask = jnp.concatenate([suffix_prefix_mask, suffix_only_mask], axis=-1)
    (_, kv_suffix), _ = model.PaliGemma.llm(
        [None, suffix_tokens],
        mask=kv_full_mask,
        positions=full_positions[:, prefix_mask.shape[1] :],
        kv_cache=kv_cache,
        adarms_cond=[None, adarms_cond],
    )

    np.testing.assert_allclose(
        np.asarray(full_suffix, dtype=np.float32),
        np.asarray(kv_suffix, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )


def test_config_validation_and_pi05_contract():
    template = pi0_config.Pi05SEPV1Config()
    assert template.model_type.value == "pi05"
    assert template.arm_indices == template.hand_indices == ()

    with pytest.raises(ValueError, match="both be empty or both be non-empty"):
        dataclasses.replace(template, arm_indices=(0,))
    with pytest.raises(ValueError, match="must not contain duplicates"):
        dataclasses.replace(template, arm_indices=(0, 0), hand_indices=(1,))
    with pytest.raises(ValueError, match="must not overlap"):
        dataclasses.replace(template, arm_indices=(0,), hand_indices=(0,))
    with pytest.raises(ValueError, match=r"must be in \[0, 32\)"):
        dataclasses.replace(template, arm_indices=(32,), hand_indices=(1,)).create(jax.random.key(0))
    with pytest.raises(ValueError, match="requires pi05=True"):
        dataclasses.replace(template, pi05=False)
    with pytest.raises(ValueError, match="discrete_state_input=True"):
        dataclasses.replace(template, discrete_state_input=False)
    with pytest.raises(NotImplementedError, match="does not support loading PyTorch"):
        template.load_pytorch(None, "unused")


def test_pisepv1_loss_sample_are_finite_and_zero_unused_dimensions():
    config = _config()
    model = config.create(jax.random.key(0))
    obs, actions = config.fake_obs(batch_size=1), config.fake_act(batch_size=1)

    loss = nnx_utils.module_jit(model.compute_loss)(jax.random.key(1), obs, actions)
    assert loss.shape == (1, config.action_horizon)
    assert bool(jnp.isfinite(loss).all())

    # Pass num_steps through the jitted wrapper as the evaluator does.  The
    # unused action dimensions must be exactly zero in the returned action.
    sampled = nnx_utils.module_jit(model.sample_actions)(jax.random.key(2), obs, num_steps=2)
    assert sampled.shape == actions.shape
    assert bool(jnp.isfinite(sampled).all())
    unused = tuple(index for index in range(config.action_dim) if index not in config.arm_indices + config.hand_indices)
    np.testing.assert_array_equal(sampled[..., unused], 0.0)
