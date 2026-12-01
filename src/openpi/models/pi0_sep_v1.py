"""JAX Pi0.5 model with separate arm and hand action streams.

The model keeps the Pi0.5 image/language backbone and adaptive-RMS flow
conditioning unchanged.  Only the action token path is split: arm and hand
tokens use independent input/output projections while sharing the same action
expert.  The two streams are laid out as ``[arm_0..arm_H, hand_0..hand_H]``.
"""

from typing import Literal

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0 import posemb_sincos
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

SuffixAttentionPattern = Literal["arm_to_hand", "bidirectional"]


def make_suffix_ar_mask(
    action_horizon: int,
    *,
    pattern: SuffixAttentionPattern,
) -> jnp.ndarray:
    """Return the autoregressive block pattern for the two action streams.

    ``arm_to_hand`` gives arm tokens their own causal block and places hand
    tokens in the following block, so hand queries can see arm keys.  The
    ``bidirectional`` variant puts all action tokens in one block and is useful
    for the attention ablation while keeping exactly the same parameters and
    token layout.
    """
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")
    if pattern == "arm_to_hand":
        action_mask = ([True] + [False] * (action_horizon - 1)) * 2
    elif pattern == "bidirectional":
        action_mask = [True] + [False] * (2 * action_horizon - 1)
    else:
        raise ValueError(f"Unknown suffix attention pattern: {pattern!r}")
    return jnp.asarray(action_mask, dtype=jnp.bool_)


class Pi0_sep_v1(_model.BaseModel):  # noqa: N801 - checkpoint/config API name.
    """Pi0.5 with independent arm and hand action projections."""

    _llm_class = _gemma.Module

    def __init__(self, config: pi0_config.Pi05SEPV1Config, rngs: nnx.Rngs):
        config.validate_action_indices()
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        if not config.pi05:
            raise ValueError("Pi0_sep_v1 requires a Pi0.5 config")
        self.suffix_attention_pattern = config.suffix_attention_pattern
        self.arm_indices = tuple(config.arm_indices)
        self.hand_indices = tuple(config.hand_indices)

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        # TODO: rewrite gemma in NNX. For now, use bridge as upstream Pi0 does.
        llm = nnx_bridge.ToNNX(
            self._llm_class(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=True,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

        # Keep these names stable: released DAM checkpoints use them.
        self.arm_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.hand_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)

        self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)

        self.arm_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.hand_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _require_action_indices(self) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if not self.arm_indices or not self.hand_indices:
            raise ValueError(
                "Pi05SEPV1 model execution requires non-empty arm_indices and hand_indices; "
                "the empty pair is only valid for a template config"
            )
        arm_indices = jnp.asarray(self.arm_indices, dtype=jnp.int32)
        hand_indices = jnp.asarray(self.hand_indices, dtype=jnp.int32)
        return arm_indices, hand_indices, jnp.concatenate([arm_indices, hand_indices], axis=0)

    def revised_rope(self, prefix_mask, suffix_mask):
        """Assign one RoPE position per action timestep to both streams."""
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        # Prefix masks may contain padded prompt tokens at the end.  The first
        # suffix position follows the last *valid* prefix token, not the final
        # array slot.
        prefix_end_pos = jnp.sum(prefix_mask, axis=1, keepdims=True) - 1

        arm_mask = suffix_mask[:, : self.action_horizon]
        hand_mask = suffix_mask[:, self.action_horizon :]
        arm_positions = prefix_end_pos + jnp.cumsum(arm_mask, axis=1)
        hand_positions = prefix_end_pos + jnp.cumsum(hand_mask, axis=1)
        suffix_positions = jnp.concatenate([arm_positions, hand_positions], axis=1)
        return jnp.concatenate([prefix_positions, suffix_positions], axis=1)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]

        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        return tokens, input_mask, jnp.asarray(ar_mask, dtype=jnp.bool_)

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        # Each stream receives a full action-width vector with the other
        # stream's coordinates zeroed.  This keeps projection shapes and the
        # resulting parameter tree compatible with the released checkpoints.
        if noisy_actions.shape[1] != self.action_horizon:
            raise ValueError(f"Expected action horizon {self.action_horizon}, got {noisy_actions.shape[1]}")
        arm_x_t = jnp.zeros_like(noisy_actions)
        hand_x_t = jnp.zeros_like(noisy_actions)
        if self.arm_indices:
            arm_x_t = arm_x_t.at[..., self.arm_indices].set(noisy_actions[..., self.arm_indices])
        if self.hand_indices:
            hand_x_t = hand_x_t.at[..., self.hand_indices].set(noisy_actions[..., self.hand_indices])

        arm_tokens = self.arm_in_proj(arm_x_t)
        hand_tokens = self.hand_in_proj(hand_x_t)
        action_tokens = jnp.concatenate([arm_tokens, hand_tokens], axis=1)

        time_emb = posemb_sincos(
            timestep,
            self.arm_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
        )
        time_emb = self.time_mlp_in(time_emb)
        time_emb = nnx.swish(time_emb)
        time_emb = self.time_mlp_out(time_emb)
        time_emb = nnx.swish(time_emb)
        input_mask = jnp.ones(action_tokens.shape[:2], dtype=jnp.bool_)
        suffix_ar_mask = make_suffix_ar_mask(
            self.action_horizon,
            pattern=self.suffix_attention_pattern,
        )
        return action_tokens, input_mask, suffix_ar_mask, time_emb

    def _flow_outputs(self, suffix_out):
        arm_suffix_out = suffix_out[:, -2 * self.action_horizon : -self.action_horizon]
        hand_suffix_out = suffix_out[:, -self.action_horizon :]
        return self.arm_out_proj(arm_suffix_out), self.hand_out_proj(hand_suffix_out)

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]:
        arm_indices, hand_indices, action_indices = self._require_action_indices()
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = (noise - actions)[..., action_indices]

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = self.revised_rope(prefix_mask, suffix_mask)

        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        arm_out_padded, hand_out_padded = self._flow_outputs(suffix_out)
        arm_out = arm_out_padded[..., arm_indices]
        hand_out = hand_out_padded[..., hand_indices]
        v_t = jnp.concatenate([arm_out, hand_out], axis=-1)
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        _, _, action_indices = self._require_action_indices()
        if isinstance(num_steps, int) and num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation,
                x_t,
                jnp.broadcast_to(time, batch_size),
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            positions = self.revised_rope(prefix_mask, suffix_mask)[:, prefix_mask.shape[1] :]

            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            arm_out_padded, hand_out_padded = self._flow_outputs(suffix_out)
            v_t = jnp.zeros_like(x_t)
            arm_indices = jnp.asarray(self.arm_indices, dtype=jnp.int32)
            hand_indices = jnp.asarray(self.hand_indices, dtype=jnp.int32)
            v_t = v_t.at[..., arm_indices].set(arm_out_padded[..., arm_indices])
            v_t = v_t.at[..., hand_indices].set(hand_out_padded[..., hand_indices])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return jnp.zeros_like(x_0).at[..., action_indices].set(x_0[..., action_indices])
