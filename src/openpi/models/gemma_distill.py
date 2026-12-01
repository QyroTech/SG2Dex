# Copyright 2024 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0
# See the License for the specific language governing permissions and
# limitations under the License.

"""Layer-aware Gemma backbone for clean prefix feature capture.

Ordinary Gemma definitions are imported from openpi.models.gemma so
parameter names, initialization and numerical behavior stay identical to the
upstream/DAM backbone. Only the scan carry and selected-layer capture path
live here.
"""

from collections.abc import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models.gemma import PALIGEMMA_VOCAB_SIZE
from openpi.models.gemma import Block as GemmaBlock
from openpi.models.gemma import Config
from openpi.models.gemma import Embedder
from openpi.models.gemma import KVCache
from openpi.models.gemma import RMSNorm
from openpi.models.gemma import Variant
from openpi.models.gemma import _name
from openpi.models.gemma import get_config
from openpi.models.pi0 import make_attn_mask
import openpi.shared.array_typing as at
from openpi.training.prefix_sidecar import FINAL_NORM_LAYER
from openpi.training.prefix_sidecar import validate_feature_layers


class PrefixFeatureCapture:
    """Clean, prefix-only forward pass shared by the SRD student and cache teacher."""

    @at.typecheck
    def extract_prefix_features(
        self,
        observation: _model.Observation,
        *,
        feature_layers: Sequence[int],
    ) -> dict[int, dict[str, at.Array]]:
        layers = validate_feature_layers(feature_layers)
        unavailable = [layer for layer in layers if layer != FINAL_NORM_LAYER and layer > self._prefix_feature_depth]
        if unavailable:
            raise ValueError(f"Post-block layers {unavailable} exceed backbone depth {self._prefix_feature_depth}")
        observation = _model.preprocess_observation(None, observation, train=False)
        tokens, mask, ar_mask = self.embed_prefix(observation)
        positions = jnp.cumsum(mask, axis=1) - 1
        _, _, hidden_states = self.PaliGemma.llm(
            [tokens, None],
            mask=make_attn_mask(mask, ar_mask),
            positions=positions,
            method="call_with_hidden_states",
            hidden_state_layers=layers,
        )
        return {
            layer: {"hidden": hidden, "mask": mask, "position": positions}
            for layer, hidden in zip(layers, hidden_states, strict=True)
        }


@at.typecheck
class Block(GemmaBlock):
    """Gemma block with an optional sparse post-block capture slot."""

    def __call__(
        self,
        carry,
        kv_cache,
        positions,
        attn_mask,
        adarms_cond,
        deterministic=True,  # noqa: FBT002
        capture_slot=-1,
    ):
        xs, capture_buffer = carry
        xs, kv_cache = super().__call__(xs, kv_cache, positions, attn_mask, adarms_cond, deterministic)

        # Capture the prefix expert after both attention and MLP residuals.
        if xs[0] is not None and capture_buffer.shape[0] > 0:
            capture_buffer = jax.lax.cond(
                capture_slot >= 0,
                lambda buffer: buffer.at[capture_slot].set(xs[0]),
                lambda buffer: buffer,
                capture_buffer,
            )

        return (xs, capture_buffer), kv_cache


@at.typecheck
class Module(nn.Module):
    """Gemma mixture-of-experts backbone with sparse prefix capture."""

    configs: Sequence[Config]
    embed_dtype: str
    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()
    adarms: bool = False

    def setup(self):
        assert all(config.depth == self.configs[0].depth for config in self.configs)
        self.embedder = Embedder(
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            embed_dim=self.configs[0].width,
            name="embedder",
        )
        block_cls = nn.remat(
            Block,
            prevent_cse=False,
            static_argnums=(5,),
            policy=jax.checkpoint_policies.nothing_saveable,
        )
        self.layers = nn.scan(
            block_cls,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=(
                0,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
                0,
            ),
            length=self.configs[0].depth,
        )(
            configs=self.configs,
            dropout=self.dropout,
            dropout_bdims=self.dropout_bdims,
        )
        self.final_norms = [RMSNorm(name=_name("final_norm", i)) for i in range(len(self.configs))]

    @at.typecheck
    def embed(self, tokens: at.Int[at.Array, "b t"]) -> at.Float[at.Array, "b t d"]:
        return self.embedder.encode(tokens).astype(self.embed_dtype)

    @at.typecheck
    def __call__(
        self,
        embedded: Sequence[at.Float[at.Array, "b _t _d"] | None],
        positions: at.Int[at.Array, "b t"],
        mask: at.Bool[at.Array, "b t s"],
        adarms_cond: Sequence[at.Float[at.Array, "b _d"] | None] | None = None,
        *,
        kv_cache: KVCache | None = None,
        deterministic: bool = True,
    ) -> tuple[Sequence[at.Float[at.Array, "b _t _d"] | None], KVCache]:
        embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)
        mask = jnp.asarray(mask)[:, None, :, :]
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)
        capture_buffer = _make_capture_buffer(embedded[0], 0, self.embed_dtype)
        capture_slots = jnp.full((self.configs[0].depth,), -1, dtype=jnp.int32)
        (embedded, _), kv_cache = self.layers(
            (embedded, capture_buffer), kv_cache, positions, mask, adarms_cond, deterministic, capture_slots
        )
        assert all(e.dtype == jnp.dtype(self.embed_dtype) for e in embedded if e is not None)
        return [
            f(e, a)[0] if e is not None else e for f, e, a in zip(self.final_norms, embedded, adarms_cond, strict=True)
        ], kv_cache

    @at.typecheck
    def call_with_hidden_state(
        self,
        embedded: Sequence[at.Float[at.Array, "b _t _d"] | None],
        positions: at.Int[at.Array, "b t"],
        mask: at.Bool[at.Array, "b t s"],
        adarms_cond: Sequence[at.Float[at.Array, "b _d"] | None] | None = None,
        *,
        kv_cache: KVCache | None = None,
        deterministic: bool = True,
        hidden_state_layer: int | at.Int[at.Array, ""],
    ) -> tuple[Sequence[at.Float[at.Array, "b _t _d"] | None], KVCache, at.Float[at.Array, "b _t _d"]]:
        outputs, kv_cache, hidden_states = self.call_with_hidden_states(
            embedded,
            positions,
            mask,
            adarms_cond,
            kv_cache=kv_cache,
            deterministic=deterministic,
            hidden_state_layers=(hidden_state_layer,),
        )
        return outputs, kv_cache, hidden_states[0]

    def call_with_hidden_states(
        self,
        embedded: Sequence[at.Float[at.Array, "b _t _d"] | None],
        positions: at.Int[at.Array, "b t"],
        mask: at.Bool[at.Array, "b t s"],
        adarms_cond: Sequence[at.Float[at.Array, "b _d"] | None] | None = None,
        *,
        kv_cache: KVCache | None = None,
        deterministic: bool = True,
        hidden_state_layers: tuple[int, ...],
    ) -> tuple[Sequence[at.Array | None], KVCache, tuple[at.Array, ...]]:
        """Run one scan and return selected post-block or final-norm prefix states."""

        if embedded[0] is None:
            raise ValueError("call_with_hidden_states requires prefix expert tokens in embedded[0].")
        if not isinstance(hidden_state_layers, tuple):
            raise ValueError("hidden_state_layers must be a static tuple of Python ints.")
        if not hidden_state_layers:
            raise ValueError("call_with_hidden_states requires at least one hidden-state layer.")

        depth = self.configs[0].depth
        requested: list[int] = []
        for layer in hidden_state_layers:
            if type(layer) is not int:
                raise ValueError(f"hidden_state_layers must contain only Python ints, got {layer!r}.")
            if layer != FINAL_NORM_LAYER and not 1 <= layer <= depth:
                raise ValueError(
                    f"hidden_state_layer must be a post-block layer in [1, {depth}] "
                    f"or final_norm layer {FINAL_NORM_LAYER}, got {layer}."
                )
            if layer in requested:
                raise ValueError(f"hidden_state_layers must not contain duplicate layer {layer}.")
            requested.append(layer)

        embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)
        mask = jnp.asarray(mask)[:, None, :, :]
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)

        captured_layers = tuple(layer for layer in requested if layer != FINAL_NORM_LAYER)
        capture_buffer = _make_capture_buffer(embedded[0], len(captured_layers), self.embed_dtype)
        slot_by_layer = [-1] * depth
        for slot, layer in enumerate(captured_layers):
            slot_by_layer[layer - 1] = slot
        capture_slots = jnp.asarray(slot_by_layer, dtype=jnp.int32)

        (embedded, capture_buffer), kv_cache = self.layers(
            (embedded, capture_buffer), kv_cache, positions, mask, adarms_cond, deterministic, capture_slots
        )
        assert all(e.dtype == jnp.dtype(self.embed_dtype) for e in embedded if e is not None)
        outputs = [
            f(e, a)[0] if e is not None else e for f, e, a in zip(self.final_norms, embedded, adarms_cond, strict=True)
        ]
        captured_by_layer = {layer: capture_buffer[slot] for slot, layer in enumerate(captured_layers)}
        final_norm_layer = outputs[0]
        hidden_states = tuple(
            final_norm_layer if layer == FINAL_NORM_LAYER else captured_by_layer[layer] for layer in requested
        )
        return outputs, kv_cache, hidden_states

    def init(self, use_adarms: Sequence[bool]):
        self.embed(jnp.zeros((1, 1), dtype=jnp.int32))
        self(
            [jnp.zeros((1, 1, c.width)) for c in self.configs],
            jnp.zeros((1, len(self.configs)), dtype=jnp.int32),
            jnp.zeros((1, len(self.configs), len(self.configs)), dtype=bool),
            adarms_cond=[
                jnp.zeros((1, c.width)) if use else None for use, c in zip(use_adarms, self.configs, strict=True)
            ],
        )


def _make_capture_buffer(prefix_embedded, num_layers: int, embed_dtype: str):
    if prefix_embedded is None:
        return jnp.empty((0,), dtype=embed_dtype)
    return jnp.empty((num_layers, *prefix_embedded.shape), dtype=embed_dtype)


__all__ = [
    "FINAL_NORM_LAYER",
    "Config",
    "Module",
    "Variant",
    "get_config",
]
