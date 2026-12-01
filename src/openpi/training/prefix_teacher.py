"""Tool-only π0.5 teacher used to generate clean prefix sidecars.

The extractor is deliberately not a ``BaseModel`` and is not registered in
the training model config.  It owns only the image encoder and PaliGemma
backbone needed for clean prefix features, and therefore exposes neither a
flow loss nor an action sampler.
"""

import pathlib
from typing import Any

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma_distill as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.download as _download


class Pi05PrefixFeatureExtractor(_gemma.PrefixFeatureCapture, nnx.Module):
    """Extract clean prefix features from an ordinary Pi0.5 checkpoint.

    ``config`` must describe ordinary ``Pi0Config(pi05=True)``.  The
    constructor initializes a shape-compatible, capture-enabled backbone;
    callers can use :meth:`from_params` or :meth:`from_checkpoint` to restore
    ordinary Pi0.5 parameters.  Only the ``PaliGemma`` subtree is needed, so
    extra action projection leaves in the checkpoint are ignored after strict
    validation of all required backbone leaves.
    """

    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        if type(config) is not pi0_config.Pi0Config or not config.pi05:
            raise ValueError("Pi05PrefixFeatureExtractor requires an ordinary Pi0Config(pi05=True) teacher")

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        self._prefix_feature_depth = paligemma_config.depth

        llm = nnx_bridge.ToNNX(
            _gemma.Module(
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

    @classmethod
    def from_checkpoint(
        cls,
        config: pi0_config.Pi0Config,
        params_path: str | pathlib.Path,
        *,
        rng: at.KeyArrayLike | None = None,
    ) -> "Pi05PrefixFeatureExtractor":
        """Create and restore an extractor from a regular Pi0.5 params tree."""

        params = _model.restore_params(_download.maybe_download(str(params_path)), restore_type=np.ndarray)
        return cls.from_params(config, params, rng=rng)

    @classmethod
    def from_params(
        cls,
        config: pi0_config.Pi0Config,
        params: at.Params,
        *,
        rng: at.KeyArrayLike | None = None,
    ) -> "Pi05PrefixFeatureExtractor":
        # Build only an abstract shape/state tree.  In particular, do not
        # allocate a second random Gemma/SigLIP parameter set before replacing
        # it with the checkpoint, which is material on production teacher
        # configurations.
        rng = jax.random.key(0) if rng is None else rng
        shape_extractor = nnx.eval_shape(lambda key: cls(config, nnx.Rngs(key)), rng)
        graphdef, state = nnx.split(shape_extractor)
        expected = state.to_pure_dict()
        source = params.to_pure_dict() if hasattr(params, "to_pure_dict") else params
        if "PaliGemma" not in source and "llm" in source:
            source = {"PaliGemma": source}
        expected_flat = traverse_util.flatten_dict(expected, sep="/")
        source_flat = traverse_util.flatten_dict(source, sep="/")
        missing = sorted(key for key in expected_flat if key not in source_flat)
        if missing:
            raise ValueError(f"Teacher checkpoint is missing required Pi0.5 backbone parameters: {missing[:8]}")
        restored: dict[str, Any] = {}
        for key, expected_value in expected_flat.items():
            actual = source_flat[key]
            if tuple(actual.shape) != tuple(expected_value.shape):
                raise ValueError(
                    f"Teacher parameter shape mismatch for {key!r}: "
                    f"checkpoint {actual.shape} vs expected {expected_value.shape}"
                )
            restored[key] = jnp.asarray(actual, dtype=expected_value.dtype)
        state.replace_by_pure_dict(traverse_util.unflatten_dict(restored, sep="/"))
        return nnx.merge(graphdef, state)

    @at.typecheck
    def embed_prefix(
        self,
        observation: _model.Observation,
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        tokens = []
        input_masks = []
        ar_mask = []
        for name in observation.images:
            image_tokens, _ = self.PaliGemma.img(observation.images[name], train=False)
            tokens.append(image_tokens)
            input_masks.append(
                jnp.broadcast_to(
                    observation.image_masks[name][:, None],
                    (observation.image_masks[name].shape[0], image_tokens.shape[1]),
                )
            )
            ar_mask.extend([False] * image_tokens.shape[1])

        if observation.tokenized_prompt is not None:
            prompt_tokens = self.PaliGemma.llm(observation.tokenized_prompt, method="embed")
            tokens.append(prompt_tokens)
            input_masks.append(observation.tokenized_prompt_mask)
            ar_mask.extend([False] * prompt_tokens.shape[1])

        if not tokens:
            raise ValueError("Pi05PrefixFeatureExtractor requires at least one prefix image or prompt")
        return (
            jnp.concatenate(tokens, axis=1),
            jnp.concatenate(input_masks, axis=1),
            jnp.asarray(ar_mask, dtype=jnp.bool_),
        )
