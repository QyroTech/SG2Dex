"""PiSepV1 student with offline prefix distillation."""

import flax.nnx as nnx
import jax.numpy as jnp

from openpi.models import gemma_distill
from openpi.models import pi0_config
from openpi.models.pi0_sep_v1 import Pi0_sep_v1


class PiSepV1DistillV1(gemma_distill.PrefixFeatureCapture, Pi0_sep_v1):
    """Inherit the DAM flow and sampling paths with a capture-enabled backbone."""

    _llm_class = gemma_distill.Module

    def __init__(self, config: pi0_config.Pi05SEPV1DisV1Config, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        prefix = gemma_distill.get_config(config.paligemma_variant)
        self._prefix_feature_depth = prefix.depth
        self.prefix_log_gain = nnx.Param(jnp.zeros((prefix.depth, prefix.width), dtype=jnp.float32))
