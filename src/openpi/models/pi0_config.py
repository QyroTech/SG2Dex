import dataclasses
from typing import TYPE_CHECKING, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override
import tyro

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0
    from openpi.models.pi0_sep_v1 import Pi0_sep_v1
    from openpi.models.pi0_sep_v1_dis_v1 import PiSepV1DistillV1


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


@dataclasses.dataclass(frozen=True)
class Pi05SEPV1Config(Pi0Config):
    """Pi0.5 with independent arm and hand action-token streams.

    ``arm_indices`` and ``hand_indices`` are filled by the data/configuration
    layer for a concrete robot.  Empty tuples are intentionally accepted so a
    generic template config can still be parsed and inspected; model execution
    requires both groups to be supplied.
    """

    pi05: bool = True
    arm_indices: tyro.conf.Suppress[tuple[int, ...]] = ()
    hand_indices: tyro.conf.Suppress[tuple[int, ...]] = ()
    suffix_attention_pattern: Literal["arm_to_hand", "bidirectional"] = "arm_to_hand"

    def __post_init__(self):
        super().__post_init__()

        if not self.pi05:
            raise ValueError("Pi05SEPV1Config requires pi05=True")
        if not self.discrete_state_input:
            raise ValueError("Pi05SEPV1Config requires discrete_state_input=True")
        if self.suffix_attention_pattern not in ("arm_to_hand", "bidirectional"):
            raise ValueError(
                "suffix_attention_pattern must be 'arm_to_hand' or 'bidirectional', "
                f"got {self.suffix_attention_pattern!r}"
            )

        for name, indices in (("arm_indices", self.arm_indices), ("hand_indices", self.hand_indices)):
            if not isinstance(indices, tuple):
                raise ValueError(f"{name} must be a tuple of integer indices, got {type(indices).__name__}")
            if any(type(index) is not int for index in indices):  # bool is not a valid action index.
                raise ValueError(f"{name} must contain only integer indices, got {indices!r}")
            if any(index < 0 for index in indices):
                raise ValueError(f"{name} must contain non-negative indices, got {indices!r}")
            if len(set(indices)) != len(indices):
                raise ValueError(f"{name} must not contain duplicates, got {indices!r}")

        # A pair of empty tuples is the template form.  A one-sided split is
        # almost certainly a configuration mistake and cannot be represented by
        # the two-stream model.
        if bool(self.arm_indices) != bool(self.hand_indices):
            raise ValueError("arm_indices and hand_indices must both be empty or both be non-empty")
        overlap = set(self.arm_indices).intersection(self.hand_indices)
        if overlap:
            raise ValueError(f"arm_indices and hand_indices must not overlap, got {sorted(overlap)}")

    def validate_action_indices(self) -> None:
        """Validate index bounds after data layout resolution.

        TrainConfig resolves the action layout after Tyro has parsed all
        overrides.  Delaying only this check allows an action-dimension/data
        override to replace stale template indices before model allocation.
        """
        for name, indices in (("arm_indices", self.arm_indices), ("hand_indices", self.hand_indices)):
            if any(index >= self.action_dim for index in indices):
                raise ValueError(f"{name} must be in [0, {self.action_dim}), got {indices!r}")

    @property
    @override
    def model_type(self) -> _model.ModelType:
        # PiSepV1 uses the regular Pi0.5 data/model transforms.  It is not a
        # new data model type, even though it has a distinct JAX parameter tree.
        return _model.ModelType.PI05

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0_sep_v1":
        from openpi.models.pi0_sep_v1 import Pi0_sep_v1

        return Pi0_sep_v1(self, rngs=nnx.Rngs(rng))

    @override
    def load_pytorch(self, train_config, weight_path: str):
        raise NotImplementedError("Pi05SEPV1 does not support loading PyTorch checkpoints")


@dataclasses.dataclass(frozen=True)
class Pi05SEPV1DisV1Config(Pi05SEPV1Config):
    """PiSepV1 student with a clean prefix feature extraction API.

    The distillation student deliberately inherits the PiSepV1 action model
    contract.  Its only extra trainable state is the zero-initialized prefix
    alignment gain used by the distillation loss; regular flow training and
    action sampling continue to use the same action projections and attention
    topology as :class:`Pi05SEPV1Config`.
    """

    @override
    def create(self, rng: at.KeyArrayLike) -> "PiSepV1DistillV1":
        from openpi.models.pi0_sep_v1_dis_v1 import PiSepV1DistillV1

        return PiSepV1DistillV1(self, rngs=nnx.Rngs(rng))
