import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


# PiSepV1 keeps the pretrained action projection shape and duplicates it into
# independent arm/hand projections.  These names intentionally describe
# parameter-tree segments, rather than arbitrary substrings in a flattened
# path.  This prevents a similarly named unrelated parameter from being
# migrated accidentally.
_ACTION_PROJECTION_ROOTS = frozenset(("action_in_proj", "action_out_proj"))
_SEP_PROJECTION_ROOTS = frozenset(("arm_in_proj", "hand_in_proj", "arm_out_proj", "hand_out_proj"))
_PROJECTION_LEAVES = frozenset(("kernel", "bias"))


@dataclasses.dataclass(frozen=True)
class _ProjectionFamily:
    """A complete ordinary or PiSep projection family grouped by parent path."""

    kind: str
    groups: dict[tuple[tuple[str, ...], str], dict[str, str]]
    parents: tuple[tuple[str, ...], ...]


def _projection_groups(
    flat_params: dict[str, object], *, tree_name: str
) -> dict[tuple[tuple[str, ...], str], dict[str, str]]:
    """Collect projection leaves while enforcing exact root/leaf structure.

    A projection is represented by ``.../<root>/{kernel,bias}``.  We reject a
    projection root with extra path segments or missing leaves here, before the
    generic merge logic gets a chance to silently discard anything.
    """

    groups: dict[tuple[tuple[str, ...], str], dict[str, str]] = {}
    all_roots = _ACTION_PROJECTION_ROOTS | _SEP_PROJECTION_ROOTS
    for key in flat_params:
        segments = tuple(key.split("/"))
        root_positions = [index for index, segment in enumerate(segments) if segment in all_roots]
        if not root_positions:
            continue
        if len(root_positions) != 1:
            raise ValueError(f"{tree_name} projection path {key!r} contains multiple projection roots")
        root_index = root_positions[0]
        root = segments[root_index]
        suffix = segments[root_index + 1 :]
        if len(suffix) != 1 or suffix[0] not in _PROJECTION_LEAVES:
            raise ValueError(f"{tree_name} projection path {key!r} must end in exactly '/kernel' or '/bias'")
        parent = segments[:root_index]
        group_key = (parent, root)
        leaves = groups.setdefault(group_key, {})
        leaf = suffix[0]
        if leaf in leaves:
            raise ValueError(f"{tree_name} projection leaf {key!r} is duplicated")
        leaves[leaf] = key

    for (parent, root), leaves in groups.items():
        if set(leaves) != _PROJECTION_LEAVES:
            missing = sorted(_PROJECTION_LEAVES - set(leaves))
            extra = sorted(set(leaves) - _PROJECTION_LEAVES)
            details = []
            if missing:
                details.append(f"missing {missing}")
            if extra:
                details.append(f"unexpected {extra}")
            raise ValueError(
                f"{tree_name} projection {('/'.join((*parent, root)) or root)!r} is incomplete: " + ", ".join(details)
            )
    return groups


def _projection_family(
    groups: dict[tuple[tuple[str, ...], str], dict[str, str]], *, tree_name: str
) -> _ProjectionFamily | None:
    """Classify a tree as ordinary, PiSep, or no projection tree."""

    roots = {root for _, root in groups}
    if not roots:
        return None
    has_action = bool(roots & _ACTION_PROJECTION_ROOTS)
    has_sep = bool(roots & _SEP_PROJECTION_ROOTS)
    if has_action and has_sep:
        raise ValueError(f"{tree_name} projection tree mixes action_* and arm/hand projection roots")

    if has_action:
        expected_roots = _ACTION_PROJECTION_ROOTS
        kind = "ordinary"
    else:
        expected_roots = _SEP_PROJECTION_ROOTS
        kind = "sep"
    if roots != expected_roots:
        missing = sorted(expected_roots - roots)
        unexpected = sorted(roots - expected_roots)
        details = []
        if missing:
            details.append(f"missing {missing}")
        if unexpected:
            details.append(f"unexpected {unexpected}")
        raise ValueError(f"{tree_name} projection tree is partial: {', '.join(details)}")

    parent_sets = {root: {parent for parent, group_root in groups if group_root == root} for root in expected_roots}
    parents = parent_sets[next(iter(expected_roots))]
    if any(root_parents != parents for root_parents in parent_sets.values()):
        raise ValueError(f"{tree_name} projection roots do not share the same parent paths")
    return _ProjectionFamily(
        kind=kind,
        groups=groups,
        parents=tuple(sorted(parents)),
    )


def _is_floating_projection_value(value: object) -> bool:
    """Return whether a restored projection leaf is a supported float array."""

    dtype = np.dtype(value.dtype)  # type: ignore[attr-defined]
    # NumPy exposes ml_dtypes.bfloat16 as kind ``V`` rather than ``f``.
    return dtype.kind == "f" or dtype.name == "bfloat16"


def _duplicate_pi05_action_projections_for_sep(loaded_params: at.Params, reference_params: at.Params) -> at.Params:
    """Migrate ordinary π0.5 projections to a PiSep reference tree in memory.

    The migration is deliberately structural.  Ordinary→ordinary and
    PiSep→PiSep loads remain direct; ordinary→PiSep duplicates each kernel and
    bias, while split→ordinary and partial/mixed trees fail fast.
    """

    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")
    flat_reference = flax.traverse_util.flatten_dict(reference_params, sep="/")
    source_family = _projection_family(_projection_groups(flat_loaded, tree_name="source"), tree_name="source")
    target_family = _projection_family(_projection_groups(flat_reference, tree_name="target"), tree_name="target")

    if source_family is None and target_family is None:
        return loaded_params
    if source_family is None or target_family is None:
        # Preserve upstream behavior for unrelated model trees (for example a
        # target without action projections). Split projections are the one
        # exception: silently dropping a partial PiSep interaction is unsafe.
        if (source_family is not None and source_family.kind == "sep") or (
            target_family is not None and target_family.kind == "sep"
        ):
            raise ValueError("Projection tree mismatch: source and target must both contain a complete PiSep family")
        return loaded_params
    if source_family.kind == target_family.kind:
        return loaded_params
    if source_family.kind == "sep":
        raise ValueError("Cannot load a PiSep checkpoint into an ordinary action-projection target")

    # The only migration path is ordinary π0.5 -> PiSep.  Match each source
    # projection by its exact parent path, then duplicate only its two small
    # leaves.  The source action leaves are removed from the returned tree.
    if source_family.kind != "ordinary" or target_family.kind != "sep":
        raise ValueError(f"Unsupported projection migration: source={source_family.kind}, target={target_family.kind}")
    if source_family.parents != target_family.parents:
        raise ValueError("Source and target projection parent paths do not match")

    source_to_target = {
        "action_in_proj": ("arm_in_proj", "hand_in_proj"),
        "action_out_proj": ("arm_out_proj", "hand_out_proj"),
    }
    migrated = dict(flat_loaded)
    for parent in source_family.parents:
        for source_root, target_roots in source_to_target.items():
            source_group = source_family.groups[(parent, source_root)]
            for leaf in _PROJECTION_LEAVES:
                source_key = source_group[leaf]
                source_value = flat_loaded[source_key]
                if not _is_floating_projection_value(source_value):
                    raise ValueError(
                        f"Source projection leaf {source_key!r} must have a floating dtype, got {source_value.dtype}"
                    )
                source_shape = tuple(source_value.shape)
                for target_root in target_roots:
                    target_key = target_family.groups.get((parent, target_root), {}).get(leaf)
                    if target_key is None:
                        raise ValueError(f"Target is missing {(*parent, target_root, leaf)}")
                    target_value = flat_reference[target_key]
                    target_shape = tuple(target_value.shape)
                    if source_shape != target_shape:
                        raise ValueError(
                            f"Projection shape mismatch for {source_key!r} -> {target_key!r}: "
                            f"source {source_shape}, target {target_shape}"
                        )
                    # Make each branch an independent host array.  Restored
                    # source leaves are NumPy arrays; np.array also handles
                    # JAX arrays used by focused unit tests.
                    migrated[target_key] = np.array(source_value, dtype=target_value.dtype, copy=True)
                migrated.pop(source_key, None)
    logger.info("Duplicated ordinary π0.5 action projections into independent PiSep arm/hand projections")
    return flax.traverse_util.unflatten_dict(migrated, sep="/")


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """Loads an entire set of weights from a checkpoint.

    Compatible with:
      trained checkpoints:
        example: "./checkpoints/<config>/<exp>/<step>/params"
      released checkpoints:
        example: "gs://openpi-assets/checkpoints/<model>/params"
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        # We are loading np.ndarray and relying on the training code to properly convert and shard the params.
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        loaded_params = _duplicate_pi05_action_projections_for_sep(loaded_params, params)
        # A PiSep checkpoint has no SRD alignment gain. Keep the student's
        # zero initialization for this leaf, and restore it on SRD-to-SRD loads.
        return _merge_params(loaded_params, params, missing_regex=r".*lora.*|prefix_log_gain")


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    """Loads weights from the official PaliGemma checkpoint.

    This will overwrite existing weights with similar names while keeping all extra weights intact.
    This allows us to support the action expert which is used by the Pi0 model.
    """

    def load(self, params: at.Params) -> at.Params:
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # Add all missing weights.
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # First, take all weights that are a subset of the reference weights.
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v

    flat_loaded.clear()

    # Then, merge any missing weights as defined by the missing regex.
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    return flax.traverse_util.unflatten_dict(result, sep="/")
