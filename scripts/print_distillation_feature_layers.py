"""Print the current integer-only SRD feature-layer contract."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from openpi.training.prefix_sidecar import FINAL_NORM_LAYER
from openpi.training.prefix_sidecar import MAX_FEATURE_LAYER
from openpi.training.prefix_sidecar import POST_BLOCK_LAST_LAYER
from openpi.training.prefix_sidecar import layer_storage_key
from openpi.training.prefix_sidecar import validate_feature_layers


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List current SRD prefix layers (1..18 post-block, 19 final-norm) and a config snippet."
    )
    parser.add_argument("config_name", nargs="?", help="TrainConfig name; optional when using --list-configs.")
    parser.add_argument("--list-configs", action="store_true", help="List configs that define distillation.")
    parser.add_argument("--sidecar-dir", default=None, help="Sidecar directory used in the snippet.")
    parser.add_argument("--layers", type=int, nargs="+", default=None, help="Specific integer layers to print.")
    return parser.parse_args()


def _selected_layers(requested: Sequence[int] | None, depth: int = MAX_FEATURE_LAYER) -> tuple[int, ...]:
    if requested is None:
        return tuple(range(1, depth + 1)) + ((FINAL_NORM_LAYER,) if depth < FINAL_NORM_LAYER else ())
    layers = validate_feature_layers(requested, max_layer=MAX_FEATURE_LAYER)
    unavailable = tuple(layer for layer in layers if layer != FINAL_NORM_LAYER and layer > depth)
    if unavailable:
        raise ValueError(f"Requested post-block layers are unavailable for depth={depth}: {unavailable}.")
    return layers


def _layer_kind(layer: int) -> str:
    if layer == FINAL_NORM_LAYER:
        return "final_norm"
    return "post_block"


def _feature_depth(config) -> int:
    """Resolve a model depth without making ordinary Pi0 expose feature APIs."""

    try:
        from openpi.models import gemma_distill

        # Gemma ``depth`` counts post-block outputs.  The final norm is a
        # separate public selector (19), not ``depth + 1``; this matters for
        # small dummy variants where layer 5 may not exist but layer 19 does.
        depth = int(gemma_distill.get_config(config.model.paligemma_variant).depth)
    except (AttributeError, ImportError, KeyError, ValueError):
        depth = POST_BLOCK_LAST_LAYER
    return min(depth, POST_BLOCK_LAST_LAYER)


def _config_by_name(name: str):
    from openpi.training import config as training_config

    try:
        return training_config.get_config(name)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Unknown TrainConfig {name!r}.") from exc


def _snippet(layers: tuple[int, ...], sidecar_dir: str) -> str:
    rendered = ", ".join(str(layer) for layer in layers)
    if len(layers) == 1:
        rendered += ","
    return "\n".join(
        [
            "distillation=_distillation.DistillationConfig(",
            f"    sidecar_dir={sidecar_dir!r},",
            f"    feature_layers=({rendered}),",
            ")",
        ]
    )


def main() -> None:
    args = _parse_args()
    if args.list_configs:
        from openpi.training import config as training_config

        for config in training_config._CONFIGS_DICT.values():  # noqa: SLF001 - read-only listing utility
            if config.distillation is not None:
                print(config.name)
        return
    if args.config_name is None:
        raise ValueError("config_name is required unless --list-configs is used.")
    config = _config_by_name(args.config_name)
    depth = _feature_depth(config)
    layers = _selected_layers(args.layers, depth)
    configured = getattr(config.distillation, "feature_layers", None)
    sidecar_dir = (
        args.sidecar_dir
        or (getattr(config.distillation, "sidecar_dir", None) if config.distillation is not None else None)
        or "/path/to/prefix_sidecar"
    )

    print(f"TrainConfig: {config.name}")
    print(f"Prefix Gemma post-block depth: {depth}; final-norm layer: {FINAL_NORM_LAYER}")
    print("Layer mapping:")
    for layer in layers:
        print(f"  {layer:2d}: {_layer_kind(layer):10s} {layer_storage_key(layer)}")
    if configured is not None:
        print(f"Configured feature_layers: {tuple(configured)}")
    print("\n# Current layer-only DistillationConfig")
    print(_snippet(layers, str(sidecar_dir)))
    print("\nCallers select integer layers only; source/site/name selectors are not part of the public contract.")


if __name__ == "__main__":
    main()
