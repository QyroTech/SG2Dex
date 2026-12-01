import ml_dtypes
import numpy as np
import pytest

from openpi.training import weight_loaders


def _ordinary_tree(*, dtype=np.float32, include_out=True):
    tree = {
        "backbone": {"weight": np.arange(6, dtype=dtype).reshape(2, 3)},
        "action_in_proj": {
            "kernel": np.arange(12, dtype=dtype).reshape(3, 4),
            "bias": np.arange(4, dtype=dtype),
        },
    }
    if include_out:
        tree["action_out_proj"] = {
            "kernel": np.arange(12, dtype=dtype).reshape(4, 3),
            "bias": np.arange(3, dtype=dtype),
        }
    return tree


def _sep_tree(*, dtype=np.float16):
    tree = {"backbone": {"weight": np.arange(6, dtype=dtype).reshape(2, 3)}}
    for source_name, target_names, shape in (
        ("action_in_proj", ("arm_in_proj", "hand_in_proj"), (3, 4)),
        ("action_out_proj", ("arm_out_proj", "hand_out_proj"), (4, 3)),
    ):
        del source_name
        for target_name in target_names:
            tree[target_name] = {
                "kernel": np.zeros(shape, dtype=dtype),
                "bias": np.zeros(shape[-1], dtype=dtype),
            }
    return tree


def _flat(tree):
    return weight_loaders.flax.traverse_util.flatten_dict(tree, sep="/")


@pytest.mark.parametrize("previous_gain", [False, True])
def test_srd_gain_is_initialized_from_target_or_restored(monkeypatch, tmp_path, previous_gain):
    source = _sep_tree()
    target = {**_sep_tree(), "prefix_log_gain": np.zeros((2, 4), dtype=np.float32)}
    if previous_gain:
        source["prefix_log_gain"] = np.ones((2, 4), dtype=np.float32)
    monkeypatch.setattr(weight_loaders._model, "restore_params", lambda *args, **kwargs: source)  # noqa: SLF001
    loaded = weight_loaders.CheckpointWeightLoader(str(tmp_path)).load(target)
    np.testing.assert_array_equal(loaded["prefix_log_gain"], source.get("prefix_log_gain", target["prefix_log_gain"]))
    assert set(_flat(loaded)) == set(_flat(target))


def test_ordinary_checkpoint_is_duplicated_into_independent_sep_projections():
    source = _ordinary_tree(dtype=np.float32)
    target = _sep_tree(dtype=np.float16)

    migrated = weight_loaders._duplicate_pi05_action_projections_for_sep(source, target)  # noqa: SLF001
    flat = _flat(migrated)
    source_flat = _flat(source)

    assert "action_in_proj/kernel" not in flat
    assert "action_out_proj/bias" not in flat
    for source_root, target_roots in {
        "action_in_proj": ("arm_in_proj", "hand_in_proj"),
        "action_out_proj": ("arm_out_proj", "hand_out_proj"),
    }.items():
        for leaf in ("kernel", "bias"):
            expected = source_flat[f"{source_root}/{leaf}"]
            for target_root in target_roots:
                actual = flat[f"{target_root}/{leaf}"]
                np.testing.assert_array_equal(actual, expected)
                assert actual.dtype == np.float16

    flat["arm_in_proj/kernel"][0, 0] = -123
    assert flat["hand_in_proj/kernel"][0, 0] != -123
    np.testing.assert_array_equal(flat["backbone/weight"], source_flat["backbone/weight"])


def test_bfloat16_source_projection_is_supported():
    source = _ordinary_tree(dtype=ml_dtypes.bfloat16)
    target = _sep_tree(dtype=np.float32)
    migrated = weight_loaders._duplicate_pi05_action_projections_for_sep(source, target)  # noqa: SLF001
    assert _flat(migrated)["arm_in_proj/kernel"].dtype == np.float32


def test_same_projection_family_does_not_migrate():
    ordinary = _ordinary_tree()
    assert weight_loaders._duplicate_pi05_action_projections_for_sep(ordinary, ordinary) is ordinary  # noqa: SLF001

    sep = _sep_tree()
    assert weight_loaders._duplicate_pi05_action_projections_for_sep(sep, sep) is sep  # noqa: SLF001


def test_non_projection_trees_are_left_untouched():
    tree = {"backbone": {"weight": np.ones((2, 2), dtype=np.float32)}}
    assert weight_loaders._duplicate_pi05_action_projections_for_sep(tree, tree) is tree  # noqa: SLF001


def test_unrelated_target_tree_keeps_upstream_loader_behavior():
    source = _ordinary_tree()
    target = {"backbone": {"weight": np.zeros((2, 3), dtype=np.float32)}}
    assert weight_loaders._duplicate_pi05_action_projections_for_sep(source, target) is source  # noqa: SLF001


def test_split_interaction_with_unrelated_tree_fails_fast():
    with pytest.raises(ValueError, match="Projection tree mismatch"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(_sep_tree(), {"backbone": {"weight": 1}})  # noqa: SLF001


def test_split_checkpoint_cannot_load_into_ordinary_target():
    with pytest.raises(ValueError, match="PiSep checkpoint.*ordinary"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(_sep_tree(), _ordinary_tree())  # noqa: SLF001


def test_partial_source_projection_family_fails_fast():
    source = _ordinary_tree(include_out=False)
    with pytest.raises(ValueError, match="source projection tree is partial"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(source, _sep_tree())  # noqa: SLF001


def test_partial_projection_leaves_fail_fast():
    source = _ordinary_tree()
    del source["action_in_proj"]["bias"]
    with pytest.raises(ValueError, match="source projection.*incomplete"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(source, _sep_tree())  # noqa: SLF001


def test_mixed_source_projection_family_fails_fast():
    source = _ordinary_tree()
    source["arm_in_proj"] = {
        "kernel": np.zeros((3, 4), dtype=np.float32),
        "bias": np.zeros(4, dtype=np.float32),
    }
    with pytest.raises(ValueError, match="mixes action_.*arm/hand"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(source, _sep_tree())  # noqa: SLF001


def test_malformed_projection_leaf_fails_fast():
    source = _ordinary_tree()
    source["action_in_proj"]["scale"] = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="must end in exactly"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(source, _sep_tree())  # noqa: SLF001


def test_non_floating_source_projection_leaf_fails_fast():
    source = _ordinary_tree(dtype=np.float32)
    source["action_in_proj"]["bias"] = np.arange(4, dtype=np.int32)
    with pytest.raises(ValueError, match="must have a floating dtype"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(source, _sep_tree())  # noqa: SLF001


def test_target_shape_mismatch_fails_fast():
    target = _sep_tree()
    target["arm_in_proj"]["kernel"] = np.zeros((3, 5), dtype=np.float16)
    with pytest.raises(ValueError, match="Projection shape mismatch"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(_ordinary_tree(), target)  # noqa: SLF001


def test_target_partial_sep_family_fails_fast():
    target = _sep_tree()
    del target["hand_out_proj"]
    with pytest.raises(ValueError, match="target projection tree is partial"):
        weight_loaders._duplicate_pi05_action_projections_for_sep(_ordinary_tree(), target)  # noqa: SLF001
