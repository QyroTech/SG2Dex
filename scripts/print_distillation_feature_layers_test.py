import pytest

from scripts import print_distillation_feature_layers as script


def test_current_contract_lists_post_block_and_final_norm():
    assert script._selected_layers(None) == tuple(range(1, 20))  # noqa: SLF001
    assert script._layer_kind(18) == "post_block"  # noqa: SLF001
    assert script._layer_kind(19) == "final_norm"  # noqa: SLF001


def test_selected_layers_rejects_duplicates_and_out_of_range():
    with pytest.raises(ValueError, match="duplicate"):
        script._selected_layers([1, 1])  # noqa: SLF001
    with pytest.raises(ValueError, match=r"\[1, 19\]"):
        script._selected_layers([0])  # noqa: SLF001


def test_small_dummy_depth_keeps_final_norm_but_excludes_missing_blocks():
    assert script._selected_layers(None, depth=4) == (1, 2, 3, 4, 19)  # noqa: SLF001
    assert script._selected_layers((19,), depth=4) == (19,)  # noqa: SLF001
    with pytest.raises(ValueError, match="unavailable"):
        script._selected_layers((5,), depth=4)  # noqa: SLF001


def test_snippet_is_layer_only():
    snippet = script._snippet((3, 19), "/tmp/sidecar")  # noqa: SLF001
    assert "feature_layers=(3, 19)" in snippet
    assert "source=" not in snippet
    assert "site=" not in snippet
    assert "name=" not in snippet
