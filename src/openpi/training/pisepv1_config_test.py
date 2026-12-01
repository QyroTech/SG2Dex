import dataclasses
import sys

import pytest

from openpi.models import pi0_config
from openpi.training import config
from scripts import train_pytorch


@pytest.mark.parametrize(
    ("dataset", "arm_dims", "hand_dims"),
    [("a2d_10411", 14, 12), ("franka_arrange_flowers", 6, 16)],
)
def test_pisep_templates_share_base_norm_and_derive_action_positions(dataset, arm_dims, hand_dims):
    base = config.get_config(f"pi05_{dataset}")
    main = config.get_config(f"pisepv1_{dataset}")
    ablation = config.get_config(f"pisepv1_{dataset}_attn_bidirectional")

    assert isinstance(main.model, pi0_config.Pi05SEPV1Config)
    assert main.data == ablation.data == base.data
    assert main.weight_loader == ablation.weight_loader == base.weight_loader
    assert main.data.norm_asset_id(main.model) == base.data.norm_asset_id(base.model)
    assert main.model.arm_indices == tuple(range(arm_dims))
    assert main.model.hand_indices == tuple(range(arm_dims, arm_dims + hand_dims))
    assert main.model.suffix_attention_pattern == "arm_to_hand"
    assert ablation.model == dataclasses.replace(main.model, suffix_attention_pattern="bidirectional")


def test_pisep_uses_repacked_model_positions_after_a2d_override():
    original = config.get_config("pisepv1_a2d_10411")
    reduced = dataclasses.replace(original.data, action_arm_idx=(37, 26), action_hand_idx=(6,))
    overridden = dataclasses.replace(original, data=reduced)

    assert overridden.model.arm_indices == (0, 1)
    assert overridden.model.hand_indices == (2,)


def test_pisep_cli_rederives_indices_when_both_dimension_and_data_are_overridden(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "pisepv1_a2d_10411",
            "--exp-name",
            "action_layout",
            "--model.action-dim",
            "4",
            "--data.state-idx",
            "0",
            "1",
            "2",
            "3",
            "--data.action-arm-idx",
            "26",
            "27",
            "--data.action-hand-idx",
            "0",
            "1",
        ],
    )

    overridden = config.cli()

    assert overridden.model.action_dim == 4
    assert overridden.model.arm_indices == (0, 1)
    assert overridden.model.hand_indices == (2, 3)


def test_pisep_rejects_non_dexterous_data_config():
    dam = config.get_config("pisepv1_a2d_10411")
    with pytest.raises(ValueError, match="requires an A2D or Franka"):
        dataclasses.replace(dam, data=config.FakeDataConfig())


def test_pytorch_trainer_rejects_pisep_before_setting_up_devices():
    with pytest.raises(NotImplementedError, match="JAX"):
        train_pytorch.train_loop(config.get_config("pisepv1_a2d_10411"))
