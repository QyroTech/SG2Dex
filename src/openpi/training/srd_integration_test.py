import dataclasses
import sys

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import model as model_lib
from openpi.training import config
from openpi.training import data_loader
from openpi.training import utils
from scripts import train


@pytest.mark.parametrize("dataset", ["a2d_10411", "franka_arrange_flowers"])
def test_srd_keeps_dam_data_contract(dataset):
    dam = config.get_config(f"pisepv1_{dataset}")
    student = config.get_config(f"pisepv1_distill_{dataset}")

    assert (student.data, student.weight_loader) == (dam.data, dam.weight_loader)
    assert student.data.norm_asset_id(student.model) == dam.data.norm_asset_id(dam.model)
    assert student.model.arm_indices == dam.model.arm_indices
    assert student.model.hand_indices == dam.model.hand_indices
    assert student.distillation.feature_layers == (3,)
    with pytest.raises(ValueError, match="selected together"):
        dataclasses.replace(student, distillation=None)
    with pytest.raises(ValueError, match="selected together"):
        dataclasses.replace(dam, distillation=student.distillation)


def test_srd_cli_layer_override(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "pisepv1_distill_a2d_10411",
            "--exp-name",
            "smoke",
            "--distillation.sidecar-dir",
            "cache",
            "--distillation.feature-layers",
            "1",
            "19",
        ],
    )
    distillation = config.cli().distillation
    assert str(distillation.sidecar_dir) == "cache"
    assert distillation.feature_layers == (1, 19)


def test_sidecar_joins_before_profile_transform_discards_metadata():
    class Dataset:
        def __getitem__(self, index):
            assert index == 2
            return {"frame_index": 21, "observation.state": np.array([123])}

    class Sidecar:
        def get_aligned(self, raw):
            return {"frame_index": raw["frame_index"]}

    def repack(sample):
        return {"state": sample["observation.state"]}

    result = data_loader.TransformedDataset(Dataset(), [repack], sidecar=Sidecar())[2]
    assert result["teacher_features"]["frame_index"] == 21
    np.testing.assert_array_equal(result["state"], [123])


def test_train_step_differentiates_clean_feature_objective_only_when_scheduled():
    class Probe(nnx.Module):
        def __init__(self):
            self.weight = nnx.Param(jnp.ones((1, 1)))

        def compute_loss(self, rng, observation, actions, *, train):
            assert train
            return jnp.square(self.weight.value - 1)

        def extract_prefix_features(self, observation, *, feature_layers):
            assert feature_layers == (3,)
            hidden = (observation.state @ self.weight.value)[:, None, :]
            return {3: {"hidden": hidden, "mask": jnp.ones((1, 1), bool), "position": jnp.zeros((1, 1), int)}}

    cfg = config.get_config("pisepv1_distill_a2d_10411")
    graph, params = nnx.split(Probe())
    tx = optax.sgd(0.1)
    state = utils.TrainState(
        step=jnp.array(0), params=params, model_def=graph, tx=tx, opt_state=tx.init(params), ema_decay=None
    )
    obs = model_lib.Observation(images={}, image_masks={}, state=jnp.array([[2.0]]))
    teacher = {3: {"hidden": jnp.zeros((1, 1, 1)), "mask": jnp.ones((1, 1), bool), "position": jnp.zeros((1, 1), int)}}
    batch = (obs, jnp.zeros((1, 1, 1)), teacher)
    off, off_info = train.train_step(cfg, jax.random.key(0), state, batch, distill_enabled=False)
    on, on_info = train.train_step(cfg, jax.random.key(0), state, batch, distill_enabled=True)
    assert set(off_info) == set(on_info)
    np.testing.assert_array_equal(off.params["weight"].value, [[1.0]])
    np.testing.assert_allclose(on.params["weight"].value, [[0.992]])
    assert float(on_info["total_loss"]) == pytest.approx(0.04)
