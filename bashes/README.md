# Dataset training launchers

From SG2Dex, pass the LeRobot dataset root on the command line and run one of:

```bash
HF_LEROBOT_HOME=/mnt/pfs/caimuhe/opensource_data_sg2dex/10411 \
  bash bashes/train_a2d_10411.sh

HF_LEROBOT_HOME=/mnt/pfs/caimuhe/opensource_data_sg2dex \
  bash bashes/train_franka_arrange_flowers.sh
```

Each launcher first runs `scripts.compute_norm_stats --skip-existing`, then the
standard `scripts.train`. Compatible existing bundles are validated and reused
without scanning the dataset. A failed computation or validation stops the
script. Training does not automatically overwrite an existing experiment.

| Launcher | Config | Dataset relative to `HF_LEROBOT_HOME` |
| --- | --- | --- |
| A2D 10411 | `pi05_a2d_10411` | `task_8647` |
| Franka arrange flowers | `pi05_franka_arrange_flowers` | `flower_v9_c` |

A2D selects state `[38:52, 0:12]`, arm actions `[26:40]`, and hand actions
`[0:12]`, matching the original 10411 config. Franka uses all 23 state dimensions
and 22 action dimensions. Both obtain prompts from the dataset task metadata.
No data conversion is performed.

Model and training settings are inherited from the existing Pi0.5 robot
templates: action dimension 32, horizon 50, batch size 1, 30,000 steps, 2 data
workers, FSDP 1, seed 42, and the public `pi05_base` checkpoint. The older
research scripts' 8-GPU, batch-128, custom step counts and DROID initialization
are not copied. The concrete configs only change the dataset contract.

Norm bundles (`norm_stats.json` plus `manifest.json`) default to
`assets/norms/<profile>/<repo-id>/<layout-fingerprint>/`, shared across configs
and experiments with the same normalized layout. Checkpoints are saved under
`checkpoints/<config>/<exp-name>/`. `EXP_NAME` defaults to `a2d_10411` or
`franka_arrange_flowers`. Paths are rooted in SG2Dex even when launched elsewhere.

## Python environment

A separate environment is recommended for reproducibility, but it is not
required to use the existing dependencies. The launchers select Python in this
order: explicit `PYTHON`, SG2Dex's `.venv/bin/python`, then the sibling
`dexpi/.venv/bin/python`. They prepend SG2Dex's `src`, client package, and repo
root to `PYTHONPATH` so both `openpi` and `openpi_client` come from this checkout.
Simply activating the old environment without setting these paths would keep
its editable installs pointing to dexpi.

To build an independent environment from the checked-in lockfile:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
```

To explicitly reuse the research environment:

```bash
PYTHON=../dexpi/.venv/bin/python bash bashes/train_franka_arrange_flowers.sh
```

This does not reinstall packages or repoint the research environment's editable
installs. For an import check using the same selection as the launchers:

```bash
source bashes/_common.sh
"$PYTHON" -c 'import openpi, openpi_client; print(openpi.__file__); print(openpi_client.__file__)'
```

## Overrides

Set `HF_LEROBOT_HOME` inline for every launch, `EXP_NAME` for a new run, or
`CUDA_VISIBLE_DEVICES` to choose GPUs. Training CLI arguments are passed through:

```bash
HF_LEROBOT_HOME=/mnt/pfs/caimuhe/opensource_data_sg2dex \
  EXP_NAME=flowers_smoke bash bashes/train_franka_arrange_flowers.sh \
  --num-train-steps 1 --no-wandb-enabled
```

Pass-through arguments apply to training only. Keep model and data layout settings
in the registered config so norm and training use identical transforms. Use
`NORM_ASSETS_DIR` and optional `NORM_ASSET_ID` to apply the same norm location
to both stages:

```bash
NORM_ASSETS_DIR=/path/to/shared/norms NORM_ASSET_ID=a2d_10411_full \
  bash bashes/train_a2d_10411.sh
```

Computation-only controls are `NORM_BATCH_SIZE` (32), `NORM_NUM_WORKERS` (2),
and optional `MAX_NORM_FRAMES`. Set `RECOMPUTE_NORM=1` to recompute a compatible
bundle; an incompatible bundle is rejected and needs a different asset ID.
None of these controls change the training batch size or workers.

To load existing plain JSON or intentionally bypass bundle validation, skip
the computation stage and pass the explicit training flag:

```bash
SKIP_NORM_COMPUTE=1 NORM_ASSETS_DIR=/path/to/shared/norms NORM_ASSET_ID=old_bundle \
  bash bashes/train_a2d_10411.sh --data.assets.skip-validation
```

The skip flag bypasses manifest/hash/layout/array checks, but still requires
a readable `norm_stats.json`; subsequent normalization can still fail for
incompatible arrays. It never disables normalization. Full CLI and checkpoint
behavior are described in [norm_assets.md](../docs/norm_assets.md).

WandB behavior follows the upstream default; use `WANDB_MODE=offline` or
`--no-wandb-enabled` when desired.
