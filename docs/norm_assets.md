# Shared normalization bundles

A2D and Franka + LEAP keep separate DataConfigs but share norm computation,
asset resolution, and validation. `norm_stats.json` holds mean/std/q01/q99 for
state and actions. `manifest.json` records the normalized layout, computation
provenance, array dimensions, and the SHA256 of the serialized stats.

## Compute once and reuse

With a Python environment selected as in the launchers:

```bash
source bashes/_common.sh

HF_LEROBOT_HOME=/mnt/pfs/caimuhe/opensource_data_sg2dex/10411 \
  "$PYTHON" -m scripts.compute_norm_stats pi05_a2d_10411 \
  --data.assets.assets-dir "$SG2DEX_ROOT/assets/norms" \
  --data.assets.asset-id a2d_10411_full \
  --batch-size 32 --num-workers 2 --skip-existing

HF_LEROBOT_HOME=/mnt/pfs/caimuhe/opensource_data_sg2dex/10411 \
  "$PYTHON" -m scripts.train pi05_a2d_10411 --exp-name run1 \
  --data.assets.assets-dir "$SG2DEX_ROOT/assets/norms" \
  --data.assets.asset-id a2d_10411_full
```

The compute CLI accepts the same registered config and nested overrides as
training, including `--data.repo-id`, `--data.state-idx` (A2D),
`--data.state-indices` (Franka), `--data.action-arm-idx`,
`--data.action-hand-idx`, `--model.action-dim`, `--model.action-horizon`,
`--assets-base-dir`, and `--data.assets.*`. Include every changed layout field
in the training invocation too, or put those defaults in a shared config.
No model weights are loaded to compute statistics.

Compute-only options:

| Option | Behavior |
| --- | --- |
| `--max-frames N` | Select a deterministic subset without replacement, at most N source frames for LeRobot |
| `--drop-last` | Drop the last incomplete batch; default retains it for LeRobot |
| `--skip-existing` | Strictly validate and reuse a compatible existing bundle before loading the dataset |
| `--batch-size`, `--num-workers` | Override compute batching/workers independently from a later training invocation |

At least two source frames must remain. Partial LeRobot batches are included by
default, even when the dataset is smaller than the batch size. Action statistics
aggregate the selected frames' action chunks, so a source-frame budget is not a
count of individual action timesteps. Norm generation supports local output
directories; remote asset roots may be used for loading.

LeRobot norm computation reads the proprioception/action rows and their action
chunks without decoding camera videos. Tiny image placeholders keep the same
profile transform path, while only transformed `state` and `actions` enter the
statistics. This avoids allocating full-resolution multi-camera batches; tests
cover both A2D and Franka transform equivalence.

The old CLI form `--config-name pi05_a2d_10411` remains accepted and can also be
combined with nested overrides. Existing compatible bundles can be recomputed
by omitting `--skip-existing`; incompatible or incomplete bundles are rejected
instead of overwritten.

## Asset paths

With no overrides, a robot config uses:

```text
<assets_base_dir>/norms/<profile>/<repo_id>/<layout-fingerprint>/
  norm_stats.json
  manifest.json
```

An explicit `--data.assets.assets-dir <root>` replaces the root before the
asset ID. An explicit `--data.assets.asset-id <alias>` replaces the entire
`<profile>/<repo_id>/<fingerprint>` suffix. Compute and loading use the same
resolver. Neither config name nor exp name enters this shared path.

The fingerprint binds profile, repo ID, optional A2D collection `dataset_id`, selected state/action indices and their
order, arm/hand partition, action source keys, effective action stats dimension,
padding/selection semantics, and normalization mode. Model type, model horizon,
batch size, and config name are provenance rather than compatibility keys.
Different models and horizons may intentionally use the same fixed statistics;
changing a horizon does not silently regenerate an existing bundle. To obtain
new statistics for a new sampling protocol, recompute or use a new asset alias.

A2D statistics use the selected state size and padded action dimension. Franka
statistics use the selected state size and the unpadded 22D action vector.
Changing an index order or effective stats dimension changes the default ID.

## Strict loading and explicit bypass

Dexterous training checks the bundle schema (currently v3), exact layout,
fingerprint, hash, state/actions keys, array shapes, finite values, nonnegative
std, quantile ordering, and computation metadata. A config/experiment name
difference alone is permitted. Non-dexterous upstream profiles retain standard
JSON loading.

To intentionally use an older/plain bundle or bypass compatibility checks:

```bash
"$PYTHON" -m scripts.train pi05_a2d_10411 --exp-name manual_run \
  --data.assets.assets-dir /path/to/norms --data.assets.asset-id old_bundle \
  --data.assets.skip-validation
```

This bypasses manifest, hash, layout and array sanity validation. It still loads
the norm JSON and still applies normalization; missing or unparseable JSON
fails. Shape or quantile errors can still surface in normalization. The flag
defaults to false and logs an explicit warning. `--skip-existing` always validates
strictly, even if the config has the bypass enabled; use the training command
directly (or `SKIP_NORM_COMPUTE=1` with a bash launcher) to use such a bundle.

The v3 layout schema generalizes the original dexpi A2D checker to both robots.
It does not claim compatibility with dexpi's old v2 manifests. Recompute a v3
bundle or explicitly opt out of validation when using older files.

## Checkpoints, serving, and evaluation

Training snapshots the active norm stats and validated manifest under
`<checkpoint-step>/assets/<asset-id>/`. Checkpoint inference builds transforms
without consulting external training assets, then loads and validates that
snapshot. Evaluation uses the same checkpoint stats for policy inputs, targets,
and output unnormalization. No fallback to training-local norms occurs.

Checkpoint CLI options for an explicit alias or bypass:

```bash
"$PYTHON" -m scripts.open_loop_eval pi05_a2d_10411 \
  --checkpoint-dir <checkpoint-step> --asset-id a2d_10411_full
# Add --skip-norm-validation only when intentionally bypassing bundle checks.

"$PYTHON" -m scripts.serve_policy policy:checkpoint \
  --policy.config pi05_a2d_10411 --policy.dir <checkpoint-step> \
  --policy.asset-id a2d_10411_full
# Add --policy.skip-norm-validation for an explicit bypass.
```

When training loads with validation skipped, it saves the active JSON without
claiming a validated manifest. Loading that checkpoint requires an explicit
bypass too. Resume still obtains its norm from the current training data config;
it does not automatically compare against or replace it with a checkpoint copy.

## Internal verification

The CPU regression run passed 86 tests across bundle validation, computation,
robot configuration, checkpoint/policy loading, evaluation, both robot policy
transforms, upstream Pi0 tests, and synthetic upstream data-loader tests. The
real-dataset loader test was excluded. After adding two further reuse
regressions, the computation and norm integration suites passed all 25 tests.
The two real-profile video-bypass regressions bring the covered total to 90
distinct checks. Ruff lint, formatting of the modified
norm/config/checkpoint/policy/evaluation modules, shell syntax, and launcher
command-flow checks passed. Existing JAX/Flax deprecation warnings remain.

Full real-data norm generation was additionally run on the two
`opensource_data_sg2dex` datasets with horizon 32, batch 128, six workers, and
all frames. The resulting A2D and Franka `norm_stats.json` files were byte-for-byte
identical to the corresponding dexpi artifacts. For each dataset, the first 100
shuffled training batches were also compared field by field without loading a
model. Franka matched exactly for every model input. A2D matched exactly for
images, masks, normalized state, and action chunks; prompt tokens differ by
design because SG2Dex preserves the LeRobot task prompt while dexpi forced its
separate `tasks.json` mapping. Full model training could not run under the
session's 15 GB host-memory limit because the 12 GB checkpoint is materialized
on the host before device transfer.
