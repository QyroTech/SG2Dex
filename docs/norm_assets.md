# Shared normalization bundles

A2D and Franka + LEAP keep separate DataConfigs but share norm computation,
asset resolution, and validation. `norm_stats.json` holds mean/std/q01/q99 for
state and actions. `manifest.json` records the normalized layout, computation
provenance, array dimensions, and the SHA256 of the serialized stats.

## Compute once and reuse

For A2D 10411, set `DATA_ROOT` to the directory containing `10411/task_8647/`.
Run both commands from the same checkout to compute and reuse the bundle.

```bash
source bashes/_common.sh

HF_LEROBOT_HOME="$DATA_ROOT/10411" \
  "$PYTHON" -m scripts.compute_norm_stats pi05_a2d_10411 \
  --data.assets.assets-dir "$SG2DEX_ROOT/assets/norms" \
  --data.assets.asset-id a2d_10411_full \
  --batch-size 32 --num-workers 2 --skip-existing

HF_LEROBOT_HOME="$DATA_ROOT/10411" \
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
statistics. Both profiles use their training state and action transforms.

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
HF_LEROBOT_HOME="$DATA_ROOT/10411" "$PYTHON" -m scripts.train pi05_a2d_10411 --exp-name manual_run \
  --data.assets.assets-dir /path/to/norms --data.assets.asset-id old_bundle \
  --data.assets.skip-validation
```

This bypasses manifest, hash, layout and array sanity validation. It still loads
the norm JSON and still applies normalization; missing or unparseable JSON
fails. Shape or quantile errors can still surface in normalization. The flag
defaults to false and logs an explicit warning. `--skip-existing` always validates
strictly, even if the config has the bypass enabled; use the training command
directly (or `SKIP_NORM_COMPUTE=1` with a bash launcher) to use such a bundle.

Both robots use the v3 layout schema. For an older manifest, recompute the
bundle or use the explicit validation bypass.

## Checkpoints, serving, and evaluation

Training snapshots the active norm stats and validated manifest under
`<checkpoint-step>/assets/<asset-id>/`. Checkpoint inference builds transforms
without consulting external training assets, then loads and validates that
snapshot. Evaluation uses the same checkpoint stats for policy inputs, targets,
and output unnormalization. No fallback to training-local norms occurs.

Set `CHECKPOINT_STEP` to the saved step directory. Pass the same asset ID
to evaluation and serving.

```bash
HF_LEROBOT_HOME="$DATA_ROOT/10411" "$PYTHON" -m scripts.open_loop_eval pi05_a2d_10411 \
  --checkpoint-dir "$CHECKPOINT_STEP" --asset-id a2d_10411_full
# Add --skip-norm-validation only when intentionally bypassing bundle checks.

"$PYTHON" -m scripts.serve_policy policy:checkpoint \
  --policy.config pi05_a2d_10411 --policy.dir "$CHECKPOINT_STEP" \
  --policy.asset-id a2d_10411_full
# Add --policy.skip-norm-validation for an explicit bypass.
```

When training loads with validation skipped, it saves the active JSON without
claiming a validated manifest. Loading that checkpoint requires an explicit
bypass too. Resume still obtains its norm from the current training data config;
it does not automatically compare against or replace it with a checkpoint copy.
