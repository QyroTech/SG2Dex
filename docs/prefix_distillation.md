# SRD prefix distillation

The JAX PiSepV1DistillV1 student learns from a frozen π0.5 teacher. The
teacher cache stores clean prefix features for each LeRobot frame. On an
active distillation step the student runs its usual augmented flow objective,
then encodes the clean prefix from the same observations. Gradients from both
objectives update the student. On an inactive step only the flow objective runs.

| Dataset | Teacher data config | Student training config |
| --- | --- | --- |
| A2D 10411 | `pi05_a2d_10411` | `pisepv1_distill_a2d_10411` |
| Franka arrange flowers | `pi05_franka_arrange_flowers` | `pisepv1_distill_franka_arrange_flowers` |

Layer numbers 1 through 18 select the output after a complete transformer
block. Layer 19 selects the final normalized output. Use the same layer
selection and norm bundle for caching and training. Each cached row carries
the original index, episode, frame, task and timestamp. The loader matches
these fields before the robot transforms discard them. The loss masks padded
image and text tokens and checks that teacher and student token masks and
positions agree. The loader also checks the dataset ID and, when a norm
manifest is available, the norm digest. Regenerate the cache if the images,
prompts, tokenizer, transforms or teacher weights change in place.

An ordinary π0.5 checkpoint or a trained PiSepV1 checkpoint can initialize
the student. A PiSep checkpoint supplies the backbone and the four action
projections directly. The student inherits PiSep's sampling path. Serving
and open-loop evaluation need the saved student checkpoint, its norm assets,
and the corresponding student config. See [PiSepV1](pisepv1.md) and the
[robot data contracts](robot_profiles.md).

## Cache and train

Set `DATA_ROOT` to the parent of `10411/task_8647/` and `flower_v9_c/`.
For Franka, use `HF_LEROBOT_HOME="$DATA_ROOT"` with the Franka teacher and
student configs listed above. Point `NORM_ROOT`
at the existing norm bundles and set `NORM_ID` to the matching asset ID.
Use a separate sidecar directory per dataset.

```bash
HF_LEROBOT_HOME="$DATA_ROOT/10411" uv run python -m scripts.cache_pi05_prefix_hidden_states \
  --config-name pi05_a2d_10411 --teacher-params-path "$PI05_PARAMS" \
  --norm-assets-dir "$NORM_ROOT" --norm-asset-id "$NORM_ID" \
  --feature-layers 3 --output-dtype bfloat16 --storage-format memmap \
  --sidecar-dir "$SIDECAR"

HF_LEROBOT_HOME="$DATA_ROOT/10411" uv run python -m scripts.train pisepv1_distill_a2d_10411 \
  --exp-name srd-a2d --weight-loader.params-path "$PISEP_PARAMS" \
  --checkpoint-base-dir "$CHECKPOINT_ROOT" \
  --data.assets.assets-dir "$NORM_ROOT" --data.assets.asset-id "$NORM_ID" \
  --distillation.sidecar-dir "$SIDECAR" --distillation.feature-layers 3
```

The default objective adds 0.01 times the layer-3 masked mean squared error
to the mean flow loss. `--distillation.start-step`, `--distillation.end-step`
and `--distillation.interval` select whole optimizer steps. Cache all layers
needed by the student. The cache command also accepts `--dry-run` to check
the data and norm transforms before extracting the full dataset.

Choose `--distillation.alignment-mode unit_rms` to normalize each token vector
before matching, or `learned_rms` to learn per-channel gains for post-block
layers 1 through 18. The default is `raw`. Logs expose `flow_loss`,
`distill/raw_loss`, `distill/weighted_loss`, valid token counts and the
optimized `total_loss`. The usual `loss` series tracks flow loss for comparison
with DAM runs.

For an episode NPZ cache, use `--storage-format npz`. To inspect a layer's
storage precision and then convert that cache to BF16 memmaps, run

```bash
uv run python -m scripts.check_sidecar_precision --sidecar-path "$SIDECAR" --feature-layer 3
uv run python -m scripts.convert_prefix_sidecar_to_memmap --sidecar-dir "$SIDECAR" --output-dtype bfloat16
```

During conversion the original NPZ shards remain readable. If a conversion
stops before publishing its memmap manifest, rerun the converter with
`--overwrite` to replace the partially published arrays.
