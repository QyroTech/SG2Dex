# A2D and Franka + LEAP profiles

Both profiles consume an existing LeRobot dataset and use the same
`scripts/train.py` entry point. They differ only in the dataset feature names,
camera count, and index contract. A2D uses `LeRobotA2DDataConfig`; Franka + LEAP
uses `LeRobotFrankaLeapDataConfig`. Each keeps its own repack and policy
transforms; there is no `--data.profile` switch.

## Shape contract

Let `H` be `model.action_horizon`, `D` be `model.action_dim` (the stage-one
Pi0.5 configs use `D=32`), and `B` be the batch size.

| stage | A2D | Franka + LEAP |
| --- | --- | --- |
| raw sample | images `(h,w,3)` or `(3,h,w)`, state `(...,30+)`, action `(H,26+)` | side image `(h,w,3)` or `(3,h,w)`, state `(...,23)`, action `(H,22)` |
| repack | `top_head/hand_left/hand_right → image_front/image_left/image_right`; state/action → `state/actions` | `side_camera_256 → image`; state/action → `state/actions` |
| state/action selection | state `[..., state_idx] → (...,|state_idx|)`; action `[..., action_arm_idx + action_hand_idx] → (H,26)` | state `[..., state_indices] → (...,|state_indices|)`; action remains `(H,22)` in `[6 arm,16 hand]` order |
| padding | action is padded to `(H,D)` before normalization; state is padded to `(...,D)` by the shared model transform after normalization | shared model transform pads state/action after normalization to `(...,D)` and `(H,D)` |
| normalization | `state/actions` keep the selected dimensions while applying standard `norm_stats.json` | same, using the standard `AssetsConfig`/`norm_stats.json` path |
| model input | images `(224,224,3)` × 3, state `(D)`, actions `(H,D)` | images `(224,224,3)` × 1 plus two zero wrist images masked false, state `(D)`, actions `(H,D)` |
| batched `Observation/Actions` | images `(B,224,224,3)`, state `(B,D)`, actions `(B,H,D)` | same |

On output, standard policy loading first unnormalizes and then applies the
profile output transform. A2D removes padding and applies the inverse of the
configured action gather, so a non-identity index order is restored to the raw
robot order. Franka + LEAP removes padding and returns the physical `(6 arm,
16 hand)` order. The profile tests use unique values in every dimension to
verify this round trip.

## Prompt behavior

Both profiles use two levels of prompt resolution:

1. The sample-level `prompt` from the LeRobot dataset is used first.
2. `default_prompt`, passed through `ModelTransformFactory`, is injected only
   when the common input does not already contain a `prompt` key.

This follows Aloha's `InjectDefaultPrompt` behavior: repack does not require
`prompt`, and an explicit sample prompt (including an empty string) takes
precedence over the default. Upstream LeRobot task-to-prompt conversion can be
enabled with `base_config.prompt_from_task` in a training config when needed.

If neither source is available, the existing `Prompt is required` error is
preserved. No repository-level `tasks.json`, task JSON, or current-working-
directory lookup is involved.

## Commands

Use the registered profile config with an existing LeRobot dataset and a norm
bundle. Both robots support shared, validated norm assets and parameter overrides
in `scripts.compute_norm_stats`; see [norm_assets.md](norm_assets.md).
For a single-card smoke run:

```bash
python -m scripts.train pi05_a2d --data.repo-id <lerobot-repo> \
  --data.assets.assets-dir <assets-root> --exp-name stage1-smoke \
  --batch-size 1 --num-train-steps 1 --no-wandb-enabled
```

For a dataset that does not provide a prompt, set the fallback directly:

```bash
python -m scripts.train pi05_a2d --data.repo-id <lerobot-repo> \
  --data.default-prompt "pick up the object" --exp-name <run-name> --batch-size 1
```

For Franka + LEAP use `pi05_franka_leaphand` (`pi05_franka_leap` is an alias).

## Open-loop evaluation

```bash
python -m scripts.open_loop_eval pi05_a2d \
  --repo-id <lerobot-repo> --checkpoint-dir <checkpoint-step-dir> \
  --default-prompt "pick up the object" --episodes 0,1 \
  --seed 0 --diffusion-steps 10 --stride 1 \
  --max-frames-per-episode 100 --output <metrics.json>
```

The checkpoint directory contains `params/`,
`assets/<asset-id>/norm_stats.json`, and its validated `manifest.json`.
The evaluator redirects DataConfig asset lookup to that checkpoint before
constructing transforms. Policy inputs, targets, and output unnormalization all
use its norm stats; local training assets do not affect evaluation. Missing
checkpoint norm assets fail instead of falling back to local files.
For an explicit shared asset alias pass `--asset-id <alias>`; for intentional
manifest/hash/layout validation bypass pass `--skip-norm-validation`. A missing
or unreadable norm JSON still fails.

Targets come from the same sample as predictions. Action chunks are truncated at
episode boundaries. Noise is keyed by seed and dataset frame index, so a shared
frame receives the same noise even when the episode selection changes.
`--max-frames-per-episode` caps the number of sampled frames after applying stride.
Use `--episodes "" --episode-count N` for deterministic random episode selection.

The evaluator reports overall, arm, and hand MAE, MSE, and mean L2 in physical
action units. A2D groups follow the restored raw action order; Franka groups use
the policy module's arm/hand dimensions. Output includes config, checkpoint,
dataset, norm source, seed, solver steps, frame controls, groups, and sample count.
These are open-loop action errors; they do not measure closed-loop success.

Internal closeout checks and remaining runtime validation are recorded in
`docs/stage1_validation.md`.
