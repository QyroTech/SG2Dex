# PiSepV1 and DAM attention

PiSepV1 is the JAX dual-action-stream extension of π0.5. It uses the same
image and text prefix and the same action expert. Separate arm and hand
projections embed two copies of the action horizon and read out the two streams.
The A2D and Franka + LEAP DataConfigs define which model-space action positions
each stream owns. Unused model-space positions are excluded from the loss and
are zero in sampled actions.

For batch size `B`, action horizon `H`, action dimension `D`, and expert width
`W`, the `[B,H,D]` action chunk is masked to the arm and hand positions and
projected into two `[B,H,W]` streams. The suffix orders all `H` arm tokens
before the `H` hand tokens. Corresponding arm and hand timesteps share the
same RoPE position, immediately after the valid prefix positions. Cached
sampling uses the same suffix positions and visibility as training.

On `ablation/dam-bidirectional`, arm and hand queries attend to the prefix
and to every action token in both streams. Prefix queries attend only to the
prefix. PiSepV1 and its SRD student use this mask in training and sampling.
The `public-release` branch runs the asymmetric baseline.

Use the experiment configs below to give the ablation its own checkpoint
directory. The usual PiSepV1 names also run bidirectional attention on this
branch. Use the training branch when serving or evaluating a checkpoint;
the parameter shapes are identical for both attention patterns.

| Dataset | Ablation training and evaluation config |
| --- | --- |
| A2D 10411 | `pisepv1_a2d_10411_attn_bidirectional` |
| Franka arrange flowers | `pisepv1_franka_arrange_flowers_attn_bidirectional` |

For A2D 10411, set `DATA_ROOT` to the directory containing `10411/task_8647/`,
`NORM_ROOT` to the directory containing the `a2d_10411` norm bundle, and
`CHECKPOINT_ROOT` to the output directory.

```bash
HF_LEROBOT_HOME="$DATA_ROOT/10411" \
  uv run scripts/train.py pisepv1_a2d_10411_attn_bidirectional \
  --exp-name dam-a2d-bidirectional --checkpoint-base-dir "$CHECKPOINT_ROOT" \
  --data.assets.assets-dir "$NORM_ROOT" --data.assets.asset-id a2d_10411
```

The weight loader reads a regular π0.5 checkpoint and initializes both input
projections from `action_in_proj` and both output projections from
`action_out_proj`. Each projection has independent weights after initialization.
A complete PiSep checkpoint initializes PiSep directly. Training resumes from
the full saved training state, including optimizer state, through `--resume`.

Serving and open-loop evaluation use the same entry points as π0.5. Pass the
matching PiSep config and checkpoint step directory. See the robot input
contracts and norm asset options in [robot_profiles.md](robot_profiles.md).
