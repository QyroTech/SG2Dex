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

| Attention pattern | Arm queries see | Hand queries see |
| --- | --- | --- |
| `arm_to_hand` (default) | Prefix and arm | Prefix, arm, and hand |
| `bidirectional` (DAM ablation) | Prefix, arm, and hand | Prefix, arm, and hand |

Prefix queries see the prefix in both patterns. Both variants use the same
parameter tree. The `*_attn_bidirectional` configs select DAM attention.

| Dataset | Main config | Attention ablation |
| --- | --- | --- |
| A2D 10411 | `pisepv1_a2d_10411` | `pisepv1_a2d_10411_attn_bidirectional` |
| Franka arrange flowers | `pisepv1_franka_arrange_flowers` | `pisepv1_franka_arrange_flowers_attn_bidirectional` |

With `HF_LEROBOT_HOME` pointing to the corresponding LeRobot root, use the
existing norm bundle for the matching robot and run the standard trainer.

```bash
HF_LEROBOT_HOME=/path/to/10411 \
  uv run scripts/train.py pisepv1_a2d_10411_attn_bidirectional \
  --exp-name dam-a2d --checkpoint-base-dir /path/on/pfs/checkpoints \
  --data.assets.assets-dir /path/on/pfs/norms --data.assets.asset-id a2d_10411
```

The weight loader reads a regular π0.5 checkpoint and initializes both input
projections from `action_in_proj` and both output projections from
`action_out_proj`. Each projection has independent weights after initialization.
A complete PiSep checkpoint initializes PiSep directly. Training resumes from
the full saved training state, including optimizer state, through `--resume`.

Serving and open-loop evaluation use the same entry points as π0.5. Pass the
matching PiSep config and checkpoint step directory. See the robot input
contracts and norm asset options in [robot_profiles.md](robot_profiles.md).

## Stage-two runtime validation

On one A100 80 GB, both bidirectional configs loaded the same local π0.5
base weights used in stage one. The four new projections matched their source
kernels and biases element for element. Both runs saved step 1, restored the
model and optimizer in a fresh process, ran step 2, and saved it. The runs
used the SG2Dex locked environment and an 8 GB Orbax I/O concurrency limit
per handler. Each step-2 norm bundle matched its training copy.

| Dataset | Loss at steps 0, 1, 2 | WebSocket action shape | Bidirectional MAE | Arm-to-hand MAE |
| --- | --- | --- | ---: | ---: |
| A2D 10411 | 0.7547, 0.4662, 0.8353 | `(50, 26)` | 0.44391 | 0.47965 |
| Franka arrange flowers | 0.8525, 1.2143, 0.6529 | `(50, 22)` | 0.22501 | 0.18643 |

Both MAE columns use the same bidirectionally trained checkpoint per dataset.
Only the attention pattern changes at inference. Each column covers the first
two frames of episodes 0 and 1, with seed 42 and ten diffusion steps.
The WebSocket requests used real observations and returned finite actions.

A separate CPU comparison ran the dexpi implementation at `5604f17` and
SG2Dex with the dummy backbone, identical initialization, non-contiguous
action indices, revised RoPE, and fixed inputs and noise. The attention gate
was set to 0.5 in both models so the two patterns produced distinct results.
Within each pattern, the per-timestep loss and two-step sampled actions
matched element for element across repositories.
