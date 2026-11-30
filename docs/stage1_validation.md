# Stage-one internal closeout record

## 2026-11-30 runtime validation

On one A100 80 GB GPU, the JAX trainer loaded the local π0.5 initialization and
ran steps 0 and 1 on A2D 10411 and Franka arrange flowers at the registered
action horizon of 50. Both runs saved step 1, restored model and optimizer
state in a new process, ran step 2, and saved the final checkpoint. Training
reused the already verified full-data norms, and each final checkpoint's
norm JSON matched the training copy and its manifest hash.

| Profile | Step 0 loss | Step 1 loss | Resumed step 2 loss | Serving action shape | Open-loop overall MAE |
| --- | ---: | ---: | ---: | --- | ---: |
| A2D 10411 | 0.7045 | 0.5287 | 0.9110 | `(50, 26)` | 0.46199 |
| Franka arrange flowers | 0.4005 | 0.7032 | 0.3608 | `(50, 22)` | 0.17952 |

The standard policy factory and WebSocket server served one real sample from
each dataset with strict checkpoint norm validation. The evaluator ran twice
per checkpoint with seed 42, 10 sampling steps, and two frames each from
episodes 0 and 1. Both repeated JSON reports were byte-identical. The metrics
are for the four-sample open-loop smoke runs. The local PFS archive
`sg2dex_stage1_20261130.5YGnLM` contains logs, reports and the final checkpoints.

Orbax's default save concurrency triggered a host OOM under the 100 GiB session
limit. The successful runs used an experiment-local wrapper with an 8 GB I/O
concurrency limit per handler and used the existing research virtual environment
with SG2Dex source first on `PYTHONPATH`. Full parameter training and EMA
remained enabled. The runtime smoke used local base weights.

The real-data run found that the prompt transform wrapper hid LeRobot's episode
index from the evaluator, causing an initial scan of all video frames. The
evaluator now reads metadata through that wrapper. The final CPU regression run
passed 87 tests, including a test that rejects any sample read while resolving
episode boundaries. Ruff lint and format checks passed for the evaluator files.

## 2026-10-30 code closeout

Date: 2026-10-30. Branch: `public-release`. Upstream baseline:
`Physical-Intelligence/openpi@981483dca0fd9acba698fea00aa6e52d56a66c58`.

This record describes the original stage-one closeout before the subsequent
norm revision. The owner has since requested parameter-overridable norm
computation, shared norm bundles, strict dexterous loading, and an explicit
validation bypass. Those changes supersede the norm exclusion and upstream byte
comparisons below for compute_norm, serve, data loader, checkpoint, and policy
factory files. Current behavior is documented in [norm_assets.md](norm_assets.md).

The code closeout retains separate A2D and Franka + LEAP DataConfigs and policy
transforms with shared tool entry points. Prompt handling follows Aloha:
optional sample prompt, then configured default, then the upstream missing-prompt
error. Evaluation uses checkpoint norm stats for the complete input/target/output
pipeline. Norm generation and its dataset configuration were excluded from this
closeout by the project owner.

This is an internal validation record, not a completed release acceptance. Keep
the DEXPI tests during internal work; remove them and this internal record during
the stage-three public export according to the release plan.

## Completed checks

- 35 tests passed across A2D policy, Franka policy, robot profile pipelines, and
  the unchanged upstream `pi0_test.py`.
- 12 evaluator tests passed, for 47 passing tests across the five files.
- Profile fixtures exercise nonidentity state/action selection, padding,
  normalization, inverse output order, sample prompt priority, missing sample
  prompt fallback, task-derived prompt passthrough, and the upstream error when
  neither sample nor default provides a prompt.
- Evaluator fixtures write real checkpoint norm JSON and conflicting local norm
  JSON, run the real target transforms, and substitute a policy with known
  physical predictions. They verify checkpoint-only norms, same-sample target
  alignment, physical-unit errors, noncontiguous A2D output groups, boundary
  horizons, frame-stable noise across episode subsets, JSON serialization, and
  failure when checkpoint norms are missing despite available local norms.
- Frame controls, invalid options, duplicate episodes, nonfinite predictions,
  and overall/arm/hand MAE, MSE, and mean L2 have targeted coverage.
- Ruff lint and format checks, and `git diff --check`, pass.
- Byte comparison against the pinned upstream commit passes for norm, serve,
  train, Pi0/model, `pi0_test.py`, checkpoint/data/weight loaders, policy factory,
  `pyproject.toml`, and `uv.lock`.
- Independent read-only review found no material correctness issues.

## Validation environment and commands

The existing research virtual environment was reused with SG2Dex source paths
first on `PYTHONPATH`; no fresh locked install was claimed. Python 3.11.0rc1,
JAX/jaxlib 0.5.3, Flax 0.10.2, NumPy 1.26.4, Torch 2.7.1, pytest 8.3.5, and
Ruff 0.11.12. Model tests ran with `JAX_PLATFORMS=cpu`. Upstream model tests
emitted existing JAX/Flax deprecation warnings.

From the repository root, with the validation environment active:

```bash
PYTHONPATH=src:packages/openpi-client/src:. JAX_PLATFORMS=cpu \
  python -m pytest -q -p no:cacheprovider \
  src/openpi/policies/a2d_policy_test.py \
  src/openpi/policies/franka_leaphand_policy_test.py \
  src/openpi/training/robot_profiles_test.py \
  scripts/open_loop_eval_test.py \
  src/openpi/models/pi0_test.py
```

## Remaining acceptance work as of 2026-10-30

The environment cannot communicate with the NVIDIA driver. CPU fixtures do not
establish real-model training or serving behavior. The following remain pending:

- Real LeRobot samples from both robots and existing norm assets.
- Pi0.5 checkpoint loading, minimum training step, save/resume, and sampling.
- Standard serving requests using each robot's client input contract.
- Real-checkpoint open-loop runs and archived metrics for both datasets.
- A clean environment built from the pinned lockfile and an upstream runtime
  baseline (beyond the preserved upstream model tests).

Do not create the `stage-1-pi05-data` acceptance tag until that runtime evidence
is recorded. No migration commit or acceptance tag was created by this closeout.
