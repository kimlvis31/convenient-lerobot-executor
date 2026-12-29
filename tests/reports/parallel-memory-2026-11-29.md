# Parallel evaluation memory verification — 2026-11-28–29

> Withdrawn as a parallelism-preserving optimization: this version disabled native per-environment parallel execution. Its memory/time measurements describe that changed behavior and are not evidence of preserving the original parallelism. The native-interface restoration supersedes it.

Development and commits were made in the external solid-state drive checkout. The server
validation checkout received the candidate only through GitHub and `git pull`.
The production server checkout was left at `ee572da` until verification passed.
The original LeRobot checkout, environments, weights and user outputs were preserved.

## Behavior

Standard LIBERO jobs with multiple tasks and multiple episode slots now default
to in-process vector environments. Four task threads and a batch of five per
task retain up to twenty live simulator slots, sharing model parameters and retaining
task-local policy state. Within each task, simulator stepping is synchronous;
this trades per-episode process parallelism for substantially lower memory.
Explicit `--eval.use_async_envs=true` retains the previous backend. Custom Hub
environments, config-file commands and other benchmark backends retain their
choices. Old saved commands receive the same default when executed.

Each completed task closes its environment before that worker starts another.
Recognized native evaluators spool observed-video frames to anonymous temporary
files, avoiding the episode-sized frame list and second stacked array. The
original encoder reads individual frames; predicted-video latent storage is
unchanged. Cancellation is checked between environment operations so interrupting
in-process task threads does not wait for complete episodes.

In-process LIBERO hard resets seed and use process-global NumPy random state.
Initial validation caught different camera observations when task resets raced.
Only child resets (including native automatic resets) now share a guard; normal
task stepping stays concurrent. The published product hooks matched the async
reference's complete observations, image hashes, rewards and termination flags
exactly for four tasks × two environments × four control steps, twice. Regression
checks verify reset exclusion, automatic resets, concurrent stepping and cleanup
after reset failures. No global NumPy or Torch functions are patched.

## Comparable real-model memory samples

The Linux test server had an RTX 5070 Ti (16,303 MiB reported graphics memory)
and 65,718,960 KiB of system RAM. We used the existing `lerobot` environment. The temporary
filesystem was on ext4. LeRobot revision:
`145cc7ea53e5864bd5efec4e9bb70ee799e47bd8` (installed version 0.6.2).
SmolVLA used the user's existing 1,000-step checkpoint from
`20261128T125553Z_smolvla_6aa5cc0b`, offline. Tests used actual rendered
LIBERO environments, CUDA inference and native video encoding.

| Four tasks, 30 control steps maximum | Baseline | Optimized |
| --- | ---: | ---: |
| Episode batch per task | 3 | 3 |
| Completed episodes / decoded videos | 12 / 12 | 12 / 12 |
| Peak sampled process-tree proportional memory, KiB | 24,653,974 | 7,519,825 |
| Same memory, decimal GB | 25.25 | 7.70 |
| Peak simulator child processes | 12 | 0 |
| Peak owned processes including launch/cleanup wrappers | 20 | 8 |
| Sampled invocation plus video-check time, seconds | 40.487 | 58.119 |
| Remaining owned processes | 0 | 0 |

This sample reduced proportional memory by **69.5%**. Its measured invocation
time increased by **43.5%**. These short, startup-heavy samples are not a general
throughput benchmark. Counts include validation-controller overhead; eight is
not the number of model instances. Memory uses sampled `/proc/*/smaps_rollup`
proportional totals, rather than summing shared resident pages repeatedly.

At the requested **four tasks × batch five**, the optimized run completed all
twenty episodes and twenty 30-frame videos, with peak sampled proportional
memory **9,083,768 KiB (9.30 decimal GB)** and no simulator child processes.
The baseline four-by-five run failed at its first inference with CUDA memory
exhaustion; its peak system/proportional memory was not retained, so no equal-size
memory reduction is claimed for that case. Neither comparison reproduces or
attributes the user's earlier approximately 63 GB total-system peak.

## Validation scope

Baseline source: `ee572da648e38b3d0272f251e50b333e33caac55`.
The final memory sample and guarded-environment parity checks used candidate
`502a6d3c67f612ce031ec78d0324bcf521be1b54`. Earlier compatibility checks used
`2aa03d1`. The final release adds this report without changing the verified runtime.

- Linux: 402 regression tests passed with no skips. Windows: 402 tests run,
  386 passed and 16 platform/dependency skips. Windows used isolated temporary
  NumPy/packaging test dependencies; installed environments were not changed.
- Full task inventory: four LIBERO suites, forty distinct tasks, five episodes
  per task, four task workers and batch five. All 200 two-step episodes and
  200 decoded videos completed. Peak sampled proportional memory was
  12,138,855 KiB (12.43 decimal GB), simulator child processes stayed at zero,
  and no owned process survived. This exercises task replacement and scene
  variation; it is not a full-horizon policy evaluation.
- Native video parity: given identical observed frames, original buffered and
  spooled inputs produced exactly identical decoded video pixels, including
  the native handling of odd image dimensions. Regression checks also cover
  concurrent task storage, encoder failures and cleanup after rollout errors.
- Repeated Ctrl+C after actual nonzero control progress with four tasks and
  batch five: exit 130, final status `interrupted`, 9.005 seconds from first
  signal to full cleanup, no tracked process remained. Task cancellation
  regressions also preserve the original task failure and custom signal handlers.
- Old saved command without an environment-mode argument: four tasks, batch
  five, twenty two-step episodes and twenty videos completed; the runtime
  reported automatic `--eval.use_async_envs=false`, with no simulator children
  or surviving owned processes.
- Explicit async override: two tasks and batch two completed four episodes
  and four videos with four simulator child processes, confirming the explicit
  choice was preserved. All owned processes were cleaned up.
- TinyVLA compatibility check: both baseline and candidate failed with the
  same `no kernel image is available` error. Its existing separate worker
  environment uses PyTorch `2.0.1+cu117`, whose compiled architectures end at
  `sm_86`; the current RTX 5070 Ti reports `sm_120`. This is a pre-existing
  environment/device incompatibility, not a successful TinyVLA inference
  validation. Both failed jobs cleaned up all owned processes. No environment
  upgrade or model/runtime installation was performed in this change.

The checks demonstrate execution, resource use and cleanup. They do not measure
task success rates or policy quality, and do not establish full-length episode
performance across all supported models and benchmarks.
