# Native LeRobot interface restoration — 2026-11-29

The executor now launches the installed `lerobot-train` and `lerobot-eval`
with the displayed arguments. It leaves model loading, policy state, batch
inference, task scheduling, environment processes, resets and video storage
to LeRobot. The previous shared-process optimization is withdrawn: it reduced
environment parallelism and did not satisfy the requested constraint.

## Removed interventions

| Location | Removed behavior | Current boundary |
| --- | --- | --- |
| Adapter planning | Forced synchronous environments, inferred observation/camera remapping and model-specific training defaults | Construct visible native flags from selected settings; explicit extra flags pass through |
| Runtime activation | Automatic redirection through a native-runtime interceptor | Execute the selected command and unchanged argument tail in the selected environment |
| Native runtime | Loader/device staging, model/processor factories and dataset hooks | Legacy saved-command delegate only; no LeRobot function replacement |
| Parallel helper | Task-local policy/buffer copies, inference locking, reset locking, rollout/progress wrapping and environment close interception | Native `eval_policy_all` and vector-environment backend |
| Video/camera helpers | Recompiled evaluator frame storage, frame spooling and observation reuse | Native recording and encoder behavior |
| Checkpoint preparation | Automatic temporary conversion, reference substitution and revision-pinning patches | Preserve checkpoint references and revision flags for native handling |
| Split simulator preparation | Runtime factory/evaluator injection | Reuse compatible native installations; reject retired bridges before probing or provisioning |

Owned-process supervision, Ctrl+C cleanup, streaming logs, bounded failure-log
inspection, job settings, status files and result display remain interface
responsibilities. Explicit checkpoint/source preparation utilities and the
opt-in external TinyVLA integration are separate tools, not patches applied to
every native job. Existing LeRobot installations, environments and user assets
were preserved.

New commands omit `eval.use_async_envs` unless the user supplies it. Native
defaults therefore apply. Saved helper paths still work as plain native
delegates. No saved settings or commands are edited. An explicit `false` in a
saved command remains explicit; the interface does not secretly replace it
with `true`. No such explicit-false saved commands were found in the server's
production output tree during this audit.

## Actual native versus interface comparison

Verified runtime source: `ac0ec30436004254e1773dcc225761d6638f2753`.
LeRobot: existing 0.6.2 installation, revision
`145cc7ea53e5864bd5efec4e9bb70ee799e47bd8`. Hardware: RTX 5070 Ti,
16,303 MiB graphics memory, 65,718,960 KiB system memory.
SmolVLA used the existing 1,000-step checkpoint from
`20261128T125553Z_smolvla_6aa5cc0b`, with existing cached data/weights offline.
Both paths used seed 0, the same camera/control settings and the same policy
device. No native functions or source files were instrumented or replaced.

The direct control ran the installed `lerobot-eval` under Conda. The interface
ran that same command through its normal runner. Arguments were checked for
exact equality, including batch/task counts; only the per-run output directory
differed. Timing includes activation, loading, initialization, evaluation and
native recording, and excludes the audit's subsequent video decoding.
Memory is sampled process-tree proportional memory from `smaps_rollup`, not
an uncorrected sum of shared resident pages.

### Requested four tasks × batch five

Both paths created **20 simulator worker processes**. Both failed with the
same native CUDA out-of-memory class at inference, requesting another 16 MiB.
The direct run sampled 40,517,041 KiB proportional memory; the interface sampled
39,829,410 KiB. Neither completed the evaluation, so those failure samples are
not a successful speed comparison or evidence of memory savings. All owned
processes were cleaned up after both failures. This condition remains failed;
the interface does not lower the batch or disable parallelism to make it pass.

### Exact saved forty-task configuration

The production saved job `20261128T132557Z_smolvla_2d3bf641` was also read
without executing or editing its settings file: four LIBERO suites, all forty
tasks, five episodes per task, batch five, four parallel tasks, and the native
default episode lengths (`episode_length=0` in the interface, no native length
override). Both paths used that configuration unchanged apart from output paths.

Neither run completed within the audit's memory safety budget. The passive
validation controller interrupted only the owned job when system available
memory fell below 12 GiB; this limit is not implemented in the product.
Observed existing simulator-worker counts reached 30 for direct native and 35
for the interface, including workers still alive outside their active task's
execution. Sampled proportional process-tree memory reached 46,460,749 and
48,302,599 KiB. Minimum observed system available memory was 12,542,800 and
3,957,040 KiB respectively. These are incomplete, safety-interrupted runs;
their elapsed times are not a successful throughput comparison. No owned
process survived either interruption.

An initial direct-only attempt also hit the same safety floor. Its controller
did not retain peak samples, so it is excluded from quantitative comparisons.
The subsequent paired audit retained the safety-stop reason and samples.
The full saved workload's high memory use remains unresolved and is reproduced
by direct native execution; it is not hidden by switching environment modes or
patching native task/resource management in the interface.

### Separate four tasks × batch three comparison

This is a separate reference condition, not a replacement pass for four-by-five.
Tasks `libero_spatial/0..3`, three episodes per task, maximum 100 control steps,
were run three times per path, alternating the order in the second pair.
Every run completed 12 episodes, 12 decoded nonblack videos and 1,200 video
frames, with 12 simulator workers and no survivors.

| Metric | Direct native | Interface |
| --- | ---: | ---: |
| Invocation seconds, run 1 | 46.431 | 46.195 |
| Invocation seconds, run 2 | 46.221 | 47.430 |
| Invocation seconds, run 3 | 45.526 | 47.482 |
| Median invocation seconds | 46.221 | 47.430 |
| Median sampled proportional memory, decimal GB | 26.609 | 26.675 |
| Simulator worker count | 12 | 12 |

The interface's median invocation time was 2.6% higher in these samples.
Memory was at the native level, approximately 0.25% higher. Three runs are not
a general throughput guarantee. No large memory reduction is claimed while
preserving the native execution behavior.

A separate one-task, batch-one, four-step check completed through both paths
and produced exactly identical decoded video pixels. Repeated Ctrl+C after
nonzero native control progress with four tasks and batch three returned 130,
recorded `interrupted`, and left no owned process after approximately 2.31 s.

### Native training invocation

Both paths reused the existing local `lerobot/libero` data, episode 886, and
the same SmolVLA checkpoint with batch 48, seed 0 and two training updates.
The direct invocation completed in 28.896 s and the interface in 30.089 s.
Both saved the model and training state at step 2, with sampled proportional
memory 6,514,423 and 6,489,585 KiB, and the same sampled graphics-memory peak
of 10,329 MiB. No owned process survived.

The first interface training harness attempt incorrectly put audit logs inside
the native training output directory, causing an output-exists preflight error
before training. That attempt is excluded from the comparison. The corrected
harness uses the normal sibling log directory; no product or engine change
was made to accommodate the invalid attempt.

## Regression scope

Linux: 321 tests passed without skips. Windows: 300 passed and 21 platform or
dependency skips. Tests that required the retired engine mutations were removed
or replaced with checks for exact native argument forwarding, unchanged framework
functions, legacy saved-command delegation, checkpoint/reference preservation,
failure-before-provisioning and process ownership. The lower count is not a
claim that the previous 402 tests certified the intended architecture.

Model execution checks establish integration and resource behavior, not policy
quality. Earlier 27-model compatibility reports describe their dated runtime
interventions and do not certify all native-only combinations on this hardware.
