# Menu discovery and parallel dashboard — 2026-11-29

Verified runtime: `986722373f75a1b0f4e292424493c39d37eb4fe1`.

## New-job model menu

The model prompt previously waited for detailed catalogs from every discovered
Conda environment. It now reads literal policy registration names from installed
configuration files, including standard editable-install pointers. It does not
execute configuration files, executable `.pth` lines, model imports or simulator
imports. Names are cached in the current menu session. Detailed compatibility
checks remain after selection and during launch preparation; listing a name does
not mark a runtime ready. Manual names and external adapters remain supported.

One paired measurement on the test server covered the same five environments and
returned exactly the same 26 native policy names:

| New-job model-list path | Seconds |
| --- | ---: |
| Previous detailed discovery | 25.272 |
| File-based discovery | 0.924 |
| Cached file-based discovery in the same menu session | 0.000002 |

The file-based discovery interpreter imported none of `torch`, `lerobot`,
`mujoco` or `robosuite`. Timings cover reaching the model prompt; detailed
checks still take time later. This single measurement is not a general latency
guarantee. The final runtime's menu files match those used for the measurement.

## Parallel dashboard

- Four parallel task slots show four `[Episode]` rows, including waiting slots.
  A smaller known task inventory caps the row count; unknown inventory retains
  the configured count.
- Rows show `Task 1 | Batch 14`, with task-slot number before batch number.
  These are display slots, not inferred benchmark names or IDs. Native output
  does not supply a reliable name-to-row mapping; the user accepted generic
  numbering. Released slots can display later batches.
- Total percentage and remaining-time estimates include observed rollout-step
  fractions and retired batches. Rollouts have equal weight within a task so
  padded last batches do not inflate requested episodes. This is estimated
  work; the completed-episode counter still requires confirmed completion.
- Estimated percentage does not retreat and stays below 100% until result
  validation. Early termination, loading and video encoding affect predictions.
- One shared minimum 0.1-second gate updates total, episode rows and remaining
  time on incoming progress events, at most ten refreshes per second. Quiet
  output adds no polling thread. Final results refresh immediately; status-file
  writes retain their separate two-second throttle.

## Verification and scope

Linux: **341 tests passed without skips**. Windows: **320 passed, 21 platform
or dependency skips**. Ten additional tests cover static discovery, preservation
of readiness checks, four rendered Rich rows, stable slot reuse, in-flight total
percentage and time estimates, partial-batch weighting and the shared refresh
gate. Existing native argument/function-preservation and process-cleanup checks
remain in the full suite. Real captured parallel output and subprocess-pipe
replay remain covered; no new model evaluation was required for this interface
change.

Product changes were made on the external drive. Server validation received
the candidate through GitHub clone/pull. Native LeRobot functions, arguments,
model loading, scheduling, environment parallelism, checkpoints and user assets
were preserved. Deployment takes effect on the next manager invocation;
already-running jobs are not restarted or patched.
