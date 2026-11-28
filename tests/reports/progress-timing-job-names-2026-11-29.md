# Progress timing and saved job names — 2026-11-29

Verified runtime: `060e60225f590d6c3764dfcb223d51565bcf52f0`.

Training and evaluation remaining-time estimates now use the same span-100
exponential moving average: new-observation weight `2/101`, previous weight
`99/101`. An observation is a measured interval with increasing progress,
not a dataset example or a fixed window of 100 items. Evaluation smooths its
partial rollout work rate; confirmed-count fallback uses the same weight.
Duplicate or retreating work does not add timing samples or discard waiting
time. The first measured interval seeds the estimate. Historical estimates
remain a fallback before live measurements, with the existing stage scope.

Training displays `Seconds Per Step` to three decimal places using that same
smoothed seconds-per-iteration rate, or `N/A` before measurement. Batch 12
still increments the iteration count by one. Evaluation's existing cumulative
`Seconds Per Episode` metric remains separate from its smoothed time estimate.
The shared minimum 0.1-second display interval, raw logs and status-save
throttling remain in place; no extra output producer or polling thread is added.

After choosing to save outputs, the final configuration question accepts an
optional job name. Blank or whitespace input keeps the automatic timestamp,
model and random suffix. Spaces and Unicode are supported. A name is one
portable filename component (up to 180 UTF-8 bytes); invalid characters,
reserved filenames and paths are rejected. Existing output names and names
already reserved by the queue receive `_2`, `_3`, etc. without overwriting.
`run_name` also works in imported job dictionaries. One training-and-evaluation
job uses the same name for both output folders and the native training job
name. Run history is ordered by time rather than lexicographic custom names.

## Verification

- Linux: **363 tests passed, no skips**.
- Windows: **342 passed, 21 platform/dependency skips**.
- Fourteen added tests cover the exact smoothing weight in both paths,
  duplicate observations, fallback timing, training-only speed display,
  optional names, validation/back navigation, queued collisions, preserved
  command flags and chronological history. Existing batch tests now include
  batch 12 alongside 1 and 48.
- Existing actual EVO1 output replay follows all 421 native bar updates through
  step 420. Replay timestamps are synthetic, so this is parsing/display
  validation, not a throughput measurement or a new model run.
- The installed native LeRobot training configuration parser accepts a name
  with spaces and Korean text, preserving batch 12, 1,000 steps and log
  frequency 50. Parsing creates no training outputs or model run.
- `adapters.py`, `runtime_activation.py`, `native_runtime.py`,
  `process_lifecycle.py` and `progress_output.py` match the previous deployment
  `1ca68272485aab4210355d137a93dede5857d623`. Native LeRobot remains clean at
  `145cc7ea53e5864bd5efec4e9bb70ee799e47bd8`.

Product edits and commits were made on the external SSD. Server validation
received the candidate through a GitHub clone; production receives the final
version with `git pull --ff-only`. Training arguments, logging frequency and
engine behavior are preserved, apart from the explicitly requested job name.
Existing jobs are not restarted or patched; changes apply to the next manager
invocation. Video/performance-option work remains on hold.
