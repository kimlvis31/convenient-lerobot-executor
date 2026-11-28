# Native parallel evaluation progress — 2026-11-29

Verified runtime commit: `0505a20f44acd95822c62c6baf51cb3f9d69dbde`.

## Failure and change

The restored native evaluator does not emit the old `[Eval progress]` aggregate
messages. The parallel progress parser still required them, leaving the displayed
total at zero. Native rollout lines also omit task names, so interleaved values
overwrote a single unnamed episode gauge.

The interface now preserves carriage returns and cursor controls in its output
pipe and log. A bounded output reader identifies native progress rows and the
retained final snapshot of each task's batch loop. Parallel totals add that
task's requested episode count once, including a partial last batch. The last
redraw and closing snapshot are not counted twice.

The episode gauge stays on one observed batch until it ends. Distinct `Batch`
labels identify display batches, not benchmark task IDs. Cleared rows remove
early-terminated rollouts; reused rows receive a new batch label. Switching to
a new label may start at a lower percentage. Unidentified plain parallel lines
are not represented as a single episode. External aggregate messages and
labelled rollout messages remain supported.

No evaluation options, model loading, scheduling, environment mode, framework
functions, checkpoints or process-cleanup policy were changed. The update only
reads output and displays progress. Already-running managers retain their loaded
reader; the fix takes effect on the next invocation without stopping current jobs.

## Evidence

- A captured `tqdm 4.70.1` trace has eight tasks, four concurrent task threads,
  five requested episodes per task and batch three, with early-ending rollouts.
  Replay in one-character, seven-character and larger chunks counts exactly
  `5, 10, 15, 20, 25, 30, 35, 40` episodes. All sixteen rollout rows are retired,
  and the selected batch never decreases within the same label.
- CRLF streams, split line endings, repeated final redraws, row reuse, early
  termination, sequential partial batches and legacy external messages are
  covered. A real subprocess pipe verifies the normal runner integration and
  preservation of the controls emitted by the child.
- The existing actual SmolVLA job used four suites, forty tasks, three episodes
  per task, batch three and four parallel tasks. Its status stayed at `0/120`
  while the log advanced. A captured partial log replay identifies thirty-three
  unambiguous final task snapshots, advancing to `99/120`, with no regression
  within the same displayed batch. The historical log converted carriage returns
  to newlines; replay reconstructs them only at native bar/clear prefixes.
  This was an output replay, not another model run or an alteration of that job.
- Linux candidate: **331 tests passed, no skips**. Windows: **310 passed and
  21 platform/dependency skips**. Ten regression tests were added. The Linux
  candidate was cloned from GitHub; product edits occurred on the external drive.

## Limits

Progress is based on observable output. A warning interleaved with a final
snapshot can make its completion ambiguous; such a snapshot is not guessed.
The actual log contained one such case. Intermediate totals may therefore lag,
and parallel native totals advance at confirmed task-loop boundaries rather
than every environment step. Validated final result counts determine completion.
This change makes no claim about policy quality, memory savings or model speed.
