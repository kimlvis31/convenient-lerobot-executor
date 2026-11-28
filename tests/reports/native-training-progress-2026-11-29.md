# Native Training progress — 2026-11-29

Verified runtime: `680f71bbf5d3e243204a155c4016d96dd356f09c`.

Training completion previously followed periodic `step:` logs, even though
native LeRobot already emitted a more frequent `Training` progress bar. The
interface now reads the bar's exact iteration count and updates completion and
remaining-time estimates through the existing shared minimum 0.1-second gate
(at most ten refreshes per second). Updates follow incoming output; no polling
thread, inferred intermediate steps or increased producer output is added.

For resumed runs, native bars that count only remaining iterations are offset
by the checkpoint's starting step. Absolute-count bars are also accepted.
Unrelated/wrong-total bars are ignored. Once a valid native bar appears, its
counts take precedence over abbreviated periodic metrics; legacy step and
checkpoint logs remain supported. Duplicate redraws do not add work.

Native progress is consumed by the custom gauge instead of being duplicated in
verbose messages. The original output, including terminal controls, remains in
the raw training log. Completion still waits for normal result validation.

## Verification

- Linux candidate: **349 tests passed, no skips**.
- Windows: **328 passed, 21 platform/dependency skips**.
- Eight added tests cover fresh training at batch 1 and 48, counts below a
  50-step logging interval, resumed remaining/absolute bars, invalid totals,
  duplicate redraws, abbreviated metrics, raw subprocess-pipe output, legacy
  logs, remaining-time updates and the shared 0.1-second refresh gate.
- Resume example: checkpoint step 750 plus native `25/250` displays `775/1000`;
  an absolute `775/1000` bar produces the same count.
- Existing actual EVO1 training output contained 421 native bar snapshots
  through step 420, with `--log_freq=50` in its saved command. Replay followed
  every reported step, including 412 non-multiples of fifty, and ended at the
  same 420 as the last native bar. This was read-only replay, not a new model run.
- Command tests retain `--log_freq=50` and the selected batch. The adapter,
  manager, activation, native dispatcher and process-lifecycle files are
  unchanged from `27d4589214e996f35e4eb441a3d54d304afd8e84`.

Product edits were made on the external drive. Server validation received the
candidate through GitHub. Logging frequency, training arguments, model code,
data, checkpoint handling and native LeRobot were preserved. Existing jobs
are not restarted or patched; the fix applies to the next manager invocation.
Video/performance-option work remains on hold as requested.
