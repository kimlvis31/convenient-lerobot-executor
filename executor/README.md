# LeRobot Executor

[Native interface restoration and verification](../tests/reports/native-interface-2026-11-29.md)

The interface forwards native arguments and manages jobs, logs and owned process cleanup. Batch inference, task scheduling, simulator processes, policy state, loading and video storage belong to LeRobot. It does not patch LeRobot functions or inject an unrequested environment mode. Older reports describe their dated implementations; the native-interface restoration report supersedes the withdrawn shared-process optimization.

On startup, the executor lists local training datasets, model weights, checkpoints with training state, results, and saved job settings. Choose training, evaluation, training followed by evaluation, or checkpoint resume. You can also reuse a previous job's settings.

The new-job model menu reads installed configuration declarations without importing model or simulator code. The list is cached for the current menu session. Names are discovery results, not readiness claims; detailed environment and dependency checks still run after selection and before launch. Manual model entry and external adapters remain available.

## Getting started

Follow the [setup guide](../README.md) to install LeRobot in a Conda environment and run the executor from the project checkout. Use a terminal with Python 3.10 or later and Conda.

```bash
python -B ~/convLexecutor/executor/manage.py --inventory
python -B ~/convLexecutor/executor/manage.py --dry-run
python -B ~/convLexecutor/executor/manage.py
```

`--inventory` shows the full list. The executor looks for training datasets in `datasets/` and its local LeRobot dataset cache, checkpoints and results in `outputs/`, and TinyVLA base weights in `externals/TinyVLA/models/`. The inventory checks for local model files and lists compatible Hugging Face model snapshots already on disk. Snapshots are labeled with their repository and revision. A model-only snapshot can be evaluated or used to initialize training. Resume requires saved training state.

`--dry-run` shows the commands and Conda environments selected by the settings. Use `--lerobot-root` for older relative input paths outside the managed directories. Use `--tinyvla-root` to override the bundled TinyVLA integration.

In a numbered menu, press Enter to select the row marked [Default]. In a text or numeric prompt, press Enter to use the value shown in [Default: ...]. Select a model number explicitly from the list labeled [LeRobot Native] or [External]. Native models come from the selected LeRobot environment and appear before external models. Model size labels show the parameter count of a representative checkpoint in millions or billions. Another checkpoint or policy configuration may have a different count. Policies without a verified count display [N/A]. For plain terminal output, set NO_COLOR=1. The evaluation menu lists LeRobot benchmarks and accepts an environment name manually. Select a LIBERO suite, all four standard suites, or enter a custom suite list. Native policies and TinyVLA accept separate evaluation batch and parallel-task counts on multi-task benchmarks. The batch size is capped at episodes per task. Where offered, Episode Length sets the maximum control steps per episode. Meta-World uses its simulator default. Enter 0 to use the benchmark default. The display separates status, questions, settings, progress, and completion. Other benchmarks may need their corresponding LeRobot environment dependencies.

`Parallel Evaluation Tasks` / `eval.parallel_tasks` selects how many distinct tasks run together; the default is 1. `Evaluation Batch Size` / `eval.batch` selects simultaneous episodes within each task. For example, `parallel_tasks=3` and `batch=2` can run six simulation episodes together when at least three tasks and two episodes per task are available. Actual concurrency is capped at the number of tasks returned by the benchmark, and progress uses that actual task inventory. The same setting works for native policies with LIBERO, LIBERO-plus, Meta-World, RoboMME, RoboTwin, RoboCasa, VLABench, and other installed environment plugins that provide multiple tasks. It also works after training and in imported queues. PushT and ALOHA expose one task per job and use `batch` for concurrent episodes.

**Policy Evaluation Options** discovers supported inference controls from the selected runtime's policy configuration. It offers action steps per prediction, sampler/denoising steps, data type, mixed precision and compilation controls when that model declares them. Defaults shown for a local policy come from its saved configuration. Finish without selecting a field to preserve it. Imported dictionaries use `eval.policy_options`, for example `{"n_action_steps": 16}` only for a model that declares that field. Additional native options remain available through `extra`. Choosing a longer action chunk changes prediction frequency and can change task behavior; the manager never makes that choice automatically.

Use **Add Another Job?** after configuring a job to build a queue interactively. The Questions section shows job numbers during manual setup and replaces the previous questions on interactive terminals. Enter **B** to go to the previous prompt. Settings shows all jobs before execution. Press Enter to accept the execution confirmation's default of **Y**.

The first menu includes **Delete all evaluation results** and **Delete all training results**. Each action shows its target folder and requires confirmation. Cleanup selects run directories inside `outputs/evaluation/` or `outputs/training/`, including their logs and training checkpoints. It skips active runs and redirected folders. Example assets live in `outputs/example/` and datasets live in `datasets/`.

Choose **N** at **Save Job Outputs?** or set `"save_outputs": False` in a Python job dictionary for temporary runs. Evaluation summaries and failure causes are printed before the temporary files are removed.

`Ctrl+C` stops the stage and its descendant processes before the manager returns. On Linux, each stage has a dedicated supervisor that adopts orphaned workers, including workers in separate sessions. It allows up to eight seconds for interruption, then requests termination and finally forces remaining workers to exit and reaps them. Windows uses a private kill-on-close Job Object that contains the launcher and its descendants. A launcher exiting early does not leave its workers running; repeated interrupts do not abandon cleanup. Other jobs are outside that ownership boundary. This also covers checkpoint conversion. A normal termination request follows the same cleanup path on POSIX systems, preserving existing custom signal handlers. Other POSIX platforms retain process-group interruption and do not have Linux's orphan adoption.

Native LeRobot jobs use an existing compatible Conda environment; dependency preparation remains an environment-management operation. Source benchmarks must be supported natively by the selected LeRobot environment/plugin. Removed split-simulator bridges fail before probing or provisioning. Installation alone is not evidence that a benchmark can run through the original native CLI.

The policy menu shows local checkpoints and the local Hugging Face cache. Settings displays the constructed arguments. User-selected policy fields, checkpoint paths and revision flags are forwarded to LeRobot. The interface does not convert checkpoints, replace loaders/processors or enforce revisions through runtime patches. Native failures remain failures and Result links to the complete native log.

For new native training, **Training Scope** shows the component controls exposed by the selected policy. Supported policies can configure LoRA (Low-Rank Adaptation) rank, scale, target modules, and fully trained modules when starting from pretrained weights. MolmoAct2 exposes its own vision-language training mode and adapter parameters. Resume uses the checkpoint's training configuration. TinyVLA offers action-head training alone or action-head training with language-attention adapters. Set `train.lora` to `{"rank": 16, "alpha": 16, "dropout": 0.0}` to select the latter; omit it or use `None` for action-head training alone. Other TinyVLA backbone weights remain frozen.

## Import a job queue

Select **Import a job queue script** to list job queue and settings files in the project `scripts/` directory. In [example_script.py](../scripts/example_script.py), `JOBS` is an ordered list of job dictionaries. The interactive prompts fill the same fields. Specify `adapter`, `model`, and at least one of `train` or `eval` for each job. Include both stages in a single dictionary to evaluate the checkpoint produced by training.

The example contains five TinyVLA jobs: batched evaluation of the base model across two parallel tasks, checkpoint evaluation, reset training followed by evaluation, continuation from saved weights with a new optimizer, and exact resume from step 2. The preparation script writes the demonstration and its split under `datasets/example/libero/`, and the checkpoints under `outputs/example/`. Copy or remove individual dictionaries to select the scenarios you want to run.

```bash
python -B ~/convLexecutor/executor/manage.py --queue ~/convLexecutor/scripts/example_script.py --dry-run
python -B ~/convLexecutor/executor/manage.py --queue ~/convLexecutor/scripts/example_script.py
```

The executor reads literal settings from the file and runs jobs in order. If a job fails, the queue stops and the executor retains the scripts and logs of jobs that started. For one job, use a `SETTINGS` dictionary or `--settings`. Relative dataset and checkpoint paths are resolved from the convLexecutor checkout. See [the per-model formats](../scripts/) for independent training and evaluation jobs. Review placeholders and select the jobs you want before running the queue.

## Model and environment selection

Use `"adapter": "native"` for a built-in LeRobot policy. Set `model` to the policy name, such as `"smolvla"`. Native training and evaluation use `lerobot-train` and `lerobot-eval`. TinyVLA trains its action head, optionally with language-attention adapters, in a separate Conda environment and uses LeRobot for evaluation.

The default environments are `lerobot` and `tinyvla_infer`. If only `lerobot_tinyvla` is available for the TinyVLA model, the executor selects it. Use `--env-map` to map models to specific environments.

```json
{
  "native": "lerobot",
  "tinyvla": "tinyvla_infer",
  "smolvla": "lerobot_smolvla"
}
```

Use `--name=value` for additional LeRobot options. For example, set a camera mapping with `--env.camera_name_mapping='{"agentview_image":"camera1","robot0_eye_in_hand_image":"camera2"}'`. When reproducing an evaluation, check the task IDs, action steps, camera mapping, control mode, resolution, maximum episode length, and random seed.

## Results and resume

The Execution section shows each numbered job's (Status) and (Result) before moving to the next job. Evaluation results include overall and per-suite success rates, total evaluation time, average time per episode, and the result path.

After you confirm the settings, the executor generates and runs one script per job.

| Path | Contents |
| --- | --- |
| `outputs/{training,evaluation}/<run-name>/executor/run.py` | The script that ran, including job settings, commands, and environment details |
| `outputs/{training,evaluation}/<run-name>/executor/script.py` | The effective settings for that job, saved as a reusable `JOBS` list |
| `outputs/{training,evaluation}/<run-name>/executor/status.json` | Start and end times, duration, and status for the job and its stages |
| `outputs/{training,evaluation}/<run-name>/executor/{train,eval}.log` | Console output for each stage that ran |
| `outputs/training/<run-name>/` | Checkpoints, training results, and the saved dataset split where applicable |
| `outputs/evaluation/<run-name>/` | Evaluation results and videos saved by LeRobot |

With Rich installed, evaluation displays an episode row per concurrent task slot, including waiting slots. Four parallel tasks therefore show four episode rows, capped by the actual task count. Each row shows steps elapsed and the environment's step limit, followed by `Task 1 | Batch 14`. Task numbers are stable display slots, not benchmark task names or IDs. Finished batches release their slot; a new batch has a new number and may start at a lower percentage. Episodes can end before the step limit. Unidentified plain parallel lines are not assigned invented task identities. Install Rich with `python -m pip install rich` in the executor's environment if needed. Redirected output uses plain total-status lines.

The status line shows overall completion, the current stage's completed and total units, and the estimated time remaining in hours, minutes, and seconds. Training counts iterations: batch 12 still advances one step per iteration. Sequential evaluation counts reported batches. Native parallel evaluation adds each task's requested episodes when its batch loop emits a confirmed final snapshot, including partial last batches. Duplicate redraws do not count twice. Cursor controls are read from the output pipe; no LeRobot functions or options are changed. Ambiguous output interleaved with unrelated messages is not guessed, so intermediate totals can lag; validated final result counts determine completion. Explicit aggregate counts from external adapters remain supported. Seconds Per Episode shows measured elapsed time per completed episode, including parallel episodes. The executor estimates the whole job when timings for remaining stages are available; otherwise it shows the current-stage estimate. The remaining duration includes days for 24 hours or more and shows N/A without a usable estimate.

Overall percentage and remaining-time estimates also use observed rollout step fractions and retired batches. Rollouts are weighted equally within each task so a padded last batch does not add extra requested episodes. This is estimated work progress: the completed-episode counter remains based on confirmed counts. The percentage never retreats and remains below 100% until results validate. Early endings, initialization and encoding can change the estimate. Every incoming progress event can refresh all gauges and the time estimate through one shared minimum 0.1-second interval (at most ten refreshes per second); quiet output does not start an extra polling thread. Final results refresh immediately. Status-file writes remain throttled separately.

Training completion and remaining time also read the native `Training` progress bar through that same 0.1-second refresh gate. On resume, a bar that counts only remaining iterations is offset by the checkpoint's starting step; absolute-count bars are supported too. Once a valid native bar appears, its exact counts take precedence over abbreviated periodic metrics. Legacy step/checkpoint logs remain a fallback. This display change preserves the existing training command and logging frequency. Updates follow incoming native progress; it does not add polling or force the training process to emit more output.

Training and evaluation remaining-time estimates both use a span-100 exponential moving average (new-observation weight `2/101`) of measured seconds per progress unit. Training displays **Seconds Per Step** using an independent span-10 average (weight `2/11`) of the same observed seconds per iteration, or N/A before measurement. The faster display average does not feed the remaining-time estimate. Evaluation includes partial rollout work and retains **Seconds Per Episode** as its cumulative confirmed-episode metric. Repeated or retreating progress does not add samples. Spans describe progress-observation intervals, not dataset samples or fixed windows.

- Native resume uses LeRobot's `train_config.json` and `training_state/`. Select a checkpoint or a previous run and set a target step count greater than the saved step.
- TinyVLA exact resume uses the previous training state and job settings. It restores all configured trainable tensors, including any language-attention adapters, the optimizer, random state, and sampler position. Keep the same split, base model snapshot, trainer, batch, learning rate, seed, adapter settings, and planned total updates; exact resume continues an interrupted run toward its original target. Completed training exports a full model with adapter weights merged for evaluation, while `action_head.safetensors` contains only the action head. To initialize a new run from saved weights with a fresh optimizer, choose **Start training with existing action-head weights** under either **Training Continuation** job type. That route loads the exported full model, including previously merged changes, and creates new adapters only if requested.
- **Reuse settings from a previous run** and `--queue /path/to/script.py` create a new job using saved settings. You can also copy `script.py` into `scripts/` under a new name. Previous `run.py` and `settings.json` files are supported. To evaluate an existing model, select evaluation and specify its `pretrained_model` directory.

## Add another adapter

Extend `NativeAdapter` and give the class a unique `key` and a `label`. Return a `Stage` from `train()` and `evaluate(after_training)` with its environment, command, output directory, and expected files. Keep the module importable and register it with `--plugin module:Class`.

Adapters that reuse the base planners must extend `train_fields` and `eval_fields` for their own setting names. Unknown keys are rejected with a spelling hint instead of silently ignored. Native policy dataclass values belong in `policy_options`; other supported LeRobot arguments belong in `extra`. Validate adapter-specific values in the corresponding planner. Gaussian Actor cannot use the ordinary supervised training planner: its actor/learner training requires a separate launcher.

Optional native values such as `seed=None` are serialized as LeRobot's `null` value. TinyVLA's `eval.action_steps` is adapter-specific; for native policies, use `--policy.n_action_steps=<count>` in `eval.extra` when the selected policy supports that field.

The training-options menu includes declared loss controls, knowledge insulation, detach switches, diffusion training timesteps, and gradient checkpointing. Optional Boolean and numeric fields accept `null` for the policy's automatic/default behavior. Leave an option unselected to preserve the checkpoint's existing setting. MolmoAct2 uses its internal vision-language LoRA mode and exposes its bias and discrete-loss weighting choices; the executor does not stack a second outer adapter on that recipe.

Native jobs launch the installed `lerobot-train` or `lerobot-eval` with the displayed arguments. The executor does not replace policy, loader, processor, rollout, scheduler, reset or video functions. Legacy helper paths remain as plain native delegates for saved commands; explicit flags are preserved and absent flags use LeRobot defaults. Checkpoint references and revision flags are not converted or substituted.

Dependency preparation failures are saved under the job's `executor/` directory as `setup.log`, `status.json`, reusable `script.py`, and a retry `run.py`. The retry script does not imply a model stage ran. Managed Conda clones store a value-free `conda-meta/convlex-source` pointer. During confirmed preparation, older validated `convlex-source.json` pointers are migrated before re-cloning; preview and inventory do not migrate them. A pinned source can reuse an already compatible managed descendant with verified path provenance; other environments remain excluded. Partial final episode batches use the shared native evaluator wrapper to cap video saving at the requested episode count.

## Verification

Automated checks live in `tests/`, separately from the executor's runtime modules. Run them with `python -B -m unittest discover -s ~/convLexecutor/tests -t ~/convLexecutor -v`, or run `python -B -m unittest discover -v` from the project root. Keep machine-specific audit scripts, downloaded weights, and run artifacts outside the source checkout.
