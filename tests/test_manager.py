import contextlib
from dataclasses import asdict
import io
import json
import re
import shlex
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from adapters import NativeAdapter, Stage, TinyVLAAdapter, load_adapters, read_json, training_flags
from inventory import Inventory, scan, show
from manage import (LeRobotEnvironments, prepare_job_environments, ask, choose_evaluation_environment, choose_policy,
                    choose, command_preview, component_scopes, configure_job, configure_policy_options, configure_training_scope,
                    delete_result_runs, eval_settings,
                    main, native_dataset, model_size, normalize_paths, number, plan,
                    settings_jobs, show_job_result, show_settings, wizard)
from manage import validate_model_training_fields
from questions import QuestionDisplay, QuestionHistory
from runner import (Progress, StageFailure, available_environments, evaluation_timing_key, execute, history, load_settings,
                    prepare_stage_checkpoint, progress_display, resolve_arguments, seconds, status_line)


class RenderedTerminal(io.StringIO):
    # Render the cursor-up and erase commands used by QuestionDisplay.
    def __init__(self):
        super().__init__()
        self.lines = [""]
        self.row = 0

    def isatty(self):
        return True

    def write(self, text):
        for chunk in re.split(r"(\x1b\[[0-?]*[ -/]*[@-~])", text):
            if move := re.fullmatch(r"\x1b\[(\d+)F", chunk):
                self.row = max(0, self.row - int(move[1]))
            elif chunk == "\x1b[J":
                self.lines[self.row:] = [""]
            elif not chunk.startswith("\x1b["):
                for char in chunk:
                    if char == "\n":
                        self.row += 1
                        if self.row == len(self.lines):
                            self.lines.append("")
                    elif char != "\r":
                        self.lines[self.row] += char
        return len(text)

    def screen(self):
        return "\n".join(self.lines)


class ModelTrainingFieldTests(unittest.TestCase):
    def test_imported_options_follow_the_selected_runtime_model_fields(self):
        catalog = {"policy_fields": {"fineart_vla": ["train_expert_only", "gradient_checkpointing"],
                                     "smolvla": ["train_expert_only", "train_state_proj"]}}
        train = {"policy_training": {"train_state_proj": True}}
        validate_model_training_fields("smolvla", train, catalog)
        with self.assertRaisesRegex(ValueError, "fineart_vla.*policy_training.*train_state_proj"):
            validate_model_training_fields("fineart_vla", train, catalog)
        validate_model_training_fields("fineart_vla", {"policy_options": {"gradient_checkpointing": True}}, catalog)
        with self.assertRaisesRegex(ValueError, "policy_options.*train_state_proj"):
            validate_model_training_fields("fineart_vla", {"policy_options": {"train_state_proj": True}}, catalog)

    def test_unavailable_catalog_defers_and_exact_resume_keeps_saved_configuration(self):
        train = {"policy_training": {"version_specific_field": True}}
        validate_model_training_fields("new_policy", train, {})
        validate_model_training_fields("new_policy", {**train, "resume": "checkpoint"},
                                       {"policy_fields": {"new_policy": []}})


class NativeOptionalArgumentTests(unittest.TestCase):
    def test_fineart_inherited_native_lora_is_available(self):
        arguments = training_flags({"pretrained": "team/fineart-checkpoint",
                                    "lora": {"rank": 2, "alpha": 2}}, "fineart_vla")
        self.assertIn("--peft.method_type=LORA", arguments)
        self.assertIn("--peft.r=2", arguments)

    def test_missing_checkpoint_setting_names_the_required_key_but_after_training_is_valid(self):
        evaluation = {"env": "libero", "tasks": ["libero_object"], "episodes": 1,
                      "batch": 1, "seed": 0, "device": "cpu"}
        native = NativeAdapter({"model": "act", "eval": evaluation}, "test", Path.cwd(),
                               None, {"native": "lerobot"})
        with self.assertRaisesRegex(ValueError, "Missing evaluation settings: policy"):
            native.evaluate(False)
        self.assertEqual(native.evaluate(True).name, "eval")
        self.assertNotIn("policy", TinyVLAAdapter.eval_required)
        self.assertNotIn("device", TinyVLAAdapter.eval_required)

    def test_native_evaluation_does_not_silently_ignore_the_external_action_setting(self):
        native = NativeAdapter({"model": "act", "eval": {"action_steps": 8}}, "test",
                               Path.cwd(), None, {"native": "lerobot"})
        with self.assertRaisesRegex(ValueError, "TinyVLA.*policy.n_action_steps"):
            native.evaluate(False)
        self.assertIn("action_steps", TinyVLAAdapter.eval_fields)

    def test_optional_seed_round_trips_through_the_native_evaluation_parser(self):
        try:
            import draccus
            from lerobot.configs.eval import EvalPipelineConfig
        except ImportError:
            self.skipTest("The native LeRobot parser is not installed in this test environment")
        from adapters import flag

        config = draccus.parse(EvalPipelineConfig, args=["--policy.type=act", "--policy.device=cpu",
                                                       "--env.type=pusht", flag("seed", None)])
        self.assertIsNone(config.seed)


FAKE_BACKEND = r'''
from pathlib import Path
import sys

args = sys.argv[1:]
if args[0] == 'python':
    output = Path(args[args.index('--output') + 1])
    model = output / 'pretrained_model'
    model.mkdir(parents=True)
    (model / 'model.safetensors').write_bytes(b'test')
    (model / 'action_head.safetensors').write_bytes(b'head')
    (output / 'checkpoints').mkdir()
    (output / 'checkpoints/training_state.pt').write_bytes(b'resume')
    (output / 'training_result.json').write_text('{"steps":8}')
    (output.parent / 'selection.json').write_text('{"train_episodes":[0]}')
    print('step:8/8 completed', flush=True)
    sys.exit(0)
output = Path(next(arg.split('=', 1)[1] for arg in args if arg.startswith('--output_dir=')))
if args[0] == 'lerobot-train':
    steps = int(next(arg.split('=', 1)[1] for arg in args if arg.startswith('--steps=')))
    if '--resume=true' in args:
        previous = Path(next(arg.split('=', 1)[1] for arg in args if arg.startswith('--config_path=')))
        assert (previous.parent.parent / 'training_state/training_step.json').is_file(), previous
    if '--save_checkpoint=false' in args:
        output.mkdir(parents=True)
        print(f'step:{steps} smoothed loss:0.2', flush=True)
        sys.exit(0)
    model = output / 'checkpoints/last/pretrained_model'
    model.mkdir(parents=True)
    (model / 'train_config.json').write_text('{"policy":{"type":"smolvla"}}')
    (model / 'config.json').write_text('{"type":"smolvla"}')
    (model / 'model.safetensors').write_bytes(b'fixture-model')
    state = model.parent / 'training_state'
    state.mkdir()
    (state / 'training_step.json').write_text('{"step":%d}' % steps)
    (state / 'rng_state.safetensors').write_bytes(b'fixture-rng')
    (state / 'optimizer_state.safetensors').write_bytes(b'fixture-optimizer')
    (state / 'optimizer_param_groups.json').write_text('{}')
    print('step:4 smoothed loss:0.2', flush=True)
    print(f'Checkpoint policy after step {steps}', flush=True)
elif args[0] == 'lerobot-eval':
    model = Path(next(arg.split('=', 1)[1] for arg in args
                      if arg.startswith(('--policy.path=', '--policy.model_path='))))
    assert model.is_dir(), model
    if '--seed=2' in args:
        raise ValueError('Temporary backend failed.')
    output.mkdir(parents=True, exist_ok=True)
    print('Stepping through eval batches: 0%|          | 0/2 [00:00<?, ?it/s]', flush=True)
    print('Stepping through eval batches: 100%|##########| 2/2 [00:00<00:00, 2it/s]', flush=True)
    if '--seed=0' in args:
        (output / 'eval_info.json').write_text('{"overall":{"pc_success":0}}')
        video = output / 'videos/test.mp4'
        video.parent.mkdir()
        video.write_bytes(b'test-video')
'''


def sample_settings():
    return {
        "adapter": "native", "model": "smolvla", "schema": 1,
        "train": {"steps": 8, "dataset": "example/dataset", "device": "cpu", "batch": 1,
                  "seed": 0, "save_freq": 4, "extra": []},
        "eval": {"env": "libero", "tasks": ["libero_object"], "task_ids": [1], "batch": 1,
                 "episodes": 2, "seed": 0, "device": "cpu", "control": "relative", "size": 256},
    }


class ManagerTests(unittest.TestCase):
    def test_environment_setup_failure_keeps_retry_settings_and_hides_conda_environment_dump(self):
        from manage import record_preparation_failure
        from datetime import datetime, timezone
        error = RuntimeError("Traceback:\nValueError: broken package record\n\nenvironment variables:\n"
                             "HF_TOKEN=dummy-private-value\n")
        run = self.root / "outputs/evaluation/setup-failed/executor"
        settings = sample_settings()
        failure = record_preparation_failure(error, settings, run, self.root, "conda",
                                             datetime.now(timezone.utc))
        self.assertIn("broken package record", failure.reason)
        self.assertNotIn("dummy-private-value", (run / "setup.log").read_text())
        self.assertEqual(load_settings(run / "script.py")["jobs"], [settings])
        self.assertEqual(load_settings(run / "run.py")["jobs"], [settings])
        state = json.loads((run / "status.json").read_text())
        self.assertEqual((state["status"], state["phase"], state["stages"]),
                         ("failed", "environment_setup", []))

    def test_imported_jobs_do_not_silently_ignore_misspelled_fields(self):
        settings = sample_settings()
        settings["eval"]["parallel_task"] = 2
        with self.assertRaisesRegex(ValueError, "Did you mean parallel_tasks"):
            NativeAdapter(settings, "invalid", self.root, self.external, self.envs).evaluate(False)
        settings = sample_settings()
        settings["train"]["batch_size"] = 2
        with self.assertRaisesRegex(ValueError, "Unknown training setting"):
            NativeAdapter(settings, "invalid", self.root, self.external, self.envs).train()

    def test_gaussian_actor_requires_its_separate_training_launcher(self):
        settings = sample_settings()
        settings["model"] = "gaussian_actor"
        with self.assertRaisesRegex(ValueError, "separate reinforcement-learning"):
            NativeAdapter(settings, "invalid", self.root, self.external, self.envs).train()

    def test_gaussian_actor_wizard_explains_training_boundary_before_configuration(self):
        with patch("manage.choose_policy", return_value=("native", "gaussian_actor")), \
             patch("manage.choose", return_value="eval") as menu, \
             patch("manage.eval_settings", return_value=sample_settings()["eval"]), \
             patch("manage.confirm", return_value=True), patch("manage.ask", return_value=""), \
             contextlib.redirect_stdout(io.StringIO()) as screen:
            result = configure_job(load_adapters([]), Inventory(), self.root, {"gaussian_actor"},
                                   lambda model: self.fail("Unsupported training must not be configured"),
                                   lambda model, tiny: ("libero", "lerobot", False))
        self.assertEqual(menu.call_args.args[1], [("eval", "Evaluation")])
        self.assertNotIn("train", result)
        self.assertIn("separate reinforcement-learning", screen.getvalue())

    def test_tinyvla_rejects_unknown_training_fields_before_loading_weights(self):
        settings = sample_settings()
        settings.update(adapter="tinyvla", model="tinyvla")
        settings["train"]["batch_size"] = 2
        with self.assertRaisesRegex(ValueError, "Unknown training setting"):
            TinyVLAAdapter(settings, "invalid", self.root, self.external, self.envs).train()

    def test_imported_native_jobs_reject_invalid_training_batch_and_checkpoint_interval(self):
        for field in ("batch", "save_freq"):
            for value in (0, -1, True, 1.5, "2"):
                settings = sample_settings()
                settings["train"][field] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, "positive integer"
                ):
                    NativeAdapter(settings, "invalid", self.root, self.external, self.envs).train()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        hub_cache = patch.dict("os.environ", {"HF_HUB_CACHE": str(self.root / "hub"),
                                               "XDG_CONFIG_HOME": str(self.root / "config"),
                                               "CONVLEX_CUSTOM_POLICIES": ""})
        hub_cache.start()
        self.addCleanup(hub_cache.stop)
        self.logs = self.root / "executor/log"
        self.external = self.root / "externals/TinyVLA"
        self.envs = {"native": "lerobot", "tinyvla": "tinyvla_infer", "smolvla": "smolvla_env"}
        self.backend = self.root / "backend.py"
        self.backend.write_text(FAKE_BACKEND, encoding="utf-8")
        self.environment = {"python": sys.executable, "tinyvla_bridge": str(self.backend), "entrypoints": {
            name: {"source": str(self.backend), "launcher": str(self.backend)}
            for name in ("lerobot-train", "lerobot-eval")
        }}

    def test_train_eval_outputs_and_native_resume(self):
        settings = sample_settings()
        run = self.logs / "smolvla-run"
        adapter = NativeAdapter(settings, run.name, self.root, self.external, self.envs)
        text = io.StringIO()
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(text):
            execute([adapter.train(), adapter.evaluate(True)], settings, run, self.root, "fake", False)
        status = read_json(run / "status.json")
        self.assertEqual(status["status"], "completed")
        self.assertTrue(status["ended_at"] >= status["started_at"])
        self.assertGreater(status["seconds"], 0)
        self.assertIn(
            f"    • Evaluation · Model smolvla · Environment smolvla_env\n    • Run script: {run / 'run.py'}\n"
            f"    • Output directory: {adapter.eval_dir}\n    • [Total]",
            text.getvalue(),
        )
        self.assertRegex(text.getvalue(), r"100\.000 % \| 2/2 Episodes \| Seconds Per Episode: \d+\.\d{2} s \| Estimated Time of Completion: 00:00:00")
        script = run / "run.py"
        self.assertEqual(load_settings(script), settings)
        self.assertIn("smolvla_env", script.read_text(encoding="utf-8"))
        reusable = run / "script.py"
        self.assertEqual(settings_jobs(load_settings(reusable)), [settings])
        self.assertEqual(set(run.glob("*.py")), {script, reusable})
        self.assertTrue((run / "train.log").is_file())
        self.assertTrue((run / "eval.log").is_file())
        self.assertTrue((adapter.eval_dir / "videos/test.mp4").is_file())
        self.assertFalse(list((self.root / "outputs").rglob("*.py")))
        inventory = scan(self.root, self.external, self.logs)
        self.assertEqual(inventory.settings, [reusable])
        self.assertIn(adapter.eval_dir / "eval_info.json", inventory.results)
        self.assertTrue(inventory.native_resume)
        settings["train"] = {"resume": str(adapter.train_dir), "steps": 10, "save_freq": 4}
        retry = NativeAdapter(settings, "resume-run", self.root, self.external, self.envs)
        resumed = retry.train()
        self.assertIn("--resume=true", resumed.arguments)
        self.assertIn(f"--output_dir={retry.train_dir / 'train'}", resumed.arguments)
        self.assertEqual(resumed.start, 8)
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(io.StringIO()):
            execute([resumed], settings, self.logs / retry.run_name, self.root, "fake", False)
        self.assertEqual(read_json(retry.train_dir / "train/checkpoints/last/training_state/training_step.json")["step"], 10)

    def test_completed_dynamic_suite_uses_the_total_reported_by_the_evaluator(self):
        settings = sample_settings()
        settings["eval"].update(env="vlabench", tasks=["select_poker"], task_ids=[], policy=str(self.root))
        adapter = NativeAdapter(settings, "dynamic", self.root, self.external, self.envs)
        stage = adapter.evaluate(False)
        self.assertIsNone(stage.units)
        self.backend.write_text(FAKE_BACKEND.replace('"pc_success":0', '"pc_success":0,"n_episodes":2'))
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            execute([stage], settings, self.logs / "dynamic", self.root, "fake", False)
        self.assertIn("100.000 % | 2/2 Episodes", output.getvalue())
        status = read_json(self.logs / "dynamic/status.json")["stages"][0]
        self.assertEqual((status["units_done"], status["units_total"]), (2, 2))

    def test_zero_exit_without_eval_artifact_is_failed(self):
        settings = sample_settings()
        run = self.logs / "failed"
        settings["eval"].update(seed=1, policy=str(self.root))
        adapter = NativeAdapter(settings, run.name, self.root, self.external, self.envs)
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(StageFailure, "eval did not produce valid results") as failure:
                execute([adapter.evaluate(False)], settings, run, self.root, "fake", False)
        self.assertIn("eval_info.json", failure.exception.reason)
        self.assertEqual(failure.exception.logfile, run / "eval.log")
        self.assertEqual(read_json(run / "status.json")["status"], "failed")

    def test_tinyvla_routes_each_stage_to_its_environment(self):
        for name in ("training/train_head.py", "training/lerobot_data.py", "runtime/tinyvla_loader.py",
                     "models/Llava-Pythia-700M/config.json", "models/Llava-Pythia-700M/model.safetensors"):
            path = self.external / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        settings = sample_settings()
        settings.update(adapter="tinyvla", model="tinyvla", train={
            "task": ["libero_object", 1], "batch": 1, "updates": 8, "seed": 0, "lr": 0.001, "save_freq": 4,
        })
        run = self.logs / "tinyvla-run"
        adapter = TinyVLAAdapter(settings, run.name, self.root, self.external, self.envs)
        train, evaluate = adapter.train(), adapter.evaluate(True)
        self.assertEqual((train.environment, evaluate.environment), ("tinyvla_infer", "lerobot"))
        self.assertIn("@python:lerobot", train.arguments)
        self.assertIn("--policy.inference_python=@python:tinyvla_infer", evaluate.arguments)
        self.assertIn(f"--policy.model_path={adapter.train_dir / 'train/pretrained_model'}", evaluate.arguments)
        self.assertIn(f"--policy.worker_log_dir={adapter.eval_dir / 'worker_logs'}", evaluate.arguments)
        self.assertEqual(train.units, 8)
        actual = resolve_arguments(train.arguments, {"lerobot": self.environment})
        self.assertEqual(Path(actual[2]).parent, self.external / "training")
        self.assertTrue(Path(actual[2]).with_name("lerobot_data.py").is_file())
        self.assertTrue(Path(actual[actual.index("--loader") + 1]).is_file())

        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(io.StringIO()):
            execute([train, evaluate], settings, run, self.root, "fake", False)
        self.assertEqual(read_json(run / "status.json")["status"], "completed")
        self.assertTrue((adapter.eval_dir / "videos/test.mp4").is_file())
        self.assertIn(adapter.train_dir, scan(self.root, self.external, self.logs).tiny_resume)
        self.assertEqual(set(run.glob("*.py")), {run / "run.py", run / "script.py"})
        state = adapter.train_dir / "train/checkpoints/training_state.pt"
        settings["train"]["resume"] = str(state)
        resumed = TinyVLAAdapter(settings, "resume", self.root, self.external, self.envs).train()
        self.assertEqual(resumed.arguments[resumed.arguments.index("--resume-state") + 1], str(state))
        self.assertNotIn("--model", resumed.arguments)
        self.assertIsNone(resumed.start)

    def test_declared_external_checkpoint_is_the_menu_default_without_scanning_its_tree(self):
        from manage import choose_model

        default = self.root / "private/model"
        other = self.root / "outputs/other"
        for path in (default, other, default / "unrelated"):
            path.mkdir(parents=True)
            (path / "config.json").write_text('{"type":"demo"}')
            (path / "model.safetensors").write_bytes(b"test")
        registry = self.root / "policies.json"
        registry.write_text(json.dumps({"policies": {"demo": {"default_checkpoint": str(default)}}}))
        with patch.dict("os.environ", {"CONVLEX_CUSTOM_POLICIES": str(registry)}):
            inventory = scan(self.root, self.external, self.logs)
        self.assertEqual(inventory.default_checkpoints, {"demo": default})
        self.assertCountEqual(inventory.models, [(other, "demo"), (default, "demo")])
        self.assertFalse(inventory.native_resume)
        self.assertFalse(inventory.warnings)
        with patch("sys.stdin", io.StringIO("\n\n2\n3\n")), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(choose_model(inventory, "demo"), str(default))
            self.assertEqual(choose_model(inventory, "demo", optional=True), str(default))
            self.assertEqual(choose_model(inventory, "demo", optional=True), "")
            self.assertEqual(choose_model(inventory, "demo", optional=True), str(other))
        self.assertIn("Initialize a New Model", out.getvalue())
        with patch("inventory.load_custom_policies", return_value={"demo": {"default_checkpoint": str(other)}}):
            inventory = scan(self.root, self.external, self.logs)
        self.assertEqual(inventory.models, [(other, "demo")])
        self.assertEqual(inventory.default_checkpoints, {"demo": other})

    def test_invalid_default_checkpoints_warn_independently_and_preserve_other_choices(self):
        from manage import choose_model

        path = self.root / "private/demo"
        path.mkdir(parents=True)
        (path / "config.json").write_text('{"type":"demo"}')
        (path / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"part.safetensors"}}')
        policies = {"demo": {"default_checkpoint": str(path)}, "wrong": {"default_checkpoint": str(path)},
                    "missing": {"default_checkpoint": str(self.root / "missing")},
                    "relative": {"default_checkpoint": "relative/path"}}
        with patch("inventory.load_custom_policies", return_value=policies):
            self.assertFalse(scan(self.root, self.external, self.logs).models)
            (path / "part.safetensors").write_bytes(b"test")
            inventory = scan(self.root, self.external, self.logs)
        self.assertEqual(inventory.default_checkpoints, {"demo": path})
        self.assertEqual(len(inventory.warnings), 3)
        with contextlib.redirect_stdout(io.StringIO()) as out, patch("sys.stdin", io.StringIO("\n")):
            show(inventory, [])
            self.assertEqual(choose_model(inventory, "missing", optional=True), "")
        for model in ("wrong", "missing", "relative"):
            self.assertIn(f"Skipping default checkpoint for {model}", out.getvalue())

    def test_inventory_rejects_incomplete_datasets_and_checkpoints(self):
        for name in ("complete", "partial"):
            dataset = self.root / "datasets" / name
            (dataset / "meta").mkdir(parents=True)
            (dataset / "meta/info.json").write_text(json.dumps({"features": {"action": {}}, "total_episodes": 5}))
        (self.root / "datasets/complete/data").mkdir()
        (self.root / "datasets/complete/data/sample.parquet").write_bytes(b"sample")
        model = self.external / "models/Llava-Pythia-700M"
        model.mkdir(parents=True)
        (model / "config.json").write_text('{"model_type":"llava_pythia"}')
        self.assertEqual(scan(self.root, self.external, self.logs).models, [])
        (model / "model.safetensors").write_bytes(b"test")
        inventory = scan(self.root, self.external, self.logs)
        self.assertEqual([path.name for path, _ in inventory.datasets], ["complete"])
        self.assertEqual(inventory.models, [(model, "tinyvla")])

    def test_plan_detects_server_tinyvla_environment(self):
        from argparse import Namespace

        fixture = self.external / "models/Llava-Pythia-700M"
        fixture.mkdir(parents=True)
        (fixture / "config.json").write_text('{"model_type":"llava_pythia"}')
        (fixture / "model.safetensors").write_bytes(b"sample")
        (self.external / "runtime").mkdir()
        (self.external / "runtime/tinyvla_loader.py").write_bytes(b"sample")
        settings = sample_settings()
        del settings["train"]
        settings.update(adapter="tinyvla", model="tinyvla")
        settings_path = self.root / "settings.json"
        settings_path.write_text(json.dumps(settings))
        args = Namespace(settings=settings_path, queue=None, lerobot_root=str(self.root), tinyvla_root=str(self.external),
                         conda="fake", inventory=False, plugin=None, env_map=None)
        project = self.root / "convLexecutor"
        with patch("manage.PROJECT_ROOT", project), \
             patch("manage.available_environments", return_value={"lerobot", "lerobot_tinyvla"}):
            jobs, _ = plan(args)
        (configured, stages, _, working_directory), = jobs
        self.assertEqual(working_directory, project)
        self.assertEqual(stages[0].output.parent, project / "outputs/evaluation")
        self.assertEqual(stages[0].env["HF_LEROBOT_HOME"], str(project / "datasets/.hub"))
        self.assertEqual(configured["tinyvla_root"], str(self.external))
        self.assertEqual(configured["environments"]["tinyvla"], "lerobot_tinyvla")
        self.assertIn("--policy.inference_python=@python:lerobot_tinyvla", stages[0].arguments)

    def test_project_paths_are_independent_of_a_lerobot_checkout(self):
        project = self.root / "convLexecutor"
        lerobot_base = self.root / "lerobot"
        data = {"adapter": "tinyvla", "train": {"dataset_root": "datasets/example/libero",
                 "base_model": "externals/TinyVLA/models/base",
                 "resume": "outputs/example/state.pt",
                 "selection": str(lerobot_base / "legacy-split.json")},
                 "eval": {"policy": "outputs/example/model"}}
        with patch("manage.PROJECT_ROOT", project):
            resolved = normalize_paths(data, lerobot_base)
        for name in ("dataset_root", "base_model", "resume"):
            self.assertEqual(Path(resolved["train"][name]), project / data["train"][name])
        self.assertEqual(resolved["train"]["selection"], data["train"]["selection"])
        self.assertEqual(Path(resolved["eval"]["policy"]), project / data["eval"]["policy"])

    def test_interactive_import_lists_scripts_and_uses_literal_jobs(self):
        directory = self.root / "scripts"
        directory.mkdir(parents=True)
        fixture = directory / "evaluate.py"
        settings = sample_settings()
        fixture.write_text(f"JOBS = {[settings, settings]!r}\nraise RuntimeError('must not be executed')\n", encoding="utf-8")
        (directory / "notes.txt").touch()
        (directory / "prepare_examples.py").write_text("SETTINGS = {'steps': 4}\n", encoding="utf-8")
        with patch("manage.SCRIPT_ROOT", directory), patch("sys.stdin", io.StringIO("2\n2\nB\n1\n")), \
             contextlib.redirect_stdout(io.StringIO()) as menu:
            imported = wizard(load_adapters([]), Inventory(), self.root)
        self.assertIn("evaluate.py", menu.getvalue())
        self.assertIn("B. Back", menu.getvalue())
        self.assertNotIn("[Job ", menu.getvalue())
        self.assertNotIn("notes.txt", menu.getvalue())
        self.assertNotIn("prepare_examples.py", menu.getvalue())
        self.assertEqual(settings_jobs(imported), [settings, settings])

    def test_interactive_questions_queue_retains_previous_job_settings(self):
        jobs = [
            {**sample_settings(), "label": "first"},
            {**sample_settings(), "label": "second"},
        ]
        with patch("sys.stdin", io.StringIO("1\nY\nN\n")), \
             patch("manage.environment_catalog", return_value={"policies": {"smolvla": True}}), \
             patch("manage.configure_job", side_effect=jobs), \
             contextlib.redirect_stdout(io.StringIO()) as menu:
            settings = wizard(load_adapters([]), Inventory(), self.root)
        self.assertIn("<Questions>\n  1. Configure a New Job", menu.getvalue())
        self.assertIn("What Would You Like to Do?", menu.getvalue())
        self.assertIn("[Job 1]", menu.getvalue())
        self.assertIn("<Questions>\n[Job 2]\n", menu.getvalue())
        self.assertEqual(menu.getvalue().count("Add Another Job? (Y/N) [Default: N]"), 2)
        self.assertEqual(settings_jobs(settings), [{"schema": 1, **job} for job in jobs])

    def test_back_edits_the_previous_question_and_the_add_job_decision(self):
        def configure(*_, **__):
            settings = sample_settings()
            settings["label"] = ask("Job Name")
            settings["train"]["steps"] = number("Training Steps", 20)
            return settings

        answers = io.StringIO("1\nfirst\ninvalid\n60\nB\n80\nY\nB\nN\n")
        with patch("sys.stdin", answers), patch("manage.environment_catalog", return_value={"policies": {"smolvla": True}}), \
             patch("manage.configure_job", side_effect=configure), contextlib.redirect_stdout(io.StringIO()) as menu:
            settings = wizard(load_adapters([]), Inventory(), self.root)
        job, = settings_jobs(settings)
        self.assertEqual(job["label"], "first")
        self.assertEqual(job["train"]["steps"], 80)
        self.assertIn("<Questions>\n[Job 2]\n", menu.getvalue())
        self.assertEqual(menu.getvalue().count("Enter an integer within the allowed range."), 1)

    def test_job_type_menu_defaults_to_evaluation_and_routes_all_native_modes(self):
        adapters, inventory = load_adapters([]), Inventory()
        train, evaluation = {"steps": 4}, {"env": "libero"}
        catalog = {"policies": {"pi05": True}}
        cases = (("", None, True), ("2", False, False), ("3", False, True),
                 ("4", True, False), ("5", True, True))
        for answer, resume, evaluate in cases:
            with self.subTest(answer=answer):
                with patch("sys.stdin", io.StringIO(f"{answer}\n\n\n")), \
                     patch("manage.choose_policy", return_value=("native", "pi05")), \
                     patch("manage.native_train", return_value=train) as configure_training, \
                     patch("manage.eval_settings", return_value=evaluation) as configure_evaluation, \
                     contextlib.redirect_stdout(io.StringIO()) as menu:
                    display = QuestionDisplay(menu, lambda title: print(f"<{title}>"))
                    settings = QuestionHistory(display).run(lambda: configure_job(
                        adapters, inventory, self.root, ["pi05"], lambda model: (catalog, None),
                        lambda model, tiny: ("libero", "lerobot", False),
                    ))
                self.assertIn(
                    "  1. Evaluation [Default]\n  2. Training\n  3. Training + Evaluation\n"
                    "  4. Training Continuation\n  5. Training Continuation + Evaluation\n  B. Back\n",
                    menu.getvalue(),
                )
                if resume is None:
                    configure_training.assert_not_called()
                    self.assertNotIn("train", settings)
                else:
                    configure_training.assert_called_once_with(resume, inventory, "pi05", catalog)
                    self.assertEqual(settings["train"], train)
                if evaluate:
                    configure_evaluation.assert_called_once_with(
                        "pi05", False, train if resume is not None else None, inventory, "libero",
                        catalog if resume is not None else {},
                    )
                    self.assertEqual(settings["eval"], evaluation)
                else:
                    configure_evaluation.assert_not_called()
                    self.assertNotIn("eval", settings)

    def test_tinyvla_continuation_keeps_restore_and_warm_start(self):
        adapters, inventory = load_adapters([]), Inventory()
        state, weights = {"resume": "state.pt"}, {"warm_start": "weights"}
        cases = (("4\n1\n\n\n", False), ("4\nB\n5\n2\n\n\n", True))
        for answers, warm in cases:
            with self.subTest(warm=warm):
                with patch("sys.stdin", io.StringIO(answers)), \
                     patch("manage.choose_policy", return_value=("tinyvla", "tinyvla")), \
                     patch("manage.tiny_resume", return_value=state) as restore, \
                     patch("manage.tiny_train", return_value=weights) as train, \
                     patch("manage.eval_settings", return_value={"env": "libero"}) as evaluate, \
                     contextlib.redirect_stdout(io.StringIO()) as menu:
                    display = QuestionDisplay(menu, lambda title: print(f"<{title}>"))
                    settings = QuestionHistory(display).run(lambda: configure_job(
                        adapters, inventory, self.root, [], lambda model: ({}, None),
                        lambda model, tiny: ("libero", "lerobot", False),
                    ))
                self.assertIn("Continuation Method", menu.getvalue())
                self.assertEqual(settings["train"], weights if warm else state)
                if warm:
                    train.assert_called_once_with(True, inventory, self.root)
                    restore.assert_not_called()
                    evaluate.assert_called_once_with("tinyvla", True, weights, inventory, "libero", {})
                else:
                    restore.assert_called_once_with(inventory)
                    train.assert_not_called()
                    evaluate.assert_not_called()

    def test_run_confirmation_retries_and_defaults_to_yes(self):
        plans = [({"model": "tinyvla"}, [], self.logs, self.root)]
        with patch("sys.argv", ["manage.py"]), patch("sys.stdin", io.StringIO("maybe\n\n")), \
             patch("manage.plan", return_value=(plans, "fake")), patch("manage.run_plans") as execute, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(), 0)
        self.assertEqual(output.getvalue().count("Run 1 job? (Y/N) [Default: Y]"), 2)
        execute.assert_called_once_with(plans, "fake", False, {}, {})

    def test_temporary_native_jobs_clean_outputs_after_summary_or_failure(self):
        for case in ("train", "both", "failure", "dry-run"):
            with self.subTest(case=case):
                job = sample_settings()
                job["save_outputs"] = False
                if case in {"train", "dry-run"}:
                    del job["eval"]
                if case == "failure":
                    job["eval"]["seed"] = 2
                job_file = self.root / f"{case}.json"
                job_file.write_text(json.dumps(job), encoding="utf-8")
                created = []
                commands = []

                def make_scratch(**kwargs):
                    folder = tempfile.TemporaryDirectory(dir=self.root, **kwargs)
                    created.append(Path(folder.name))
                    return folder

                def backend(conda, environment, args):
                    commands.append(args)
                    return [sys.executable, "-u", str(self.backend), *args]

                cli = ["manage.py", "--settings", str(job_file)]
                if case == "dry-run":
                    cli.append("--dry-run")
                with patch("sys.argv", cli), patch("manage.PROJECT_ROOT", self.root), \
                     patch("manage.conda_executable", return_value="fake"), \
                     patch("manage.available_environments", return_value=set()), \
                     patch("manage.environment_catalog", return_value={}), \
                     patch("manage.TemporaryDirectory", side_effect=make_scratch), \
                     patch("runner.resolve_environment", return_value=self.environment), \
                     patch("runner.conda_command", side_effect=backend), \
                     contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(output):
                    self.assertEqual(main(), 1 if case == "failure" else 0)
                printed = output.getvalue()
                self.assertIn("Job outputs: temporary", printed)
                self.assertFalse((self.root / "outputs").exists())
                self.assertNotIn("Result path:", printed)
                if case == "dry-run":
                    self.assertFalse(created)
                    self.assertFalse(commands)
                else:
                    self.assertEqual(len(created), 1)
                    self.assertFalse(created[0].exists())
                    self.assertIn("--save_checkpoint=false" if case == "train" else "--save_checkpoint=true",
                                  commands[0])
                if case == "both":
                    self.assertIn("Overall success rate", printed)
                    self.assertIn("Job outputs were not saved.", printed)
                if case == "failure":
                    self.assertIn("Cause: ValueError: Temporary backend failed.", printed)
                    self.assertIn("Job outputs were not saved.", printed)
                    self.assertNotIn("Full log:", printed)

    def test_dataset_download_catalog_is_listed_even_when_inventory_is_empty(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            show(Inventory(), [])
        rendered = output.getvalue()
        link = "https://huggingface.co/datasets?author=lerobot"
        self.assertEqual(rendered.count(link), 1)
        self.assertLess(rendered.index("Training Datasets"), rendered.index(link))
        self.assertLess(rendered.index(link), rendered.index("Models for Evaluation"))

    def test_wizard_deletes_only_confirmed_result_run_folders(self):
        paths = {
            name: self.root / relative for name, relative in {
                "evaluation": "outputs/evaluation/completed",
                "active": "outputs/evaluation/running",
                "training": "outputs/training/completed",
                "example": "outputs/example",
                "dataset": "datasets/example",
            }.items()
        }
        for path in paths.values():
            (path / "executor").mkdir(parents=True)
            (path / "executor/status.json").write_text('{"status": "completed"}', encoding="utf-8")
        (paths["active"] / "executor/status.json").write_text('{"status": "running"}', encoding="utf-8")
        preparing = paths["evaluation"].parent / "preparing"
        (preparing / "executor").mkdir(parents=True)
        (preparing / "executor/run.py").touch()
        starting = paths["evaluation"].parent / "starting"
        starting.mkdir()
        marker = paths["evaluation"].parent / ".gitkeep"
        marker.touch()
        with patch("sys.stdin", io.StringIO("3\n\n5\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            self.assertIsNone(wizard(load_adapters([]), Inventory(), self.root))
        self.assertIn("Delete All Evaluation Results", menu.getvalue())
        self.assertIn("Delete All Training Results", menu.getvalue())
        self.assertIn("Deletion Canceled.", menu.getvalue())
        self.assertTrue(paths["evaluation"].is_dir())
        with patch("sys.stdin", io.StringIO("3\nB\n5\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            self.assertIsNone(wizard(load_adapters([]), Inventory(), self.root))
        self.assertIn("[B: Back]", menu.getvalue())
        self.assertNotIn("[Job ", menu.getvalue())
        self.assertTrue(paths["evaluation"].is_dir())
        with patch("sys.stdin", io.StringIO("3\nY\n6\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            self.assertIsNone(wizard(load_adapters([]), Inventory(), self.root))
        self.assertIn("Deleted 1 of 1 Evaluation Run Folder.", menu.getvalue())
        self.assertFalse(paths["evaluation"].exists())
        self.assertTrue(all(paths[name].is_dir() for name in ("active", "training", "example", "dataset")))
        self.assertTrue(marker.is_file())
        self.assertTrue(preparing.is_dir())
        self.assertTrue(starting.is_dir())
        with patch("sys.stdin", io.StringIO("Y\n")), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(delete_result_runs(self.root, "training"))
        self.assertFalse(paths["training"].exists())
        self.assertTrue(paths["example"].is_dir())

    def test_combined_run_records_each_stage_in_its_result_folder(self):
        settings = sample_settings()
        adapter = NativeAdapter(settings, "job", self.root, self.external, self.envs)
        training = self.root / "outputs/training/job/executor"
        evaluation = self.root / "outputs/evaluation/job/executor"
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             contextlib.redirect_stdout(io.StringIO()):
            execute([adapter.train(), adapter.evaluate(True)], settings, training, self.root, "fake", False)
        self.assertEqual({p.name for p in training.iterdir()}, {"run.py", "script.py", "status.json", "train.log"})
        self.assertEqual({p.name for p in evaluation.iterdir()}, {"run.py", "script.py", "status.json", "eval.log"})
        self.assertEqual(read_json(training / "status.json"), read_json(evaluation / "status.json"))
        self.assertEqual(scan(self.root, self.external, self.logs).settings, [training / "script.py"])
        self.assertFalse(self.logs.exists())

    def test_settings_numbers_a_single_job_and_wraps_the_shell_command(self):
        command = ["python", "-u", "path with spaces/eval.py", "--env.type=libero", "--title", "one 'two'"]
        stage = Stage("eval", "lerobot", command, (), 4)
        plans = [({"model": "smolvla", "label": "Evaluate on LIBERO"}, [stage], self.logs, self.root)]
        with contextlib.redirect_stdout(io.StringIO()) as text:
            show_settings(plans, show_commands=True)
        title, environment, preview = text.getvalue().split("\n", 2)
        self.assertEqual(title, "[Job 1] Evaluate on LIBERO")
        self.assertEqual(environment, "  Evaluation · Model smolvla · Environment lerobot")
        self.assertGreater(len(preview.splitlines()), 1)
        self.assertEqual(shlex.split(preview.replace("\\\n", "")), command)

    def test_job_result_summarizes_completed_evaluations(self):
        output = self.root / "evaluation"
        output.mkdir()
        report = {"overall": {"n_success": 3, "n_episodes": 4, "eval_s": 8.8, "eval_ep_s": 2.2},
                  "per_group": {"libero_object": {"n_success": 1, "n_episodes": 2},
                                "libero_goal": {"n_success": 2, "n_episodes": 2}}}
        (output / "eval_info.json").write_text(json.dumps(report), encoding="utf-8")
        stage = Stage("eval", "lerobot", [], (), 4, output=output)
        with contextlib.redirect_stdout(io.StringIO()) as text:
            show_job_result([stage])
        self.assertIn("  (Result)\n    • Overall success rate:", text.getvalue())
        self.assertIn("• Overall success rate: 3/4 (75.00%)", text.getvalue())
        self.assertIn("      ◦ libero_object: 1/2 (50.00%)", text.getvalue())
        self.assertIn("      ◦ libero_goal: 2/2 (100.00%)", text.getvalue())
        self.assertIn("Total evaluation time: 00:00:09", text.getvalue())
        self.assertIn("Average time per episode: 2.20 s", text.getvalue())
        self.assertIn(f"Result path: {output}", text.getvalue())
        self.assertNotIn("• Job completed.", text.getvalue())
        self.assertRegex(text.getvalue(), r"\n-+\n\Z")

        report = {"aggregated": {"n_episodes": 2, "pc_success": 50, "eval_s": 3}}
        (output / "eval_info.json").write_text(json.dumps(report), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as text:
            show_job_result([stage])
        self.assertIn("Overall success rate: 50.00%", text.getvalue())
        self.assertIn("Suite success rates: N/A", text.getvalue())
        self.assertIn("Average time per episode: 1.50 s", text.getvalue())

    def test_parallel_rollouts_use_the_aggregate_episode_count(self):
        settings = sample_settings()
        settings["eval"]["parallel_tasks"] = 2
        stage = Stage("eval", "lerobot", [], (), 4, eval_batches=1)
        progress = Progress(stage, settings, started_at=0)
        self.assertFalse(progress.update("Stepping through eval batches: 100%|#| 1/1 [00:01<00:00, 1it/s]", 1))
        self.assertTrue(progress.update("[Eval progress] Episodes completed: 2", 2))
        self.assertTrue(progress.update("[Eval progress] Episodes completed: 4", 3))
        self.assertEqual(progress.count, 4)
        self.assertEqual(progress.average(), 0.75)

    def test_queue_executes_in_order_and_stops_after_a_failed_job(self):
        plans = []
        for index, seed in enumerate((0, 1, 0)):
            settings = sample_settings()
            del settings["train"]
            settings["eval"].update(seed=seed, policy=str(self.root))
            run = self.logs / f"job-{index}"
            adapter = NativeAdapter(settings, run.name, self.root, self.external, self.envs)
            plans.append((settings, [adapter.evaluate(False)], run, self.root))
        with patch("runner.resolve_environment", return_value=self.environment), \
             patch("runner.conda_command", side_effect=lambda c, e, argv: [sys.executable, "-u", str(self.backend), *argv]), \
             patch("manage.plan", return_value=(plans, "fake")), \
             patch("sys.argv", ["manage.py", "--queue", "example.py"]), \
             contextlib.redirect_stdout(io.StringIO()) as output, \
             contextlib.redirect_stderr(output):
            self.assertEqual(main(), 1)
        execution = output.getvalue().split("<Execution>\n", 1)[1]
        first_result = execution.index("(Result)")
        second_job = execution.index("[Job 2]")
        self.assertTrue(execution.startswith("[Job 1]"))
        self.assertIn("\n  (Status)\n    • Evaluation", execution)
        self.assertLess(first_result, execution.index("• Overall success rate:"))
        self.assertLess(execution.index("• Overall success rate:"), second_job)
        self.assertIn("  (Result)\n    • Run failed", execution[second_job:])
        self.assertNotIn("[Job 3]", execution)
        self.assertEqual(read_json(self.logs / "job-0/status.json")["status"], "completed")
        self.assertEqual(read_json(self.logs / "job-1/status.json")["status"], "failed")
        self.assertFalse((self.logs / "job-2").exists())

    def test_progress_uses_measured_intervals_and_partial_batches(self):
        settings = sample_settings()
        settings["eval"].update(episodes=3, batch=2)
        stage = Stage("eval", "lerobot", [], (), 6, eval_batches=2)
        progress = Progress(stage, settings)
        bar = "Stepping through eval batches: 50%|#####     | {}/2 [00:01<00:01]"
        for count, when in ((0, 0), (1, 2), (2, 3), (0, 4), (1, 6)):
            progress.update(bar.format(count), when)
        self.assertEqual(progress.count, 5)
        self.assertAlmostEqual(progress.eta(), 102 / 101)
        self.assertTrue(progress.update(bar.format(2), 7))
        self.assertEqual(progress.count, 6)
        self.assertEqual(progress.fraction(), 0.99)
        self.assertAlmostEqual(progress.average(), 7 / 6)
        self.assertEqual(status_line(99, 6, 6, "eval", None, progress.average()),
                         "[Total] Completion: 99.000 % | 6/6 Episodes | Seconds Per Episode: 1.17 s | Estimated Time of Completion: N/A")
        self.assertIsNone(progress.eta())

    def test_inventory_lists_complete_hugging_face_snapshots_without_assuming_resume_state(self):
        hub = self.root / "hub"
        repo = hub / "models--lerobot--smolvla-test/snapshots"
        snapshot = repo / "abc12345"
        incomplete = repo / "def67890"
        for path in (snapshot, incomplete):
            path.mkdir(parents=True)
            (path / "config.json").write_text('{"type": "smolvla"}', encoding="utf-8")
        (snapshot / "model.safetensors").write_bytes(b"weights")
        inventory = scan(self.root, self.external, self.logs)
        self.assertEqual(inventory.models, [(snapshot, "smolvla")])
        self.assertFalse(inventory.native_resume)
        self.assertEqual(inventory.cached_models[snapshot], "lerobot/smolvla-test @ abc12345")

    def test_inventory_lists_numbered_entries_and_item_counts(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            show(Inventory(), {"lerobot", "lerobot_tinyvla"})
        self.assertTrue(output.getvalue().startswith("Conda Environments [2 found]\n  1. lerobot\n  2. lerobot_tinyvla"))
        self.assertIn("\n\nTraining Datasets [0 found]", output.getvalue())

    def test_estimate_from_first_positive_measurement(self):
        stage = Stage("train", "lerobot", [], (), 8)
        progress = Progress(stage, sample_settings(), started_at=10)
        self.assertTrue(progress.update("step:2/8", 14))
        self.assertEqual(progress.eta(), 12)
        self.assertEqual(status_line(25, 2, 8, "train", progress.eta()),
                         "[Total] Completion: 25.000 % | 2/8 Steps | Seconds Per Step: N/A | Estimated Time of Completion: 00:00:12")
        self.assertEqual(status_line(0, 0, None, "eval", None),
                         "[Total] Completion: 0.000 % | 0/N/A Episodes | Seconds Per Episode: N/A | Estimated Time of Completion: N/A")

    def test_reuses_a_legacy_evaluation_timing_with_a_different_checkpoint_path(self):
        settings = {"adapter": "tinyvla", "model": "tinyvla"}
        runtime = {"lerobot": {"python": "python"}}
        stage = Stage("eval", "lerobot", ["--env.type=libero", "--eval.n_episodes=1",
                                         "--policy.model_path=previous"], (), 1)
        log = self.logs / "previous"
        log.mkdir(parents=True)
        (log / "status.json").write_text(json.dumps({"stages": [{
            "name": "eval", "status": "completed", "signature": "legacy", "seconds": 28
        }]}), encoding="utf-8")
        job = {"settings": settings, "runtime": runtime, "stages": [asdict(stage)]}
        (log / "run.py").write_text(f"JOB = {job!r}", encoding="utf-8")
        stage.arguments[-1] = "--policy.model_path=next"
        rates = history(self.logs)
        self.assertEqual(rates[evaluation_timing_key(settings, stage, runtime)], 28)
        stage.arguments[1] = "--eval.n_episodes=2"
        self.assertNotIn(evaluation_timing_key(settings, stage, runtime), rates)

    def test_blocks_overriding_output_directory(self):
        settings = sample_settings()
        settings["train"]["extra"] = ["--output_dir=other"]
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        with self.assertRaises(ValueError):
            adapter.train()

    def test_interactive_retry_and_back_clear_only_the_old_prompt_and_warning(self):
        terminal = RenderedTerminal()
        answers = iter(("kept", "invalid", "99", "4", "B", "5", "done"))
        snapshots = []

        def input_with_echo():
            snapshots.append(terminal.screen())
            answer = next(answers)
            terminal.write(answer + "\n")
            return answer

        with patch("sys.stdin", terminal), patch.dict("os.environ", {"TERM": "xterm"}), \
             patch("builtins.input", side_effect=input_with_echo):
            display = QuestionDisplay(terminal, lambda title: print(f"<{title}>"))
            with contextlib.redirect_stdout(display):
                def configure():
                    start = ask("Earlier")
                    value = number("Count", 3, maximum=9)
                    return start, value, ask("Later")

                settings = QuestionHistory(display).run(configure)
        warning = "Enter an integer within the allowed range."
        self.assertEqual(settings, ("kept", 5, "done"))
        for failed_attempt in snapshots[2:4]:
            self.assertEqual(failed_attempt.count(warning), 1)
            self.assertEqual(failed_attempt.count("Count"), 1)
            self.assertIn("kept", failed_attempt)
        self.assertNotIn(warning, snapshots[4])
        self.assertNotIn(warning, terminal.screen())
        self.assertEqual(terminal.screen().count("Count"), 1)
        self.assertIn("kept", terminal.screen())

    def test_progress_fallback_clears_one_row_on_success_failure_and_interrupt(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        original_import = __import__

        def no_rich(name, *args, **kwargs):
            if name.startswith("rich"):
                raise ImportError(name)
            return original_import(name, *args, **kwargs)

        for error in (None, RuntimeError, KeyboardInterrupt):
            with self.subTest(error=error):
                terminal = Terminal()
                with contextlib.redirect_stdout(terminal), patch.dict("os.environ", {"TERM": "xterm"}), \
                     patch("builtins.__import__", side_effect=no_rich):
                    try:
                        with progress_display(True) as (refresh, note, _):
                            refresh("First progress", 10, None)
                            note("Verbose diagnostic")
                            refresh("Last progress", 100, None)
                            if error:
                                raise error()
                    except (RuntimeError, KeyboardInterrupt):
                        pass
                    print("(Result)")
                display = terminal.getvalue()
                self.assertIn("\r\x1b[2K    • Verbose diagnostic\n", display)
                self.assertTrue(display.endswith("\r\x1b[2K(Result)\n"))

    def test_question_notice_has_one_slot_and_is_cleared_on_redraw_and_exit(self):
        terminal = RenderedTerminal()
        with patch("sys.stdin", terminal), patch.dict("os.environ", {"TERM": "xterm"}):
            display = QuestionDisplay(terminal, lambda title: print(f"<{title}>"))
            with contextlib.redirect_stdout(display), display:
                print("Inventory")
                display.mark()
                display.show()
                display.notice("Old notice")
                display.notice("Latest notice")
                display.show()
                screen = terminal.screen()
                self.assertNotIn("Old notice", screen)
                self.assertEqual(screen.count("Latest notice"), 1)
                self.assertLess(screen.index("Latest notice"), screen.index("<Questions>"))
                display.show()
                self.assertNotIn("Latest notice", terminal.screen())
                display.notice("Last notice")
                display.show()
            self.assertEqual(terminal.screen(), "Inventory\n")

    def test_accepts_zero_seed_default(self):
        with patch("builtins.input", return_value="") as prompt:
            self.assertEqual(number("seed", 0, 0), 0)
        prompt.assert_called_once_with("\nseed [Default: 0]: ")

    def test_invalid_task_ids_retry_and_all_is_case_insensitive(self):
        cases = ((("x", "0,0", "-1", "10", "0,9"), [0, 9]), (("ALL",), []))
        for answers, expected in cases:
            with self.subTest(answers=answers):
                inputs = "\n".join(("1", "", "", "", "", "", *answers, "", "", "", "", ""))
                with patch("sys.stdin", io.StringIO(inputs)), contextlib.redirect_stdout(io.StringIO()) as menu:
                    cfg = eval_settings("act", False, {"steps": 4}, Inventory(), "libero")
                self.assertEqual(cfg["task_ids"], expected)
                self.assertEqual(menu.getvalue().count("Task IDs (comma-separated, or all)"), len(answers))

    def test_tinyvla_evaluation_defaults_to_training_suite_and_task(self):
        answers = io.StringIO("\n3\n2\n\n\n\n10\n\n\n")
        with patch("sys.stdin", answers), contextlib.redirect_stdout(io.StringIO()) as menu:
            cfg = eval_settings("tinyvla", True, {"task": ["libero_goal", 7]}, Inventory(), "libero")
        self.assertEqual((cfg["env"], cfg["tasks"], cfg["task_ids"]), ("libero", ["libero_goal"], [7]))
        self.assertEqual(cfg["batch"], 2)
        self.assertIn("3. libero_goal [Default]", menu.getvalue())
        self.assertNotIn("Select an option", menu.getvalue())

    def test_policy_menu_lists_native_models_before_external_and_marks_missing_checkpoints(self):
        cached = self.root / "hub/act/snapshots/version"
        inventory = Inventory(models=[(cached, "act"), (self.external / "models/base", "tinyvla")],
                              cached_models={cached: "lerobot/act @ version"})
        answers = io.StringIO("\n4\n")
        with patch("sys.stdin", answers), contextlib.redirect_stdout(io.StringIO()) as menu:
            selected = choose_policy(load_adapters([]), ["xvla", "act"], inventory)
        self.assertEqual(selected, ("tinyvla", "tinyvla"))
        output = menu.getvalue()
        self.assertIn("Enter a response.", output)
        self.assertEqual(output.count("Policy Model:"), 2)
        self.assertNotIn("[Default", output)
        rows = [line.strip() for line in output.splitlines() if "Native]" in line or "External]" in line]
        self.assertTrue(rows[0].startswith("1. [LeRobot Native] act"))
        self.assertTrue(rows[0].endswith("[51.7 M]"))
        self.assertTrue(rows[1].endswith("[879.7 M] <No Local Checkpoint>"))
        self.assertIn("3. [LeRobot Native] Enter a Model Name Manually", rows[2])
        self.assertTrue(rows[3].endswith("TinyVLA   [740.4 M]"))
        self.assertEqual(rows[0].index("act"), rows[1].index("xvla"))
        self.assertEqual(rows[0].index("[51.7 M]"), rows[1].index("[879.7 M]"))
        self.assertNotEqual(rows[1].index("[879.7 M]"), rows[3].index("[740.4 M]"))
        with patch("sys.stdin", io.StringIO("3\n\nact\n")), contextlib.redirect_stdout(io.StringIO()) as manual:
            self.assertEqual(choose_policy(load_adapters([]), ["xvla", "act"], inventory), ("native", "act"))
        self.assertNotIn("[Default", manual.getvalue())

    def test_dependencies_prepared_together_and_catalog_refreshed(self):
        environments = LeRobotEnvironments("conda", self.root, "preferred", {"preferred"})
        environments.catalogs = {"preferred": {"benchmarks": {"pusht": False},
                                               "policies": {"pi05": False}, "policy_installable": ["pi05"]}}
        refreshed = {"benchmarks": {"pusht": True}, "policies": {"pi05": True}}
        with patch("manage.subprocess.run") as process, \
             patch("manage.environment_catalog", return_value=refreshed), \
             contextlib.redirect_stdout(io.StringIO()):
            process.return_value.returncode = 0
            selected = environments.prepare("preferred", model="pi05", benchmark="pusht")
        command = process.call_args.args[0]
        self.assertEqual(command[:5], ["conda", "run", "--no-capture-output", "-n", "preferred"])
        self.assertEqual(command[-4:], ["--policy", "pi05", "--install", "pusht"])
        self.assertEqual(selected, "preferred")
        self.assertEqual(environments.catalog("preferred"), refreshed)

    def test_benchmark_clones_automatically_on_dependency_conflict(self):
        environments = LeRobotEnvironments("conda", self.root, "preferred", {"preferred", "preferred_pusht"})
        environments.catalogs = {"preferred": {"benchmarks": {"pusht": False}, "policies": {"act": True}},
                                 "preferred_pusht": {}}
        refreshed = {"benchmarks": {"pusht": True}, "policies": {"act": True}}
        results = [subprocess.CompletedProcess([], code, stdout="") for code in (3, 0, 0)]
        with patch("manage.subprocess.run", side_effect=results) as process, \
             patch("manage.available_environments", return_value=set()), \
             patch("manage.configure_clone_inheritance") as inherited, \
             patch("manage.prepare_clone_source"), \
             patch("manage.environment_catalog", return_value=refreshed), \
             contextlib.redirect_stdout(io.StringIO()):
            selected = environments.prepare("preferred", model="act", benchmark="pusht")
        first, clone, retry = [call.args[0] for call in process.call_args_list]
        self.assertIn("preferred", first)
        self.assertEqual(clone, ["conda", "create", "--yes", "--name", "preferred_pusht_2", "--clone", "preferred"])
        self.assertIn("preferred_pusht_2", retry)
        self.assertEqual(retry[-3:], ["--install", "pusht", "--isolated"])
        self.assertIn("preferred_pusht_2", environments.names)
        self.assertEqual(selected, "preferred_pusht_2")
        inherited.assert_called_once_with("conda", "preferred", "preferred_pusht_2", self.root)
        job = sample_settings()
        job["eval"]["environment"] = selected
        adapter = NativeAdapter(job, "run", self.root, self.external, self.envs)
        self.assertEqual(adapter.evaluate(after_training=True).environment, selected)
        self.assertEqual(adapter.train().environment, "smolvla_env")

    def test_benchmark_selection_uses_runtime_capabilities_instead_of_environment_names(self):
        environments = LeRobotEnvironments("conda", self.root, "preferred", {"sim_a", "sim_b", "inference"})
        catalogs = {
            "preferred": {"benchmarks": {"libero": True, "pusht": False}, "policies": {"act": True}},
            "sim_a": {"benchmarks": {"pusht": True}, "policies": {"act": False}},
            "sim_b": {"benchmarks": {"pusht": True}, "policies": {"act": True}},
            "inference": {},
        }
        with patch("manage.environment_catalog", side_effect=lambda _, name, root: catalogs[name]) as probe, \
             patch("sys.stdin", io.StringIO("2\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            self.assertEqual(choose_evaluation_environment(environments, "preferred", "act", False), ("pusht", "sim_b"))
        self.assertIn("PushT [sim_b]", menu.getvalue())
        self.assertEqual(probe.call_count, 4)
        with patch("manage.subprocess.run") as process:
            self.assertEqual(environments.prepare("preferred", model="act", benchmark="pusht"), "sim_b")
        process.assert_not_called()

    def test_checkpoint_paths_and_revisions_are_never_automatically_converted(self):
        stage = Stage("eval", "lerobot", [], (), 1)
        source = self.root / "legacy"
        source.mkdir()
        (source / "config.json").write_bytes(b"source")
        command = ["lerobot-eval", f"--policy.path={source}", "--policy.pretrained_revision=abc", "--seed=0"]
        logfile = self.root / "eval.log"
        with patch("runner.owned_process", side_effect=AssertionError("No automatic conversion")), logfile.open("w") as log:
            with prepare_stage_checkpoint(command, stage, self.root, {}, logfile, log, ("conda", "vqbet")) as prepared:
                self.assertIs(prepared, command)
        self.assertEqual((source / "config.json").read_bytes(), b"source")
        self.assertEqual(logfile.read_text(), "")

    def test_base_uses_its_conda_name(self):
        prefix = self.root / "miniconda3"
        listing = {"root_prefix": str(prefix), "envs": [str(prefix), str(prefix / "envs/robot")]}
        with patch("runner.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(listing))):
            self.assertEqual(available_environments("conda", self.root), {"base", "robot"})

    def test_managed_prefix_is_not_advertised_as_a_named_conda_environment(self):
        prefix = self.root / "miniconda3"
        user_envs = self.root / "user-envs"
        listing = {"root_prefix": str(prefix), "envs_dirs": [str(prefix / "envs"), str(user_envs)],
                   "envs": [str(prefix), str(prefix / "envs/robot"), str(user_envs / "custom"),
                            str(self.root / "runtime/conda-worker")]}
        with patch("runner.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(listing))):
            self.assertEqual(available_environments("conda", self.root), {"base", "robot", "custom"})

    def test_native_lora_inventory_requires_weights_and_complete_training_state(self):
        model = self.root / "outputs/training/run/train/checkpoints/003/pretrained_model"
        model.mkdir(parents=True)
        (model / "config.json").write_text('{"type":"smolvla","use_peft":true}')
        (model / "adapter_config.json").write_text('{"base_model_name_or_path":"lerobot/smolvla_base"}')
        (model / "train_config.json").write_text('{"policy":{"type":"smolvla","use_peft":true}}')
        self.assertFalse(scan(self.root, self.external, self.logs).models)
        (model / "adapter_model.safetensors").write_bytes(b"adapter")
        state = model.parent / "training_state"
        state.mkdir()
        (state / "training_step.json").write_text('{"step":3}')
        inventory = scan(self.root, self.external, self.logs)
        self.assertIn((model, "smolvla"), inventory.models)
        self.assertFalse(inventory.native_resume)
        for name in ("rng_state.safetensors", "optimizer_state.safetensors", "optimizer_param_groups.json"):
            (state / name).write_bytes(b"fixture")
        self.assertIn(model, scan(self.root, self.external, self.logs).native_resume)

    def test_native_lora_prepares_runtime_for_training_and_evaluation(self):
        environments = LeRobotEnvironments("conda", self.root, "lerobot", set())
        sessions = {(self.root, "lerobot"): environments}
        settings = sample_settings()
        settings["train"].update(pretrained="lerobot/smolvla_base", lora={"rank": 2})
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        with patch.object(environments, "prepare", return_value="smolvla_env") as prepare:
            prepare_job_environments(settings, [adapter.train(), adapter.evaluate(True)], self.root, "conda", sessions)
        self.assertEqual([(call.kwargs["runtime"], call.kwargs["peft"]) for call in prepare.call_args_list],
                         [("training", True), ("evaluation", True)])
        local = self.root / "adapter"
        local.mkdir()
        (local / "adapter_config.json").write_text('{"base_model_name_or_path":"lerobot/smolvla_base"}')
        (local / "adapter_model.safetensors").write_bytes(b"adapter")
        settings["eval"]["policy"] = str(local)
        del settings["train"]
        with patch.object(environments, "prepare", return_value="smolvla_env") as prepare:
            prepare_job_environments(settings, [adapter.evaluate(False)], self.root, "conda", sessions)
        self.assertTrue(prepare.call_args.kwargs["peft"])

    def test_environment_preview_shares_selection_without_installing(self):
        environments = LeRobotEnvironments("conda", self.root, "lerobot", {"lerobot", "sim"})
        base = {"policies": {"act": True}, "runtime": {"evaluation": True}}
        environments.catalogs = {"lerobot": {**base, "benchmarks": {"pusht": False}},
                                 "sim": {**base, "benchmarks": {"pusht": True}}}
        with patch("manage.subprocess.run") as command, patch.object(environments, "catalog", side_effect=AssertionError):
            self.assertEqual(environments.prepare("lerobot", model="act", benchmark="pusht",
                                                  runtime="evaluation", preview=True), "sim")
            self.assertIn("Alternative to lerobot", environments.selection_reason)
            self.assertEqual(environments.prepare("lerobot", model="act", benchmark="pusht", pinned=True,
                                                  runtime="evaluation", preview=True), "lerobot")
            self.assertIn("Pinned", environments.selection_reason)
            self.assertIn("setup required", environments.selection_reason)
            self.assertEqual(environments.prepare("lerobot", model="custom", benchmark="custom", preview=True), "lerobot")
            self.assertIn("unverified", environments.selection_reason)
            command.assert_not_called()

    def test_tiny_reports_both_roles_and_old_stage_loads(self):
        from dataclasses import asdict
        from adapters import Stage
        environments = LeRobotEnvironments(None, self.root, "lerobot", set())
        cfg = {"adapter": "tinyvla", "model": "tinyvla", "environments": {"native": "lerobot", "tinyvla": "worker"},
               "train": {}, "eval": {"env": "libero", "environment": "sim"}}
        stages = [Stage("train", "worker", ["train", "--dataset-python", "@python:lerobot"], (), 1),
                  Stage("eval", "sim", ["eval"], (), 1)]
        old = asdict(stages[0])
        del old["environment_notes"]
        self.assertEqual(Stage(**old).environment_notes, ())
        prepare_job_environments(cfg, stages, self.root, None, {(self.root, "lerobot"): environments}, preview=True)
        train_summary, eval_summary = (" ".join(stage.environment_notes) for stage in stages)
        self.assertIn("TinyVLA training: worker", train_summary)
        self.assertIn("LeRobot dataset reader: lerobot", train_summary)
        self.assertIn("TinyVLA inference: worker", eval_summary)
        self.assertIn("LeRobot evaluation: sim. Pinned", eval_summary)
        self.assertIn("Simulator libero", eval_summary)
        self.assertIn("versions unverified", eval_summary)

    def test_pinned_environment_reuses_only_a_ready_verified_descendant(self):
        environments = LeRobotEnvironments("conda", self.root, "lerobot", {"ready", "unrelated", "incomplete"})
        base = {"policies": {"act": True}, "runtime": {"evaluation": True}}
        prefix = str(self.root / "lerobot")
        catalogs = {"lerobot": {**base, "prefix": prefix, "benchmarks": {"pusht": False}},
                    "ready": {**base, "clone_sources": [prefix], "benchmarks": {"pusht": True}},
                    "unrelated": {**base, "clone_sources": [str(self.root / "other")], "benchmarks": {"pusht": True}},
                    "incomplete": {**base, "clone_sources": [prefix], "benchmarks": {"pusht": False}}}
        environments.catalogs = catalogs
        with patch("manage.subprocess.run") as process, patch.object(environments, "lerobot", return_value=catalogs):
            self.assertEqual(environments.prepare("lerobot", model="act", benchmark="pusht", pinned=True,
                                                  runtime="evaluation"), "ready")
            self.assertIn("Verified managed clone", environments.selection_reason)
            self.assertEqual(environments.prepare("lerobot", model="act", benchmark="pusht", pinned=True,
                                                  runtime="evaluation", preview=True), "ready")
            process.assert_not_called()
        environments.catalogs = {k: v for k, v in catalogs.items() if k != "ready"}
        with patch("manage.subprocess.run") as process:
            self.assertEqual(environments.prepare("lerobot", model="act", benchmark="pusht", pinned=True,
                                                  runtime="evaluation", preview=True), "lerobot")
            self.assertIn("setup required", environments.selection_reason)
            process.assert_not_called()

    def test_dependency_install_tries_an_existing_alternate_before_cloning(self):
        environments = LeRobotEnvironments("conda", self.root, "preferred", {"alternate"})
        needs_eval = {"policies": {"act": True}, "runtime": {"evaluation": False}}
        ready = {"policies": {"act": True}, "runtime": {"evaluation": True}}
        environments.catalogs = {"preferred": needs_eval, "alternate": needs_eval}
        results = [subprocess.CompletedProcess([], code, stdout="") for code in (3, 0)]
        with patch("manage.subprocess.run", side_effect=results) as process, \
             patch("manage.environment_catalog", return_value=ready), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(environments.prepare("preferred", model="act", runtime="evaluation"), "alternate")
        commands = [call.args[0] for call in process.call_args_list]
        self.assertEqual([command[4] for command in commands], ["preferred", "alternate"])
        self.assertTrue(all(command[-2:] == ["--runtime", "evaluation"] for command in commands))

    def test_dependency_install_removes_its_failed_clone(self):
        environments = LeRobotEnvironments("conda", self.root, "preferred", set())
        environments.catalogs = {"preferred": {"policies": {"act": True}, "benchmarks": {"pusht": False}}}
        results = [subprocess.CompletedProcess([], code, stdout="isolated error") for code in (3, 0, 1, 0)]
        with patch("manage.subprocess.run", side_effect=results) as process, \
             patch("manage.configure_clone_inheritance"), \
             patch("manage.prepare_clone_source"), \
             patch("manage.available_environments", return_value=set()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "isolated error"):
                environments.prepare("preferred", model="act", benchmark="pusht")
        self.assertEqual(process.call_args.args[0], ["conda", "env", "remove", "--yes", "--name", "preferred_pusht"])
        self.assertNotIn("preferred_pusht", environments.names)

    def test_clone_inheritance_failure_removes_only_new_clone_before_installing(self):
        from runtime_activation import ActivationError

        environments = LeRobotEnvironments("conda", self.root, "preferred", set())
        environments.catalogs = {"preferred": {"policies": {"act": True}, "benchmarks": {"pusht": False}}}
        results = [subprocess.CompletedProcess([], code, stdout="") for code in (3, 0, 0)]
        with patch("manage.subprocess.run", side_effect=results) as process, \
             patch("manage.configure_clone_inheritance", side_effect=ActivationError("Safe clone setup failure")), \
             patch("manage.prepare_clone_source"), \
             patch("manage.available_environments", return_value=set()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Safe clone setup failure"):
                environments.prepare("preferred", model="act", benchmark="pusht")
        self.assertEqual(len(process.call_args_list), 3)
        self.assertEqual(process.call_args.args[0], ["conda", "env", "remove", "--yes", "--name", "preferred_pusht"])
        self.assertNotIn("preferred_pusht", environments.names)

    def test_single_task_benchmarks_keep_batched_inference_with_sync_workers(self):
        settings = sample_settings()
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        for kind, task in (("pusht", "PushT-v0"), ("aloha", "AlohaTransferCube-v0")):
            with self.subTest(kind=kind):
                settings["eval"].update(env=kind, tasks=[task], task_ids=[], episodes=5, batch=2, episode_length=10)
                stage = adapter.evaluate(True)
                self.assertEqual(stage.units, 5)
                self.assertEqual(stage.eval_batches, 3)
                self.assertIn("--eval.batch_size=2", stage.arguments)
                self.assertFalse(any(a.startswith("--eval.use_async_envs=") for a in stage.arguments))
                self.assertEqual(stage.auto_flags, ())
                settings["eval"]["tasks"] = [task, "second"]
                with self.assertRaisesRegex(ValueError, "one evaluation task"):
                    adapter.evaluate(True)
        settings["eval"].update(env="metaworld", tasks=["reach-v3", "push-v3"])
        with self.assertRaisesRegex(ValueError, "default episode length"):
            adapter.evaluate(True)

    def test_tinyvla_uses_matching_local_dataset_split_without_network(self):
        for name in ("training/train_head.py", "training/lerobot_data.py", "runtime/tinyvla_loader.py",
                     "models/Llava-Pythia-700M/config.json", "models/Llava-Pythia-700M/model.safetensors"):
            file = self.external / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"fixture")
        dataset = self.root / "datasets" / "partial"
        dataset.mkdir(parents=True)
        split = dataset / "selection.json"
        split.write_text('{"train_episodes":[886], "tasks":{"fixture":{"suite":"libero_object","task_id":1}}}')
        settings = {"model": "tinyvla", "train": {"dataset_root": str(dataset), "task": ["libero_object", 1],
                    "batch": 1, "updates": 1, "seed": 0, "lr": 0.001, "save_freq": 1}}
        adapter = TinyVLAAdapter(settings, "run", self.root, self.external, self.envs)
        stage = adapter.train()
        self.assertIn(f"--data={split}", stage.arguments)
        self.assertIn("data", stage.auto_flags)
        settings["train"]["task"] = ["libero_spatial", 1]
        with self.assertRaisesRegex(ValueError, "split"):
            adapter.train()

    def test_local_dataset_does_not_ask_for_a_repository_and_limits_episodes(self):
        folder = self.root / "datasets/libero"
        (folder / "meta").mkdir(parents=True)
        (folder / "meta/info.json").write_text("{}", encoding="utf-8")
        split = {"dataset_repo": "lerobot/libero", "train_episodes": [886]}
        (folder / "selection.json").write_text(json.dumps(split), encoding="utf-8")
        with patch("sys.stdin", io.StringIO("2\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            dataset = native_dataset(Inventory(datasets=[(folder, {})]))
        self.assertNotIn("Dataset Repository Name", menu.getvalue())
        self.assertEqual(dataset, {"dataset": "lerobot/libero", "dataset_root": str(folder)})
        job = sample_settings()
        job["train"].update(dataset)
        adapter = NativeAdapter(job, "run", self.root, self.external, self.envs)
        self.assertIn("--dataset.repo_id=lerobot/libero", adapter.train().arguments)
        stage = adapter.train()
        self.assertIn("--dataset.episodes=[886]", stage.arguments)
        self.assertIn("dataset.episodes", stage.auto_flags)

    def test_model_training_options_are_typed_and_preserve_unselected_defaults(self):
        train = {}
        options = {"optimizer_lr": {"default": 0.0001}, "scheduler_decay_steps": {"default": 30000}}
        with patch("sys.stdin", io.StringIO("2\nwrong\n0.0003\n1\n")), contextlib.redirect_stdout(io.StringIO()):
            configure_policy_options(train, options)
        self.assertEqual(train, {"policy_options": {"optimizer_lr": 0.0003}})
        self.assertEqual(training_flags(train, "act"), ["--policy.optimizer_lr=0.0003"])

    def test_local_checkpoint_options_display_saved_values_without_changing_catalog(self):
        folder = self.root / "saved-policy"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"optimizer_lr": 0.002}), encoding="utf-8")
        train = {"pretrained": str(folder)}
        options = {"optimizer_lr": {"default": 0.0001}}
        with patch("sys.stdin", io.StringIO("2\n\n1\n")), contextlib.redirect_stdout(io.StringIO()) as output:
            configure_policy_options(train, options)
        self.assertIn("Optimizer Lr [0.002]", output.getvalue())
        self.assertEqual(train["policy_options"], {"optimizer_lr": 0.002})
        self.assertEqual(options["optimizer_lr"]["default"], 0.0001)

    def test_evaluation_menu_reads_saved_action_chunk_count_and_forwards_explicit_selection(self):
        folder = self.root / "evaluation-policy"
        folder.mkdir()
        (folder / "config.json").write_text('{"n_action_steps": 1}', encoding="utf-8")
        settings = sample_settings()
        options = {"n_action_steps": {"default": 50}, "num_steps": {"default": 10}}
        settings["eval"]["policy"] = str(folder)
        selected = {"pretrained": str(folder)}
        with patch("sys.stdin", io.StringIO("2\n0\n8\n1\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            configure_policy_options(selected, options, question="Policy Evaluation Options")
        self.assertIn("Policy Evaluation Options", menu.getvalue())
        self.assertIn("Actions to Execute per Prediction [1]", menu.getvalue())
        settings["eval"]["policy_options"] = selected["policy_options"]
        stage = NativeAdapter(settings, "eval-options", self.root, self.external, self.envs).evaluate(False)
        self.assertIn("--policy.n_action_steps=8", stage.arguments)
        self.assertFalse(any(arg.startswith("--policy.num_steps=") for arg in stage.arguments))
        settings["eval"]["extra"] = ["--policy.n_action_steps=4"]
        with self.assertRaises(ValueError):
            NativeAdapter(settings, "duplicate-eval-options", self.root, self.external, self.envs).evaluate(False)

    def test_evaluation_options_reject_training_fields_invalid_step_counts_and_nonfinite_values(self):
        from adapters import evaluation_policy_flags
        for options in ({"optimizer_lr": 0.01}, {"n_action_steps": 0}, {"num_steps": True},
                        {"temperature": float("nan")}, {"device": "cuda"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluation_policy_flags({"policy_options": options})
        self.assertEqual(evaluation_policy_flags({"policy_options": {"use_amp": True, "num_steps": None}}),
                         ["--policy.use_amp=true", "--policy.num_steps=null"])

    def test_runtime_catalog_lists_only_declared_inference_controls(self):
        from dataclasses import dataclass
        from typing import Literal
        from benchmarks import policy_evaluation_options
        @dataclass
        class Configuration:
            n_action_steps: int = 16
            optimizer_lr: float = 0.0001
            dtype: Literal["float32", "bfloat16"] = "float32"
            num_steps: int | None = None
        options = policy_evaluation_options(Configuration)
        self.assertNotIn("optimizer_lr", options)
        self.assertEqual(options["dtype"]["choices"], ["float32", "bfloat16"])
        self.assertEqual(options["num_steps"]["value_type"], "int")
        self.assertTrue(options["num_steps"]["nullable"])

    def test_standalone_evaluation_uses_its_selected_runtime_catalog(self):
        catalog = {"evaluation_options": {"smolvla": {"n_action_steps": {"default": 50}}}}
        with patch("manage.choose_policy", return_value=("native", "smolvla")), \
             patch("manage.choose", return_value="eval"), \
             patch("manage.eval_settings", return_value={"env": "libero"}) as settings, \
             patch("manage.confirm", return_value=True), patch("manage.ask", return_value=""), \
             contextlib.redirect_stdout(io.StringIO()):
            configure_job(load_adapters([]), Inventory(), self.root, {"smolvla"},
                          lambda _: self.fail("Evaluation must not configure training"),
                          lambda *_: ("libero", "selected-runtime", False),
                          evaluation_catalog=lambda name: catalog if name == "selected-runtime" else {})
        self.assertIs(settings.call_args.args[-1], catalog)

    def test_invalid_checkpoint_option_types_keep_catalog_defaults_and_finish_keeps_inheritance(self):
        folder = self.root / "bad-policy-options"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"optimizer_lr": "wrong", "gradient_checkpointing": 1}), encoding="utf-8")
        train = {"pretrained": str(folder)}
        options = {"optimizer_lr": {"default": 0.0001}, "gradient_checkpointing": {"default": False}}
        with patch("sys.stdin", io.StringIO("1\n")), contextlib.redirect_stdout(io.StringIO()) as output:
            configure_policy_options(train, options)
        self.assertIn("Optimizer Lr [0.0001]", output.getvalue())
        self.assertIn("Gradient Checkpointing [False]", output.getvalue())
        self.assertNotIn("policy_options", train)

    def test_molmo_bias_options_reach_the_command_through_the_question_menu(self):
        from dataclasses import dataclass
        from benchmarks import policy_training_options

        @dataclass
        class Configuration:
            lora_bias: str = "none"

        options = policy_training_options(Configuration)
        self.assertEqual(options["lora_bias"]["choices"], ["none", "all", "lora_only"])
        train = {}
        with patch("sys.stdin", io.StringIO("2\n3\n1\n")), contextlib.redirect_stdout(io.StringIO()) as screen:
            configure_policy_options(train, options)
        self.assertIn("LoRA Bias", screen.getvalue())
        self.assertEqual(training_flags(train, "molmoact2"), ["--policy.lora_bias=lora_only"])
        for model, value in (("molmoact2", "invalid"), ("groot", "none")):
            with self.subTest(model=model, value=value), self.assertRaisesRegex(ValueError, "MolmoAct2 lora_bias"):
                training_flags({"policy_options": {"lora_bias": value}}, model)

        @dataclass
        class WeightedConfiguration:
            discrete_loss_token_weighting: str = "root_subsegments_root_tokens"

        self.assertEqual(policy_training_options(WeightedConfiguration)["discrete_loss_token_weighting"]["choices"],
                         ["none", "token", "root_tokens", "root_subsegments", "root_subsegments_root_tokens"])

    def test_optional_checkpointing_and_loss_options_are_typed_and_keep_inheritance(self):
        from dataclasses import dataclass
        from benchmarks import policy_training_options

        @dataclass
        class Configuration:
            ae_gradient_checkpointing_layers: int | None = None
            do_mask_loss_for_padding: bool = False
            knowledge_insulation: bool = True
            optimizer_lr: float = 0.001
            vlm_gradient_checkpointing: bool | None = None

        options = policy_training_options(Configuration)
        self.assertEqual(set(options), set(Configuration.__dataclass_fields__))
        self.assertTrue(options["ae_gradient_checkpointing_layers"]["nullable"])
        self.assertEqual(options["vlm_gradient_checkpointing"]["choices"], [None, True, False])
        for answers, expected in (("2\nbad\n2\n6\n3\n1\n", ["2", "false"]),
                                  ("2\nnull\n6\n1\n1\n", ["null", "null"])):
            with self.subTest(answers=answers):
                train = {}
                with patch("sys.stdin", io.StringIO(answers)), contextlib.redirect_stdout(io.StringIO()):
                    configure_policy_options(train, options)
                arguments = training_flags(train, "dm05")
                self.assertEqual(arguments, ["--policy.ae_gradient_checkpointing_layers=" + expected[0],
                                             "--policy.vlm_gradient_checkpointing=" + expected[1]])

    def test_training_scope_and_lora_map_to_native_flags(self):
        catalog = {"training": {"smolvla": ["freeze_vision_encoder"]},
                   "peft_policies": ["smolvla"], "peft_ready": True}
        train = {"pretrained": "lerobot/smolvla_base"}
        with patch("sys.stdin", io.StringIO("4\n8\n16\nq_proj\nnone\n")), \
             contextlib.redirect_stdout(io.StringIO()):
            configure_training_scope(train, "smolvla", catalog)
        self.assertEqual(train["lora"], {"rank": 8, "alpha": 16, "target_modules": "q_proj",
                                        "full_training_modules": []})
        self.assertEqual(training_flags(train, "smolvla"), [
            "--peft.method_type=LORA", "--peft.r=8", "--peft.lora_alpha=16",
            "--peft.target_modules=q_proj", "--peft.full_training_modules=[]",
        ])
        with self.assertRaises(ValueError):
            training_flags({**train, "resume": "checkpoint"}, "smolvla")
        train = {}
        with patch("sys.stdin", io.StringIO("3\n")), contextlib.redirect_stdout(io.StringIO()):
            configure_training_scope(train, "smolvla", catalog)
        self.assertEqual(training_flags(train, "smolvla"), ["--policy.freeze_vision_encoder=true"])

    def test_training_scope_lists_every_distinct_smolvla_combination_together(self):
        fields = ("train_expert_only", "freeze_vision_encoder", "train_state_proj")
        choices = component_scopes("smolvla", fields)
        self.assertEqual(len(choices), 6)
        self.assertTrue(all(not scope["train_expert_only"] or scope["freeze_vision_encoder"] for scope, _ in choices))
        self.assertEqual(len({label for _, label in choices}), 6)
        with patch("sys.stdin", io.StringIO("2\n")), contextlib.redirect_stdout(io.StringIO()) as menu:
            configure_training_scope({}, "smolvla", {"training": {"smolvla": fields}})
        self.assertEqual(menu.getvalue().count("Training Scope"), 1)
        self.assertIn("State Projection Trained", menu.getvalue())
        self.assertIn("State Projection Frozen", menu.getvalue())

    def test_only_required_scope_arguments_are_marked_as_automatic(self):
        job = sample_settings()
        job["model"] = "fineart_vla"
        job["train"]["policy_training"] = {"train_expert_only": True}
        stage = NativeAdapter(job, "run", self.root, self.external, self.envs).train()
        self.assertEqual(set(stage.auto_flags), {"policy.text_loss_weight", "policy.enable_fast_action_loss"})
        with patch("manage.styled", side_effect=lambda text, style: f"<{style}>{text}</{style}>"):
            preview = command_preview(stage.arguments, stage.auto_flags)
        self.assertIn("<32>--policy.enable_fast_action_loss=false</32>", preview)
        self.assertNotIn("<32>--policy.train_expert_only=true</32>", preview)
        self.assertIn("--policy.text_loss_weight=0.0", preview)
        self.assertLess(preview.index("--policy.push_to_hub=false"), preview.index("<32>"))
        self.assertLess(stage.arguments.index("--policy.text_loss_weight=0.0"),
                        stage.arguments.index("--policy.push_to_hub=false"))

    def test_training_does_not_infer_camera_remapping_from_another_saved_configuration(self):
        dataset = self.root / "dataset"
        (dataset / "meta").mkdir(parents=True)
        (dataset / "meta/info.json").write_text(json.dumps({"features": {"observation.images.image": {"dtype":"video","shape":[3,16,16]}}}))
        checkpoint = self.root / "model"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps({"type":"smolvla"}))
        (checkpoint / "train_config.json").write_text(json.dumps({"dataset":{"repo_id":"example/dataset"},"rename_map":{"source":"target"}}))
        job = sample_settings()
        job["train"].update(dataset_root=str(dataset), pretrained=str(checkpoint))
        stage = NativeAdapter(job, "test", self.root, self.external, self.envs).train()
        self.assertNotIn("rename_map", stage.auto_flags)
        self.assertFalse(any(arg.startswith("--rename_map=") for arg in stage.arguments))
        job["train"]["extra"] = ['--rename_map={"source":"chosen"}']
        stage = NativeAdapter(job, "test", self.root, self.external, self.envs).train()
        self.assertIn('--rename_map={"source":"chosen"}', stage.arguments)

    def test_wall_oss_native_camera_slots_accept_dataset_feature_names(self):
        from training_preflight import native_training_preflight

        root = self.root / "wall_dataset"
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps({"features": {
            "observation.images.image": {"dtype": "video", "shape": [224, 224, 3],
                                         "names": ["height", "width", "channels"]}}}))
        base = self.root / "wall_checkpoint"
        base.mkdir()
        (base / "config.json").write_text(json.dumps({"type": "wall_oss_05", "input_features": {
            "observation.images.face_view": {"type": "VISUAL", "shape": [3, 448, 448]}}}))
        config = {"model": "wall_oss_05", "train": {"dataset_root": str(root), "pretrained": str(base),
                  "extra": ['--policy.camera_key_mapping={"observation.images.image":"face_view"}']}}
        self.assertEqual(native_training_preflight(config), {})
        info = root / "meta/info.json"
        data = json.loads(info.read_text())
        data["features"]["observation.images.image2"] = dict(data["features"]["observation.images.image"])
        info.write_text(json.dumps(data))
        config["train"].update(dataset="lerobot/libero", extra=[])
        expected = {"policy.camera_key_mapping": {"observation.images.image": "face_view",
                                                  "observation.images.image2": "right_wrist_view"}}
        self.assertEqual(native_training_preflight(config), expected)
        del config["train"]["pretrained"]
        self.assertEqual(native_training_preflight(config), expected)
        config["train"]["dataset"] = "user/unknown-cameras"
        self.assertEqual(native_training_preflight(config), {})

    def test_failed_stage_keeps_log_and_explains_feature_mismatch(self):
        logfile = self.root / "train.log"
        logfile.write_text(
            "ValueError: Feature mismatch between dataset and policy.\n"
            "- Missing features: ['camera1']\n- Extra features: ['image']\n"
            "ERROR conda.cli.main_run:execute(149): runner failed.\n",
            encoding="utf-8",
        )
        failure = StageFailure("train", 1, logfile)
        self.assertEqual(failure.logfile, logfile)
        self.assertIn("Feature mismatch", failure.reason)
        self.assertIn("Missing features: ['camera1']", failure.reason)
        self.assertIn("Extra features: ['image']", failure.reason)
        self.assertNotIn("conda", failure.reason)

    def test_cuda_failure_summary_keeps_the_important_memory_figures(self):
        logfile = self.root / "train.log"
        logfile.write_text(
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 MiB. "
            "GPU 0 has a total capacity of 11.61 GiB of which 15.38 MiB is free. "
            "Additional allocator statistics.\n",
            encoding="utf-8",
        )
        failure = StageFailure("train", 1, logfile)
        self.assertEqual(failure.reason, "CUDA out of memory. Requested 16.00 MiB with 15.38 MiB free.")
        self.assertEqual(failure.logfile, logfile)

    def test_explicitly_ignored_cleanup_errors_do_not_hide_the_stage_failure(self):
        logfile = self.root / "eval.log"
        ignored = ("Exception ignored in: <function Context.__del__ at 0x01234>\n"
                   "Traceback (most recent call last):\n  File \"render.py\", line 8, in __del__\n"
                   "    self.context.free()\nAttributeError: missing context\n")
        error = "ImportError: Cannot initialize the renderer."
        for log, expected in (
            (error + "\n" + ignored + ignored, error),
            (ignored + "Traceback (most recent call last):\n" + error + "\n", error),
            (ignored, "AttributeError: missing context"),
        ):
            with self.subTest(log=log):
                logfile.write_text(log, encoding="utf-8")
                failure = StageFailure("eval", 1, logfile)
                self.assertEqual(failure.reason, expected)
                self.assertIn(str(logfile), str(failure))

    def test_config_constructor_wrapper_only_shows_a_linked_cause(self):
        logfile = self.root / "eval.log"
        cause = "ValueError: The checkpoint uses exactly 10 Euler flow steps."
        wrapper = "draccus.utils.ParsingError: Couldn't instantiate class WallOSS05Config using given arguments."
        direct = "The above exception was the direct cause of the following exception:"
        handling = "During handling of the above exception, another exception occurred:"
        traceback = "Traceback (most recent call last):\n"
        parse_error = "draccus.utils.ParsingError: Unknown policy option."
        for log, expected in (
            (f"{cause}\n\n{direct}\n\n{traceback}{wrapper}", cause),
            (f"{cause}\n\n{handling}\n\n{traceback}{wrapper}", cause),
            (traceback + wrapper, wrapper),
            (f"ImportError: An unrelated earlier warning.\n{traceback}{wrapper}", wrapper),
            (f"{cause}\n\n{direct}\n\n{traceback}{parse_error}", parse_error),
        ):
            with self.subTest(log=log):
                logfile.write_text(log, encoding="utf-8")
                failure = StageFailure("eval", 1, logfile)
                self.assertEqual(failure.reason, expected)
                self.assertIn(str(logfile), str(failure))

    def test_tokenizer_wrapper_shows_the_chained_cause_and_full_log_path(self):
        logfile = self.root / "eval.log"
        wrapper = "RuntimeError: Failed to load required tokenizers for PI0FastPolicy initialization"
        for cause, expected in (
            ("OSError: Can't load tokenizer for 'example/exact-tokenizer'.",
             "OSError: Can't load tokenizer for 'example/exact-tokenizer'."),
            ("huggingface_hub.errors.OfflineModeIsEnabled: Network access to example/tokenizer is disabled.",
             "huggingface_hub.errors.OfflineModeIsEnabled: Network access to example/tokenizer is disabled."),
            ("huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the requested files in the disk cache "
             "and outgoing traffic has been disabled.\n\n"
             "The above exception was the direct cause of the following exception:\n\n"
             "Traceback (most recent call last):\n"
             "OSError: We couldn't connect to 'https://huggingface.co' to load the files, "
             "and couldn't find them in the cached files.",
             "Required files are missing from the Hugging Face cache and network access is disabled."),
        ):
            with self.subTest(expected=expected):
                logfile.write_text(cause + "\n\nThe above exception was the direct cause of the following exception:"
                                   "\n\nTraceback (most recent call last):\n  File \"policy.py\", line 42\n" + wrapper,
                                   encoding="utf-8")
                failure = StageFailure("eval", 1, logfile)
                self.assertEqual(failure.reason, expected)
                self.assertIn(str(logfile), str(failure))

    def test_gated_hub_errors_name_the_model_or_dataset_that_needs_access(self):
        logfile = self.root / "eval.log"
        for location, page in (
            ("https://huggingface.co/nvidia/Cosmos-Reason2-2B/resolve/main/config.json?token=secret",
             "https://huggingface.co/nvidia/Cosmos-Reason2-2B"),
            ("https://huggingface.co/api/models/example/private-base/auth-check", "https://huggingface.co/example/private-base"),
            ("https://huggingface.co/api/datasets/example/tasks/revision/abc", "https://huggingface.co/datasets/example/tasks"),
            ("https://hf.co/datasets/example/tasks/resolve/main/data.parquet", "https://huggingface.co/datasets/example/tasks"),
            ("https://huggingface.co/spaces/example/demo/resolve/main/config.json", "https://huggingface.co/spaces/example/demo"),
        ):
            with self.subTest(location=location):
                logfile.write_text("Loading GR00T from a separate checkpoint.\n"
                                   "huggingface_hub.errors.GatedRepoError: 403 Client Error.\n"
                                   f"Cannot access gated repo for url {location}.\n\n"
                                   "The above exception was the direct cause of the following exception:\n\n"
                                   "Traceback (most recent call last):\n"
                                   "OSError: You are trying to access a gated repo.\n", encoding="utf-8")
                failure = StageFailure("eval", 1, logfile)
                self.assertIn(f"Open {page} with the Hugging Face account used on this server", failure.reason)
                self.assertIn("request access", failure.reason)
                self.assertIn("already approved", failure.reason)
                self.assertIn("read permissions", failure.reason)
                self.assertNotIn("secret", failure.reason)
                self.assertIn(str(logfile), str(failure))
        logfile.write_text("huggingface_hub.errors.GatedRepoError: 403 Client Error.", encoding="utf-8")
        reason = StageFailure("eval", 1, logfile).reason
        self.assertIn("its Hugging Face repository page", reason)
        self.assertNotIn("https://", reason)

    def test_hub_http_status_alone_does_not_imply_a_gated_repository(self):
        logfile = self.root / "eval.log"
        for status, expected in (("401 Unauthorized", "could not authenticate"), ("403 Forbidden", "denied the request")):
            with self.subTest(status=status):
                logfile.write_text(f"huggingface_hub.errors.RepositoryNotFoundError: {status}.\n"
                                   "Repository Not Found for url: https://huggingface.co/api/models/example/job.\n"
                                   "If you are trying to access a private or gated repo, make sure you are authenticated.",
                                   encoding="utf-8")
                reason = StageFailure("eval", 1, logfile).reason
                self.assertIn(expected, reason)
                self.assertIn("https://huggingface.co/example/job", reason)
                self.assertNotIn("Gated repository", reason)
        logfile.write_text("huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error. Repository Not Found.",
                           encoding="utf-8")
        self.assertIn("Repository Not Found", StageFailure("eval", 1, logfile).reason)
        logfile.write_text("HTTPError: 403 Forbidden for https://another.example/project", encoding="utf-8")
        self.assertNotIn("Hugging Face", StageFailure("eval", 1, logfile).reason)

    def test_tokenizer_wrapper_does_not_pick_an_unrelated_earlier_error(self):
        logfile = self.root / "eval.log"
        wrapper = "RuntimeError: Failed to load required tokenizers for PI0FastPolicy initialization"
        logfile.write_text("FileNotFoundError: An unrelated earlier warning.\n"
                           "Traceback (most recent call last):\n" + wrapper, encoding="utf-8")
        self.assertEqual(StageFailure("eval", 1, logfile).reason, wrapper)

    def test_failure_summary_omits_credentials_and_signed_download_queries(self):
        logfile = self.root / "eval.log"
        logfile.write_text(
            "OSError: Download failed for https://user:secret@example.com/files/tokenizer.json?X-Amz-Signature=secret "
            "Authorization: Bearer private-value; token hf_secretABCDEF123456.", encoding="utf-8",
        )
        reason = StageFailure("eval", 1, logfile).reason
        self.assertIn("https://example.com/files/tokenizer.json", reason)
        self.assertIn("[redacted]", reason)
        for credential in ("secret", "Signature", "private-value", "user:"):
            self.assertNotIn(credential, reason)

    def test_download_access_links_are_per_job_and_respect_selected_tokenizer(self):
        from manage import hub_access_hints
        from types import SimpleNamespace

        def stage(*flags):
            return SimpleNamespace(arguments=["lerobot-eval", *flags])

        groot = stage("--policy.path=nvidia/gr00t17-lerobot-libero_object-640")
        self.assertEqual(hub_access_hints("groot", [groot, groot]), ["nvidia/Cosmos-Reason2-2B"])
        self.assertEqual(hub_access_hints("pi0_fast", [stage()]), ["google/paligemma-3b-pt-224"])
        custom = stage("--policy.text_tokenizer_name=/local/text")
        self.assertEqual(hub_access_hints("pi0_fast", [custom]), [])
        checkpoint = self.root / "custom-config"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"text_tokenizer_name": "private/custom"}')
        self.assertEqual(hub_access_hints("pi05", [stage(f"--policy.path={checkpoint}")]), [])
        self.assertEqual(hub_access_hints("act", [stage()]), [])
        self.assertEqual(hub_access_hints("flux3", [stage("--policy.path=black-forest-labs/flux-3-action-so101")]),
                         ["black-forest-labs/flux-3-action-base", "black-forest-labs/flux-3-action-so101"])

    def test_model_size_uses_parameter_units_or_na(self):
        self.assertEqual(model_size("diffusion"), "[262.7 M]")
        self.assertEqual(model_size("dm05"), "[5.2 B]")
        self.assertEqual(model_size("fastwam"), "[6 B]")
        self.assertEqual(model_size("gaussian_actor"), "[N/A]")

    def test_completion_time_includes_days_when_needed(self):
        self.assertEqual(seconds(None), "N/A")
        self.assertEqual(seconds(86399), "23:59:59")
        self.assertEqual(seconds(86400), "1d 00:00:00")
        self.assertEqual(seconds(2 * 86400 + 3 * 3600 + 4 * 60 + 5), "2d 03:04:05")

    def test_native_evaluation_accepts_an_explicit_policy_initializer(self):
        settings = sample_settings()
        settings["model"] = "molmoact2"
        settings["eval"].update(policy=None, extra=["--policy.checkpoint_path=allenai/MolmoAct2-LIBERO",
                                                   "--policy.norm_tag=libero"])
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        args = adapter.evaluate(after_training=False).arguments
        self.assertIn("--policy.type=molmoact2", args)
        self.assertIn("--policy.checkpoint_path=allenai/MolmoAct2-LIBERO", args)
        self.assertFalse(any(arg.startswith("--policy.path=") for arg in args))
        settings["eval"]["extra"] = []
        combined = adapter.evaluate(after_training=True).arguments
        self.assertTrue(any(arg.startswith("--policy.path=") for arg in combined))
        self.assertNotIn("--policy.type=molmoact2", combined)

    def test_native_evaluation_uses_selected_benchmark(self):
        answers = io.StringIO("\n1\n\n\n\nlerobot/act_pusht\n125\n\n")
        with patch("sys.stdin", answers), contextlib.redirect_stdout(io.StringIO()) as menu:
            cfg = eval_settings("act", False, None, Inventory(), "pusht")
        self.assertEqual((cfg["env"], cfg["tasks"]), ("pusht", ["PushT-v0"]))
        self.assertEqual(cfg["episode_length"], 125)
        job = {"adapter": "native", "model": "act", "eval": cfg}
        adapter = NativeAdapter(job, "run", self.root, self.external, self.envs)
        self.assertIn("--env.episode_length=125", adapter.evaluate(False).arguments)
        cfg["episode_length"] = 0
        self.assertFalse(any(arg.startswith("--env.episode_length=") for arg in adapter.evaluate(False).arguments))
        self.assertIn("[Default: PushT-v0]", menu.getvalue())

    def test_libero_honors_the_selected_mujoco_renderer(self):
        settings = sample_settings()
        settings["eval"]["policy"] = "lerobot/smolvla_libero"
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        for renderer, platform, expected in (
            ("", "", {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}),
            ("osmesa", "", {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}),
            ("", "osmesa", {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}),
            ("glfw", "glx", {}),
        ):
            with self.subTest(renderer=renderer, platform=platform), patch.dict(
                "os.environ", {"MUJOCO_GL": renderer, "PYOPENGL_PLATFORM": platform}
            ):
                self.assertEqual(adapter.evaluate(False).env, expected)

    def test_libero_plus_routes_selected_variants_and_preserves_manual_environment(self):
        settings = sample_settings()
        config = settings["eval"]
        config.update(env="libero_plus", tasks=["libero_spatial", "libero_object"],
                      task_ids=[0, 21], control="absolute", size=224, episode_length=5,
                      policy="lerobot/smolvla_libero", environment="custom_libero_plus")
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        with patch.dict("os.environ", {"MUJOCO_GL": "", "PYOPENGL_PLATFORM": ""}):
            stage = adapter.evaluate(False)
        self.assertEqual(stage.environment, "custom_libero_plus")
        self.assertEqual(stage.units, 8)
        self.assertEqual(stage.env["MUJOCO_GL"], "egl")
        for argument in (
            "--env.type=libero_plus", "--env.task=libero_spatial,libero_object",
            "--env.task_ids=[0,21]", "--env.control_mode=absolute", "--env.observation_width=224",
            "--env.observation_height=224", "--env.episode_length=5",
        ):
            self.assertIn(argument, stage.arguments)
        config["task_ids"] = []
        self.assertIsNone(adapter.evaluate(False).units)
        config.update(env="libero", tasks=["libero_spatial"], task_ids=[21])
        with self.assertRaisesRegex(ValueError, "in-range task IDs"):
            adapter.evaluate(False)

    def test_libero_plus_wizard_defaults_to_one_variant(self):
        answers = io.StringIO("1\n\n\n\n\n\n\n5\n\n224\n\n")
        with patch("sys.stdin", answers), contextlib.redirect_stdout(io.StringIO()) as screen:
            config = eval_settings("smolvla", False, {"steps": 4}, Inventory(), "libero_plus")
        self.assertIn("Variant IDs per Suite", screen.getvalue())
        self.assertEqual(config["task_ids"], [0])
        self.assertEqual((config["episode_length"], config["size"]), (5, 224))

    def test_robomme_routes_task_ids_and_episode_length(self):
        settings = sample_settings()
        config = settings["eval"]
        config.update(env="robomme", tasks=["PickXtimes"], task_ids=[3], episode_length=8,
                      policy="lerobot/smolvla_robomme")
        adapter = NativeAdapter(settings, "run", self.root, self.external, self.envs)
        stage = adapter.evaluate(False)
        self.assertIn("--env.task_ids=[3]", stage.arguments)
        self.assertIn("--env.episode_length=8", stage.arguments)
        self.assertNotIn("--env.control_mode=relative", stage.arguments)
        config.update(env="pusht", tasks=["PushT-v0"])
        with self.assertRaisesRegex(ValueError, "does not support task IDs"):
            adapter.evaluate(False)

    def test_native_parallel_evaluation_plans_all_models_and_multitask_benchmarks(self):
        from manage import REFERENCE_MODEL_SIZES

        for model in (REFERENCE_MODEL_SIZES.keys() | {"tdmpc", "gaussian_actor"}) - {"tinyvla"}:
            for kind in ("libero", "libero_plus", "metaworld", "robomme", "robotwin",
                         "robocasa", "vlabench", "isaaclab_arena", "custom_plugin"):
                with self.subTest(model=model, kind=kind):
                    settings = sample_settings()
                    settings["model"] = model
                    settings["eval"].update(env=kind, parallel_tasks=2, policy=None,
                                            tasks=["libero_object"] if kind in ("libero", "libero_plus")
                                            else ["first", "second"],
                                            task_ids=[0, 1] if kind in ("libero", "libero_plus", "robomme") else [])
                    stage = NativeAdapter(settings, "run", self.root, self.external, self.envs).evaluate(False)
                    self.assertEqual(stage.arguments[0], "lerobot-eval")
                    self.assertEqual(stage.arguments.count("--env.max_parallel_tasks=2"), 1)
                    self.assertIn(f"--policy.type={model}", stage.arguments)

    def test_parallel_entrypoint_keeps_user_options_and_native_command(self):
        from manage import simulator_entrypoint
        settings = sample_settings()
        settings["eval"].update(parallel_tasks=2, policy=None, extra=['--rename_map={"source":"chosen"}'])
        for kind in ("libero", "libero_plus", "robotwin"):
            with self.subTest(kind=kind):
                settings["eval"].update(env=kind, task_ids=[])
                stage = NativeAdapter(settings, "run", self.root, self.external, self.envs).evaluate(True)
                original = list(stage.arguments)
                simulator_entrypoint(stage)
                self.assertEqual(stage.arguments, original)
                self.assertEqual(stage.arguments[0], "lerobot-eval")
                self.assertIn('--rename_map={"source":"chosen"}', stage.arguments)

    def test_native_multitask_wizard_exposes_parallel_count_independently_of_batch(self):
        answers = io.StringIO("1\n5\n2\n0\ncpu\n3\n0,1,2\n10\nrelative\n256\n\n")
        with patch("sys.stdin", answers), contextlib.redirect_stdout(io.StringIO()) as menu:
            cfg = eval_settings("smolvla", False, {"steps": 4}, Inventory(), "libero")
        self.assertEqual((cfg["batch"], cfg["parallel_tasks"], cfg["task_ids"]), (2, 3, [0, 1, 2]))
        self.assertIn("Parallel Evaluation Tasks", menu.getvalue())

    def test_parallel_counts_are_validated_and_single_task_benchmarks_use_episode_batches(self):
        settings = sample_settings()
        settings["eval"]["policy"] = None
        for invalid in (0, -1, 1.5, True, "2"):
            settings["eval"]["parallel_tasks"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                NativeAdapter(settings, "run", self.root, self.external, self.envs).evaluate(False)
        for kind, task in (("pusht", "PushT-v0"), ("aloha", "AlohaInsertion-v0")):
            settings["eval"].update(env=kind, tasks=[task], task_ids=[], parallel_tasks=2)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "use batch"):
                NativeAdapter(settings, "run", self.root, self.external, self.envs).evaluate(False)


if __name__ == "__main__":
    unittest.main()
