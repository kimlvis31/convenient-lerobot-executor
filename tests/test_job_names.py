"""Optional output names preserve automatic naming and existing results."""

from argparse import Namespace
import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adapters import load_adapters
from inventory import Inventory
from manage import configure_job, job_run_name, plan, validate_run_name
from questions import QuestionDisplay, QuestionHistory
from runner import run_log_directories


class JobNameTests(unittest.TestCase):
    def configure(self, answers):
        screen = io.StringIO()
        with patch("sys.stdin", io.StringIO(answers)), \
             patch("manage.choose_policy", return_value=("native", "smolvla")), \
             patch("manage.eval_settings", return_value={"env": "libero"}), \
             contextlib.redirect_stdout(screen):
            display = QuestionDisplay(screen, lambda title: print(f"<{title}>"))
            cfg = QuestionHistory(display).run(lambda: configure_job(
                load_adapters([]), Inventory(), Path.cwd(), {"smolvla"},
                lambda _: ({}, None), lambda *_: ("libero", "lerobot", False)))
        return cfg, screen.getvalue()

    def test_last_configuration_question_accepts_spaces_and_unicode(self):
        cfg, screen = self.configure("\nY\n  trial 12 테스트  \n")
        self.assertEqual(cfg["run_name"], "trial 12 테스트")
        self.assertGreater(screen.index("Saved Job Name"), screen.index("Save Job Outputs?"))

    def test_blank_or_whitespace_keeps_automatic_names(self):
        for answer in ("", "   "):
            with self.subTest(answer=answer):
                cfg, _ = self.configure(f"\nY\n{answer}\n")
                self.assertNotIn("run_name", cfg)
                name = job_run_name(cfg, Path.cwd(), set())
                self.assertRegex(name, r"^\d{8}T\d{6}Z_smolvla_[0-9a-f]{8}$")

    def test_temporary_runs_skip_the_saved_name_question(self):
        cfg, screen = self.configure("\nN\n")
        self.assertFalse(cfg["save_outputs"])
        self.assertNotIn("run_name", cfg)
        self.assertNotIn("Saved Job Name", screen)

    def test_invalid_name_retries_and_back_returns_to_save_question(self):
        cfg, screen = self.configure("\nY\n../outside\nB\nY\ncorrect name\n")
        self.assertEqual(cfg["run_name"], "correct name")
        self.assertIn("invalid filename characters", screen)

    def test_unsafe_or_nontext_imported_names_are_rejected(self):
        for name in (None, 12, "../outside", "C:\\elsewhere", "/tmp/run", ".", "..", "CON", "nul.txt",
                     "COM1", "LPT²", "bad:name", "bad*name", "end.", "line\nbreak", "테" * 61):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_run_name(name)

    def test_existing_outputs_and_names_reserved_by_queue_get_suffixes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            saved = root / "outputs/training/trial"
            saved.mkdir(parents=True)
            marker = saved / "keep.txt"
            marker.write_text("existing result")
            self.assertEqual(job_run_name({"run_name": "trial"}, root, {"trial_2"}), "trial_3")
            self.assertEqual(marker.read_text(), "existing result")

    def test_queued_names_reach_output_paths_and_native_job_name_without_other_command_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {"schema": 1, "adapter": "native", "model": "smolvla", "run_name": "trial 12",
                   "train": {"dataset": "example/data", "steps": 1000, "save_freq": 100,
                             "batch": 12, "seed": 0, "device": "cpu"},
                   "eval": {"env": "libero", "tasks": ["libero_object"], "task_ids": [1],
                            "episodes": 5, "batch": 3, "parallel_tasks": 4, "device": "cpu", "seed": 0}}
            source = root / "queue.json"
            source.write_text(json.dumps({"schema": 1, "jobs": [cfg, cfg]}), encoding="utf-8")
            args = Namespace(settings=None, queue=source, conda=None, lerobot_root=str(root), tinyvla_root=None,
                             inventory=False, plugin=None, env_map=None, dry_run=True)
            with patch("manage.PROJECT_ROOT", root), \
                 patch("manage.conda_executable", side_effect=FileNotFoundError), \
                 patch("manage.available_environments", return_value=set()), \
                 patch("manage.prepare_job_environments"):
                jobs, _ = plan(args)
            for (settings, stages, logs, _), name in zip(jobs, ("trial 12", "trial 12_2")):
                self.assertEqual(settings["run_name"], "trial 12")
                self.assertEqual(logs, root / "outputs/training" / name / "executor")
                self.assertEqual(stages[0].output, root / "outputs/training" / name / "train")
                self.assertEqual(stages[1].output, root / "outputs/evaluation" / name)
                self.assertIn(f"--job_name={name}", stages[0].arguments)
                self.assertIn("--batch_size=12", stages[0].arguments)
                self.assertIn("--log_freq=50", stages[0].arguments)
                self.assertIn("--eval.batch_size=3", stages[1].arguments)
                self.assertIn("--env.max_parallel_tasks=4", stages[1].arguments)
            def normalized(stage):
                return [arg for arg in stage.arguments if not arg.startswith(("--output_dir=", "--job_name=", "--policy.path="))]
            self.assertEqual([normalized(s) for s in jobs[0][1]], [normalized(s) for s in jobs[1][1]])
            self.assertFalse((root / "outputs").exists())

    def test_run_history_orders_custom_names_by_time(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, when in (("z-older", 10), ("a-newer", 20)):
                logs = root / "outputs/training" / name / "executor"
                logs.mkdir(parents=True)
                (logs / "run.py").touch()
                os.utime(logs, (when, when))
            self.assertEqual([p.parent.name for p in run_log_directories(root, root / "executor/log")],
                             ["a-newer", "z-older"])
