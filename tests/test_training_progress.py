"""Native Training bars drive presentation without changing training arguments."""

import contextlib
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adapters import NativeAdapter, Stage
from runner import Progress, run_job, run_stage


FIXTURE = Path(__file__).parent / "fixtures/native_training_tqdm.json"


def bar(current, total):
    return f"Training: {100 * current // total:3d}%|####| {current}/{total} [00:01<00:30, 2.00step/s]"


class TrainingProgressTests(unittest.TestCase):
    def progress(self, start=0, total=1000, batch=1):
        return Progress(Stage("train", "native", [], (), total, start=start),
                        {"train": {"batch": batch}}, started_at=0)

    def test_steps_below_logging_frequency_advance_for_different_batch_sizes(self):
        for batch in (1, 12, 48):
            with self.subTest(batch=batch):
                progress = self.progress(batch=batch)
                for count in range(4):
                    progress.update(bar(count, 1000), count)
                self.assertEqual(progress.count, 3)
                self.assertAlmostEqual(progress.fraction(), 0.003)
                self.assertEqual(progress.eta(), 997)

    def test_resume_remaining_and_absolute_bars_do_not_double_count_the_offset(self):
        for current, total in ((25, 250), (775, 1000)):
            with self.subTest(current=current, total=total):
                progress = self.progress(start=750)
                progress.update(bar(0 if total == 250 else 750, total), 0)
                progress.update(bar(current, total), 5)
                self.assertEqual(progress.count, 775)
                self.assertEqual(progress.fraction(), 0.775)
                self.assertEqual(progress.eta(), 45)

    def test_unrelated_invalid_and_wrong_total_bars_do_not_claim_training_progress(self):
        progress = self.progress(start=750)
        for line in (bar(1, 300), bar(251, 250), bar(5, 1000),
                     bar(25, 250).replace("Training:", "Validation:"),
                     "Running rollout with at most 250 steps: 10%|#| 25/250"):
            self.assertFalse(progress.update(line, 1), line)
        self.assertEqual(progress.count, 750)
        self.assertFalse(progress.training_bar_seen)
        self.assertTrue(progress.update("step:800 smoothed loss:0.2", 2))

    def test_exact_bar_supersedes_coarse_metrics_and_duplicate_redraws(self):
        progress = self.progress(total=10000)
        progress.update(bar(1543, 10000), 1)
        self.assertFalse(progress.update("step:1.6K smoothed loss:0.2", 2))
        self.assertFalse(progress.update(bar(1543, 10000), 3))
        self.assertTrue(progress.update(bar(1544, 10000), 4))
        self.assertEqual(progress.count, 1544)
        self.assertTrue(progress.update("Checkpoint policy after step 1550", 5))

    def test_legacy_logs_without_a_native_bar_are_still_supported(self):
        progress = self.progress()
        self.assertTrue(progress.update("step:50 loss:0.2", 1))
        self.assertEqual(progress.count, 50)
        self.assertTrue(progress.update("step:100/1000 loss:0.2", 2))
        self.assertEqual(progress.count, 100)

    def test_training_command_keeps_its_existing_log_frequency_and_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for batch in (1, 12, 48):
                settings = {"schema": 1, "adapter": "native", "model": "smolvla",
                            "train": {"dataset": "local/example", "batch": batch, "device": "cpu",
                                      "seed": 0, "steps": 1000, "save_freq": 100}}
                stage = NativeAdapter(settings, "case", root, root / "external", {"native": "native"}).train()
                arguments = tuple(stage.arguments)
                progress = Progress(stage, settings)
                progress.update(bar(1, 1000), 1)
                self.assertEqual(tuple(stage.arguments), arguments)
                self.assertIn("--log_freq=50", arguments)
                self.assertNotIn("--log_freq=1", arguments)
                self.assertIn(f"--batch_size={batch}", arguments)

    def test_real_subprocess_pipe_reads_native_bars_before_fifty_steps_and_keeps_raw_log(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        command = [sys.executable, "-B", "-c",
                   "import json,sys;from pathlib import Path;"
                   "sys.stdout.write(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['trace']);sys.stdout.flush()",
                   str(FIXTURE.resolve())]
        for start in (0, 750):
            with self.subTest(start=start), TemporaryDirectory() as directory:
                root = Path(directory)
                stage = Stage("train", "native", command, (), start + 30, start=start)
                progress = Progress(stage, {"train": {"batch": 48}}, started_at=0)
                seen, messages = [], []
                def update(line):
                    if progress.update(line, len(seen) + 1):
                        seen.append(progress.count)
                run_stage(command, stage, root, root / "train.log", update, messages.append)
                self.assertEqual(seen, list(range(start, start + 31)))
                self.assertFalse(any(line.startswith("Training:") for line in messages))
                with (root / "train.log").open(encoding="utf-8", newline="") as log:
                    self.assertEqual(log.read(), fixture["trace"].replace("\n", os.linesep))

    def test_training_completion_and_eta_share_the_point_one_second_refresh_gate(self):
        for start, batch in ((0, 1), (750, 48)):
            with self.subTest(start=start, batch=batch), TemporaryDirectory() as directory:
                root, clock, renders = Path(directory), [10.0], []
                @contextlib.contextmanager
                def display(_evaluation):
                    yield lambda message, fraction, _rows: renders.append((clock[0], message, fraction)), lambda _: None, False
                def backend(_command, _stage, _root, _log, update, *_args, **_kwargs):
                    clock[0] = 10.0
                    update(bar(0, 1000 - start))
                    for n in range(1, 31):
                        clock[0] = 10 + n * 0.02
                        update(bar(n, 1000 - start))
                    raise KeyboardInterrupt()
                stage = Stage("train", "native", ["unused", "--log_freq=50"], (), 1000, start=start)
                job = {"root": str(root), "settings": {"adapter": "native", "model": "smolvla", "train": {"batch": batch}},
                       "runtime": {}, "stages": [asdict(stage)], "verbose": False, "conda": None}
                with patch("runner.time.monotonic", side_effect=lambda: clock[0]), \
                     patch("runner.progress_display", display), patch("runner.run_stage", side_effect=backend), \
                     contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                    run_job(job, root)
                self.assertGreater(len(renders), 3)
                self.assertTrue(all(b[0] - a[0] >= 0.1 - 1e-9 for a,b in zip(renders, renders[1:])))
                self.assertTrue(all("Estimated Time of Completion: N/A" not in r[1] for r in renders[1:]))
                self.assertTrue(all("Seconds Per Step: 0.020 s" in r[1] for r in renders[1:]))
                saved = json.loads((root / "status.json").read_text(encoding="utf-8"))["stages"][0]
                self.assertAlmostEqual(saved["smoothed_seconds_per_step"], 0.02)
                self.assertGreater(len({r[1].split("Estimated Time of Completion: ")[-1] for r in renders[1:]}), 1)
                self.assertGreater(renders[-1][2], renders[1][2])
                self.assertTrue(all(r[2] < 100 for r in renders))


if __name__ == "__main__":
    unittest.main()
