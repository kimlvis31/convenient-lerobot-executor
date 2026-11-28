"""Replay native terminal output; no evaluation-engine replacements are used."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import contextlib
import io
from importlib.util import find_spec
from dataclasses import asdict

from adapters import Stage
from progress_output import NativeProgressOutput, ProgressLine
from runner import EpisodeProgress, Progress, progress_display, run_stage, run_job


FIXTURE = Path(__file__).parent / "fixtures/native_parallel_tqdm.json"


def read_events(text, chunk_size=4096):
    observer = NativeProgressOutput()
    for start in range(0, len(text), chunk_size):
        yield from observer.feed(text[start:start + chunk_size])
    yield from observer.finish()


class NativeProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def progress(self):
        settings = {"eval": {"episodes": 5, "batch": 3, "parallel_tasks": 4}}
        return Progress(Stage("eval", "native", [], (), 40, eval_batches=2), settings, started_at=0)

    def test_real_parallel_tqdm_updates_total_once_per_task_with_partial_batches(self):
        for chunk in (1, 7, 4096):
            with self.subTest(chunk=chunk):
                progress = self.progress()
                counts = []
                for index, line in enumerate(read_events(self.fixture["trace"], chunk), 1):
                    if progress.update(line, index):
                        counts.append(progress.count)
                self.assertEqual(counts, list(range(5, 41, 5)))
                self.assertEqual(progress.fraction(), 0.99)  # Result validation finishes the job.

    def test_crlf_stream_and_split_line_endings_keep_the_same_completions(self):
        trace = self.fixture["trace"].replace("\n", "\r\n")
        for chunk in (1, 7, 4096):
            progress = self.progress()
            for index, line in enumerate(read_events(trace, chunk), 1):
                progress.update(line, index)
            self.assertEqual(progress.count, 40)

    def test_sequential_batch_counts_keep_the_partial_last_batch(self):
        progress = Progress(Stage("eval", "native", [], (), 6, eval_batches=2),
                            {"eval": {"episodes": 3, "batch": 2}}, started_at=0)
        trace = "".join(f"\rStepping through eval batches: 50%|#| {n}/2" for n in (0, 1, 2, 2)) + "\n"
        for index, line in enumerate(read_events(trace * 2, 1), 1):
            progress.update(line, index)
        self.assertEqual(progress.count, 6)

    def test_same_selected_batch_never_regresses_in_real_interleaved_output(self):
        episodes = EpisodeProgress(parallel=True)
        previous = {}
        for line in read_events(self.fixture["trace"], 7):
            episodes.update(line)
            if current := episodes.current():
                label, count, _ = current
                self.assertGreaterEqual(count, previous.get(label, 0), label)
                previous[label] = count
        self.assertEqual(episodes.serial, 16)
        self.assertIsNone(episodes.current())

    def test_selection_stays_on_one_batch_as_other_rows_advance(self):
        episodes = EpisodeProgress(parallel=True)
        def row(position, current):
            return ProgressLine(f"Running rollout with at most 300 steps: 50%|###| {current}/300", position)
        episodes.update(row(1, 167))
        selected = episodes.current()
        episodes.update(row(2, 157))
        episodes.update(row(3, 91))
        self.assertEqual(episodes.current(), selected)
        episodes.update(row(1, 168))
        self.assertEqual(episodes.current(), (selected[0], 168, 300))
        episodes.update(ProgressLine("", 1, cleared=True))
        self.assertNotEqual(episodes.current()[0], selected[0])
        self.assertEqual(episodes.current()[1], 157)

    def test_reused_row_starts_a_new_label_and_early_finish_clears_it(self):
        episodes = EpisodeProgress(parallel=True)
        episodes.update(ProgressLine("Running rollout with at most 300 steps: 50%|#| 100/300", 2))
        first = episodes.current()[0]
        episodes.update(ProgressLine("", 2, cleared=True))
        self.assertIsNone(episodes.current())
        episodes.update(ProgressLine("Running rollout with at most 300 steps: 0%|#| 0/300", 2))
        self.assertNotEqual(episodes.current()[0], first)

    def test_four_display_slots_keep_task_before_batch_and_waiting_rows(self):
        episodes = EpisodeProgress(parallel=True)
        self.assertEqual(len(episodes.rows(4)), 4)
        for row, n in ((1, 60), (3, 90), (5, 150), (7, 210)):
            episodes.update(ProgressLine(f"Running rollout with at most 300 steps: 50%|#| {n}/300", row))
        rows = episodes.rows(4)
        self.assertEqual([r[0] for r in rows], [f"Task {n} | Batch {n}" for n in range(1, 5)])
        self.assertEqual([r[1] for r in rows], [60, 90, 150, 210])
        episodes.update(ProgressLine("", 3, cleared=True))
        self.assertIsNone(episodes.rows(4)[1][1])
        episodes.update(ProgressLine("Running rollout with at most 300 steps: 0%|#| 0/300", 9))
        self.assertEqual(episodes.rows(4)[1][0], "Task 2 | Batch 5")

    @unittest.skipUnless(find_spec("rich"), "Rich rendering is optional")
    def test_rich_table_renders_total_and_four_episode_rows(self):
        from rich.console import Console
        screen = io.StringIO()
        rendered = []
        console = Console(file=screen, width=200, color_system=None)
        class Live:
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def update(self, value, **kwargs): rendered.append(value)
        episodes = EpisodeProgress(parallel=True)
        for row in range(4):
            episodes.update(ProgressLine("Running rollout with at most 300 steps: 50%|#| 150/300", row))
        with patch("sys.stdout.isatty", return_value=True), patch.dict(os.environ, {"TERM": "xterm"}), \
             patch("rich.console.Console", return_value=console), patch("rich.live.Live", Live):
            with progress_display(True) as (refresh, _, _show):
                refresh("[Total] Completion: 50.000 %", 50, episodes.rows(4))
        console.print(rendered[-1])
        text = screen.getvalue()
        self.assertEqual(text.count("[Episode]"), 4)
        self.assertEqual(text.count("[Total]"), 1)
        for slot in range(1, 5):
            self.assertIn(f"Task {slot} | Batch {slot}", text)

    def test_inflight_steps_update_total_fraction_and_eta_without_completed_episodes(self):
        progress = Progress(Stage("eval", "native", [], (), 120, eval_batches=1),
                            {"eval": {"episodes": 3, "batch": 3, "parallel_tasks": 4}}, started_at=0)
        episodes = EpisodeProgress(parallel=True)
        for row in range(4):
            episodes.update(ProgressLine("Running rollout with at most 300 steps: 50%|#| 150/300", row))
        progress.observe_episode_work(episodes.observed_work(3, 1), 30)
        self.assertEqual(progress.count, 0)
        self.assertAlmostEqual(progress.fraction(), 0.05)
        self.assertAlmostEqual(progress.eta(), 570)
        episodes.update(ProgressLine("Running rollout with at most 300 steps: 60%|#| 180/300", 1))
        progress.observe_episode_work(episodes.observed_work(3, 1), 30.1)
        self.assertGreater(progress.fraction(), 0.05)
        self.assertLess(progress.eta(), 570)
        previous = progress.fraction()
        episodes.update(ProgressLine("", 2, cleared=True))
        progress.observe_episode_work(episodes.observed_work(3, 1), 31)
        self.assertGreaterEqual(progress.fraction(), previous)
        self.assertEqual(progress.count, 0)

    def test_partial_last_batch_work_is_weighted_to_requested_episodes(self):
        episodes = EpisodeProgress(parallel=True)
        progress = self.progress()
        previous = 0
        for index, line in enumerate(read_events(self.fixture["trace"], 7), 1):
            episodes.update(line)
            progress.observe_episode_work(episodes.observed_work(5, 2), index)
            self.assertGreaterEqual(progress.fraction(), previous)
            previous = progress.fraction()
        self.assertEqual(episodes.finished_batches, 16)
        self.assertEqual(episodes.observed_work(5, 2), 40)
        self.assertEqual(progress.fraction(), 0.99)
        self.assertEqual(progress.count, 0)

    def test_all_gauges_and_eta_share_the_minimum_point_one_second_gate(self):
        clock = [10.0]
        renders = []
        @contextlib.contextmanager
        def display(_evaluation):
            yield lambda message, fraction, rows: renders.append((clock[0], message, fraction, rows)), lambda _: None, True
        def backend(_command, _stage, _root, _log, update, *_args, **_kwargs):
            for index in range(1, 31):
                clock[0] = 10 + index * 0.02
                update(ProgressLine(f"Running rollout with at most 300 steps: 10%|#| {index}/300", 1))
            clock[0] = 11
            return {"overall": {"n_episodes": 120}}
        settings = {"adapter": "native", "model": "smolvla", "eval": {"episodes": 3, "batch": 3, "parallel_tasks": 4}}
        stage = Stage("eval", "native", ["unused"], (), 120, eval_batches=1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"root": str(root), "settings": settings, "runtime": {}, "stages": [asdict(stage)],
                   "verbose": False, "conda": None}
            with patch("runner.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("runner.run_stage", side_effect=backend), patch("runner.progress_display", display), \
                 contextlib.redirect_stdout(io.StringIO()):
                run_job(job, root)
        updates = [r for r in renders if 10 < r[0] < 11]
        self.assertGreater(len(updates), 2)
        self.assertTrue(all(b[0]-a[0] >= 0.1-1e-9 for a,b in zip(renders[:-1],renders[1:-1])))
        self.assertTrue(all(len(r[3]) == 4 for r in updates))
        self.assertGreater(updates[-1][2], updates[0][2])
        self.assertTrue(all("Estimated Time of Completion: N/A" not in r[1] for r in updates))

    def test_plain_unidentified_parallel_lines_do_not_fake_one_episode(self):
        episodes = EpisodeProgress(parallel=True)
        for count in (167, 157, 91):
            self.assertFalse(episodes.update(f"Running rollout with at most 300 steps: 50%|#| {count}/300"))
        self.assertIsNone(episodes.current())

    def test_legacy_labelled_progress_and_episode_counts_remain_supported(self):
        episodes = EpisodeProgress(parallel=True)
        episodes.update("Running rollout [suite/1] with at most 300 steps: 50%|#| 150/300")
        self.assertEqual(episodes.current(), ("suite/1", 150, 300))
        episodes.update("[Eval progress] Rollout ended: suite/1")
        self.assertIsNone(episodes.current())
        progress = self.progress()
        progress.update("[Eval progress] Episodes completed: 5", 1)
        progress.update(ProgressLine("Stepping through eval batches: 100%|#| 2/2", 0, closed=True), 2)
        self.assertEqual(progress.count, 5)

    def test_unfinished_and_ambiguous_bars_never_become_completed_episodes(self):
        for text in (
            "\rStepping through eval batches: 50%|#| 1/2\n",
            "\rStepping through eval batches: 100%|#| 2/2\nwarning\n\rRunning rollout with at most 6 steps: 0%|#| 0/6\x1b[A",
        ):
            progress = self.progress()
            for index, line in enumerate(read_events(text, 1), 1):
                progress.update(line, index)
            self.assertEqual(progress.count, 0)

    def test_actual_subprocess_pipe_preserves_native_controls_and_updates_progress(self):
        progress = self.progress()
        episodes = EpisodeProgress(parallel=True)
        counts = []
        def update(line):
            episodes.update(line)
            if progress.update(line, len(counts) + 1):
                counts.append(progress.count)
        command = [sys.executable, "-B", "-c",
                   "import json,sys;from pathlib import Path;"
                   "sys.stdout.write(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['trace']);sys.stdout.flush()",
                   str(FIXTURE.resolve())]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_stage(command, Stage("eval", "native", command, (), 40, eval_batches=2),
                      root, root / "eval.log", update)
            with (root / "eval.log").open(encoding="utf-8", newline="") as log:
                self.assertEqual(log.read(), self.fixture["trace"].replace("\n", os.linesep))
        self.assertEqual(counts, list(range(5, 41, 5)))
        self.assertIsNone(episodes.current())


if __name__ == "__main__":
    unittest.main()
