"""Replay native terminal output; no evaluation-engine replacements are used."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from adapters import Stage
from progress_output import NativeProgressOutput, ProgressLine
from runner import EpisodeProgress, Progress, run_stage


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
