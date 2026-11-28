"""Time estimates smooth progress observations, independently of data batch size."""

import unittest

from adapters import Stage
from runner import ETA_EMA_ALPHA, ETA_EMA_SPAN, STEP_EMA_ALPHA, STEP_EMA_SPAN, Progress, status_line


class ProgressTimingTests(unittest.TestCase):
    def test_training_uses_separate_ten_and_hundred_spans(self):
        self.assertEqual(ETA_EMA_SPAN, 100)
        self.assertEqual(ETA_EMA_ALPHA, 2 / 101)
        self.assertEqual(STEP_EMA_SPAN, 10)
        self.assertEqual(STEP_EMA_ALPHA, 2 / 11)
        for batch in (1, 12, 48):
            with self.subTest(batch=batch):
                progress = Progress(Stage("train", "native", [], (), 10),
                                    {"train": {"batch": batch}}, started_at=0)
                progress.update("step:1/10", 1)
                progress.update("step:2/10", 4)
                self.assertAlmostEqual(progress.rate, 105 / 101)
                self.assertAlmostEqual(progress.step_rate, 15 / 11)
                self.assertAlmostEqual(progress.eta(), 8 * 105 / 101)
                self.assertEqual(progress.count, 2)

    def test_partial_evaluation_uses_the_same_weight_instead_of_a_cumulative_average(self):
        progress = Progress(Stage("eval", "native", [], (), 10), {}, started_at=0)
        for units, when in ((0, 0), (1, 1), (2, 4)):
            progress.observe_episode_work(units, when)
        self.assertAlmostEqual(progress.work_rate, 105 / 101)
        self.assertAlmostEqual(progress.eta(4), 8 * 105 / 101)
        self.assertEqual(progress.count, 0)
        self.assertEqual(progress.fraction(), 0.2)

    def test_duplicate_or_retreating_work_does_not_add_rate_samples_or_erase_waiting_time(self):
        progress = Progress(Stage("eval", "native", [], (), 10), {}, started_at=0)
        progress.observe_episode_work(1, 1)
        progress.observe_episode_work(1, 2)
        progress.observe_episode_work(0.5, 2.5)
        self.assertEqual(progress.work_rate, 1)
        self.assertEqual(progress.work_anchor, (1, 1))
        progress.observe_episode_work(2, 4)
        self.assertAlmostEqual(progress.work_rate, 105 / 101)
        self.assertEqual(progress.work_units, 2)

    def test_evaluation_without_a_start_time_waits_for_a_measured_interval(self):
        progress = Progress(Stage("eval", "native", [], (), 10), {})
        progress.observe_episode_work(1, 3)
        self.assertIsNone(progress.eta())
        progress.observe_episode_work(2, 5)
        self.assertEqual(progress.work_rate, 2)
        self.assertEqual(progress.eta(), 16)

    def test_confirmed_evaluation_counts_also_keep_the_span_one_hundred_fallback(self):
        progress = Progress(Stage("eval", "native", [], (), 10),
                            {"eval": {"parallel_tasks": 4}}, started_at=0)
        progress.update("[Eval progress] Episodes completed: 1", 1)
        progress.update("[Eval progress] Episodes completed: 2", 4)
        self.assertAlmostEqual(progress.eta(), 8 * 105 / 101)

    def test_seconds_per_step_is_training_only_and_unavailable_before_measurement(self):
        self.assertIn("Seconds Per Step: N/A", status_line(0, 0, 10, "train", None))
        self.assertIn("Seconds Per Step: 1.364 s", status_line(20, 2, 10, "train", 8, step_seconds=15 / 11))
        evaluation = status_line(20, 2, 10, "eval", 8, average=2, step_seconds=15 / 11)
        self.assertNotIn("Seconds Per Step", evaluation)
        self.assertIn("Seconds Per Episode: 2.00 s", evaluation)
