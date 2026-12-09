"""Targeted profile contracts using real PyTorch ops when the dependency is installed."""
from pathlib import Path
import importlib.util
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def test_every_policy_with_a_repository_example_is_covered(self):
        from inference_profile_catalog import POLICY_NAMES, prediction_unit, process_boundary
        expected = {s.stem.removeprefix("format_") for s in (ROOT / "scripts").glob("format_*.py")}
        self.assertEqual(set(POLICY_NAMES), expected)
        self.assertEqual(len(expected), 27)
        for name in expected:
            self.assertTrue(prediction_unit(name))
        self.assertEqual(process_boundary("tinyvla"), "external_worker")

    def test_smolvla_groups_are_disjoint(self):
        from inference_profile_catalog import component_for
        names = ("model.vlm_with_expert.vlm.model.text_model.layers.0.mlp.down_proj.weight",
                 "model.vlm_with_expert.lm_expert.layers.0.mlp.down_proj.weight",
                 "model.action_in_proj.weight")
        self.assertEqual(len({component_for("smolvla", name) for name in names}), 3)

    def test_opt_in_menu_is_present(self):
        self.assertIn("추론 프로파일 검사", (ROOT / "executor/manage.py").read_text(encoding="utf-8"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class ParameterTraceTests(unittest.TestCase):
    def test_conditional_layer_shared_weights_and_functional_reads(self):
        import torch
        import torch.nn.functional as F
        from inference_profile_metrics import measure_inference
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.eye(3), requires_grad=False)
                self.b = self.a
                self.skipped = torch.nn.Parameter(torch.ones(3, 3))
            def forward(self, data, use_extra):
                x = F.linear(F.linear(data, self.a), self.b)
                return F.linear(x, self.skipped) if use_extra else x
        policy = Policy().eval()
        x = torch.tensor([[1., 2., 3.]])
        for branch, count in ((False, 9), (True, 18)):
            calls = []
            def predict():
                calls.append(True)
                return policy(x, branch)
            report = measure_inference(policy, predict, lambda n: n, warmups=1, repeats=3)
            self.assertEqual(len(calls), 5)
            info = report["parameters"]
            self.assertEqual(info["status"], "observed", info)
            self.assertEqual(info["total"], {"resident": 18, "used": count})
            self.assertEqual(sum(r["used"] for r in info["modules"].values()), count)
            self.assertEqual(sum(r["resident"] for r in info["modules"].values()), 18)
            timing = report["timing"]
            self.assertEqual(len(timing["samples_ms"]), 3)
            self.assertEqual(timing["mean_ms"], statistics.fmean(timing["samples_ms"]))
            self.assertGreater(timing["mean_ms"], 0)

    def test_post_compute_mask_is_not_a_skipped_layer(self):
        import torch
        from inference_profile_metrics import trace_inference
        policy = torch.nn.Linear(3, 2, bias=False).eval()
        trace = trace_inference(policy, lambda: policy(torch.ones(1, 3)) * 0, lambda n: "layer")
        self.assertEqual(trace["total"]["used"], 6)

    def test_inactive_queue_or_opaque_path_never_becomes_fake_count(self):
        import torch
        from inference_profile_metrics import measure_inference
        policy = torch.nn.Linear(2, 2).eval()
        report = measure_inference(policy, lambda: torch.zeros(2), lambda _: "layer", repeats=1, warmups=0)
        self.assertIsNone(report["parameters"]["total"]["used"])
        self.assertEqual(report["parameters"]["status"], "unavailable")
        self.assertGreater(report["timing"]["mean_ms"], 0)

    def test_rng_is_replayed_and_restored(self):
        import torch
        from inference_profile_metrics import measure_inference
        policy = torch.nn.Linear(2, 2).eval()
        rng_before = torch.get_rng_state().clone()
        draws = []
        def predict():
            x = torch.rand(1, 2)
            draws.append(x.detach().clone())
            return policy(x)
        measure_inference(policy, predict, lambda _: "layer", repeats=2, warmups=1)
        self.assertEqual(len(draws), 4)
        self.assertTrue(all(torch.equal(draws[0], x) for x in draws))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_embedding_metric_counts_table_once(self):
        import torch
        from inference_profile_metrics import trace_inference
        table = torch.nn.Embedding(8, 3).eval()
        args = torch.tensor([0, 0, 2])
        report = trace_inference(table, lambda: table(args), lambda _: "embedding")
        self.assertEqual(report["total"]["used"], 24)
