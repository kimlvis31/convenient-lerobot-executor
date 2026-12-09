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
        self.assertIn("Model Profiling", (ROOT / "executor/manage.py").read_text(encoding="utf-8"))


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

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class ProfileBoundaryTests(unittest.TestCase):
    def test_lazy_hidden_root_is_resolved_only_after_first_real_prediction(self):
        import torch
        from inference_profile_metrics import measure_inference
        policy = torch.nn.Linear(2, 2, bias=False).eval()
        hidden, counts = {}, []
        x = torch.ones(1, 2)

        def predict():
            counts.append(True)
            if not hidden:
                hidden["encoder"] = torch.nn.Linear(2, 1, bias=False).eval()
            return hidden["encoder"](policy(x))

        def roots():
            self.assertGreater(len(counts), 0, "lazy module was resolved before inference")
            yield "hidden", hidden["encoder"]

        report = measure_inference(policy, predict, lambda n: n.split(".")[0], extra_roots=roots,
                                   warmups=0, repeats=2)
        self.assertEqual(len(report["timing"]["samples_ms"]), 2)
        self.assertEqual(report["parameters"]["trace_sample_count"], 1)
        self.assertEqual(report["parameters"]["total"], {"resident": 6, "used": 6})
        self.assertEqual(report["parameters"]["modules"]["hidden"], {"resident": 2, "used": 2})

    def test_unresolved_external_weights_preserve_timing(self):
        import torch
        from inference_profile_metrics import measure_inference
        policy = torch.nn.Linear(2, 2).eval()
        x = torch.ones(1, 2)

        def missing():
            raise ValueError("external encoder inaccessible")

        result = measure_inference(policy, lambda: policy(x), lambda n: "encoder", extra_roots=missing,
                                   warmups=0, repeats=2)
        self.assertEqual(len(result["timing"]["samples_ms"]), 2)
        trace = result["parameters"]
        self.assertEqual(trace["status"], "unavailable")
        self.assertEqual(trace["trace_sample_count"], 0)
        self.assertIn("external encoder inaccessible", trace["reason"])
        self.assertIsNone(trace["total"]["used"])

    def test_disjoint_flat_storage_does_not_count_the_neighbor(self):
        import torch
        from inference_profile_metrics import trace_inference
        flat = torch.arange(8, dtype=torch.float32)
        policy = torch.nn.Module().eval()
        policy.left = torch.nn.Parameter(flat[:4])
        policy.right = torch.nn.Parameter(flat[4:])

        def predict():
            # Creating a view of the left tensor is not a numerical weight read.
            policy.left.view(2, 2)
            return policy.right[1::2].sum()

        report = trace_inference(policy, predict, lambda n: n)
        self.assertEqual(report["status"], "observed", report)
        self.assertEqual(report["total"], {"resident": 8, "used": 4})
        self.assertEqual(report["modules"]["left"]["used"], 0)
        self.assertEqual(report["modules"]["right"]["used"], 4)

    def test_partially_overlapping_parameter_views_have_no_spurious_total(self):
        import torch
        from inference_profile_metrics import trace_inference
        flat = torch.arange(6, dtype=torch.float32)
        policy = torch.nn.Module().eval()
        policy.left = torch.nn.Parameter(flat[:4])
        policy.right = torch.nn.Parameter(flat[2:])
        report = trace_inference(policy, lambda: policy.left.sum() + policy.right.sum(), lambda n: n)
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("Overlapping", report["reason"])
        self.assertIsNone(report["total"]["used"])

    def test_real_compiled_instance_method_is_detected_without_running_compiler(self):
        import torch
        from inference_profile_metrics import trace_inference
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile unavailable")
        policy = torch.nn.Linear(2, 2, bias=False).eval()
        # Wrap only an arbitrary bound method; no OptimizedModule and no loading-time flag.
        policy.sample_actions = torch.compile(policy.forward, backend="eager")
        if not hasattr(policy.sample_actions, "_torchdynamo_orig_callable"):
            self.skipTest("this installation disabled the torch.compile wrapper")
        report = trace_inference(policy, lambda: self.fail("compiled call must not be traced"), lambda n: n)
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("compiled", report["reason"].lower())
        self.assertIsNone(report["total"]["used"])

    def test_existing_python_profile_hook_is_not_replaced(self):
        import sys
        import torch
        from inference_profile_metrics import trace_inference
        policy = torch.nn.Linear(2, 2).eval()
        previous = sys.getprofile()
        def observer(frame, event, arg):
            return None
        try:
            sys.setprofile(observer)
            trace = trace_inference(policy, lambda: policy(torch.zeros(1, 2)), lambda n: n)
            self.assertIs(sys.getprofile(), observer)
        finally:
            sys.setprofile(previous)
        self.assertEqual(trace["status"], "unavailable")
        self.assertIn("existing Python profiler", trace["reason"])

    def test_raw_weight_pointer_escape_is_not_reported_as_partial_success(self):
        import torch
        from inference_profile_metrics import trace_inference
        policy = torch.nn.Linear(2, 2).eval()
        def predict():
            # The normal bias read would otherwise hide a missed raw access to the weight.
            computed = policy.bias * 2
            policy.weight.data_ptr()
            return computed
        trace = trace_inference(policy, predict, lambda n: n)
        self.assertEqual(trace["status"], "unavailable", trace)
        self.assertIn("data_ptr", trace["reason"])
        self.assertIsNone(trace["total"]["used"])

class ProfileDefaultsTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import inference_profile_defaults as defaults

        self.defaults = defaults
        self.checkpoint = ROOT / "local/checkpoint"
        self.data = ROOT / "datasets/example/libero"
        self.inputs = {"observation.state": {"type": "STATE", "shape": [8]},
                       "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]}}
        self.recorded = {"observation.state": {"dtype": "float32", "shape": [8]},
                         "observation.images.image": {"dtype": "video", "shape": [256, 256, 3]}}
        self.files = {self.checkpoint / "config.json": {"type": "smolvla", "input_features": self.inputs},
                      self.data / "selection.json": defaults.metadata(ROOT / "datasets/example/selection.json"),
                      self.data / "meta/info.json": {"features": self.recorded}}
        original = defaults.metadata

        def read_metadata(path):
            if path in (ROOT / "datasets/example/assets.json", ROOT / "datasets/example/selection.json"):
                return original(path)
            return self.files.get(path, {})

        self.enterContext(patch.object(defaults, "metadata", side_effect=read_metadata))
        self.require = self.enterContext(patch.object(defaults, "require", side_effect=lambda path: path))
        self.supported = {"robot"}
        self.envs = SimpleNamespace(names={"robot", "other"}, catalog=lambda name: {
            "policies": {"smolvla": name in self.supported}})

    def resolve(self):
        return self.defaults.resolve_profile_defaults("smolvla", str(self.checkpoint), ROOT,
                                                      self.envs, "robot")

    def assert_unavailable(self):
        env, data, reason = self.resolve()
        self.assertIsNone(env)
        self.assertIsNone(data)
        self.assertTrue(reason)

    def test_matching_schema_and_pinned_example_choose_supported_environment(self):
        for supported, expected in [({"robot", "other"}, "robot"), ({"other"}, "other")]:
            with self.subTest(supported=supported):
                self.supported = supported
                env, data, reason = self.resolve()
                self.assertIsNone(reason)
                self.assertEqual(env, expected)
                self.assertEqual((data["dataset"], Path(data["dataset_root"]), data["episode"], data["frame"]),
                                 ("lerobot/libero", self.data, 886, 0))

    def test_no_installed_environment_supports_policy(self):
        self.supported.clear()
        self.assert_unavailable()

    def test_ambiguous_environment_or_wrong_policy_cannot_start_automatically(self):
        self.envs.names.add("third")
        self.supported = {"other", "third"}
        self.assert_unavailable()
        self.supported = {"robot"}
        self.files[self.checkpoint / "config.json"]["type"] = "act"
        self.assert_unavailable()


    def test_missing_or_incompatible_observations_are_not_selected(self):
        for key, shape in [("observation.state", [9]), ("observation.images.image", [256, 256, 1]),
                           ("observation.images.image", None)]:
            with self.subTest(key=key, shape=shape):
                if shape is None:
                    self.recorded.pop(key)
                else:
                    self.recorded[key]["shape"] = shape
                self.assert_unavailable()
                if key == "observation.state":
                    self.recorded[key]["shape"] = [8]

    def test_unverified_selection_or_missing_asset_is_not_used(self):
        selection = self.files[self.data / "selection.json"]
        self.files[self.data / "selection.json"] = dict(selection, dataset_revision="unverified")
        self.assert_unavailable()
        self.files[self.data / "selection.json"] = selection
        self.require.side_effect = FileNotFoundError("Recorded frame missing")
        self.assert_unavailable()


class ProfileMenuAndWorkerTests(unittest.TestCase):
    def _automatic_menu(self, resolution, *after_checkpoint):
        from contextlib import nullcontext, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        from inference_profile_catalog import POLICY_NAMES
        from inventory import Inventory
        import manage

        envs = SimpleNamespace(names={"robot", "fallback"}, catalog=lambda _: {})
        row = sorted(POLICY_NAMES).index("smolvla") + 1
        answers = ("5", "", str(row), "local/checkpoint", *after_checkpoint, "6")
        child = SimpleNamespace(stdout=StringIO("No inference in menu tests\n"), wait=lambda: 1)
        menu = StringIO()
        with patch("sys.stdin", StringIO("\n".join(answers) + "\n")), redirect_stdout(menu), \
                patch("inference_profile_defaults.resolve_profile_defaults", return_value=resolution) as resolve, \
                patch("process_lifecycle.owned_process", return_value=nullcontext(child)) as launch:
            self.assertIsNone(manage.wizard({}, Inventory(), ROOT, conda="conda", native_env="robot",
                                            environment_session=envs))
        resolve.assert_called_once_with("smolvla", "local/checkpoint", ROOT, envs, "robot")
        output = menu.getvalue()
        self.assertLess(output.index("Profiling Setup"), output.index("Policy to Profile"))
        self.assertIn("1. Use Automatic Defaults [Default]", output)
        self.assertIn("2. Use Custom Settings", output)
        self.assertNotIn("Training Dataset:", output)
        self.assertNotRegex(output, r"[\uac00-\ud7a3]")
        return launch, output

    def test_automatic_profile_uses_recorded_frame_and_offline_worker_after_checkpoint(self):
        from inference_profile import parser

        root = ROOT / "datasets/example/libero"
        data = {"dataset": "lerobot/libero", "dataset_root": str(root), "episode": 886,
                "frame": 0, "basis": "Local example"}
        launch, output = self._automatic_menu(("fallback", data, None))
        launch.assert_called_once()
        command = launch.call_args.args[0]
        self.assertEqual(command[:5], ["conda", "run", "--no-capture-output", "-n", "fallback"])
        worker = command.index(str(ROOT / "executor/inference_profile.py"))
        args = parser().parse_args(command[worker + 1:])
        self.assertEqual((args.policy, args.checkpoint, args.dataset, args.dataset_root, args.episode,
                          args.frame, args.warmups, args.repeats, args.device),
                         ("smolvla", "local/checkpoint", "lerobot/libero", root, 886, 0, 3, 10, None))
        for variable in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertEqual(launch.call_args.kwargs["env"][variable], "1")
        for label in ("Use a Dataset Repository", "Enter a Path Manually", "Warmup Runs [Default:"):
            self.assertNotIn(label, output)

    def test_incompatible_automatic_profile_returns_without_launching_by_default(self):
        reason = "The recorded cameras do not match the checkpoint."
        launch, output = self._automatic_menu((None, None, reason), "")
        self.assertIn(reason, output)
        launch.assert_not_called()

    def test_explicit_fallback_reuses_selected_checkpoint_for_custom_settings(self):
        from inference_profile import parser

        launch, output = self._automatic_menu((None, None, "Unknown schema"), "2", "1", "1",
                                               "other/data", "17", "5", "cpu", "", "2", "9")
        launch.assert_called_once()
        command = launch.call_args.args[0]
        worker = command.index(str(ROOT / "executor/inference_profile.py"))
        args = parser().parse_args(command[worker + 1:])
        self.assertEqual((args.checkpoint, args.dataset, args.episode, args.frame, args.repeats),
                         ("local/checkpoint", "other/data", 17, 5, 9))
        self.assertIn("Observation Dataset", output)


    def test_interactive_profile_runs_in_chosen_env_with_genuine_dataset_selection(self):
        from contextlib import nullcontext, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        import json
        import manage
        from inventory import Inventory
        from inference_profile_catalog import POLICY_NAMES
        from inference_profile import parser

        row = sorted(POLICY_NAMES).index("smolvla") + 1
        report = {"policy": "smolvla", "checkpoint": "local/checkpoint", "dataset": "local/data",
                  "dataset_episode": 886, "dataset_frame": 7, "unit": "chunk", "device": "cpu",
                  "batch_size": 1, "timing": {"mean_ms": 2.5, "median_ms": 2.4, "p95_ms": 3,
                                               "warmups": 1, "repeats": 4},
                  "parameters": {"modules": {"vision": {"resident": 8, "used": 4}},
                                 "total": {"resident": 8, "used": 4}}}
        envs = SimpleNamespace(names={"robot"}, catalog=lambda _: {})
        answers = ("5", "2", str(row), "local/checkpoint", "1", "1", "local/data", "886", "7",
                   "cpu", "", "1", "4", "6")
        for code, line in [(0, "PROFILE_RESULT " + json.dumps(report)), (1, "Native error: camera missing")]:
            with self.subTest(code=code):
                child = SimpleNamespace(stdout=StringIO(line + "\n"), wait=lambda: code)
                menu = StringIO()
                with patch("sys.stdin", StringIO("\n".join(answers) + "\n")), redirect_stdout(menu),                      patch("process_lifecycle.owned_process", return_value=nullcontext(child)) as launch:
                    result = manage.wizard({}, Inventory(), ROOT, conda="conda", native_env="robot",
                                           environment_session=envs)
                self.assertIsNone(result)
                command = launch.call_args.args[0]
                self.assertEqual(command[:5], ["conda", "run", "--no-capture-output", "-n", "robot"])
                worker_index = command.index(str(ROOT / "executor" / "inference_profile.py"))
                args = parser().parse_args(command[worker_index + 1:])
                self.assertEqual((args.policy, args.checkpoint, args.dataset, args.episode, args.frame,
                                  args.warmups, args.repeats, args.device),
                                 ("smolvla", "local/checkpoint", "local/data", 886, 7, 1, 4, "cpu"))
                self.assertEqual(launch.call_args.kwargs["cwd"], ROOT)
                if code:
                    self.assertIn("Model Profiling Failed\nNative error: camera missing", menu.getvalue())
                else:
                    self.assertIn("Mean 2.500", menu.getvalue())
                    self.assertIn("Total | 8 | 4", menu.getvalue())

    def test_profile_worker_compiles_actual_tinyvla_loader_in_memory(self):
        import ast
        import sys
        from unittest.mock import patch
        from inference_profile_tiny import build_profile_worker

        source_dir = ROOT / "externals/TinyVLA"
        source = (source_dir / "runtime/tinyvla_loader.py").read_text(encoding="utf-8")
        path = source_dir / "lerobot_policy_tinyvla/src/lerobot_policy_tinyvla/worker_builder.py"
        name = "lerobot_policy_tinyvla.worker_builder"
        spec = importlib.util.spec_from_file_location(name, path)
        builder = importlib.util.module_from_spec(spec)
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), builder.__dict__)
        original, digest = builder.build_worker(source)
        with patch.dict(sys.modules, {name: builder}):
            generated, got_digest = build_profile_worker(source)
        self.assertEqual(digest, got_digest)
        self.assertNotIn("from inference_profile_metrics import trace_inference", original)
        compile(generated, "profile-worker", "exec")
        calls = [node for node in ast.walk(ast.parse(generated)) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "trace_inference"]
        self.assertEqual(len(calls), 1)
        self.assertEqual([arg.id for arg in calls[0].args[:2]], ["model", "run_action_model"])

    def test_tiny_worker_readiness_and_external_runtime_metadata(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import json
        from inference_profile_tiny import describe_worker, prepare_worker

        order = []
        ready_path = MagicMock()
        def read_ready(**kwargs):
            order.append("ready")
            return json.dumps({"status": "TINYVLA_READY", "profile_device": "cuda:1",
                               "profile_device_name": "worker device", "seed": 42,
                               "versions": {"torch": "worker-version"}})
        ready_path.read_text.side_effect = read_ready
        channel = MagicMock()
        channel.__truediv__.return_value = ready_path
        policy = SimpleNamespace(_ensure_worker=lambda: order.append("load"), _channel=channel)
        worker = prepare_worker(policy)
        self.assertEqual(order, ["load", "ready"])
        result = {"device": "cpu", "torch_version": "proxy-version", "timing": {}}
        describe_worker(result, worker)
        self.assertEqual(result["device"], "cuda:1")
        self.assertEqual(result["proxy_device"], "cpu")
        self.assertEqual(result["torch_version"], "worker-version")
        self.assertEqual(result["proxy_torch_version"], "proxy-version")
        self.assertIn("worker RNG advances", result["timing"]["sampling"])
        self.assertIn("model loading", result["timing"]["method"])

    def test_checkpoint_action_dimensions_are_preserved_with_real_observation_schema(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from inference_profile import load_observation_policy

        def feature(kind, size):
            return SimpleNamespace(type=SimpleNamespace(value=kind), shape=(size,))
        obs = feature("STATE", 8)
        labels = feature("ACTION", 7)
        meta = SimpleNamespace(features={"observation.state": obs, "action": labels})
        for adapter, width in ((False, 20), (True, 20), (False, 7)):
            with self.subTest(adapter=adapter, action_width=width):
                cfg = SimpleNamespace(type="xvla", pretrained_path="checkpoint",
                                      pretrained_revision="saved-revision", device="cpu", use_peft=adapter,
                                      input_features={"observation.state": feature("STATE", 9)},
                                      output_features={"action": feature("ACTION", width)})
                policy = MagicMock()
                policy_cls = MagicMock()
                policy_cls.from_pretrained.return_value = policy
                factory = MagicMock()
                factory.make_policy.return_value = policy
                factory.get_policy_class.return_value = policy_cls
                modules = {"lerobot.policies.factory": factory,
                           "lerobot.policies.utils": MagicMock(),
                           "lerobot.utils.feature_utils": SimpleNamespace(dataset_to_policy_features=lambda f: f),
                           "lerobot.envs.configs": SimpleNamespace(HubEnvConfig=SimpleNamespace)}
                with patch.dict(sys.modules, modules):
                    loaded, different, notices = load_observation_policy(cfg, meta, {})
                self.assertIs(loaded, policy)
                self.assertEqual(different, width != 7)
                self.assertEqual(cfg.output_features["action"].shape, (width,))
                self.assertTrue(any("recorded shape (8,)" in notice for notice in notices))
                if width == 7:
                    factory.make_policy.assert_called_once_with(cfg=cfg, ds_meta=meta, rename_map={})
                elif adapter:
                    policy_cls.from_pretrained.assert_not_called()
                    call = factory.make_policy.call_args.kwargs
                    self.assertIs(call["cfg"], cfg)
                    self.assertNotIn("ds_meta", call)
                    self.assertEqual(call["env_cfg"].features, {"observation.state": obs})
                    self.assertEqual(call["env_cfg"].features_map, {"observation.state": "observation.state"})
                else:
                    factory.make_policy.assert_not_called()
                    policy_cls.from_pretrained.assert_called_once_with(pretrained_name_or_path="checkpoint",
                                                                       config=cfg, revision="saved-revision")
                    policy.to.assert_called_once_with("cpu")
