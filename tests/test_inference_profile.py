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

    def test_environment_fallback_is_stable_and_wrong_policy_is_rejected(self):
        self.envs.names.add("third")
        self.supported = {"other", "third"}
        self.assertEqual(self.resolve()[0], "other")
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

    def test_recorded_inventory_fallback_respects_split_or_uses_first_row(self):
        from unittest.mock import patch

        data = ROOT / "other/recording"
        info = {"repo_id": "lab/recording", "features": self.recorded}
        self.files[data / "meta/info.json"] = info
        self.files.pop(self.data / "selection.json")
        with patch.object(Path, "rglob", return_value=[data / "data/frame.parquet"]), \
                patch.object(Path, "is_file", autospec=True, side_effect=lambda path: path in self.files):
            for split, expected in [(None, None), ({"train_episodes": [0, 3]}, 0),
                                    ({"train_episodes": [12]}, 12)]:
                if split:
                    self.files[data / "selection.json"] = split
                with self.subTest(split=split):
                    env, sample, reason = self.defaults.resolve_profile_defaults(
                        "smolvla", str(self.checkpoint), ROOT, self.envs, "robot", datasets=[(data, info)])
                    self.assertIsNone(reason)
                    self.assertEqual((env, sample["dataset"], sample["episode"], sample["frame"]),
                                     ("robot", "lab/recording", expected, 0))

    def test_tinyvla_requires_a_working_bridge_environment(self):
        self.envs.catalog = lambda name: {"tinyvla_bridge": name == "other"}
        self.assertEqual(self.defaults.resolve_profile_environment(self.envs, "robot", "tinyvla"), "other")
        self.envs.catalog = lambda name: {"tinyvla_bridge": True, "runtime_issue": "Bridge cannot load"}
        with self.assertRaisesRegex(ValueError, "Bridge cannot load"):
            self.defaults.resolve_profile_environment(self.envs, "robot", "tinyvla")

    def test_unverified_selection_or_missing_asset_is_not_used(self):
        selection = self.files[self.data / "selection.json"]
        self.files[self.data / "selection.json"] = dict(selection, dataset_revision="unverified")
        self.assert_unavailable()
        self.files[self.data / "selection.json"] = selection
        self.require.side_effect = FileNotFoundError("Recorded frame missing")
        self.assert_unavailable()


class ProfileMenuAndWorkerTests(unittest.TestCase):
    def _profile_menu(self, *answers, plugin=None, recorded=None, available=True, report=None):
        from contextlib import nullcontext, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        import json
        import manage
        from inference_profile_catalog import POLICY_NAMES
        from inventory import Inventory

        model = "lab_policy" if plugin else "smolvla"
        catalog = plugin or {"policies": {model: True}}
        envs = SimpleNamespace(names={"robot", "fallback"},
                               catalog=lambda name: catalog if available and name == "fallback" else {},
                               custom_policy_names=lambda: {"lab_policy"} if plugin else set())
        row = len(POLICY_NAMES) + 1 if plugin else sorted(POLICY_NAMES).index(model) + 1
        responses = ("5", str(row), "local/checkpoint", *answers, "6")
        line = "PROFILE_RESULT " + json.dumps(report) if report else "Native error: camera missing"
        child = SimpleNamespace(stdout=StringIO(line + "\n"), wait=lambda: 0 if report else 1)
        menu = StringIO()
        with patch("sys.stdin", StringIO("\n".join(responses) + "\n")), redirect_stdout(menu), \
                patch("inference_profile_defaults.resolve_recorded_sample", return_value=recorded) as resolve, \
                patch("process_lifecycle.owned_process", return_value=nullcontext(child)) as launch:
            self.assertIsNone(manage.wizard({}, Inventory(), ROOT, conda="conda", native_env="robot",
                                            environment_session=envs))
        if recorded is None:
            resolve.assert_not_called()
        else:
            resolve.assert_called_once_with(model, "local/checkpoint", ROOT, datasets=[])
        output = menu.getvalue()
        self.assertLess(output.index("Policy to Profile"), output.index("Model Path or Repository Name"))
        self.assertLess(output.index("Model Path or Repository Name"), output.index("Profiling Input"))
        self.assertIn("1. Dummy Input [Default]", output)
        self.assertIn("2. Recorded Dataset", output)
        for prompt in ("Profiling Setup", "Use Custom Settings", "Use a Dataset Repository",
                       "Training Dataset:", "Warmup Runs [Default:", "Inference Device (", "Layer Skip Scheme"):
            self.assertNotIn(prompt, output)
        self.assertNotRegex(output, r"[\uac00-\ud7a3]")
        if launch.called:
            launch.assert_called_once()
            self.assertEqual(launch.call_args.kwargs["cwd"], ROOT)
            for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
                self.assertEqual(launch.call_args.kwargs["env"][key], "1")
            self.assertNotIn("--policy-options", launch.call_args.args[0])
        return launch, output

    def _plugin_catalog(self):
        from unittest.mock import patch
        options = {"layer_skip_scheme": {"choices": ["first", "alternate"], "default": "first"}}
        self.enterContext(patch("custom_policies.load_custom_policies",
                                return_value={"lab_policy": {"policy_options": options}}))
        return {"custom_policies": ["lab_policy"], "policies": {"lab_policy": True},
                "policy_fields": {"lab_policy": ["layer_skip_scheme"]}}

    def test_external_profile_keeps_checkpoint_options_even_with_multiple_choices(self):
        launch, output = self._profile_menu("", plugin=self._plugin_catalog())
        self.assertIn("lab_policy [Custom Policy]", output)
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--policy") + 1], "lab_policy")
        self.assertNotIn("--dataset", command)

    def test_external_policy_choices_reach_native_commands_without_losing_extra_flags(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from adapters import NativeAdapter
        from inventory import Inventory
        import manage

        catalog = self._plugin_catalog()
        answers = ("1", "lab/data", "1", "", "", "", "", "", "3", "--num_workers=2",
                   "", "", "", "", "", "", "2", "--policy.use_amp=false")
        with patch("sys.stdin", StringIO("\n".join(answers) + "\n")), redirect_stdout(StringIO()):
            train = manage.native_train(False, Inventory(), "lab_policy", catalog)
            evaluation = manage.eval_settings("lab_policy", False, train, Inventory(), "pusht", catalog)
        job = {"model": "lab_policy", "train": train, "eval": evaluation}
        adapter = NativeAdapter(job, "run", ROOT, None, {"native": "robot"})
        training = adapter.train().arguments
        evaluation = adapter.evaluate(after_training=True).arguments
        self.assertIn("--policy.type=lab_policy", training)
        self.assertIn("--num_workers=2", training)
        self.assertIn("--policy.layer_skip_scheme=alternate", training)
        self.assertIn("--policy.layer_skip_scheme=first", evaluation)
        self.assertIn("--policy.use_amp=false", evaluation)

    def test_external_policy_rejects_unknown_or_duplicate_override(self):
        from unittest.mock import patch
        import manage

        catalog = self._plugin_catalog()
        options = manage.custom_policy_choices("lab_policy", catalog)
        with patch("manage.choose", return_value="alternate"), \
                patch("manage.extra_flags", return_value=["--policy.layer_skip_scheme=first"]):
            with self.assertRaisesRegex(ValueError, "once"):
                manage.custom_extra_flags("lab_policy", catalog, options)
            catalog["policy_fields"]["lab_policy"] = []
            with self.assertRaisesRegex(ValueError, "layer_skip_scheme"):
                manage.custom_extra_flags("lab_policy", catalog, options)

    def test_dummy_is_default_and_uses_a_compatible_environment_without_data(self):
        from inference_profile import parser
        launch, output = self._profile_menu("")
        command = launch.call_args.args[0]
        self.assertEqual(command[:5], ["conda", "run", "--no-capture-output", "-n", "fallback"])
        worker = command.index(str(ROOT / "executor/inference_profile.py"))
        args = parser().parse_args(command[worker + 1:])
        self.assertEqual((args.policy, args.checkpoint, args.warmups, args.repeats, args.device),
                         ("smolvla", "local/checkpoint", 3, 10, None))
        for flag in ("--dataset", "--dataset-root", "--episode", "--frame", "--rename-map", "--device"):
            self.assertNotIn(flag, command)
        self.assertIn("Model Profiling Failed", output)
        self.assertIn("Native error: camera missing", output)

    def test_recorded_mode_forwards_resolved_sample_and_displays_profile(self):
        from inference_profile import parser
        root = ROOT / "datasets/example/libero"
        sample = {"dataset": "lerobot/libero", "dataset_root": str(root),
                  "episode": 886, "frame": 7, "basis": "Local sample"}
        report = {"policy": "smolvla", "checkpoint": "local/checkpoint", "dataset": "lerobot/libero",
                  "dataset_episode": 886, "dataset_frame": 7, "unit": "chunk", "device": "cpu",
                  "input_mode": "recorded", "input_scope": "Recorded observation", "input_shapes": {},
                  "batch_size": 1, "timing": {"mean_ms": 2.5, "median_ms": 2.4, "p95_ms": 3,
                                               "warmups": 3, "repeats": 10},
                  "parameters": {"modules": {"vision": {"resident": 8, "used": 4}},
                                 "total": {"resident": 8, "used": 4}}}
        launch, output = self._profile_menu("2", recorded=(sample, None), report=report)
        command = launch.call_args.args[0]
        worker = command.index(str(ROOT / "executor/inference_profile.py"))
        args = parser().parse_args(command[worker + 1:])
        self.assertEqual((args.dataset, args.dataset_root, args.episode, args.frame),
                         ("lerobot/libero", root, 886, 7))
        self.assertIn("Mean 2.500", output)
        self.assertIn("Total | 8 | 4", output)

    def test_missing_recording_never_silently_switches_to_dummy(self):
        unavailable = (None, "No compatible recording")
        launch, output = self._profile_menu("2", "", recorded=unavailable)
        self.assertIn("Recorded Dataset Unavailable", output)
        self.assertIn("No compatible recording", output)
        launch.assert_not_called()
        launch, output = self._profile_menu("2", "2", recorded=unavailable)
        self.assertIn("Use Dummy Input", output)
        self.assertNotIn("--dataset", launch.call_args.args[0])

    def test_missing_runtime_explains_failure_without_manual_setup(self):
        for answer in ("", "2"):
            with self.subTest(answer=answer):
                launch, output = self._profile_menu(answer, available=False)
                self.assertIn("No installed Conda environment", output)
                self.assertNotIn("Use Dummy Input", output)
                launch.assert_not_called()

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


class ExternalProfileTests(unittest.TestCase):
    def test_private_checkpoint_must_stay_in_its_own_policy_folder(self):
        from unittest.mock import patch
        from custom_policies import default_checkpoint_path

        folder = ROOT / "custom_models/demo"
        export = folder / "checkpoints/base"
        self.assertEqual(default_checkpoint_path(str(export), "demo"), export)
        external = ROOT.parent / "external-export"
        self.assertEqual(default_checkpoint_path(str(external), "demo"), external)
        for invalid in (ROOT / "executor", ROOT / "custom_models", ROOT / "custom_models/other/base",
                        folder / "../../executor", ROOT / "custom_models/.gitkeep"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                default_checkpoint_path(str(invalid), "demo")

        original = Path.resolve
        for target in (ROOT / "executor", ROOT / "custom_models/other", external):
            def redirect(path):
                return target if path == export else original(path)
            with self.subTest(target=target), patch.object(Path, "resolve", redirect), self.assertRaises(ValueError):
                default_checkpoint_path(str(export), "demo")

    def test_local_descriptor_is_data_only_and_cannot_override_builtins(self):
        import json
        import os
        from unittest.mock import patch
        from custom_policies import default_checkpoint_path, load_custom_policies, validate_policy_options

        spec = {"choices": [0, 1], "default": 0}
        entry = {"prediction": "action_chunk", "components": "smolvla",
                 "default_checkpoint": str(ROOT.parent / "export"), "policy_options": {"scheme": spec}}
        self.assertEqual(default_checkpoint_path(entry["default_checkpoint"]), ROOT.parent / "export")
        for invalid in ("relative/model", str(ROOT / "inside"), 123, None):
            with self.assertRaises(ValueError):
                default_checkpoint_path(invalid)
        with patch.dict(os.environ, {"CONVLEX_CUSTOM_POLICIES": str(ROOT / "inside.json")}):
            with self.assertRaisesRegex(ValueError, "outside"):
                load_custom_policies()
        with patch.dict(os.environ, {"CONVLEX_CUSTOM_POLICIES": str(ROOT.parent / "outside.json")}), \
                patch.object(Path, "read_text") as read:
            read.return_value = json.dumps({"policies": {"demo": entry}})
            self.assertEqual(load_custom_policies(), {"demo": entry})
            self.assertEqual(validate_policy_options("demo", {"scheme": 1}, ["scheme"]), {"scheme": 1})
            for values in ({"scheme": True}, {"scheme": 2}, {"unknown": 0}):
                with self.assertRaises(ValueError):
                    validate_policy_options("demo", values)
            for bad in ({"smolvla": entry}, {"demo": {"module": "untrusted"}},
                        {"demo": {"policy_options": {"device": spec}}},
                        {"demo": {"prediction": "arbitrary_method"}},
                        {"demo": {"policy_options": {"field": {"choices": [1, True], "default": 1}}}}):
                read.return_value = json.dumps({"policies": bad})
                with self.assertRaises(ValueError):
                    load_custom_policies()
            read.return_value = '{"policies": {"demo": {}, "demo": {}}}'
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_custom_policies()

    def test_generic_call_chunk_opt_in_and_exclusive_component_names(self):
        from unittest.mock import Mock
        from inference_profile_catalog import component_for, predict_once, prediction_unit

        policy = Mock()
        batch = {"observation.state": 1}
        self.assertIs(predict_once("demo", policy, batch), policy.select_action.return_value)
        self.assertIn("select_action", prediction_unit("demo"))
        self.assertEqual(component_for("demo", "model.encoder.weight"), "Other / encoder")
        options = {"prediction": "action_chunk", "components": {"model": "Base", "model.encoder": "Encoder"}}
        self.assertIs(predict_once("demo", policy, batch, options), policy.predict_action_chunk.return_value)
        self.assertIn("chunk", prediction_unit("demo", options))
        self.assertEqual(component_for("demo", "model.encoder.weight", options), "Encoder")
        self.assertEqual(component_for("demo", "model.encoder2.weight", options), "Base")
        self.assertEqual(component_for("demo", "model.vlm_with_expert.lm_expert.layers.0.weight",
                                       {"components": "smolvla"}), "Action expert")

    def test_native_config_accepts_only_registered_fields_and_reports_applied_values(self):
        from dataclasses import dataclass
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from inference_profile import effective_policy_options, external_profile_config, format_report

        @dataclass
        class DemoConfig:
            type: str = "demo"
            scheme: str = "saved"

        DemoConfig.__module__ = "lerobot_policy_demo.configuration_demo"
        loader = Mock()
        loader.get_known_choices.return_value = {}
        args = SimpleNamespace(policy="demo", checkpoint="local", policy_options='{"scheme":"alternate"}')
        with self.assertRaisesRegex(ValueError, "registered"):
            external_profile_config(args, loader)
        loader.from_pretrained.assert_not_called()
        loader.get_known_choices.return_value = {"demo": DemoConfig}
        spec = {"choices": ["first", "alternate", "saved"], "default": "first"}
        descriptor = {"policy_options": {"scheme": spec}}
        with patch("custom_policies.descriptor_for", return_value=descriptor):
            loader.from_pretrained.return_value = DemoConfig(scheme="alternate")
            cfg, settings, values = external_profile_config(args, loader)
            loader.from_pretrained.assert_called_once_with("local", cli_overrides=["--scheme=alternate"])
            effective = effective_policy_options(cfg, settings, values)
            self.assertEqual(effective, {"scheme": "alternate"})
            with self.assertRaisesRegex(ValueError, "did not apply"):
                effective_policy_options(DemoConfig(), settings, values)
            args.policy_options = "{}"
            loader.from_pretrained.return_value = DemoConfig()
            cfg, settings, values = external_profile_config(args, loader)
            loader.from_pretrained.assert_called_with("local")
            self.assertEqual(effective_policy_options(cfg, settings, values), {"scheme": "saved"})
            descriptor["policy_options"]["missing"] = spec
            with self.assertRaisesRegex(ValueError, "Unknown configuration fields"):
                external_profile_config(args, loader)
        report = format_report({"policy": "demo", "checkpoint": "local", "dataset": "local/demo",
                                "dataset_frame": 0, "unit": "select_action", "batch_size": 1, "device": "cpu",
                                "policy_options": effective, "parameters": {"modules": {}, "total": {"resident": 1, "used": 1}},
                                "timing": {"mean_ms": 1, "median_ms": 1, "p95_ms": 1, "repeats": 1, "warmups": 1}})
        self.assertIn('"scheme": "alternate"', report)

    def test_external_sample_requires_local_recording_and_matching_input_schema(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from inference_profile_defaults import resolve_profile_defaults

        sample = {"dataset": "local/demo", "dataset_root": str(ROOT / "mock-data"), "episode": 2, "frame": 3}
        config = {"type": "demo", "input_features": {"observation.state": {"type": "STATE", "shape": [8]}}}
        data = {"features": {"observation.state": {"dtype": "float32", "shape": [8]}}}
        envs = SimpleNamespace(names={"robot"}, catalog=lambda _: {"policies": {"demo": True}, "custom_policies": ["demo"]})
        with patch("inference_profile_defaults.descriptor_for", return_value={"sample": sample}), \
                patch("inference_profile_defaults.metadata", side_effect=lambda p: config if p.name == "config.json" else data), \
                patch("inference_profile_defaults.require"), \
                patch.object(Path, "rglob", return_value=[ROOT / "recording.parquet"]) as files:
            env, record, reason = resolve_profile_defaults("demo", "local", ROOT, envs, "robot")
            self.assertIsNone(reason)
            self.assertEqual((env, record["episode"], record["frame"]), ("robot", 2, 3))
            config["input_features"]["observation.images.cam"] = {"type": "VISUAL", "shape": [3, 12, 18]}
            camera = {"dtype": "image", "shape": [3, 12, 18], "names": ["channels", "height", "width"]}
            data["features"]["observation.images.cam"] = camera
            self.assertIsNone(resolve_profile_defaults("demo", "local", ROOT, envs, "robot")[2])
            camera["names"] = ["unknown", "width", "channels"]
            self.assertIn("dimension order", resolve_profile_defaults("demo", "local", ROOT, envs, "robot")[2])
            camera.update(shape=[12, 18, 3], names=["height", "width", "channel"])
            self.assertIsNone(resolve_profile_defaults("demo", "local", ROOT, envs, "robot")[2])
            data["features"]["observation.state"]["shape"] = [7]
            self.assertIn("mismatch", resolve_profile_defaults("demo", "local", ROOT, envs, "robot")[2])
            files.return_value = []
            self.assertIn("recorded data", resolve_profile_defaults("demo", "local", ROOT, envs, "robot")[2])


class SyntheticProfileTests(unittest.TestCase):
    @staticmethod
    def _feature(kind, shape):
        from types import SimpleNamespace
        return SimpleNamespace(type=SimpleNamespace(value=kind), shape=shape)

    def _config(self):
        from types import SimpleNamespace
        return SimpleNamespace(type="act", device="cpu", use_amp=False, use_peft=False,
                               pretrained_path="local", pretrained_revision="revision",
                               input_features={"observation.state": self._feature("STATE", (6,)),
                                               "observation.images.cam": self._feature("VISUAL", (3, 12, 14)),
                                               "observation.environment_state": self._feature("ENV", (2,))},
                               output_features={"action": self._feature("ACTION", (7,))})

    def test_recorded_input_is_opt_in_and_dataset_flags_require_a_dataset(self):
        from inference_profile import parser, prepare_profile
        from types import SimpleNamespace
        from unittest.mock import patch
        import sys

        flags = ["--policy", "act", "--checkpoint", "local"]
        self.assertIsNone(parser().parse_args(flags).dataset)
        self.assertEqual(parser().parse_args(flags + ["--dataset", "org/recorded"]).dataset, "org/recorded")
        with patch.dict(sys.modules, {"torch": SimpleNamespace(),
                                      **self._runtime_modules(self._config())}):
            for extra in (["--episode", "0"], ["--frame", "1"],
                          ["--rename-map", '{"observation.a":"observation.b"}']):
                with self.assertRaisesRegex(ValueError, "--dataset"):
                    prepare_profile(parser().parse_args(flags + extra))

    @staticmethod
    def _runtime_modules(cfg):
        from types import SimpleNamespace
        from unittest.mock import Mock
        loader = Mock()
        loader.from_pretrained.return_value = cfg
        return {"lerobot.configs": SimpleNamespace(PreTrainedConfig=loader),
                "lerobot.policies.factory": Mock(),
                "lerobot.utils.import_utils": Mock(),
                "lerobot.utils.random_utils": Mock()}

    def test_native_loader_preserves_saved_shapes_and_adapter_loading(self):
        from inference_profile import load_synthetic_policy
        from types import SimpleNamespace
        from unittest.mock import patch
        import sys

        cfg = self._config()
        modules = self._runtime_modules(cfg)
        factory = modules["lerobot.policies.factory"]
        modules["lerobot.envs.configs"] = SimpleNamespace(HubEnvConfig=SimpleNamespace)
        with patch.dict(sys.modules, modules):
            policy = load_synthetic_policy(cfg)
            factory.get_policy_class.assert_called_once_with("act")
            factory.get_policy_class.return_value.from_pretrained.assert_called_once_with(
                pretrained_name_or_path="local", config=cfg, revision="revision")
            policy.to.assert_called_once_with("cpu")
            cfg.use_peft = True
            load_synthetic_policy(cfg)
            kwargs = factory.make_policy.call_args.kwargs
            self.assertNotIn("ds_meta", kwargs)
            self.assertIs(kwargs["cfg"], cfg)
            self.assertEqual(kwargs["env_cfg"].features, {**cfg.input_features, **cfg.output_features})
            self.assertEqual(kwargs["env_cfg"].features_map["action"], "action")
            def change_schema(**kwargs):
                cfg.output_features["action"].shape = (2,)
                return policy
            factory.make_policy.side_effect = change_schema
            with self.assertRaisesRegex(ValueError, "schema"):
                load_synthetic_policy(cfg)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_fixed_raw_batch_matches_saved_modalities_and_rejects_unknown_inputs(self):
        from inference_profile import synthetic_batch
        import torch

        cfg = self._config()
        before = torch.get_rng_state()
        cfg.input_features["task"] = self._feature("LANGUAGE", ())
        batch = synthetic_batch(cfg)
        cfg.input_features.pop("task")
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertNotIn("action", batch)
        self.assertEqual(batch["task"], ["Pick up the object."])
        for key, ft in cfg.input_features.items():
            self.assertEqual(tuple(batch[key].shape), (1, *ft.shape))
            self.assertEqual(batch[key].dtype, torch.float32)
            self.assertTrue(batch[key].is_contiguous())
            self.assertFalse(batch[key].any())
        for kind, shape in (("VISUAL", (12, 10)), ("STATE", (0,)), ("LANGUAGE", (32,)),
                            ("ACTION", (2,)), ("REWARD", (1,))):
            cfg.input_features = {"observation.invalid": self._feature(kind, shape)}
            with self.assertRaises(ValueError):
                synthetic_batch(cfg)
        cfg.input_features = {}
        with self.assertRaises(ValueError):
            synthetic_batch(cfg)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_synthetic_profile_uses_native_processor_fresh_input_and_true_weight_trace(self):
        from inference_profile import parser, profile, format_report
        from unittest.mock import Mock, patch
        import sys
        import torch

        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(6, 7, bias=False)
                self.unused = torch.nn.Linear(1, 2, bias=False)
                self.reset = Mock()
            def predict_action_chunk(self, batch):
                return self.encoder(batch["observation.state"])

        cfg = self._config()
        policy = Fixture()
        modules = self._runtime_modules(cfg)
        factory = modules["lerobot.policies.factory"]
        factory.get_policy_class.return_value.from_pretrained.return_value = policy

        def process(raw):
            self.assertFalse(raw["observation.state"].any())
            raw["observation.state"].add_(1)
            return raw

        processor = Mock(side_effect=process)
        factory.make_pre_post_processors.return_value = processor, None
        args = parser().parse_args(["--policy", "act", "--checkpoint", "local", "--warmups", "1", "--repeats", "2"])
        with patch.dict(sys.modules, modules), patch("inference_profile.version", return_value="test"), \
                patch("inference_profile.recorded_input", side_effect=AssertionError("unexpected dataset access")):
            result = profile(args)
        factory.make_pre_post_processors.assert_called_once_with(
            policy_cfg=cfg, pretrained_path="local", preprocessor_overrides={"device_processor": {"device": "cpu"}})
        self.assertEqual(policy.reset.call_count, 4)
        self.assertEqual(processor.call_count, 4)
        self.assertEqual(result["input_mode"], "synthetic")
        self.assertIsNone(result["dataset"])
        self.assertIsNone(result["dataset_frame"])
        self.assertEqual(result["input_shapes"]["observation.images.cam"], [1, 3, 12, 14])
        self.assertEqual(result["parameters"]["total"], {"resident": 44, "used": 42})
        self.assertEqual(len(result["timing"]["samples_ms"]), 2)
        self.assertIn("Dummy Input", format_report(result))
        self.assertNotIn("Dataset None", format_report(result))
        result.update(input_mode="recorded", dataset="org/data", dataset_episode=3, dataset_frame=7)
        self.assertIn("Dataset org/data · Episode 3 · Frame 7", format_report(result))
        with patch.dict(sys.modules, modules), patch.object(
                policy, "predict_action_chunk", side_effect=RuntimeError("native failure")) as prediction:
            with self.assertRaisesRegex(RuntimeError, "native failure") as caught:
                profile(args)
            prediction.assert_called_once()
            self.assertIn("Loaded parameters: 44", caught.exception.__notes__[0])
            self.assertIn("not measured", caught.exception.__notes__[0])
