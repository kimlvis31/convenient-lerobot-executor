"""Opt-in native comparison using local weights and either dummy or recorded input."""
import gc
import json
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get("CONVLEX_LIVE_PROFILE_TEST"), "explicit local checkpoint required")
class LiveInferenceProfile(unittest.TestCase):
    def test_local_checkpoint_profile(self):
        import torch
        from contextlib import nullcontext
        from lerobot.utils.random_utils import set_seed
        from inference_profile import parser, prepare_profile, profile, format_report
        from inference_profile_catalog import POLICY_NAMES, prediction_unit
        from custom_policies import descriptor_for
        opts = json.loads(os.environ["CONVLEX_LIVE_PROFILE_TEST"])
        args = parser().parse_args([part for key in (
            "policy", "checkpoint", "dataset", "dataset_root", "episode", "frame",
            "device", "warmups", "repeats") if opts.get(key) is not None
            for part in ("--" + key.replace("_", "-"), str(opts[key]))])
        self.assertTrue(Path(args.checkpoint).is_dir(), "use a local checkpoint")
        if args.dataset:
            self.assertTrue(args.dataset_root.is_dir(), "use an existing recording")
        descriptor = descriptor_for(args.policy)
        if args.policy != "tinyvla":
            runtime = prepare_profile(args)
            try:
                runtime.prepare()
                set_seed(args.seed)
                batch = runtime.holder["batch"]
                single = args.policy in {"gaussian_actor", "diffusion", "multi_task_dit", "tdmpc", "vqbet"}
                if args.policy not in POLICY_NAMES:
                    single = descriptor.get("prediction") != "action_chunk"
                native_call = runtime.policy.select_action if single else runtime.policy.predict_action_chunk
                with torch.inference_mode(), (torch.autocast(torch.device(runtime.cfg.device).type)
                                              if runtime.cfg.use_amp else nullcontext()):
                    reference = native_call(dict(batch)).detach().cpu()
                runtime.prepare()
                set_seed(args.seed)
                with torch.inference_mode():
                    candidate = runtime.infer().detach().cpu()
                torch.testing.assert_close(candidate, reference)
                self.assertTrue(bool(candidate.isfinite().all()))
            finally:
                if callable(getattr(runtime.policy, "close", None)):
                    runtime.policy.close()
            del runtime, batch, native_call, reference, candidate
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        result = profile(args)
        self.assertEqual(result["unit"], prediction_unit(args.policy, descriptor))
        self.assertEqual(result["input_mode"], "recorded" if args.dataset else "synthetic")
        self.assertTrue(result["input_shapes"])
        if args.dataset:
            self.assertEqual((result["dataset"], result["dataset_episode"], result["dataset_frame"]),
                             (args.dataset, args.episode, args.frame))
        else:
            for key in ("dataset", "dataset_root", "dataset_episode", "dataset_frame"):
                self.assertIsNone(result[key], key)
        self.assertGreater(result["timing"]["mean_ms"], 0)
        self.assertEqual(len(result["timing"]["samples_ms"]), args.repeats)
        p = result["parameters"]
        print(format_report(result), flush=True)
        print("LIVE_PROFILE " + json.dumps(result, ensure_ascii=True), flush=True)
        self.assertEqual(p["status"], "observed", p)
        self.assertGreater(p["total"]["used"], 0)
        self.assertLessEqual(p["total"]["used"], p["total"]["resident"])
        self.assertEqual(sum(r["used"] for r in p["modules"].values()), p["total"]["used"])
        if args.policy == "smolvla" or descriptor.get("components") == "smolvla":
            self.assertGreater(p["modules"]["Vision-language backbone"]["used"], 0)
            self.assertGreater(p["modules"]["Action expert"]["used"], 0)
