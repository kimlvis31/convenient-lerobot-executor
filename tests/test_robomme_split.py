"""Regression tests for split RoboMME environment routing and local IPC."""

import io
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adapters import Stage
from manage import LeRobotEnvironments
from robomme_split import CAMERA_AND_STATE, SIMULATOR_ENV, make_split_env, receive, send, serve


class SplitRoboMMETests(unittest.TestCase):
    def setUp(self):
        self.session = LeRobotEnvironments("conda", Path("."), "policy", {"policy", "sim"})
        self.stage = Stage("eval", "policy", ["lerobot-eval", "--env.type=robomme"], (), 1)
        self.session.catalogs = {"policy": {"policies": {"smolvla": True}, "split_robomme": True,
                                             "manual_status": {"robomme": "simulator not installed"}}, "sim": {}}

    def select(self, evaluation, preview=False):
        return self.session.prepare_robomme(self.stage, "policy", evaluation, model="smolvla", peft=False, preview=preview)

    def test_shared_ready_environment_stays_on_native_entrypoint(self):
        self.session.catalogs["policy"]["manual_status"]["robomme"] = None
        with patch.object(self.session, "simulator", side_effect=AssertionError("unexpected probe")):
            self.assertEqual(self.select({}), ("policy", ()))
        self.assertEqual(self.stage.arguments[0], "lerobot-eval")
        self.assertFalse(self.stage.env)




    def test_missing_policy_integration_fails_before_provisioning(self):
        self.session.catalogs["policy"]["split_robomme"] = False
        with patch.object(self.session, "simulator", side_effect=AssertionError("unexpected probe")):
            with self.assertRaisesRegex(RuntimeError, "native LeRobot"):
                self.select({})

    def test_builder_scoped_to_constructor_and_reset_seed_forwarded(self):
        original = object()
        def create():
            from robomme.env_record_wrapper import BenchmarkEnvBuilder
            return SimpleNamespace(_builder=BenchmarkEnvBuilder(), reset=lambda **kwargs: kwargs)
        with patch.dict(sys.modules, {"robomme.env_record_wrapper": original}):
            env = make_split_env(create, {}, 0)
            self.assertIs(sys.modules["robomme.env_record_wrapper"], original)
            self.assertEqual(env.reset(seed=17), {"seed": 17, "options": None})
            self.assertEqual(env._builder.seed, 17)
            env.reset()
            next_seed = env._builder.seed
            env.reset(seed=17)
            env.reset()
            self.assertEqual(env._builder.seed, next_seed)

    @unittest.skipUnless(find_spec("numpy"), "NumPy is required for the simulator transport")
    def test_reset_step_preserve_camera_data_and_close_on_eof(self):
        import numpy as np
        images = {key: [np.arange(5, dtype="uint8")] for key in CAMERA_AND_STATE}
        class Episode:
            closed = False
            def reset(self):
                return images, {"task_goal": ["pick up the cube"]}
            def step(self, action):
                return images, float(action[0]), False, True, {"status": "success"}
            def close(self):
                self.closed = True
        episode = Episode()
        builder = SimpleNamespace(make_env_for_episode=lambda **kwargs: episode)
        reader, writer = io.BytesIO(), io.BytesIO()
        send(reader, {"seed": 17, "builder": {}, "episode": {}})
        send(reader, "reset")
        send(reader, "step", action=np.ones(8))
        reader.seek(0)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(manual_seed=lambda seed: None),
                                      "robomme.env_record_wrapper": SimpleNamespace(BenchmarkEnvBuilder=lambda: builder)}):
            serve(reader, writer)
        writer.seek(0)
        response, arrays = receive(writer)
        self.assertEqual(response["info"]["task_goal"], ["pick up the cube"])
        for key in CAMERA_AND_STATE:
            np.testing.assert_array_equal(arrays[key], images[key][-1])
        self.assertEqual(receive(writer)[0]["outcome"], [1.0, False, True])
        self.assertTrue(episode.closed)

    def test_removed_split_bridge_fails_before_any_simulator_probe(self):
        with patch.object(self.session, "simulator", side_effect=AssertionError("No simulator probe")):
            with self.assertRaisesRegex(RuntimeError, "native LeRobot"):
                self.select({"robomme_runtime":"split"})
        self.assertEqual(self.stage.arguments[0], "lerobot-eval")
        self.assertFalse(self.stage.env)
