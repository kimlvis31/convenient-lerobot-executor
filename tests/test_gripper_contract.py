"""AI-written checks for documented dataset names without changing normalization."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training_preflight import molmo_feature_defaults, native_training_preflight


class GripperContractTests(unittest.TestCase):
    def setUp(self):
        self.train = {"dataset": "lerobot/libero", "extra": []}
        self.dataset = {"robot_type": "panda", "features": {
            "action": {"shape": [7], "dtype": "float32", "names": ["actions"]},
            "observation.state": {"shape": [8], "dtype": "float32", "names": ["state"]}}}

    def test_standard_coarse_labels_receive_exact_gripper_positions(self):
        before = deepcopy(self.dataset)
        result = molmo_feature_defaults(self.train, self.dataset)
        names = result["policy.dataset_feature_names"]
        self.assertEqual(["gripper" in name for name in names["action"]], [False] * 6 + [True])
        self.assertEqual(["gripper" in name for name in names["observation.state"]], [False] * 6 + [True, True])
        self.assertEqual(self.dataset, before)
        self.assertNotIn("policy.normalize_gripper", result)

    def test_unknown_layouts_and_explicit_overrides_are_preserved(self):
        cases = [(dict(self.train, dataset="user/robot"), self.dataset, {}),
                 (self.train, dict(self.dataset, robot_type="other"), {}),
                 (dict(self.train, extra=['--policy.dataset_feature_names={"action":["custom"]}']), self.dataset, {}),
                 (dict(self.train, extra=['--policy.normalize_gripper=true']), self.dataset, {}),
                 (self.train, self.dataset, {"normalize_gripper": True})]
        changed = deepcopy(self.dataset)
        changed['features']['action']['shape'] = [14]
        cases.append((self.train, changed, {}))
        for train, dataset, policy in cases:
            with self.subTest(train=train, dataset=dataset, policy=policy):
                self.assertEqual(molmo_feature_defaults(train, dataset, policy), {})

    def test_target_labels_take_precedence_over_saved_source_dataset_labels(self):
        saved = {"action": ["saved_gripper"] * 7}
        result = molmo_feature_defaults(self.train, self.dataset, {"dataset_feature_names": saved})
        self.assertNotEqual(result['policy.dataset_feature_names']['action'], saved['action'])
        self.assertEqual(saved, {"action": ["saved_gripper"] * 7})
        dataset = deepcopy(self.dataset)
        for key in dataset['features']:
            dataset['features'][key]['names'] = ['dimension'] * dataset['features'][key]['shape'][0]
        self.assertEqual(molmo_feature_defaults(self.train, dataset), {})

    def test_preflight_surfaces_names_and_exact_resume_keeps_saved_configuration(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'meta').mkdir()
            (root / 'meta/info.json').write_text(json.dumps(self.dataset))
            config = {'model': 'molmoact2', 'train': {**self.train, 'dataset_root': str(root)}}
            self.assertIn('policy.dataset_feature_names', native_training_preflight(config))
            config['train']['resume'] = 'saved-checkpoint'
            self.assertEqual(native_training_preflight(config), {})

    def test_cold_hub_policy_uses_resolved_runtime_settings(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'meta').mkdir()
            (root / 'meta/info.json').write_text(json.dumps(self.dataset))
            config = {'model': 'molmoact2', 'train': {**self.train, 'dataset_root': str(root),
                                                   'pretrained': 'public/repository'}}
            self.assertEqual(native_training_preflight(config), {})
            self.assertIn('policy.dataset_feature_names', native_training_preflight(config, policy_config={
                'type': 'molmoact2', 'normalize_gripper': False}))
            self.assertEqual(native_training_preflight(config, policy_config={'type': 'molmoact2',
                                                                             'normalize_gripper': True}), {})




if __name__ == '__main__':
    unittest.main()
