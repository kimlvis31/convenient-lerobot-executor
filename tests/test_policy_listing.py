"""Menu discovery must read installed declarations without importing runtime code."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adapters import load_adapters
from inventory import Inventory
from manage import LeRobotEnvironments, wizard
from policy_listing import policy_names_in_prefix
from runner import environment_policy_names


class PolicyListingTests(unittest.TestCase):
    def configuration(self, root, name):
        path = root / "policies" / name / f"configuration_{name}.py"
        path.parent.mkdir(parents=True)
        path.write_text(f"raise RuntimeError('must never execute')\n"
                        f"@PreTrainedConfig.register_subclass({name!r})\nclass Configuration: pass\n",
                        encoding="utf-8")

    def test_regular_install_reads_registration_without_importing_the_configuration(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory)
            self.configuration(prefix / "Lib/site-packages/lerobot", "smolvla")
            self.assertEqual(policy_names_in_prefix(prefix), {"smolvla"})

    def test_editable_source_uri_and_literal_pth_paths_preserve_all_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            prefix = root / "environment"
            site = prefix / "lib/python3.12/site-packages"
            info = site / "lerobot-0.6.2.dist-info"
            info.mkdir(parents=True)
            source = root / "source %20 with spaces"
            self.configuration(source / "src/lerobot", "act")
            info.joinpath("direct_url.json").write_text(json.dumps({"url": source.as_uri()}))
            other = root / "other"
            self.configuration(other / "lerobot", "additional_policy")
            (site / "local.pth").write_text(str(other)+"\nimport must_not_be_executed\n")
            self.assertEqual(policy_names_in_prefix(prefix), {"act", "additional_policy"})

    def test_invalid_files_do_not_remove_valid_choices_or_run_arbitrary_registration_calls(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory)
            package = prefix / "Lib/site-packages/lerobot"
            self.configuration(package, "valid")
            folder = package / "policies/invalid"
            folder.mkdir()
            (folder / "configuration_bad.py").write_text("not valid python !!!")
            (folder / "configuration_other.py").write_text("@Other.register_subclass('wrong')\nclass A: pass\n")
            self.assertEqual(policy_names_in_prefix(prefix), {"valid"})

    def test_one_conda_inventory_covers_all_prefixes_without_launching_their_interpreters(self):
        with TemporaryDirectory() as directory:
            prefix = Path(directory)
            self.configuration(prefix / "Lib/site-packages/lerobot", "smolvla")
            with patch("runner.environment_prefixes", return_value={"native": prefix}) as inventory, \
                 patch("runner.environment_catalog", side_effect=AssertionError("No detailed probe")):
                self.assertEqual(environment_policy_names("conda", {"native", "unknown"}, prefix), {"smolvla"})
            inventory.assert_called_once()

    def test_new_job_model_prompt_does_not_run_full_catalogs_or_claim_readiness(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = LeRobotEnvironments("conda", root, "native", {"native", "other"})
            settings = {"schema": 1, "adapter": "native", "model": "smolvla", "eval": {}}
            def configure(*args, **kwargs):
                self.assertEqual(args[3], {"smolvla", "act"})
                self.assertEqual(session.catalogs, {})
                return settings
            with patch("manage.environment_policy_names", return_value={"smolvla", "act"}) as names, \
                 patch("manage.environment_catalog", side_effect=AssertionError("No preselection imports")), \
                 patch("manage.configure_job", side_effect=configure), patch("sys.stdin", io.StringIO("1\nN\n")), \
                 contextlib.redirect_stdout(io.StringIO()):
                wizard(load_adapters([]), Inventory(), root, environment_session=session)
                self.assertEqual(session.policy_names(), {"smolvla", "act"})
            names.assert_called_once_with("conda", {"native", "other"}, root)
