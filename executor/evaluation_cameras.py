"""Legacy entrypoint; camera and environment flags pass unchanged."""
import sys
import os
from pathlib import Path
from importlib.util import find_spec
from native_runtime import run_native


def robotwin_directory():
    """Check the official simulator repository without importing its native extensions."""
    configured = os.environ.get("ROBOTWIN_ROOT")
    if configured:
        roots = [Path(configured).expanduser().resolve()]
    else:
        package = find_spec("envs")
        paths = package.submodule_search_locations if package else ()
        roots = [Path(path).resolve().parent for path in paths or ()]
    for root in roots:
        files = ("envs/_base_task.py", "task_config/demo_clean.yml", "assets/objects/objaverse/list.json")
        if all((root / name).is_file() for name in files) and any(root.glob("assets/embodiments/*/config.yml")):
            return root
    raise FileNotFoundError("Set ROBOTWIN_ROOT to the installed RoboTwin repository with its official task, robot and object assets.")


def main():
    return run_native("lerobot-eval", sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
