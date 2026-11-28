"""Legacy entrypoint; camera and environment flags pass unchanged."""
import sys
import os
from pathlib import Path
from importlib.util import find_spec
from native_runtime import run_native


# Used only by explicit source-readiness probes, never by native job entrypoints.
def prepare_evaluation_runtime(arguments):
    """Load LIBERO-plus image libraries before LeRobot's native extensions.

    Some policy/data extensions load a different JPEG ABI. Loading Wand only
    after those modules can make ImageMagick's TIFF plugin fail to resolve its
    JPEG symbols. Initialize through Wand's public API in this evaluation
    process before importing the evaluator; other benchmarks are unchanged.
    """
    options = dict(arg[2:].split("=", 1) for arg in arguments
                   if arg.startswith("--") and "=" in arg)
    if options.get("env.type") != "libero_plus":
        return
    try:
        from wand.image import Image

        with Image(width=1, height=1):
            pass
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f"LIBERO-plus ImageMagick initialization failed before evaluation: {error}") from error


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
