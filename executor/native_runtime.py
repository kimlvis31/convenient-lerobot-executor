"""Compatibility entrypoint for saved commands; delegate to unmodified LeRobot."""
from importlib import import_module
from pathlib import Path
import sys

HELPERS = frozenset({"evaluation_cameras.py", "parallel_eval.py", "pinned_policy.py"})


def native_invocation(command):
    if not command:
        return None
    if command[0] in {"lerobot-train", "lerobot-eval"}:
        return command[0], list(command[1:])
    if Path(command[0]).name not in {"python", "python3", "python.exe", Path(sys.executable).name}:
        return None
    index = 1
    while index < len(command) and command[index] in {"-B", "-u"}:
        index += 1
    if index == len(command):
        return None
    script = Path(command[index])
    if script.name not in HELPERS or script.resolve().parent != Path(__file__).resolve().parent:
        return None
    return str(script.resolve()), list(command[index + 1:])


def run_native(entry, arguments):
    """Forward exact arguments without replacing any LeRobot functions."""
    if entry not in {"lerobot-train", "lerobot-eval"}:
        raise ValueError(f"Unsupported LeRobot entrypoint: {entry}")
    previous = sys.argv
    sys.argv = [entry, *arguments]
    try:
        module = import_module("lerobot.scripts.lerobot_" + entry.removeprefix("lerobot-"))
        return module.main()
    finally:
        sys.argv = previous


def main(command=None):
    command = list(sys.argv[1:] if command is None else command)
    if command[:1] == ["--"]:
        command.pop(0)
    selected = native_invocation(command)
    if selected is None:
        raise ValueError("Use a LeRobot train/eval command or an exact legacy executor entrypoint.")
    entry, arguments = selected
    if Path(entry).name == "pinned_policy.py":
        if not arguments or arguments[0] not in {"train", "eval"}:
            raise ValueError("A legacy pinned command requires train or eval.")
        entry = "lerobot-" + arguments.pop(0)
    elif Path(entry).name in HELPERS:
        entry = "lerobot-eval"
    return run_native(entry, arguments)


if __name__ == "__main__":
    raise SystemExit(main())
