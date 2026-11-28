"""Legacy revision entrypoint; native LeRobot handles revisions."""
import sys
from native_runtime import run_native

REVISION_FLAG = "--policy.pretrained_revision="


def requested_revision(command):
    revisions = {item[len(REVISION_FLAG):] for item in command if item.startswith(REVISION_FLAG)}
    if len(revisions) > 1:
        raise ValueError("Conflicting --policy.pretrained_revision values.")
    return next(iter(revisions), None)


def pinned_command(command, stage, reference, revision, root):
    """Retain the helper API without rewriting an invocation."""
    return command


def pinned_entrypoint(stage, reference, revision):
    return run_native("lerobot-" + stage, sys.argv[1:])


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "eval"}:
        raise ValueError("A legacy pinned command requires train or eval.")
    return run_native("lerobot-" + sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
