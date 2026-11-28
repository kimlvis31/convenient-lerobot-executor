"""Legacy entrypoint. LeRobot owns all evaluation scheduling."""
import sys
from native_runtime import run_native


def main():
    return run_native("lerobot-eval", sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
