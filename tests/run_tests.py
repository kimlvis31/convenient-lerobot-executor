"""Run the requested repository checks; expensive real-checkpoint probes are opt-in."""
import argparse
from pathlib import Path
import os
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("all", "profile", "live"), default="all", nargs="?")
    parser.add_argument("--policy")
    parser.add_argument("--checkpoint")
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-root")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--frame", default=0, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    loader = unittest.defaultTestLoader
    if args.scope == "all":
        suite = loader.discover(str(root / "tests"), top_level_dir=str(root))
    elif args.scope == "profile":
        suite = loader.loadTestsFromName("tests.test_inference_profile")
    else:
        if not args.policy or not args.checkpoint:
            parser.error("live needs --policy and --checkpoint")
        if bool(args.dataset) != bool(args.dataset_root):
            parser.error("recorded live checks need both --dataset and --dataset-root")
        if not args.dataset and (args.episode is not None or args.frame != 0):
            parser.error("episode and frame selection require a recorded dataset")
        for variable in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ[variable] = "1"
        import json
        os.environ["CONVLEX_LIVE_PROFILE_TEST"] = json.dumps(vars(args))
        suite = loader.loadTestsFromName("tests.test_inference_profile_live")
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
