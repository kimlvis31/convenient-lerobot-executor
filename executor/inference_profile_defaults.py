"""Resolve an installed policy runtime and optional recorded profiling input."""

from pathlib import Path
import re

from adapters import require
from custom_policies import descriptor_for
from inference_profile_catalog import POLICY_NAMES
from inventory import metadata

EXAMPLES = Path(__file__).resolve().parents[1] / "datasets/example"
_SMOLVLA_SNAPSHOT = ("models--HuggingFaceVLA--smolvla_libero", "snapshots",
                      "6721902bc4d61e50a3bfdb11dfb4cb626f05d102")


def resolve_profile_environment(environments, preferred, model):
    """Use an installed runtime only, in deterministic order without provisioning."""
    issues = []
    for name in sorted(environments.names, key=lambda value: (value != preferred, value)):
        catalog = environments.catalog(name)
        issue = catalog.get("runtime_issue") or catalog.get("policy_issues", {}).get(model)
        if issue:
            issues.append(f"{name}: {issue}")
            continue
        if model == "tinyvla":
            if catalog.get("tinyvla_bridge"):
                return name
        elif catalog.get("policies", {}).get(model) and (
                model in POLICY_NAMES or model in catalog.get("custom_policies", ())):
            return name
    target = "the TinyVLA bridge" if model == "tinyvla" else model
    detail = " " + " | ".join(issues) if issues else ""
    raise ValueError(f"No installed Conda environment reports support for {target}.{detail}")


def _sample(root):
    dataset = Path(root) / "datasets/example/libero"
    selection = metadata(EXAMPLES / "selection.json")
    if selection.get("dataset_repo") != "lerobot/libero" or metadata(dataset / "selection.json") != selection:
        raise ValueError("The local LIBERO example is missing or does not match the pinned selection.")
    episodes = selection.get("train_episodes")
    if not isinstance(episodes, list) or len(episodes) != 1 or type(episodes[0]) is not int or episodes[0] < 0:
        raise ValueError("The LIBERO example does not identify a single demonstration.")
    # The pinned episode lives in shared shards. Checking for any parquet/video
    # in the directory could select a different episode or trigger a download.
    files = metadata(EXAMPLES / "assets.json").get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("The LIBERO example file manifest is missing.")
    for name in files:
        require(dataset / name)
    features = metadata(dataset / "meta/info.json").get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("The LIBERO example has no readable observation metadata.")
    return {"dataset": selection["dataset_repo"], "dataset_root": str(dataset),
            "episode": episodes[0], "frame": 0}, features


def _local_sample(sample, inputs):
    sample = dict(sample)
    dataset = Path(sample["dataset_root"]).expanduser()
    sample["dataset_root"] = str(dataset)
    info = metadata(dataset / "meta/info.json")
    features = info.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("The local sample has no readable observation metadata.")
    if info.get("repo_id") and info["repo_id"] != sample["dataset"]:
        raise ValueError("The local sample declares a different dataset repository.")
    recording = next(iter((dataset / "data").rglob("*.parquet")), None)
    if recording is None:
        raise ValueError("The local sample has no recorded data files.")
    require(recording)
    _check_inputs(inputs, features)
    for key in inputs:
        if features[key].get("dtype") == "video":
            # The camera directory precedes the chunk in v3 and follows it in v2.
            videos = dataset / "videos"
            roots = [videos / key, *(chunk / key for chunk in videos.glob("chunk-*"))]
            video = next((file for root in roots for file in root.rglob("*.mp4")), None)
            if video is None:
                raise ValueError(f"The local sample has no recorded video for {key}.")
            require(video)
    return sample


def _check_inputs(inputs, features):
    if not isinstance(features, dict):
        raise ValueError("The dataset has no readable observation metadata.")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("The checkpoint does not declare its observation inputs.")
    for key, spec in inputs.items():
        recorded = features.get(key)
        if not key.startswith("observation.") or not isinstance(recorded, dict) or not isinstance(spec, dict):
            raise ValueError(f"The recorded sample cannot verify checkpoint input {key}.")
        shape = recorded.get("shape")
        if not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f"Missing or invalid recorded shape for {key}.")
        if spec.get("type") == "VISUAL":
            if recorded.get("dtype") not in ("video", "image") or len(shape) != 3:
                raise ValueError(f"The recorded sample has no compatible camera at {key}.")
            names = recorded.get("names")
            if names in (["channel", "height", "width"], ["channels", "height", "width"]):
                pass  # Already in the order used by the policy.
            elif names in (["height", "width", "channel"], ["height", "width", "channels"]) or (
                    names is None and shape[-1] in (1, 3, 4) and shape[0] not in (1, 3, 4)):
                shape = [shape[2], shape[0], shape[1]]
            else:
                raise ValueError(f"Cannot verify the camera dimension order for {key}.")
        elif (spec.get("type") != "STATE" or key != "observation.state"
              or recorded.get("dtype") not in ("float16", "float32", "float64", "int16", "int32", "int64")):
            raise ValueError(f"Cannot verify the observation type for {key}.")
        if spec.get("shape") != shape:
            raise ValueError(f"Input shape mismatch for {key}: checkpoint {spec.get('shape')}, example {shape}.")


def _inventory_sample(datasets, excluded, inputs):
    for path, info in sorted(datasets, key=lambda item: str(item[0])):
        try:
            if path.resolve() in excluded:
                continue
            _check_inputs(inputs, info.get("features") or {})
            split = path / "selection.json"
            selection = metadata(split) if split.is_file() else {}
            episodes = selection.get("train_episodes")
            if split.is_file() and (not isinstance(episodes, list) or not episodes
                                    or type(episodes[0]) is not int or episodes[0] < 0):
                continue
            name = re.sub(r"[^a-zA-Z0-9]+", "-", path.name).strip("-")[:80].rstrip("-") or "dataset"
            repo = selection.get("dataset_repo") or info.get("repo_id") or f"local/{name}"
            if not isinstance(repo, str) or not repo.strip():
                continue
            sample = _local_sample({"dataset": repo, "dataset_root": str(path),
                                    "episode": episodes[0] if episodes else None, "frame": 0}, inputs)
        except (OSError, ValueError):
            continue
        return sample
    return None


def _recorded_sample(model, root, inputs, datasets):
    custom = descriptor_for(model).get("sample")
    warning = ""
    excluded = {(Path(root) / "datasets/example/libero").resolve()}
    if custom:
        excluded.add(Path(custom["dataset_root"]).expanduser().resolve())
        try:
            sample = _local_sample(custom, inputs)
            sample["basis"] = "Matching local sample from the policy descriptor"
            return sample
        except (OSError, ValueError) as exc:
            warning = f"Configured sample unavailable ({exc}). "
    try:
        sample, features = _sample(root)
        _check_inputs(inputs, features)
    except (OSError, ValueError) as exc:
        other = _inventory_sample(datasets, excluded, inputs)
        if other:
            other["basis"] = warning + "Matching local inventory dataset"
            return other
        raise ValueError(f"{warning}LIBERO example unavailable ({exc}). No other compatible local dataset.") from exc
    sample["basis"] = warning + "Matching recorded LIBERO example"
    return sample


def resolve_recorded_sample(model, checkpoint, root, *, datasets=()):
    """Resolve a compatible real observation without substituting generated data."""
    path = Path(checkpoint).expanduser()
    config = metadata(path / "config.json")
    if not config:
        return None, "Select a local checkpoint or cached snapshot with a readable config.json."
    if model == "tinyvla":
        if config.get("model_type") != "llava_pythia" and not (path / "action_head.safetensors").is_file():
            return None, "The selected checkpoint does not identify a TinyVLA model."
        # The bundled TinyVLA bridge defines its own inputs outside the saved LLaVA config.
        inputs = {"observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
                  "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
                  "observation.state": {"type": "STATE", "shape": [8]}}
    elif config.get("type") != model:
        return None, f"The local checkpoint does not declare the selected policy ({model})."
    else:
        inputs = config.get("input_features")
    try:
        sample = _recorded_sample(model, root, inputs, datasets)
    except (OSError, ValueError) as exc:
        return None, str(exc)
    if (model == "smolvla" and path.parts[-3:] == _SMOLVLA_SNAPSHOT
            and sample["dataset_root"] == str(Path(root) / "datasets/example/libero")):
        sample["basis"] = "Previously profiled SmolVLA snapshot and LIBERO sample"
    return sample, None


def resolve_profile_defaults(model, checkpoint, root, environments, preferred, *, datasets=()):
    """Compatibility wrapper for callers requesting both runtime and recording."""
    try:
        environment = resolve_profile_environment(environments, preferred, model)
    except ValueError as exc:
        return None, None, str(exc)
    sample, reason = resolve_recorded_sample(model, checkpoint, root, datasets=datasets)
    return (None, None, reason) if reason else (environment, sample, None)
