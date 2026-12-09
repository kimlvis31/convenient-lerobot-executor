"""Read-only defaults for profiling one recorded observation."""

from pathlib import Path

from adapters import require
from custom_policies import descriptor_for
from inventory import metadata

EXAMPLES = Path(__file__).resolve().parents[1] / "datasets/example"
_SMOLVLA_SNAPSHOT = ("models--HuggingFaceVLA--smolvla_libero", "snapshots",
                      "6721902bc4d61e50a3bfdb11dfb4cb626f05d102")


def _environment(environments, preferred, model):
    def supports(name):
        catalog = environments.catalog(name)
        return (not catalog.get("runtime_issue") and not catalog.get("policy_issues", {}).get(model)
                and catalog.get("policies", {}).get(model))

    names = set(environments.names)
    if preferred in names and supports(preferred):
        return preferred
    candidates = [name for name in sorted(names - {preferred}) if supports(name)]
    if not candidates:
        raise ValueError(f"No installed Conda environment reports support for {model}.")
    if len(candidates) > 1:
        raise ValueError(f"Multiple environments support {model}. Select one in custom settings.")
    return candidates[0]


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


def _custom_sample(sample):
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
    return sample, features


def _check_inputs(inputs, features):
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


def resolve_profile_defaults(model, checkpoint, root, environments, preferred):
    """Return (environment, sample, None) or an explanation for manual setup."""
    if model == "tinyvla":
        return None, None, "TinyVLA requires a separate worker whose runtime cannot be verified automatically."
    path = Path(checkpoint).expanduser()
    config = metadata(path / "config.json")
    if not config:
        return None, None, "Select a local checkpoint or cached snapshot with a readable config.json."
    if config.get("type") != model:
        return None, None, f"The local checkpoint does not declare the selected policy ({model})."
    try:
        custom = descriptor_for(model).get("sample")
        sample, features = _custom_sample(custom) if custom else _sample(root)
        _check_inputs(config.get("input_features"), features)
        environment = _environment(environments, preferred, model)
    except (OSError, ValueError) as exc:
        return None, None, str(exc)
    if model == "smolvla" and path.parts[-3:] == _SMOLVLA_SNAPSHOT:
        sample["basis"] = "Previously profiled SmolVLA snapshot and LIBERO sample"
    else:
        sample["basis"] = "Checkpoint input names, types and shapes match the recorded sample"
    return environment, sample, None
