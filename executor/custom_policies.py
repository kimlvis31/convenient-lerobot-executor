"""Local data-only descriptions of installed external policies. Never import from a descriptor."""

import json
import math
import os
from pathlib import Path
import re

from inference_profile_catalog import POLICY_NAMES

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PROTECTED = frozenset({
    "type", "path", "config", "config_path", "device", "pretrained_path", "pretrained_revision",
    "input_features", "output_features", "normalization_mapping", "push_to_hub", "repo_id", "private",
    "tags", "license", "use_peft", "trust_remote_code", "revision", "token", "model_type", "architecture",
})


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate custom policy field: {key!r}.")
        result[key] = value
    return result


def _keys(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required).union(optional):
        raise ValueError(f"Expected a JSON object with required keys {sorted(required)} and optional keys {sorted(optional)}.")


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _allowed(value, choices):
    return any(type(value) is type(choice) and value == choice for choice in choices)


def _validate_spec(name, spec):
    _keys(spec, {"choices", "default"}, {"label"})
    if not _NAME.fullmatch(name) or name in _PROTECTED or name.endswith(("_path", "_dir", "_token")):
        raise ValueError(f"Unsupported custom policy field: {name!r}.")
    choices = spec["choices"]
    kind = type(spec["default"])
    if (kind not in (str, int, float, bool) or not isinstance(choices, list) or not choices
            or any(type(item) is not kind or kind is str and not _text(item)
                   or kind is float and not math.isfinite(item) for item in choices)
            or len(set(choices)) != len(choices) or not _allowed(spec["default"], choices)
            or "label" in spec and not _text(spec["label"])):
        raise ValueError(f"Specify distinct scalar choices of one type and a matching default for {name}.")


def _validate_descriptor(name, entry):
    if not _NAME.fullmatch(name) or name in POLICY_NAMES:
        raise ValueError(f"Expected an external policy name, got {name!r}.")
    _keys(entry, (), {"prediction", "components", "sample", "policy_options", "default_checkpoint"})
    if entry.get("prediction", "select_action") not in ("select_action", "action_chunk"):
        raise ValueError(f"Unsupported prediction for {name}.")
    components = entry.get("components", {})
    if isinstance(components, str):
        if components not in POLICY_NAMES:
            raise ValueError(f"Unknown built-in component mapping: {components!r}.")
    elif not isinstance(components, dict) or any(
            not all(part.isidentifier() or part.isdecimal() for part in prefix.split(".")) or not _text(label)
            for prefix, label in components.items()):
        raise ValueError(f"Expected module prefixes and display labels for {name}.")
    options = entry.get("policy_options", {})
    if not isinstance(options, dict):
        raise ValueError(f"Expected an object for {name}.policy_options.")
    for field, spec in options.items():
        _validate_spec(field, spec)
    if "sample" in entry:
        sample = entry["sample"]
        _keys(sample, {"dataset", "dataset_root", "episode", "frame"})
        if (not _text(sample["dataset"]) or not _text(sample["dataset_root"])
                or not Path(sample["dataset_root"]).expanduser().is_absolute()
                or any(type(sample[key]) is not int or sample[key] < 0 for key in ("episode", "frame"))):
            raise ValueError(f"Expected a dataset ID, absolute local root and nonnegative episode and frame for {name}.")


def load_custom_policies():
    """Read the optional per-user registry without creating files or registering code."""
    override = os.environ.get("CONVLEX_CUSTOM_POLICIES")
    home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = (Path(override) if override else home / "convlexecutor/custom_policies.json").expanduser()
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep the custom policy descriptor outside the convLexecutor checkout.")
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if not override:
            return {}
        raise ValueError(f"Custom policy descriptor not found: {path}") from exc
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read custom policy descriptor {path}: {exc}") from exc
    try:
        document = json.loads(content, object_pairs_hook=_object)
        _keys(document, {"policies"})
        policies = document["policies"]
        if not isinstance(policies, dict):
            raise ValueError("The policies field must be an object.")
        for name, entry in policies.items():
            _validate_descriptor(name, entry)
    except ValueError as exc:
        raise ValueError(f"Invalid custom policy descriptor {path}: {exc}") from exc
    return policies


def default_checkpoint_path(value, model=None):
    """Validate one optional inventory hint independently of other policies."""
    if not _text(value) or not Path(value).is_absolute():
        raise ValueError("default_checkpoint must be an absolute local directory path.")
    checkout = Path(__file__).resolve().parents[1]
    declared = Path(value)
    path = declared.resolve()
    if declared.is_relative_to(checkout) or path.is_relative_to(checkout):
        if not model or not _NAME.fullmatch(model) or model in POLICY_NAMES:
            raise ValueError("An in-checkout checkpoint requires a registered custom policy name.")
        # Check both paths so a private folder link cannot redirect to tracked
        # files, another policy's folder or an unrelated external directory.
        private = checkout / "custom_models" / model
        if not declared.is_relative_to(private) or not path.is_relative_to(private):
            raise ValueError(f"Use {private} or an absolute path outside the checkout for default_checkpoint.")
    return path


def descriptor_for(model):
    return {} if model in POLICY_NAMES else load_custom_policies().get(model, {})


def policy_options(model):
    return descriptor_for(model).get("policy_options", {})


def validate_policy_options(model, values, fields=None, *, descriptor=None):
    """Validate only explicit overrides. A displayed default never replaces a saved value."""
    specs = policy_options(model) if descriptor is None else descriptor.get("policy_options", {})
    if not isinstance(values, dict):
        raise ValueError("Policy options must be a JSON object.")
    if fields is not None and (missing := specs.keys() - set(fields)):
        raise ValueError(f"Unknown configuration fields for {model}: {sorted(missing)}.")
    for name, value in values.items():
        if name not in specs or not _allowed(value, specs[name]["choices"]):
            raise ValueError(f"Unsupported custom policy option for {model}: {name}={value!r}.")
    return values
