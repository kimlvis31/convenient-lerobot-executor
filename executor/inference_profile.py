"""Profile a native policy with a fixed dummy input or a recorded observation."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", help="LeRobot dataset repository ID. Omit for a fixed dummy input.")
    p.add_argument("--dataset-root", type=Path, help="Optional existing local dataset directory")
    p.add_argument("--episode", type=int, help="Restrict to one original LeRobot episode index")
    p.add_argument("--frame", type=int, default=0, help="Zero-based row in selected episode or full dataset")
    p.add_argument("--device", help="Native policy device (default: checkpoint setting)")
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny-python", help="TinyVLA worker interpreter")
    p.add_argument("--policy-options", default="{}", help="JSON object of declared external policy overrides")
    p.add_argument("--rename-map", default="{}", help="JSON object mapping recorded observation keys to policy keys")
    return p


def observation_batch(row, rename_map):
    import torch

    batch = {}
    for key, item in row.items():
        if key.startswith("observation.") or key in {"task", "task_index", "subtask", "subtask_index", "robot_type"}:
            name = rename_map.get(key, key)
            if name in batch:
                raise ValueError(f"Duplicate input after renaming: {name}")
            if isinstance(item, torch.Tensor):
                batch[name] = item.unsqueeze(0)
            elif isinstance(item, (str, int, float)):
                batch[name] = [item] if isinstance(item, str) else torch.as_tensor([item])
            else:
                raise ValueError(f"Unsupported dataset value for {key}: {type(item).__name__}")
    if not any(key.startswith("observation.") for key in batch):
        raise ValueError("The selected frame contains no policy observations.")
    return batch


def synthetic_batch(cfg):
    """Make one raw observation. Native processors handle normalization, tokenization and device transfer."""
    import torch

    if not cfg.input_features:
        raise ValueError("The checkpoint has no input features for dummy input.")
    batch = {}
    for key, feature in cfg.input_features.items():
        kind = feature.type.value
        if kind == "LANGUAGE" and key == "task":
            continue  # Provide raw text below. Only the saved processor may produce tokens.
        shape = feature.shape
        if (not isinstance(shape, (list, tuple)) or not shape
                or any(type(size) is not int or size <= 0 for size in shape)):
            raise ValueError(f"Invalid dummy input shape for {key}: {shape!r}.")
        if kind == "VISUAL" and len(shape) != 3:
            raise ValueError(f"Expected a channel-first image for {key}, got {shape!r}.")
        if kind not in ("VISUAL", "STATE", "ENV") or not key.startswith("observation."):
            raise ValueError(f"Cannot synthesize {key} ({kind}). Use a compatible recorded dataset.")
        batch[key] = torch.zeros((1, *shape), dtype=torch.float32)
    if not batch:
        raise ValueError("Dummy profiling requires at least one sensor observation.")
    batch["task"] = ["Pick up the object."]
    robot_type = getattr(cfg, "robot_type", None)
    if isinstance(robot_type, str) and robot_type:
        batch["robot_type"] = [robot_type]
    return batch


def load_synthetic_policy(cfg):
    """Load checkpoint weights without inferring policy dimensions from a dataset."""
    from lerobot.policies.factory import get_policy_class, make_policy

    if not cfg.input_features or not cfg.output_features:
        raise ValueError("Dummy profiling requires saved input and output features.")
    def schema():
        return [{key: (feature.type, tuple(feature.shape)) for key, feature in features.items()}
                for features in (cfg.input_features, cfg.output_features)]
    expected = schema()
    if cfg.use_peft:
        # Native make_policy owns base model revision and adapter loading. No simulator is constructed.
        from lerobot.envs.configs import HubEnvConfig
        features = {**cfg.input_features, **cfg.output_features}
        env_cfg = HubEnvConfig(features=features, features_map={key: key for key in features})
        policy = load_native_policy(make_policy, cfg=cfg, env_cfg=env_cfg)
    else:
        policy = load_native_policy(get_policy_class(cfg.type).from_pretrained,
                                    pretrained_name_or_path=cfg.pretrained_path, config=cfg,
                                    revision=cfg.pretrained_revision)
        policy.to(cfg.device)
    if schema() != expected:
        raise ValueError("The native loader changed the checkpoint feature schema. Profiling canceled.")
    return policy


def load_native_policy(make_policy, **kwargs):
    """Refuse a native loader's explicitly reported incomplete checkpoint."""
    import logging

    class MissingWeights(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Missing key(s) when loading model:"):
                self.missing = message

    guard = MissingWeights(level=logging.WARNING)
    guard.missing = ""
    logger = logging.getLogger()
    logger.addHandler(guard)
    try:
        policy = make_policy(**kwargs)
    finally:
        logger.removeHandler(guard)
        guard.close()
    if guard.missing:
        raise ValueError(f"Checkpoint was not loaded completely; profile canceled. {guard.missing}")
    return policy


def checkpoint_loader_inputs(cfg, observed_features, rename):
    """Keep saved output dimensions; a recorded action label is never an inference input."""
    def shape_map(values):
        return {name: tuple(value.shape) for name, value in values.items()}
    expected = shape_map(cfg.output_features or {})
    labels = shape_map({k: v for k, v in observed_features.items() if v.type.value == "ACTION"})
    obs = {k: v for k, v in observed_features.items() if k.startswith("observation.")}
    mapped = {rename.get(k, k): v for k, v in obs.items()}
    notices = []
    for key, ft in (cfg.input_features or {}).items():
        if ft.type.value not in {"STATE", "ENV"}:
            continue
        if key not in mapped:
            notices.append(f"Recorded input {key} is absent. Check the checkpoint processor and observation key mapping.")
        elif tuple(mapped[key].shape) != tuple(ft.shape):
            notices.append(f"{key}: recorded shape {tuple(mapped[key].shape)}, checkpoint shape {tuple(ft.shape)}. "
                           "Only the native processor/policy may transform this observation. "
                           "This timing does not validate the robot state representation.")
    different = bool(expected) and expected != labels
    if different:
        notices.append(f"Checkpoint output {expected} preserved. Recorded labels {labels} are excluded from inference.")
    return different, obs, notices


def load_observation_policy(cfg, data_meta, rename):
    from lerobot.policies.factory import get_policy_class, make_policy
    from lerobot.utils.feature_utils import dataset_to_policy_features

    observed = dataset_to_policy_features(data_meta.features)
    different, obs, notices = checkpoint_loader_inputs(cfg, observed, rename)
    saved_outputs = {k: tuple(v.shape) for k, v in (cfg.output_features or {}).items()}
    if not different:
        policy = load_native_policy(make_policy, cfg=cfg, ds_meta=data_meta, rename_map=rename)
    elif cfg.use_peft:
        # Preserve LeRobot's base revision and adapter resolution exactly as in native eval.
        # This provides real observed feature descriptors only; no environment is created.
        from lerobot.envs.configs import HubEnvConfig
        schema = HubEnvConfig(features=obs, features_map={key: key for key in obs})
        policy = load_native_policy(make_policy, cfg=cfg, env_cfg=schema, rename_map=rename)
    else:
        from lerobot.policies.utils import validate_visual_features_consistency
        if not rename:
            validate_visual_features_consistency(cfg, obs)
        policy = load_native_policy(get_policy_class(cfg.type).from_pretrained,
                                    pretrained_name_or_path=cfg.pretrained_path, config=cfg,
                                    revision=cfg.pretrained_revision)
        policy.to(cfg.device)
    if saved_outputs and {k: tuple(v.shape) for k, v in cfg.output_features.items()} != saved_outputs:
        raise ValueError("The native loader changed the checkpoint output shape; profile canceled.")
    return policy, different, notices


def external_profile_config(args, config_class):
    """Resolve a registered plugin and pass explicit choices through the native config loader."""
    from dataclasses import fields
    from adapters import flag
    from custom_policies import descriptor_for, validate_policy_options
    from policy_listing import is_custom_policy

    registered = config_class.get_known_choices().get(args.policy)
    if registered is None or not is_custom_policy(args.policy, registered):
        raise ValueError(f"No installed LeRobot policy plugin is registered for {args.policy!r}.")
    descriptor = descriptor_for(args.policy)
    names = {item.name for item in fields(registered) if item.init}
    values = validate_policy_options(args.policy, json.loads(args.policy_options), names, descriptor=descriptor)
    overrides = [flag(name, value) for name, value in values.items()]
    cfg = config_class.from_pretrained(args.checkpoint, **({"cli_overrides": overrides} if overrides else {}))
    if cfg.type != args.policy or not isinstance(cfg, registered):
        raise ValueError(f"Selected {args.policy}, but checkpoint declares {cfg.type}.")
    return cfg, descriptor, values


def effective_policy_options(cfg, descriptor, requested):
    """Record what LeRobot actually loaded, including untouched checkpoint defaults."""
    effective = {key: getattr(cfg, key) for key in descriptor.get("policy_options", {})}
    for key, value in effective.items():
        if type(value) is not type(descriptor["policy_options"][key]["default"]):
            raise ValueError(f"Loaded field {key} does not match its declared scalar type.")
        if key in requested and value != requested[key]:
            raise ValueError(f"The loaded policy did not apply the requested {key} value.")
    return effective


def recorded_input(args, rename):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(args.dataset, root=args.dataset_root, episodes=[args.episode] if args.episode is not None else None)
    if args.frame >= len(data):
        raise ValueError(f"Frame {args.frame} outside dataset with {len(data)} rows.")
    row = data[args.frame]
    missing = set(rename) - set(row)
    if missing:
        raise ValueError(f"Rename source not present in recorded frame: {sorted(missing)}")
    if rename:
        observation_batch(row, rename)  # check collisions before running processors
    raw = observation_batch(row, rename if args.policy == "tinyvla" else {})
    robot_type = getattr(data.meta, "robot_type", None)
    if isinstance(robot_type, str) and robot_type and "robot_type" not in raw:
        raw["robot_type"] = [robot_type]
    return raw, data.meta


def prepare_profile(args):
    """Load the policy and one fixed input. Call prepare() then infer() for a direct prediction."""
    from types import SimpleNamespace
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.import_utils import register_third_party_plugins
    from lerobot.utils.random_utils import set_seed
    from inference_profile_catalog import POLICY_NAMES, predict_once

    if args.frame < 0 or (args.episode is not None and args.episode < 0) or args.repeats < 1 or args.warmups < 0:
        raise ValueError("Frame and warmups must be nonnegative, repeats positive.")
    if args.dataset_root and not (args.dataset_root / "meta/info.json").is_file():
        raise ValueError(f"Missing local dataset metadata: {args.dataset_root / 'meta/info.json'}")
    rename = json.loads(args.rename_map)
    if not isinstance(rename, dict) or not all(isinstance(v, str) and v.startswith("observation.") and
                                               k.startswith("observation.") for k, v in rename.items()):
        raise ValueError("--rename-map must map observation feature names to observation feature names.")
    if args.dataset is None and (args.dataset_root or args.episode is not None or args.frame or rename):
        raise ValueError("Provide --dataset to select a dataset root, episode, frame or observation key mapping.")
    register_third_party_plugins()
    descriptor, requested = {}, {}
    if args.policy not in POLICY_NAMES:
        cfg, descriptor, requested = external_profile_config(args, PreTrainedConfig)
    elif json.loads(getattr(args, "policy_options", "{}")) != {}:
        raise ValueError("--policy-options is only supported for declared external policy fields.")
    set_seed(args.seed)
    raw, data_meta = recorded_input(args, rename) if args.dataset is not None else (None, None)
    notices = []
    if args.policy == "tinyvla":
        from lerobot_policy_tinyvla.configuration_tinyvla import TinyVLAConfig
        from inference_profile_tiny import make_proxy
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        if not (checkpoint / "config.json").is_file():
            raise ValueError("TinyVLA requires its real local model directory.")
        if args.device and args.device != "cpu":
            raise ValueError("TinyVLA proxy uses cpu; the actual TinyVLA worker uses cuda.")
        cfg = TinyVLAConfig(workspace=str(ROOT / "externals/TinyVLA"), model_path=str(checkpoint),
                            inference_python=args.tiny_python or "", seed=args.seed)
        policy = make_proxy(cfg)
        preprocessor, _ = make_pre_post_processors(policy_cfg=cfg)
    else:
        if args.policy in POLICY_NAMES:
            cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
        if cfg.type != args.policy:
            raise ValueError(f"Selected {args.policy}, but checkpoint declares {cfg.type}.")
        if args.device:
            cfg.device = args.device
        cfg.pretrained_path = args.checkpoint
        processor_data = {}
        if data_meta is None:
            policy = load_synthetic_policy(cfg)
        else:
            policy, different_labels, notices = load_observation_policy(cfg, data_meta, rename)
            if not different_labels:
                processor_data = {"dataset_stats": data_meta.stats, "dataset_meta": data_meta}
        overrides = {"device_processor": {"device": str(cfg.device)}}
        if rename:
            overrides["rename_observations_processor"] = {"rename_map": rename}
        preprocessor, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.checkpoint,
            preprocessor_overrides=overrides, **processor_data)
    if raw is None:
        raw = synthetic_batch(cfg)
        notices.append("Dummy input uses zeros and a fixed task. Data-dependent execution may differ on real observations.")
    effective = effective_policy_options(cfg, descriptor, requested)
    policy.eval()
    holder = {}
    def prepare():
        # Reload a clean input and reset any per-episode state outside the clock.
        from copy import deepcopy
        if args.policy == "tinyvla" and "worker_runtime" not in holder:
            from inference_profile_tiny import prepare_worker
            holder["worker_runtime"] = prepare_worker(policy)
        policy.reset()
        reset = getattr(preprocessor, "reset", None)
        if reset:
            reset()
        holder["batch"] = preprocessor(deepcopy(raw))

    def infer():
        ctx = torch.autocast(device_type=torch.device(cfg.device).type) if cfg.use_amp else nullcontext()
        with torch.no_grad(), ctx:
            return predict_once(args.policy, policy, holder["batch"], descriptor)

    return SimpleNamespace(policy=policy, prepare=prepare, infer=infer, holder=holder, cfg=cfg,
                           rename=rename, input_notices=notices, descriptor=descriptor, policy_options=effective,
                           input_shapes={key: list(value.shape) for key, value in raw.items() if torch.is_tensor(value)})


def profile(args):
    import torch
    from inference_profile_catalog import component_for, extra_parameter_roots, prediction_unit, process_boundary
    from inference_profile_metrics import measure_inference, trace_inference
    runtime = prepare_profile(args)
    policy, cfg = runtime.policy, runtime.cfg
    external = process_boundary(args.policy) == "external_worker"
    def component(name):
        return component_for(args.policy, name, runtime.descriptor)

    def roots():
        return extra_parameter_roots(args.policy, policy)

    try:
        result = measure_inference(policy, runtime.infer, component,
                                   prepare=runtime.prepare, extra_roots=roots,
                                   warmups=args.warmups, repeats=args.repeats, device=cfg.device,
                                   trace_supported=not external,
                                   trace_reason="Weights execute in a separate worker." if external else None)
        if args.policy == "tinyvla":
            from inference_profile_tiny import worker_parameters
            runtime.prepare()
            result["parameters"] = worker_parameters(policy, runtime.holder["batch"])
    except (RuntimeError, ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
        # Do not retry inference or count the TinyVLA host proxy as its worker model.
        if not external:
            counts = trace_inference(policy, runtime.infer, component, extra_roots=roots, trace_supported=False)
            resident = counts["total"]["resident"]
            if resident is not None:
                exc.add_note(f"Loaded parameters: {resident:,}. Used parameters and inference time were not measured.")
        raise
    finally:
        close = getattr(policy, "close", None)
        if callable(close):
            close()
    mode = "synthetic" if args.dataset is None else "recorded"
    result.update({"policy": args.policy, "checkpoint": args.checkpoint, "dataset": args.dataset,
                   "dataset_root": str(args.dataset_root) if args.dataset_root else None,
                   "dataset_episode": args.episode, "dataset_frame": args.frame if args.dataset is not None else None,
                   "batch_size": 1, "seed": args.seed, "input_mode": mode, "input_shapes": runtime.input_shapes,
                   "device": str(cfg.device), "torch_version": str(torch.__version__),
                   "lerobot_version": version("lerobot"), "unit": prediction_unit(args.policy, runtime.descriptor),
                   "input_scope": f"one {mode} observation, fresh episode, preprocessing outside timer",
                   "rename_map": runtime.rename, "input_notices": runtime.input_notices})
    if runtime.policy_options:
        result["policy_options"] = runtime.policy_options
    if args.policy == "smolvla":
        core = policy.model.vlm_with_expert
        result["layers"] = {"text": len(core.get_vlm_model().text_model.layers), "action_expert": len(core.lm_expert.layers)}
    if external:
        from inference_profile_tiny import describe_worker
        describe_worker(result, runtime.holder["worker_runtime"])
    return result


def format_report(result):
    t = result["timing"]
    p = result["parameters"]
    def fmt(n):
        return f"{n:,}" if isinstance(n, int) else "Not measured"
    source = ("Dummy Input · Fixed Synthetic Observation" if result.get("input_mode") == "synthetic" else
              f"Dataset {result['dataset']} · Episode {result.get('dataset_episode')} · Frame {result['dataset_frame']}")
    rows = ["Model Profiling", f"{result['policy']} · {result['checkpoint']}", source,
            f"Prediction unit {result['unit']} · Batch size {result['batch_size']} · Device {result['device']}",
            f"Mean {t['mean_ms']:.3f} ms · Median {t['median_ms']:.3f} ms · 95th percentile {t['p95_ms']:.3f} ms",
            f"Timed runs {t['repeats']} · Warmup runs {t['warmups']}",
            "Unique Parameters (Module | Resident | Used in Inference)"]
    if result.get("policy_options"):
        rows.insert(2, "Policy Options " + json.dumps(result["policy_options"], ensure_ascii=False, sort_keys=True))
    for name, counts in p["modules"].items():
        rows.append(f"  {name} | {fmt(counts['resident'])} | {fmt(counts['used'])}")
    rows.append(f"  Total | {fmt(p['total']['resident'])} | {fmt(p['total']['used'])}")
    rows.append("The count includes all elements of each weight tensor used in one prediction. Shared or reused weights are counted once.")
    rows.extend(result.get("input_notices", ()))
    if result.get("layers"):
        rows.append(f"Text layers {result['layers']['text']} · Action expert layers {result['layers']['action_expert']}")
    if p.get("reason"):
        rows.append(p["reason"])
    if result.get("timing_scope"):
        rows.append(result["timing_scope"])
        rows.append(f"Proxy device {result.get('proxy_device')} · Worker PyTorch {result.get('torch_version')}")
        rows.append("The worker advances its random number generator state on each prediction.")
    return "\n".join(rows)


def main():
    print("PROFILE_RESULT " + json.dumps(profile(parser().parse_args()), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
