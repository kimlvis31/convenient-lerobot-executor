"""Opt-in tracing inside the external TinyVLA interpreter that owns its weights."""
from pathlib import Path
from textwrap import indent
import json

EXECUTOR = Path(__file__).resolve().parent


def build_profile_worker(source):
    from lerobot_policy_tinyvla.worker_builder import build_worker
    generated, source_hash = build_worker(source)
    start = generated.index("            with torch.inference_mode():\n                for group in groups.values():")
    end = generated.index("            if not torch.isfinite(actions)", start)
    forward = generated[start:end]
    # Keep the worker's stock camera, instruction, state, sampler, and action paths.
    # The wrapper is generated only for the explicit profiling subcommand.
    replacement = ("            def run_action_model():\n" + indent(forward, "    ") +
                   "            if (channel / 'profile_request').exists():\n" +
                   f"                sys.path.insert(0, {str(EXECUTOR)!r})\n" +
                   "                from inference_profile_metrics import trace_inference\n"
                   "                from inference_profile_catalog import component_for\n"
                   "                counts = trace_inference(model, run_action_model, lambda n: component_for('tinyvla', n))\n"
                   "                if counts.get('status') != 'observed': run_action_model()\n"
                   "                (channel / 'parameter_counts.json').write_text(json.dumps(counts), encoding='utf-8')\n"
                   "            else:\n"
                   "                run_action_model()\n")
    return generated[:start] + replacement + generated[end:], source_hash


def make_proxy(cfg):
    from lerobot_policy_tinyvla.modeling_tinyvla import TinyVLAPolicy

    if not hasattr(TinyVLAPolicy, "worker_builder"):
        raise RuntimeError("Update the existing editable TinyVLA bridge installation from this checkout.")
    class ProfileProxy(TinyVLAPolicy):
        worker_builder = staticmethod(build_profile_worker)
    return ProfileProxy(cfg)


def worker_parameters(policy, batch):
    policy._ensure_worker()
    channel = policy._channel
    marker = channel / "profile_request"
    marker.touch(exist_ok=False)
    try:
        policy.predict_action_chunk(batch)
        return json.loads((channel / "parameter_counts.json").read_text(encoding="utf-8"))
    finally:
        marker.unlink(missing_ok=True)
