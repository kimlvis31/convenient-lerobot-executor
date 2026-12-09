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
    generated = generated[:start] + replacement + generated[end:]
    marker = "    ready_tmp = args.output.with_suffix('.tmp')"
    if generated.count(marker) != 1:
        raise ValueError("Cannot locate worker-ready boundary in this TinyVLA loader.")
    report_device = ("    model_device = next(model.parameters()).device\n"
                     "    ready['profile_device'] = str(model_device)\n"
                     "    if model_device.type == 'cuda':\n"
                     "        ready['profile_device_name'] = torch.cuda.get_device_name(model_device)\n"
                     "        torch.cuda.synchronize(model_device)\n")
    return generated.replace(marker, report_device + marker, 1), source_hash


def prepare_worker(policy):
    """Wait for loaded weights and record the worker's own runtime, outside any timed call."""
    policy._ensure_worker()
    ready = json.loads((policy._channel / "ready.json").read_text(encoding="utf-8"))
    if ready.get("status") != "TINYVLA_READY":
        raise RuntimeError("TinyVLA worker did not confirm model readiness.")
    return {"device": ready.get("profile_device"), "device_name": ready.get("profile_device_name"),
            "versions": ready.get("versions") or {}, "seed": ready.get("seed")}


def describe_worker(result, worker):
    """Keep the host interpreter separate from the worker performing inference."""
    result["proxy_device"] = result["device"]
    result["proxy_torch_version"] = result["torch_version"]
    result["device"] = worker.get("device") or "unreported (external worker)"
    result["torch_version"] = worker.get("versions", {}).get("torch")
    result["worker_runtime"] = worker
    result["timing_scope"] = "Proxy request through completed worker response, including transport."
    result["timing"]["method"] = "Host wall time until worker returns completed actions; model loading and tracing excluded."
    result["timing"]["sampling"] = "Same observation. Only proxy RNG is replayed; worker RNG advances across calls."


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
