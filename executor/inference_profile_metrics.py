"""Measure a native inference call in its policy process, independently of the evaluator."""
import math
import random
import statistics
import sys
import time
from collections import defaultdict


class TraceUnavailable(Exception):
    """This execution cannot be described by the supported eager tensor metric."""


def _tensors(value, torch):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item, torch)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item, torch)


def _storage(t):
    return (t.device, t.untyped_storage()._cdata)


def _extent(t):
    """Half-open byte range for a strided tensor. All registered weights must be dense."""
    width = t.element_size()
    start = end = t.storage_offset()
    for dim, stride in zip(t.shape, t.stride()):
        delta = (dim - 1) * stride
        start += min(delta, 0)
        end += max(delta, 0)
    return start * width, (end + 1) * width


def _roots(policy, extra_roots):
    roots = [("", policy), *(extra_roots() if extra_roots is not None else ())]
    for name, root in roots:
        if not callable(getattr(root, "named_parameters", None)):
            raise TraceUnavailable(f"Weight holder {name!r} is not an initialized policy module.")
    return roots


def _named_weights(roots):
    for prefix, module in roots:
        for name, parameter in module.named_parameters(remove_duplicate=False):
            yield f"{prefix}.{name}" if prefix else name, parameter


class _Weights:
    def __init__(self, roots, component_for, torch):
        self.by_storage = defaultdict(list)
        # Holding references to the registered weights keeps their storage identities alive.
        self.weights = {}
        self.groups = defaultdict(set)
        for name, p in _named_weights(roots):
            if p.device.type == "meta" or p.layout != torch.strided or p.is_quantized:
                raise TraceUnavailable(f"Packed, sparse, or unmaterialized parameter: {name}")
            if type(p) not in (torch.Tensor, torch.nn.Parameter):
                raise TraceUnavailable(f"Custom parameter storage needs a model-specific counter: {name}")
            if not p.numel():
                continue
            storage = _storage(p)
            start, end = _extent(p)
            # Reject overlapping/strided layouts for which byte intervals cannot exactly
            # represent the set of elements owned by each registered weight.
            step = 1
            for stride, size in sorted((s, d) for d, s in zip(p.shape, p.stride()) if d > 1):
                if stride != step:
                    raise TraceUnavailable(f"Non-dense registered parameter: {name}")
                step *= size
            key = (storage, start, end, p.dtype)
            if key not in self.weights:
                self.weights[key] = p
                self.by_storage[storage].append(key)
            self.groups[key].add(str(component_for(name)))
        for entries in self.by_storage.values():
            entries.sort(key=lambda k: (k[1], k[2]))
            if any(a[2] > b[1] for a, b in zip(entries, entries[1:])):
                raise TraceUnavailable("Overlapping registered weights lack a unique element attribution.")

    def identify(self, t, torch):
        if t.layout != torch.strided or t.device.type == "meta" or not t.numel():
            return ()
        entries = self.by_storage.get(_storage(t), ())
        if not entries:
            return ()
        start, end = _extent(t)
        matches = tuple(k for k in entries if start < k[2] and k[1] < end)
        if matches and end - start != t.numel() * t.element_size():
            # A strided view inside one registered tensor still uses that tensor; a view
            # spanning registered boundaries could skip all elements of a given tensor.
            if len(matches) != 1 or start < matches[0][1] or end > matches[0][2]:
                raise TraceUnavailable("Non-dense operand spans registered parameter boundaries.")
        return matches

    def summarize(self, used):
        modules = {}
        resident_total = used_total = 0
        for key, p in self.weights.items():
            groups = self.groups[key]
            group = next(iter(groups)) if len(groups) == 1 else "Shared (" + " / ".join(sorted(groups)) + ")"
            row = modules.setdefault(group, {"resident": 0, "used": None if used is None else 0})
            count = p.numel()
            row["resident"] += count
            resident_total += count
            if used is not None and key in used:
                row["used"] += count
                used_total += count
        return {"modules": modules, "total": {"resident": resident_total,
                                               "used": used_total if used is not None else None}}


# Metadata/view operations do not establish numerical participation. A later consuming
# operator will see the same storage. A real copying/casting operation reads its input.
_VIEWS = frozenset("""
alias as_strided detach detach_ diagonal expand expand_as flatten lift_fresh
movedim narrow permute reshape select slice split split_with_sizes squeeze swapaxes
swapdims t tensor_split transpose unbind unfold unflatten unsafe_split unsafe_split_with_sizes
unsqueeze view view_as view_as_complex view_as_real _reshape_alias _unsafe_view
""".split())
_METADATA = frozenset("""
dim is_contiguous is_same_size is_set_to numel size storage_offset stride sym_numel
sym_size sym_storage_offset sym_stride empty_like new_empty new_empty_strided new_full
new_ones new_zeros full_like ones_like zeros_like rand_like randn_like randint_like
""".split())


def _compiled_function(value):
    """torch.compile can replace an instance method without creating an OptimizedModule."""
    inspected = set()
    while callable(value) and id(value) not in inspected:
        inspected.add(id(value))
        if getattr(value, "_torchdynamo_disable", False):
            return False
        if getattr(value, "_torchdynamo_orig_callable", None) is not None:
            return True
        value = getattr(value, "__wrapped__", None)
    return False


def _opaque_call(frame, event, target, inventory, torch):
    """Conservatively refuse known execution backends that bypass eager tensor dispatch."""
    if event == "call":
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
    elif event == "c_call":
        module = getattr(target, "__module__", "") or ""
        name = getattr(target, "__name__", "")
        if (name in {"data_ptr", "numpy", "__dlpack__", "storage", "untyped_storage", "tolist"}
                and frame.f_globals.get("__name__") != __name__):
            owner = getattr(target, "__self__", None)
            if isinstance(owner, torch.Tensor) and inventory.identify(owner, torch):
                raise TraceUnavailable(f"Parameter storage exported through {name}; numerical use is opaque.")
    else:
        return
    if (module == "threading" and name == "start"
            or module.startswith("concurrent.futures.") and name == "submit"):
        raise TraceUnavailable("A Python worker was started during inference; its dispatch is unobserved.")
    # Importing compiler/attention packages is normal even in eager torch. Only
    # known execution boundaries invalidate a trace; setup, imports and metadata
    # calls within those packages are not evidence that a kernel was launched.
    if (name == "<module>" or frame.f_globals.get("__name__") == __name__):
        return
    if (module.startswith(("triton.runtime.", "triton.backends."))
            and name in {"run", "launch", "c_wrapper"}
            or module.startswith("torch._inductor.runtime.triton_heuristics")
            and name in {"run", "launch"}
            or module.startswith(("cupy._core.raw", "cupy.cuda.function"))
            and name in {"__call__", "linear_launch", "launch"}
            or module.startswith(("onnxruntime.", "onnxruntime_pybind11_state", "tensorrt", "torch_tensorrt"))
            and name in {"run", "run_with_iobinding", "run_with_ort_values", "execute", "execute_v2",
                         "execute_async", "execute_async_v2", "execute_async_v3"}
            or module.startswith(("flash_attn_2_cuda", "flash_attn_3_cuda", "causal_conv1d_cuda",
                                  "selective_scan_cuda"))
            and name in {"fwd", "bwd", "varlen_fwd", "fwd_kvcache", "causal_conv1d_fwd", "causal_conv1d_update"}
            or module.startswith("bitsandbytes.functional")
            and name in {"gemv_4bit", "int8_linear_matmul", "igemm", "igemmlt", "dequantize_4bit"}
            or module.startswith("torch._dynamo.eval_frame") and name == "compile_wrapper"):
        raise TraceUnavailable(f"Unobservable external or compiled call {module}.{name}")


def _trace(roots, invoke, inventory, torch):
    from torch.utils._python_dispatch import TorchDispatchMode

    checked_classes = set()
    for module in (m for _, root in roots for m in root.modules()):
        config = getattr(module, "config", None)
        if (isinstance(module, torch.jit.ScriptModule) or hasattr(module, "_orig_mod")
                or getattr(module, "_compiled_call_impl", None) is not None
                or getattr(config, "compile_model", False)
                or getattr(config, "use_torch_compile", False)):
            raise TraceUnavailable("Compiled/scripted modules need a model-specific counter.")
        functions = [v for v in vars(module).values() if callable(v) and not isinstance(v, torch.nn.Module)]
        for cls in type(module).__mro__:
            if cls not in checked_classes:
                checked_classes.add(cls)
                functions.extend(v for v in vars(cls).values() if callable(v))
        if any(_compiled_function(fn) for fn in functions):
            raise TraceUnavailable("A policy method is compiled; eager dispatch cannot verify its weights.")
    used = set()

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            namespace, name = func._schema.name.split("::", 1)
            if namespace not in {"aten", "prims"}:
                raise TraceUnavailable(f"Opaque operator {func}: hidden weights cannot be excluded.")
            result = func(*args, **kwargs)
            if name in _METADATA:
                return result
            if name in _VIEWS:
                # reshape/flatten may materialize a copy. In that case, a numerical
                # read of the original storage did take place.
                inputs = list(_tensors((args, kwargs), torch))
                if not inputs or not any(inventory.identify(t, torch) for t in inputs):
                    return result
                outputs = list(_tensors(result, torch))
                if outputs and all(_storage(t) == _storage(inputs[0]) for t in outputs):
                    return result
            for t in _tensors((args, kwargs), torch):
                used.update(inventory.identify(t, torch))
            return result

    if sys.getprofile() is not None:
        raise TraceUnavailable("An existing Python profiler is active; it was left unchanged.")
    # This observer is active only on the untimed call in the isolated profiling worker.
    with Mode():
        try:
            sys.setprofile(lambda frame, event, arg: _opaque_call(frame, event, arg, inventory, torch))
            result = invoke()
        finally:
            sys.setprofile(None)
        for tensor in _tensors(result, torch):
            used.update(inventory.identify(tensor, torch))
    if not used:
        raise TraceUnavailable("No eager registered weight operands observed; check for cached/remote execution.")
    return used


def _devices(roots, torch):
    found = {p.device for _, root in roots for p in root.parameters()}
    found.update(b.device for _, root in roots for b in root.buffers())
    return found


def _device_hooks(devices, torch):
    hooks = {}
    for device in devices:
        d = torch.device(device)
        if d.type in {"cpu", "meta"}:
            continue
        backend = getattr(torch, d.type, None)
        if d.type not in {"cuda", "xpu", "mps"} or backend is None:
            raise ValueError(f"Cannot synchronize device {d} for an inference timing.")
        if d.type == "mps":
            hooks["mps"] = (backend.synchronize, backend.get_rng_state, backend.set_rng_state)
        else:
            if d.index is None:
                d = torch.device(d.type, backend.current_device())
            hooks[str(d)] = (
                lambda b=backend, dev=d: b.synchronize(dev),
                lambda b=backend, dev=d: b.get_rng_state(dev),
                lambda state, b=backend, dev=d: b.set_rng_state(state, dev),
            )
    return hooks


def trace_inference(policy, infer_once, component_for, *, extra_roots=None, trace_supported=True,
                    trace_reason=None):
    """Observe one additional eager call; unobservable execution has no numeric used total.

    extra_roots() may supply runtime-owned modules held outside the policy module tree.
    The callback is invoked after normal warmup/timing so lazy modules can be present.
    The caller owns the observation, queues and RNG state for a standalone trace.
    """
    import torch

    notes = [
        "Counts whole unique registered parameter tensors whose storage was read by an eager "
        "operator in one fresh prediction. Includes frozen weights; repeated uses count once. "
        "An embedding lookup counts the participating table, not individual selected rows.",
        "Not hardware traffic, operation count or memory size. Shared weights across components "
        "have their own row. Only this observation and its executed route are described; "
        "conditional paths, cache contents or other observations can give different counts.",
        "Eager dispatcher evidence only. Opaque registered ops, detected external launches and "
        "compiled methods are rejected. Native code or precomputed weights entirely outside "
        "the dispatcher cannot be proven observable by a generic tracer.",
    ]
    inventory = used = None
    try:
        roots = _roots(policy, extra_roots)
        inventory = _Weights(roots, component_for, torch)
        if trace_supported:
            with torch.inference_mode():
                used = _trace(roots, infer_once, inventory, torch)
    except (TraceUnavailable, RuntimeError, ImportError, ValueError, AttributeError, KeyError, TypeError) as exc:
        trace_reason = f"{type(exc).__name__}: {exc}"
    counts = (inventory.summarize(used) if inventory is not None
              else {"modules": {}, "total": {"resident": None, "used": None}})
    counts.update(status="observed" if used is not None else "unavailable", notes=notes,
                  trace_sample_count=int(used is not None), scope="one_native_inference")
    if used is None:
        counts["reason"] = trace_reason or "The policy executes outside the supported eager process."
    return counts


def measure_inference(policy, infer_once, component_for, *, prepare=None, warmups=3, repeats=10,
                      trace_supported=True, trace_reason=None, device=None, extra_roots=None):
    """Measure an already loaded eval policy in a separate, single-process profile job.

    infer_once() must return after submitting a complete fresh native prediction.
    prepare(), outside all timing/tracing, restores model queues and observation state.
    device adds the input accelerator when it is not identifiable from the module.
    Numerical inference errors in the timed path propagate to the caller.
    """
    import torch

    if type(warmups) is not int or warmups < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmups must be nonnegative and repeats must be a positive integer.")
    if policy.training:
        raise ValueError("A policy in evaluation mode is required.")
    # Nested frozen components may not exist until the first native prediction.
    base_devices = _devices([("", policy)], torch)
    if device is not None:
        base_devices.add(torch.device(device))
    hooks = _device_hooks(base_devices, torch)
    rng = [(random.getstate, random.setstate), (torch.get_rng_state, torch.set_rng_state)]
    if "numpy" in sys.modules:
        np = sys.modules["numpy"]
        rng.append((np.random.get_state, np.random.set_state))
    rng.extend((get, put) for _, get, put in hooks.values())
    states = [(setter, getter()) for getter, setter in rng]

    def restore_rng():
        for setter, state in states:
            setter(state)

    def before():
        restore_rng()
        if prepare is not None:
            prepare()
        for wait, _, _ in hooks.values():
            wait()

    samples = []
    discovery_discards = 0
    discovered_roots = False
    try:
        with torch.inference_mode():
            iteration = 0
            while iteration < warmups + repeats:
                before()
                start = time.perf_counter_ns()
                result = infer_once()
                for wait, _, _ in hooks.values():
                    wait()
                end = time.perf_counter_ns()
                # Discovery is outside the measured interval. A sample whose device was
                # not synchronized at both boundaries is never reported as a timing.
                seen = {t.device for t in _tensors(result, torch)}
                if not discovered_roots:
                    try:
                        roots = _roots(policy, extra_roots)
                    except (TraceUnavailable, ValueError, RuntimeError, AttributeError, KeyError, TypeError, ImportError):
                        roots = [("", policy)]  # The trace reports unresolved roots separately.
                    else:
                        discovered_roots = True
                    seen.update(_devices(roots, torch))
                del result
                new = {k: v for k, v in _device_hooks(seen, torch).items() if k not in hooks}
                if new:
                    hooks.update(new)
                    for wait, get, put in new.values():
                        wait()
                        states.append((put, get()))
                    if iteration >= warmups:
                        discovery_discards += 1
                        continue
                if iteration >= warmups:
                    samples.append((end - start) / 1_000_000)
                iteration += 1
            before()
            counts = trace_inference(policy, infer_once, component_for, extra_roots=extra_roots,
                                     trace_supported=trace_supported, trace_reason=trace_reason)
            for wait, _, _ in hooks.values():
                wait()
    finally:
        restore_rng()
    return {
        "timing": {"mean_ms": statistics.fmean(samples), "median_ms": statistics.median(samples),
                   "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                   "samples_ms": samples, "warmups": warmups, "repeats": repeats,
                   "synchronized_accelerators": sorted(hooks),
                   "device_discovery_calls_excluded": discovery_discards,
                   "method": "Host wall time synchronized on known policy, input and result accelerators; "
                             "setup and tracing excluded.",
                   "sampling": "Same prepared observation and RNG replayed; warmups excluded."},
        "parameters": counts,
    }
