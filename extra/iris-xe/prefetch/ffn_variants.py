"""Private, opt-in whole-prediction FFN comparison inside the loaded server."""
import logging
import math
import os
import statistics
import time

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

VARIANTS = ("rows2", "k2", "k4", "transpose", "out")
DIRECT_VARIANTS = ("direct", "direct_contiguous")


def project(mode, x, weight, out=None):
    rows = x.reshape(-1, x.shape[-1])
    if mode == "control":
        return F.linear(x, weight)
    if mode == "rows2":
        result = torch.cat([F.linear(part, weight) for part in rows.tensor_split(2)])
    elif mode in ("k2", "k4"):
        width = rows.shape[1] // int(mode[-1])
        result = torch.mm(rows[:, :width], weight[:, :width].t())
        for start in range(width, rows.shape[1], width):
            result.add_(torch.mm(rows[:, start:start + width], weight[:, start:start + width].t()))
    elif mode == "transpose":
        result = torch.mm(weight, rows.t()).t()
    elif mode == "out":
        if out is None:
            out = rows.new_empty((rows.shape[0], weight.shape[0]))
        result = torch.mm(rows, weight.t(), out=out)
    else:
        raise ValueError(f"Unknown FFN mode: {mode}")
    return result.reshape(*x.shape[:-1], weight.shape[0])


def errors(got, reference):
    # Copy after timing, and compare on CPU to avoid unsupported XPU reductions.
    got, reference = got.detach().cpu(), reference.detach().cpu()
    delta = got - reference
    relative = (delta.norm() / reference.norm().clamp_min(1e-30)).item()
    maximum = delta.abs().max().item()
    valid = bool(torch.isfinite(got).all()) and relative <= 1e-5 and torch.allclose(
        got, reference, rtol=1e-4, atol=1e-4)
    return torch.equal(got, reference), maximum, relative, valid


class FFNMode(TorchFunctionMode):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.linear or len(args) < 2:
            return func(*args, **kwargs)
        x, weight = args[:2]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        if (x.device.type != "xpu" or x.dtype != torch.float32 or x.ndim != 3
                or tuple(weight.shape) != (4096, 16384) or bias is not None
                or torch.is_grad_enabled()):
            return func(*args, **kwargs)
        self.calls += 1
        return project(self.mode, x, weight)


class DirectFFN:
    """ModelPatcher injection restricted to the GGUF FFN-down methods."""
    def __init__(self):
        self.mode = "control"
        self.calls = 0
        self.originals = []

    def inject(self, patcher):
        if self.originals:
            return
        for name, layer in patcher.model.named_modules():
            if (name.endswith(".ff.net.2") and getattr(layer, "in_features", None) == 16384
                    and getattr(layer, "out_features", None) == 4096
                    and hasattr(layer, "forward_ggml_cast_weights")):
                original = layer.forward_ggml_cast_weights
                self.originals.append((layer, "forward_ggml_cast_weights" in layer.__dict__, original))
                layer.forward_ggml_cast_weights = self.forward(layer, original)
        logging.info("Iris FFN direct injection: layers=%d; no global torch interception", len(self.originals))

    def forward(self, layer, original):
        def execute(x):
            if (self.mode == "control" or x.device.type != "xpu" or x.dtype != torch.float32
                    or x.ndim != 3 or torch.is_grad_enabled()):
                return original(x)
            # Keep GGUF unpack, prefetch and LoRA application in their existing owner.
            weight, bias = layer.cast_bias_weight(x)
            if bias is not None or tuple(weight.shape) != (4096, 16384):
                return F.linear(x, weight, bias)
            self.calls += 1
            rows = x.reshape(-1, x.shape[-1])
            result = torch.mm(weight, rows.t()).t()
            if self.mode == "direct_contiguous":
                result = result.contiguous()
            return result.reshape(*x.shape[:-1], weight.shape[0])
        return execute

    def eject(self, patcher):
        for layer, had_own_method, original in reversed(self.originals):
            if had_own_method:
                layer.forward_ggml_cast_weights = original
            else:
                del layer.forward_ggml_cast_weights
        self.originals.clear()


def measure_prediction(executor, args, kwargs, prediction, pairs, timings, direct=None, variants=VARIANTS):
    """Replay identical model inputs; include downstream layout costs and prefetch."""
    device = args[0].device

    def synchronize():
        if device.type == "xpu":
            torch.xpu.synchronize(device)

    def run(name):
        logging.info("Iris FFN prediction start: prediction=%d mode=%s", prediction, name)
        synchronize()
        start = time.perf_counter()
        if name == "control":
            value = executor(*args, **kwargs)
            calls = 0
        elif name in DIRECT_VARIANTS:
            before = direct.calls
            direct.mode = name
            try:
                value = executor(*args, **kwargs)
            finally:
                direct.mode = "control"
            calls = direct.calls - before
        else:
            replacement = FFNMode(name)
            with replacement:
                value = executor(*args, **kwargs)
            calls = replacement.calls
        synchronize()
        elapsed = time.perf_counter() - start
        logging.info("Iris FFN prediction run: prediction=%d mode=%s seconds=%.4f replaced_calls=%d",
                     prediction, name, elapsed, calls)
        return value, elapsed, calls

    # Reverse both method order and AB/BA on prediction 3 to reduce order bias.
    names = variants if prediction == 2 else tuple(reversed(variants))
    reference = None
    for name in names:
        base_times, variant_times = [], []
        valid = True
        for pair in range(pairs):
            order = ("control", name) if (prediction + pair) % 2 == 0 else (name, "control")
            outputs = {}
            for current in order:
                value, elapsed, calls = run(current)
                outputs[current] = value
                if current == "control":
                    if reference is None:
                        reference = value.clone()
                    base_times.append(elapsed)
                else:
                    variant_times.append(elapsed)
                    valid &= calls > 0
            exact, maximum, relative, acceptable = errors(outputs[name], outputs["control"])
            # Detect stateful/stochastic model behavior invalidating identical-input replays.
            control_exact = torch.equal(outputs["control"].detach().cpu(), reference.detach().cpu())
            valid &= acceptable and control_exact
            logging.info("Iris FFN prediction check: prediction=%d mode=%s pair=%d exact=%s "
                         "max_abs=%.8g relative_L2=%.8g control_repeat_exact=%s valid=%s",
                         prediction, name, pair + 1, exact, maximum, relative, control_exact, valid)
            del outputs
        baseline, candidate = statistics.median(base_times), statistics.median(variant_times)
        timings[name].append((baseline, candidate, valid))
        logging.info("Iris FFN whole-prediction summary: prediction=%d mode=%s baseline_s=%.4f "
                     "candidate_s=%.4f saved_s=%.4f ratio=%.4f valid=%s",
                     prediction, name, baseline, candidate, baseline - candidate,
                     baseline / candidate, valid)
    # The sampler advances only once, using the original computation.
    return reference


def summarize_predictions(timings):
    for name, measurements in timings.items():
        if measurements:
            baseline = statistics.median(v[0] for v in measurements)
            candidate = statistics.median(v[1] for v in measurements)
            logging.info("Iris FFN whole-prediction aggregate: mode=%s samples=%d baseline_s=%.4f "
                         "candidate_s=%.4f saved_s=%.4f ratio=%.4f valid=%s",
                         name, len(measurements), baseline, candidate, baseline - candidate,
                         baseline / candidate, all(v[2] for v in measurements))


def report_continuous(events):
    # Preserve the normal async queue throughout all sampler predictions.
    events[-1][3].synchronize()
    gpu = {"control": [], "direct_contiguous": []}
    host = {"control": [], "direct_contiguous": []}
    gpu_valid = True
    for step, name, start, end, calls, host_seconds in events:
        try:
            seconds = start.elapsed_time(end) / 1000
        except RuntimeError as exc:
            logging.warning("Iris FFN GPU event timing unavailable: %s", exc)
            seconds = math.nan
        valid = math.isfinite(seconds) and seconds > 0
        logging.info("Iris FFN continuous timing: prediction=%d mode=%s gpu_stream_s=%.4f "
                     "gpu_timing_valid=%s host_call_s=%.4f replaced_calls=%d warmup=%s",
                     step, name, seconds, valid, host_seconds, calls, step == 1)
        if step != 1:
            gpu_valid &= valid
            gpu[name].append(seconds)
            host[name].append(host_seconds)
    active = all(calls > 0 for _, name, _, _, calls, _ in events if name == "direct_contiguous")
    for label, measurements in (("GPU-stream", gpu), ("host-call", host)):
        if not all(measurements.values()):
            continue
        if label == "GPU-stream" and not gpu_valid:
            logging.warning("Iris FFN continuous GPU summary INVALID: nonpositive/nonfinite XPU event "
                            "duration; no GPU speedup calculated")
            continue
        base = statistics.median(measurements["control"])
        candidate = statistics.median(measurements["direct_contiguous"])
        logging.info("Iris FFN continuous %s summary: control_median_s=%.4f direct_median_s=%.4f "
                     "saved_s=%.4f ratio=%.4f active=%s; different timesteps, confirm with full A/B",
                     label, base, candidate, base - candidate, base / candidate, active)


def install():
    if os.environ["LTX25_IRIS_FFN_MODE"] in ("stage-A", "stage-B", "stage-C", "stage-D", "stage-E", "stage-F", "stage-G", "stage-H"):
        from .ffn_stages import install as install_stages
        install_stages(os.environ["LTX25_IRIS_FFN_MODE"])
        return
    import nodes
    from comfy.patcher_extension import PatcherInjection, WrappersMP

    mode = os.environ["LTX25_IRIS_FFN_MODE"]
    if mode not in ("probe", "direct-probe", "direct-alternate", *VARIANTS, *DIRECT_VARIANTS):
        raise ValueError(f"Invalid LTX25_IRIS_FFN_MODE: {mode}")
    pairs = int(os.environ.get("LTX25_IRIS_FFN_PAIRS", "1"))
    if pairs < 1:
        raise ValueError("LTX25_IRIS_FFN_PAIRS must be positive")
    registered = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]
    delegate = registered.execute

    def execute(cls, noise, guider, sampler, sigmas, latent_image):
        original_patcher, original_options = guider.model_patcher, guider.model_options
        patcher = original_patcher.clone()
        probe = FFNMode(mode)
        direct = DirectFFN() if mode in ("direct-probe", "direct-alternate", *DIRECT_VARIANTS) else None
        events = []
        variants = DIRECT_VARIANTS if direct is not None else VARIANTS
        timings = {name: [] for name in variants}
        if direct is not None:
            patcher.set_injections("iris_ffn_direct", [PatcherInjection(direct.inject, direct.eject)])
        prediction = 0

        def predict(executor, *args, **kwargs):
            nonlocal prediction
            prediction += 1
            if direct is not None:
                patcher.inject_model()
            if mode in ("probe", "direct-probe"):
                if prediction in (2, 3):
                    return measure_prediction(executor, args, kwargs, prediction, pairs, timings, direct, variants)
                logging.info("Iris FFN prediction=%d: original path", prediction)
                return executor(*args, **kwargs)
            if mode == "direct-alternate":
                direct.mode = "direct_contiguous" if prediction % 2 == 0 else "control"
                start = torch.xpu.Event(enable_timing=True)
                end = torch.xpu.Event(enable_timing=True)
                stream = torch.xpu.current_stream(args[0].device)
                before = direct.calls
                start.record(stream)
                host_start = time.perf_counter()
                result = executor(*args, **kwargs)
                host_seconds = time.perf_counter() - host_start
                end.record(stream)
                events.append((prediction, direct.mode, start, end, direct.calls - before, host_seconds))
                logging.info("Iris FFN continuous prediction=%d mode=%s replaced_calls=%d; timing deferred",
                             prediction, direct.mode, direct.calls - before)
                return result
            if direct is not None:
                direct.mode = mode
                return executor(*args, **kwargs)
            with probe:
                return executor(*args, **kwargs)

        patcher.add_wrapper_with_key(WrappersMP.PREDICT_NOISE, "iris_ffn_variants", predict)
        guider.model_patcher, guider.model_options = patcher, patcher.model_options
        logging.info("Iris FFN experiment: mode=%s pairs=%d", mode, pairs)
        if mode in ("probe", "direct-probe"):
            logging.info("Iris FFN whole-prediction probe: step 1 original; steps 2/3 paired sweeps")
        try:
            result = delegate(noise, guider, sampler, sigmas, latent_image)
            if events:
                report_continuous(events)
            if mode in ("probe", "direct-probe"):
                summarize_predictions(timings)
            else:
                logging.info("Iris FFN full-render mode=%s replaced_calls=%d", mode,
                             direct.calls if direct is not None else probe.calls)
            return result
        finally:
            try:
                if direct is not None:
                    try:
                        patcher.eject_model()
                    finally:
                        direct.eject(patcher)
            finally:
                guider.model_patcher, guider.model_options = original_patcher, original_options

    registered.execute = classmethod(execute)
    registered.sample = registered.__dict__["execute"]
    logging.info("Iris FFN variant experiment enabled: %s", mode)
