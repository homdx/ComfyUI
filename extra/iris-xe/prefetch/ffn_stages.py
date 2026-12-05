"""Opt-in A/B attribution of GGUF FFN preparation, GEMM and its real consumer."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import threading
import time

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


def tensor_info(x):
    return {"shape": list(x.shape), "stride": list(x.stride()), "dtype": str(x.dtype),
            "contiguous": x.is_contiguous(), "mib": x.numel() * x.element_size() / 2**20,
            "ptr_mod_4096": x.data_ptr() % 4096, "ptr_mod_2mib": x.data_ptr() % 2**21}


def quant_name(layer):
    kind = getattr(layer.weight, "tensor_type", None)
    return kind.name if kind is not None else str(layer.weight.dtype)


class ConsumerProbe(TorchFunctionMode):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        sample = self.owner.sample
        if (sample is not None and func is torch.Tensor.addcmul_ and len(args) >= 3
                and sample.get("output_ptr") == args[1].data_ptr()):
            stream = torch.xpu.current_stream(args[0].device)
            start = time.perf_counter()
            stream.synchronize()
            sample["consumer_entry_drain_s"] = time.perf_counter() - start
            sample["consumer_inputs"] = [tensor_info(x) for x in args[:3]]
            start = time.perf_counter()
            result = func(*args, **kwargs)
            stream.synchronize()
            sample["consumer_addcmul_s"] = time.perf_counter() - start
            sample["consumer_seen"] = True
            return result
        return func(*args, **kwargs)


class StageProbe:
    def __init__(self, mode, report):
        self.mode = mode
        self.report = report
        self.prediction = 0
        self.replaced = 0
        self.sample = None
        self.originals = []
        self.records = []
        self.clocks = []
        self.stop = threading.Event()
        self.thread = None
        self.events = []
        self.variant = mode
        self.crossover = mode in ("E", "F", "G")
        self.debug = not self.crossover and os.environ.get("LTX25_IRIS_STAGE_DEBUG", "1") == "1"
        if mode.endswith("H"):
            self.debug = False
        self.fallbacks = 0

    def emit(self, kind, **data):
        record = {"kind": kind, "mode": self.mode, "prediction": self.prediction, **data}
        logging.info("Iris FFN stages: %s", json.dumps({k: v for k, v in record.items() if k != "intervals_ms"}, sort_keys=True))
        self.report.write(json.dumps(record) + "\n")
        self.report.flush()

    def monitor(self):
        paths = list(Path("/sys/class/drm").glob("card*/gt/gt*/rps_act_freq_mhz"))
        if len(paths) != 1:
            self.emit("clock_unavailable", paths=[str(p) for p in paths])
            return
        def poll():
            while not self.stop.is_set():
                try:
                    self.clocks.append((self.prediction, int(paths[0].read_text().strip())))
                except OSError:
                    break
                self.stop.wait(0.2)
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()

    def replace(self, module, method, replacement):
        self.originals.append((module, method, method in module.__dict__, getattr(module, method)))
        setattr(module, method, replacement)

    def inject(self, patcher):
        if self.originals:
            return
        signatures = []
        selected = []
        for name, layer in patcher.model.named_modules():
            if (not name.endswith(".ff.net.2") or getattr(layer, "in_features", None) != 16384
                    or getattr(layer, "out_features", None) != 4096
                    or not hasattr(layer, "forward_ggml_cast_weights")):
                continue
            original = layer.forward_ggml_cast_weights
            self.replace(layer, "forward_ggml_cast_weights", self.linear(layer, original, name, "down"))
            signatures.append((name, quant_name(layer)))
            block_name = name.rsplit(".ff.net.2", 1)[0]
            match = re.search(r"(?:^|\.)transformer_blocks\.(\d+)$", block_name)
            if match and (self.crossover or int(match[1]) in (0, 23, 47)):
                block = patcher.model.get_submodule(block_name)
                up = block.ff.net[0].proj
                if hasattr(up, "forward_ggml_cast_weights"):
                    self.replace(up, "forward_ggml_cast_weights",
                                 self.linear(up, up.forward_ggml_cast_weights, name, "up"))
                if self.crossover:
                    continue
                if self.mode != "D":
                    self.replace(block.ff, "forward", self.feedforward(block.ff.forward))
                self.replace(block, "forward", self.block(block.forward, name))
                selected.append(block_name)
            if self.mode == "D":
                ff = patcher.model.get_submodule(name.rsplit(".net.2", 1)[0])
                new_forward = self.transposed_ff(ff, ff.forward, name)
                if match and int(match[1]) in (0, 23, 47):
                    new_forward = self.feedforward(new_forward)
                self.replace(ff, "forward", new_forward)
        self.emit("injection", layers=len(signatures), selected=selected,
                  quant_layout_sha256=hashlib.sha256(json.dumps(signatures).encode()).hexdigest())

    def linear(self, layer, original, name, part):
        def execute(x):
            eligible = x.device.type == "xpu" and x.dtype == torch.float32 and x.ndim == 3 and not torch.is_grad_enabled()
            sampled = eligible and self.sample is not None and self.sample["layer"] == name
            trace = (self.mode == "E" and eligible and self.prediction > 0
                     and tuple(x.shape[:2]) == (2, 480)
                     and re.search(r"(?:^|\.)transformer_blocks\.\d+\.ff\.net\.2$", name))
            if self.crossover and self.mode == "E" and not trace:
                return original(x)
            if self.mode == "G" and (part != "down" or not eligible or self.prediction <= 1):
                return original(x)
            changed = eligible and part == "down" and self.variant in ("B", "C", "G") and self.prediction > 0
            if not sampled and not changed and not trace:
                return original(x)
            stream = torch.xpu.current_stream(x.device)
            if sampled:
                start = time.perf_counter()
                stream.synchronize()
                info = {"entry_drain_s": time.perf_counter() - start, "input": tensor_info(x),
                        "qtype": quant_name(layer)}
                start = time.perf_counter()
            weight, bias = layer.cast_bias_weight(x)
            if sampled:
                info["cast_host_s"] = time.perf_counter() - start
                start = time.perf_counter()
                stream.synchronize()
                info["cast_stream_tail_s"] = time.perf_counter() - start
                info["weight"] = tensor_info(weight)
                start = time.perf_counter()
            if trace and self.mode == "E":
                begin, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
                begin.record(stream)
            if changed and bias is None and tuple(weight.shape) == (4096, 16384):
                rows = x.reshape(-1, x.shape[-1])
                if self.mode == "G":
                    result = torch.empty((rows.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
                    torch.mm(weight, rows.t(), out=result.t())
                    result = result.reshape(*x.shape[:-1], weight.shape[0])
                elif self.mode == "C":
                    layout_start = time.perf_counter()
                    weight_t = weight.t().contiguous()
                    if sampled:
                        stream.synchronize()
                        info["weight_layout_s"] = time.perf_counter() - layout_start
                        info["materialized_weight_t"] = tensor_info(weight_t)
                        start = time.perf_counter()
                    result = torch.mm(rows, weight_t).reshape(*x.shape[:-1], weight.shape[0])
                else:
                    result = torch.mm(weight, rows.t()).t().reshape(*x.shape[:-1], weight.shape[0])
                self.replaced += 1
            else:
                result = F.linear(x, weight, bias)
            if trace and self.mode == "E":
                end.record(stream)
                self.events.append((name, part, stream, begin, end))
            if sampled:
                stream.synchronize()
                info["linear_s"] = time.perf_counter() - start
                info["output"] = tensor_info(result)
                self.sample[part] = info
                if part == "down":
                    self.sample["output_ptr"] = result.data_ptr()
            return result
        return execute

    def transposed_ff(self, ff, original, name):
        def execute(x):
            import comfy.model_management
            up, down = ff.net[0].proj, ff.net[2]
            hidden_bytes = x.numel() // x.shape[-1] * up.out_features * x.element_size()
            if (self.prediction == 0 or x.device.type != "xpu" or x.dtype != torch.float32 or x.ndim != 3
                    or torch.is_grad_enabled() or comfy.model_management.in_training
                    or up.bias is not None or down.bias is not None
                    or not up.is_ggml_quantized() or not down.is_ggml_quantized()
                    or hidden_bytes >= 2 * 1024**3):
                # Preserve the existing large-activation chunking and dense/LoRA paths.
                if self.prediction > 0:
                    self.fallbacks += 1
                return original(x)
            sampled = self.sample is not None and self.sample["layer"] == name
            stream = torch.xpu.current_stream(x.device)

            def multiply(layer, values, part):
                if sampled:
                    start = time.perf_counter()
                    stream.synchronize()
                    info = {"entry_drain_s": time.perf_counter() - start,
                            "input": tensor_info(values), "qtype": quant_name(layer),
                            "physical_layout": "channels_by_rows"}
                    start = time.perf_counter()
                weight, bias = layer.cast_bias_weight(values)
                if sampled:
                    info["cast_host_s"] = time.perf_counter() - start
                    start = time.perf_counter()
                    stream.synchronize()
                    info["cast_stream_tail_s"] = time.perf_counter() - start
                    info["weight"] = tensor_info(weight)
                    start = time.perf_counter()
                result = torch.mm(weight, values)
                self.replaced += 1
                if sampled:
                    stream.synchronize()
                    info["linear_s"] = time.perf_counter() - start
                    info["output"] = tensor_info(result)
                    self.sample[part] = info
                return result

            rows = x.reshape(-1, x.shape[-1])
            hidden = multiply(up, rows.t(), "up")
            start = time.perf_counter()
            hidden = F.gelu(hidden, approximate="tanh")
            if sampled:
                stream.synchronize()
                self.sample["gelu_s"] = time.perf_counter() - start
                self.sample["hidden_layout"] = tensor_info(hidden)
            output_t = multiply(down, hidden, "down")
            del hidden
            start = time.perf_counter()
            result = output_t.t().contiguous().reshape(*x.shape[:-1], down.out_features)
            if sampled:
                stream.synchronize()
                self.sample["output_layout_s"] = time.perf_counter() - start
                self.sample["final_output"] = tensor_info(result)
                self.sample["output_ptr"] = result.data_ptr()
            return result
        return execute

    def feedforward(self, original):
        def execute(x):
            if self.sample is None:
                return original(x)
            stream = torch.xpu.current_stream(x.device)
            start = time.perf_counter()
            stream.synchronize()
            self.sample["ffn_entry_drain_s"] = time.perf_counter() - start
            start = time.perf_counter()
            result = original(x)
            stream.synchronize()
            self.sample["ffn_total_s"] = time.perf_counter() - start
            return result
        return execute

    def block(self, original, name):
        def execute(*args, **kwargs):
            if not self.debug or self.prediction not in (2, 3):
                return original(*args, **kwargs)
            self.sample = {"layer": name, "consumer_seen": False}
            # The block APIs vary; its FFN records device-specific boundaries.
            start = time.perf_counter()
            try:
                with ConsumerProbe(self):
                    result = original(*args, **kwargs)
                record = self.sample
                record["block_host_s"] = time.perf_counter() - start
                record.pop("output_ptr", None)
                record["profile_complete"] = all(k in record for k in ("up", "down", "consumer_addcmul_s"))
                self.records.append(record)
                self.emit("block", **record)
                return result
            finally:
                self.sample = None
        return execute

    def timeline(self, wall, replaced):
        events, self.events = self.events, []
        times = {k: [] for k in ("up", "down", "up_to_down", "down_to_up")}
        valid = len(events) == 96 and replaced == (48 if self.variant == "B" else 0)
        for i, (name, part, stream, begin, end) in enumerate(events):
            valid &= part == ("up", "down")[i % 2] and stream == events[0][2]
            valid &= name.endswith(f"transformer_blocks.{i // 2}.ff.net.2")
            times[part].append(begin.elapsed_time(end))
            if i:
                times["up_to_down" if i % 2 else "down_to_up"].append(events[i-1][4].elapsed_time(begin))
        valid &= all(math.isfinite(v) and v > 0 for vs in times.values() for v in vs)
        totals = {k: sum(v) / 1000 for k, v in times.items()}
        edges = wall - sum(totals.values())
        valid &= edges >= 0
        self.emit("timeline", variant=self.variant, warmup=self.prediction <= 2,
                  valid=valid, wall_s=wall, totals_s=totals if valid else None,
                  edges_s=edges if valid else None,
                  intervals_ms={k: [round(v, 4) if math.isfinite(v) else None for v in vs]
                                for k, vs in times.items()})

    def eject(self, patcher):
        for module, method, had_own, original in reversed(self.originals):
            if had_own:
                setattr(module, method, original)
            else:
                delattr(module, method)
        self.originals.clear()


_H_RUN_COUNT = 0

def install(mode):
    import nodes
    from comfy.patcher_extension import PatcherInjection, WrappersMP
    registered = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]
    delegate = registered.execute

    def execute(cls, noise, guider, sampler, sigmas, latent_image):
        global _H_RUN_COUNT
        _H_RUN_COUNT += 1
        run_number = _H_RUN_COUNT
        run_variant = ("A", "G")[(run_number - 1) % 2] if mode.endswith("H") else None
        base_path = Path(os.environ["LTX25_IRIS_STAGE_REPORT"])
        path = base_path.with_name(f"{base_path.stem}-run{run_number}-{run_variant or 'single'}{base_path.suffix}") if run_variant else base_path
        path.parent.mkdir(parents=True, exist_ok=True)
        original_patcher, original_options = guider.model_patcher, guider.model_options
        patcher = original_patcher.clone()
        with path.open("a") as report:
            probe = StageProbe("G" if run_variant == "G" else ("A" if run_variant == "A" else mode[-1]), report)
            probe.emit("start", schema_version=1, torch=torch.__version__, cpu_threads=torch.get_num_threads(),
                       debug=probe.debug, paired_run=run_number if run_variant else None, selected_variant=run_variant,
                       seed=getattr(noise, "seed", None), latent_shape=list(latent_image["samples"].shape),
                       sigmas=sigmas.detach().cpu().tolist(),
                       env={k: os.environ.get(k) for k in ("LTX25_IRIS_PREFETCH", "LTX25_IRIS_PREFETCH_THREADS",
                            "LTX25_IRIS_PREFETCH_ASYNC_D2H", "LTX25_IRIS_ATTENTION_Q96")},
                       timing="perf_counter + compute-stream barriers; instrumentation affects sampler time")
            patcher.set_injections("iris_ffn_stages", [PatcherInjection(probe.inject, probe.eject)])
            def predict(executor, *args, **kwargs):
                probe.prediction += 1
                if mode.endswith("H"):
                    probe.variant = run_variant
                elif probe.crossover:
                    probe.variant = "ABABBAAB"[(probe.prediction - 1) % 8]
                patcher.inject_model()
                start, cpu_start, replaced = time.perf_counter(), time.process_time(), probe.replaced
                result = executor(*args, **kwargs)
                if probe.debug or (probe.crossover and not mode.endswith("H")):
                    torch.xpu.current_stream(args[0].device).synchronize()
                wall, cpu = time.perf_counter() - start, time.process_time() - cpu_start
                if probe.mode == "E":
                    probe.timeline(wall, probe.replaced - replaced)
                clocks = [v for p, v in probe.clocks if p == probe.prediction and v > 0]
                rss = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmRSS:"))
                probe.emit("prediction", variant=probe.variant, ffn_events=probe.mode == "E", wall_s=wall, process_cpu_s=cpu, cpu_cores=cpu / wall,
                           gt_median_mhz=statistics.median(clocks) if clocks else None,
                           gt_min_mhz=min(clocks) if clocks else None, gt_max_mhz=max(clocks) if clocks else None,
                           rss_mib=int(rss) / 1024, xpu_allocated_mib=torch.xpu.memory_allocated() / 2**20,
                           xpu_reserved_mib=torch.xpu.memory_reserved() / 2**20,
                           replaced_calls=probe.replaced - replaced,
                           instrumented=probe.debug and probe.prediction in (2, 3),
                           timing="compute_stream_complete" if probe.debug or (probe.crossover and not mode.endswith("H")) else "host_call_only")
                return result
            patcher.add_wrapper_with_key(WrappersMP.PREDICT_NOISE, "iris_ffn_stages", predict)
            guider.model_patcher, guider.model_options = patcher, patcher.model_options
            probe.monitor()
            try:
                sampler_start = time.perf_counter()
                result = delegate(noise, guider, sampler, sigmas, latent_image)
                sampler_node_wall = time.perf_counter() - sampler_start
                if mode.endswith("H"):
                    torch.xpu.synchronize()
                    sampler_node_wall = time.perf_counter() - sampler_start
                latent = result.result[0]["samples"].detach().cpu().contiguous()
                digest = hashlib.sha256(latent.view(torch.uint8).numpy().tobytes()).hexdigest()
                from safetensors.torch import save_file
                latent_path = path.with_suffix(".latent.safetensors")
                save_file({"samples": latent}, str(latent_path))
                complete = [r for r in probe.records if r["profile_complete"]]
                if complete:
                    probe.emit("aggregate", samples=len(complete),
                               down_cast_host_ms=statistics.median(r["down"]["cast_host_s"] for r in complete) * 1000,
                               down_cast_tail_ms=statistics.median(r["down"]["cast_stream_tail_s"] for r in complete) * 1000,
                               down_linear_ms=statistics.median(r["down"]["linear_s"] for r in complete) * 1000,
                               up_cast_host_ms=statistics.median(r["up"]["cast_host_s"] for r in complete) * 1000,
                               up_cast_tail_ms=statistics.median(r["up"]["cast_stream_tail_s"] for r in complete) * 1000,
                               up_linear_ms=statistics.median(r["up"]["linear_s"] for r in complete) * 1000,
                               consumer_ms=statistics.median(r["consumer_addcmul_s"] for r in complete) * 1000,
                               weight_layout_ms=statistics.median(r["down"].get("weight_layout_s", 0) for r in complete) * 1000,
                               output_layout_ms=statistics.median(r.get("output_layout_s", 0) for r in complete) * 1000,
                               ffn_total_ms=statistics.median(r["ffn_total_s"] for r in complete) * 1000)
                elif probe.debug:
                    probe.emit("warning", message="No complete FFN/consumer samples; inspect selected blocks and consumer_seen")
                probe.emit("finish", paired_run=run_number if run_variant else None,
                           selected_variant=run_variant, replaced_calls=probe.replaced, block_samples=len(probe.records),
                           complete_samples=len(complete), latent_sha256=digest,
                           latent_file=str(latent_path), sampler_node_wall_s=sampler_node_wall,
                           fallback_blocks=probe.fallbacks)
                return result
            finally:
                probe.stop.set()
                if probe.thread is not None:
                    probe.thread.join()
                try:
                    try:
                        patcher.eject_model()
                    finally:
                        probe.eject(patcher)
                finally:
                    guider.model_patcher, guider.model_options = original_patcher, original_options

    registered.execute = classmethod(execute)
    registered.sample = registered.__dict__["execute"]
    logging.info("Iris FFN stage profiler %s enabled; report=%s", mode, os.environ["LTX25_IRIS_STAGE_REPORT"])
