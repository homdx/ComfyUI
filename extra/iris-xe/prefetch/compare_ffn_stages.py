"""Compare the last completed stage-profile run in two JSONL reports."""
import argparse
import json
from pathlib import Path
import statistics


def load(path):
    runs = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "start":
            runs.append([])
        runs[-1].append(record)
    if not runs or not any(r["kind"] == "finish" for r in runs[-1]):
        raise ValueError(f"Last run did not finish: {path}")
    return runs[-1]


def compare(a, b):
    if a[0]["mode"] != "A" or b[0]["mode"] not in ("B", "C", "D"):
        raise ValueError("Pass report A first and candidate B/C/D second")
    debug = a[0].get("debug", True)
    if debug != b[0].get("debug", True):
        raise ValueError("Do not compare debug and uninstrumented runs")
    for key in ("seed", "latent_shape", "sigmas", "cpu_threads", "env"):
        if a[0][key] != b[0][key]:
            raise ValueError(f"A/B settings differ: {key}: {a[0][key]} vs {b[0][key]}")
    layouts = [next(r["quant_layout_sha256"] for r in run if r["kind"] == "injection") for run in (a, b)]
    if layouts[0] != layouts[1]:
        raise ValueError("A/B model quantization layouts differ; select the same GGUF model")
    finish = [next(r for r in run if r["kind"] == "finish") for run in (a, b)]
    if finish[1].get("replaced_calls") == 0:
        raise ValueError("Candidate replaced no GEMMs; inspect fallback_blocks and input/model compatibility")
    print("Candidate mode:", b[0]["mode"], "replacements:", finish[1].get("replaced_calls"),
          "fallback blocks:", finish[1].get("fallback_blocks", 0))
    print("Final latent SHA256 equal:", finish[0]["latent_sha256"] == finish[1]["latent_sha256"])
    if all(r.get("latent_file") and Path(r["latent_file"]).exists() for r in finish):
        import torch
        from safetensors.torch import load_file
        av, bv = (load_file(r["latent_file"])["samples"].float() for r in finish)
        delta = bv - av
        print("Final latent error: relative_L2=", (delta.norm() / av.norm().clamp_min(1e-30)).item(),
              "max_abs=", delta.abs().max().item(), "finite=", bool(torch.isfinite(bv).all()))
    print("Complete block samples A/B:", finish[0]["complete_samples"], finish[1]["complete_samples"])
    aggregates = [next((r for r in run if r["kind"] == "aggregate"), None) for run in (a, b)]
    for run, aggregate in zip((a, b), aggregates):
        blocks = [r for r in run if r["kind"] == "block" and r["profile_complete"]]
        if aggregate is not None and blocks:
            for name, source in (("up_cast_host_ms", "cast_host_s"), ("up_cast_tail_ms", "cast_stream_tail_s")):
                aggregate.setdefault(name, statistics.median(r["up"][source] for r in blocks) * 1000)
    if debug and not all(aggregates):
        raise ValueError("Missing complete stage profiles; inspect selected blocks and consumer_seen in the reports")
    if all(aggregates):
        print("Stage                         A median ms  B median ms  B-A ms")
        for key in ("down_cast_host_ms", "down_cast_tail_ms", "weight_layout_ms", "down_linear_ms", "up_cast_host_ms", "up_cast_tail_ms", "up_linear_ms", "output_layout_ms", "consumer_ms", "ffn_total_ms"):
            av, bv = (r.get(key, 0) for r in aggregates)
            print(f"{key:29s} {av:11.3f} {bv:11.3f} {bv-av:+9.3f}")
    for label, run in (("A", a), ("B", b)):
        predictions = [r for r in run if r["kind"] == "prediction" and r["prediction"] > 1]
        unprofiled = [r["wall_s"] for r in predictions if not r["instrumented"]]
        clocks = [r["gt_median_mhz"] for r in predictions if not r["instrumented"] and r["gt_median_mhz"] is not None]
        print(label, "unprofiled predictions 4+: median wall s=", round(statistics.median(unprofiled), 4) if unprofiled else None,
              "median GT MHz=", statistics.median(clocks) if clocks else None,
              "max RSS MiB=", max((r["rss_mib"] for r in predictions), default=None))
    if all("sampler_node_wall_s" in r for r in finish):
        print("Sampler node wall seconds A/candidate:", *(r["sampler_node_wall_s"] for r in finish))
    if not debug:
        print("Debug disabled: per-prediction times are host-call durations, not GPU completion times; use 8/8 sampler wall for speed.")
    print("Timing is instrumented; do not sum overlapping drain/FFN totals or extrapolate six samples as a proven render gain.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    compare(load(args.a), load(args.b))
