# FFN stage attribution: two manual full renders

From `/home/renat/Project/opensource/github/agent-offline/ltx-video`:

```bash
bash ./run-xpu-ffn-stages-local.sh A
```

Open `LTX25_T2V_Cup_Q5_9f_Prefetch_AB.json`. Select Q5_K_XL, 640×384,
9 frames, 8 steps, fixed seed 42. Run once. Stop that server with Ctrl+C, then:

```bash
bash ./run-xpu-ffn-stages-local.sh B
```

Open the identical workflow and run once with unchanged model, seed, prompts,
steps, frame count and resolution. A uses original FFN math; B uses the raw
transposed FP32 output projection through narrow ModelPatcher injection. B does
not use a global TorchFunctionMode or an extra contiguous-output copy. Both
keep the same native decode, prefetch and stability settings. No automatic job
submission or server stop. Each run is eight sampler predictions, without replays.

## Output

The launcher prints its JSONL report path under `experiments/ffn-variants/stages/`.
Console lines start `Iris FFN stages:`; ordinary logs remain under
`experiments/ffn-variants/logs/ffn-stage-{A,B}-*.log`.

On predictions 2 and 3, blocks 1/24/48 record actual real-path stages:

- `up` and `down`: input/weight/output shape, stride, contiguity, size, pointer
  alignment, quant type; previous queued work drain, CPU cast/decode/prefetch
  call wall time, remaining compute-stream weight tail, and linear-to-completion.
- `ffn_total_s`: full FFN wall time including GELU and the diagnostic barriers.
- `consumer_entry_drain_s`: work queued between FFN and residual consumption.
- `consumer_addcmul_s`: actual `vx.addcmul_(ff_out, gate)` wall time, with its
  three real tensor layouts. The consumer is identified by the FFN output
  storage pointer; `consumer_seen` and `profile_complete` expose missing samples.
- Per-prediction complete call wall time, process CPU seconds/mean CPU utilization,
  GT frequency samples, process RSS, XPU allocated/reserved memory, replacements.
- Finish: complete profile count (normally 6) and final sampler latent SHA256.
  A normally replaces 0 calls; B normally replaces 384 across 8 predictions.

Timing uses perf_counter plus compute-stream synchronization, not XPU Event
elapsed_time (which returned invalid negative minute-long durations here).
Selected block observers are scoped only to their block on steps 2/3 and are
identical in A/B. Predictions 4–8 have no block observers, only the diagnostic
end-of-prediction stream barrier and counters. No unconditional empty_cache(),
extra GPU allocation caches, extra model forwards, or weight copies are added.
The ordinary sampler still controls its own loading, cleanup and callbacks.

Barriers deliberately change overlap, so profile totals are diagnostic. Do not
sum drain time with enclosing FFN totals or equate six samples to a proven
whole-render speedup. `cast_host_s` includes whatever original cast_bias_weight()
waits for (CPU unpack/prefetch/transfer submission), not CPU unpack alone.
`cast_stream_tail_s` measures its remaining compute-stream tail. Copies on
other streams may still contend with GEMM, as in the actual implementation.
`block_host_s` is a host call duration, not a fully synchronized whole block.

## Compare

Pass the two exact report filenames printed by the launchers:

```bash
./venv-xpu/bin/python homdx-fork/ComfyUI/extra/iris-xe/prefetch/compare_ffn_stages.py \
  experiments/ffn-variants/stages/stage-A-YYYYMMDD-HHMMSS-PID.jsonl \
  experiments/ffn-variants/stages/stage-B-YYYYMMDD-HHMMSS-PID.jsonl
```

It checks seeds, latent shape, sigmas, CPU threads, feature settings and model
quantization layout, then prints A/B stage medians, unprofiled-step wall medians,
frequency/memory context and final latent hash parity. Quant-layout fingerprint
is a structural check, not a weight-content hash. Use the same model filename.
If multiple jobs were queued on one server, the last run in each report is used.
An incomplete last run or missing stage samples is rejected.

A faster down GEMM with an equally larger cast/consumer/FFN total points to
where the gain is spent. A GEMM that is not consistently faster rejects the
assumed kernel gain. Different clock/memory conditions remain confounders.
Any subsequent optimization still needs an uninstrumented full-render A/B.

The profiler is private/opt-in and restores injected methods and original guider
state, including exceptions. Core model/attention and nested GGUF sources were
not edited. Validated with real saved FFN XPU operands (exact A/B result, actual
residual consumer captured, all stages/layouts and restoration), real V3 routing
with the prefetch adapter, eight calls/report/hash and exception restoration;
comparison rejects mismatched seed/settings/quantization layouts. Full-model
stage profiling awaits the user's two manual runs. No commit created.

## Additional layout candidates C/D (2026-12-05)

`run-xpu-ffn-stages-local.sh C` materializes each down weight.T contiguous,
then computes rows @ weightT. `weight_layout_ms` is measured separately and
included in FFN total; no cache is assumed. The output is contiguous.

`run-xpu-ffn-stages-local.sh D` computes up.T-layout → GELU → down in a consistent
channels-by-rows layout, then materializes only the final 15 MiB output back to
normal layout on this cup. `gelu_s`, `hidden_layout`, `output_layout_ms` and
`final_output` document the added/avoided work. Both up/down casts retain the
existing native+prefetch path. Expected D replacement count is 96/prediction,
768 over eight; C remains 48/prediction. D's ≥2 GiB hidden threshold falls back
to the original chunked FFN, as do unsupported/training/dense/bias paths.

Use the unchanged Q5 cup, seed 42. A/B profile files remain valid for initial
comparison; compare_ffn_stages.py accepts A versus B/C/D. C/D can be non-bit-exact
from summation-order changes; new reports save latent.safetensors beside JSONL
for actual full-latent error calculation when both files are available.

`LTX25_IRIS_STAGE_DEBUG=0 bash ./run-xpu-ffn-stages-local.sh A` and the same for
the chosen candidate disable block observers and measurement barriers. Metadata,
frequency/host-call logging and final hash remain. Host-call timings then do
not mean GPU completion; compare full 8/8 sampler/node wall and output quality.
The comparison refuses mixing debug and non-debug runs. See
`FFN_REVIEW_20261205.md` for the audited ideas, measured A/B and numeric caveats.
