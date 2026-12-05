# Loaded-server FFN-down A/B — whole-prediction revision, 2026-12-04

Run locally on HP, from `/home/renat/Project/opensource/github/agent-offline/ltx-video`.
Stop the previous ComfyUI process before starting the other mode. The launcher
starts the server only; queue `LTX25_T2V_Cup_Q5_9f_Prefetch_AB.json` manually.
Use the same Q5 model, 640×384, 9 frames, 8 steps, seed 42, prompt and negative.

```bash
bash ./run-xpu-ffn-ab-local.sh A
```

A keeps the normal registered sampler route with existing async prefetch.
After the control finishes, stop the server with Ctrl+C, then:

```bash
bash ./run-xpu-ffn-ab-local.sh B
```

## Revised B: measure complete predictions, not isolated GEMMs

Denoising prediction 1 runs once through the original path for warmup. On
predictions 2 and 3, replay the identical model input with each of five methods,
paired with a fresh original prediction. Timings include the entire prediction:
weight decoding/prefetch, attention, modified FFN, and all downstream operations.
No per-linear synchronization or timing. Synchronize before and after each whole
prediction. The sampler advances only once per step, using the original result.
All other predictions run normally.

| Mode | Computation at every matching FP32 bias-free 16384→4096 linear |
|---|---|
| `rows2` | Flatten batch/tokens, split rows in two, linear each half, concatenate |
| `k2` | Split K into 2×8192, sum partial products |
| `k4` | Split K into 4×4096, sum partial products |
| `transpose` | `(W @ X.T).T` |
| `out` | `torch.mm(X, W.T, out=buffer)` with a fresh output per call |

Default: one original/candidate pair per method on each tested prediction,
about **26 total model predictions instead of 8**. At ~60 s/prediction this can
mean ~26 minutes of sampler work plus encoding/decoding. This is not a hang.
No cooldown between methods. Prediction 2 uses control→candidate; prediction 3
reverses method order and uses candidate→control. `LTX25_IRIS_FFN_PAIRS=2`
increases repetitions, but also increases runtime. Old five-pair overrides from
an earlier shell are still honored: leave the variable unset for the new default.

Logs: `experiments/ffn-variants/logs/ffn-control-*.log` and `ffn-probe-*.log`.
Look for:

- `Iris FFN prediction start/run`: current prediction, variant, complete time,
  replaced calls (normally 48 per candidate on the cup graph).
- `Iris FFN prediction check`: compare whole denoised output against the paired
  control, with exactness, max error, relative L2. Repeated controls must also
  match the retained original output exactly, to detect stateful replay effects.
- `Iris FFN whole-prediction summary`: measured seconds saved for that whole
  prediction, rather than an extrapolation from three linear calls.
- `Iris FFN whole-prediction aggregate`: medians across predictions 2 and 3.

`valid` requires actual replaced calls, finite outputs, relative L2 ≤1e-5,
allclose(rtol=1e-4, atol=1e-4), and identical repeated controls. K splitting changes
reduction order and can be non-exact. No winner is automatically enabled.
**Do not compare B's total sampler time against A:** B intentionally repeats
whole predictions. After reviewing both step-level results, run a selected
candidate separately, e.g. only if `transpose` wins:

```bash
bash ./run-xpu-ffn-ab-local.sh transpose
```

Other explicit full-render modes are `rows2`, `k2`, `k4`, `out`. These replace all
matching projections on every prediction without diagnostic replays. Full mode
`out` and revised B both allocate a fresh output each call to avoid aliasing
retained model outputs; the earlier isolated preallocated-buffer timing excluded
this allocation. Compare real sampler time and video quality before promotion.

Both sides use prefetch=1, async D2H=1, decode threads=8 by default, CPU VAE and
existing Iris stability fixes. Override prefetch/thread settings identically on
both sides if desired. q96=0 isolates this short-clip experiment. The scripts do
not change core FFN, attention, GGUF, prompts, seeds or workflow links.
A cloned ModelPatcher PREDICT_NOISE wrapper owns the experiment; TorchFunctionMode
intercepts matching decoded linears. Guider state restores in finally. Ordinary
launch has no FFN experiment unless LTX25_IRIS_FFN_MODE is explicitly set.

## Evidence and validation

Earlier isolated GEMMs showed transpose ~1.9× faster with exact output, but
full sampler control 8:00 vs transpose 7:55 and 8:03 did not demonstrate a gain.
This revision measures full predictions to include downstream layout costs.
No acceleration claim is made.

Revised tests: synthetic CPU prediction orchestration checks ten replays per
selected step, reversed step-3 order, original returned output, numerical checks,
and rejection of stateful controls. Real ComfyUI V3 routing checks steps 2/3,
coexistence with prefetch, unchanged control and state restoration on both success
and failure. Previous local XPU checks passed for all five linear formulations;
full model timing for this revised B is pending the user's run. No commit made.

## Direct module implementation

The old `transpose` full-render mode uses TorchFunctionMode over the entire
prediction, including operations unrelated to FFN. New opt-in modes restrict
the replacement to GGUF `.ff.net.2` layers (16384→4096) using ModelPatcher's
injection/ejection API:

```bash
bash ./run-xpu-ffn-ab-local.sh direct
bash ./run-xpu-ffn-ab-local.sh direct_contiguous
```

Stop the previous server before switching. `direct` uses the transposed MM
without a global torch interception mode. `direct_contiguous` also copies the
result to normal contiguous layout before the next model operation. Both retain
GGUF cast_bias_weight(), native decoding, prefetch and LoRA weight application.
They activate only for XPU FP32 3-D inputs outside gradient recording. The
existing full-layer forwards handle other input types. Only quantized GGUF
forwards are replaced; dense merged LoRA weights can bypass this method.
Injection is scoped to the cloned model patcher and restored after execution,
including failures. These are candidate improvements, not proven speedups.

For paired complete-prediction comparisons on steps 2 and 3:

```bash
bash ./run-xpu-ffn-ab-local.sh direct-probe
```

This compares only `direct` and `direct_contiguous` against original controls,
about 14 forwards total for an 8-step render at one pair per variant. It reports
the same whole-prediction timings/accuracy as B. Ordinary A and old B remain
available. Use one model and unchanged seed/settings for comparison.

### Normal-render alternating test

```bash
bash ./run-xpu-ffn-ab-local.sh direct-alternate
```

Queue the unchanged eight-step cup workflow. Odd predictions use original FFN;
even predictions use `direct_contiguous`. No predictions are replayed. XPU
Events record compute-stream intervals; results are read after the sampler with
one final event synchronization, without introducing per-prediction barriers.
The ordinary prefetch synchronization remains unchanged. This tests the real
continuous workload, unlike the synchronized repeated-input probe.

Read `Iris FFN continuous timing` for every prediction and `continuous summary`
for medians, excluding prediction 1 as warmup. These are GPU-stream intervals,
not per-step CPU wall timings. Original and candidate predictions are at different
timesteps, so this is a screening measurement, not an identical-input comparison
or an all-original versus all-new full-render A/B. The aggregate needs full-run
confirmation. Numerical equivalence is checked separately by the paired probe.

### Long-interval Event failure observed

Both user eight-step continuous runs returned negative XPU Event intervals.
Their old GPU summaries are invalid. The instrument now rejects zero, negative
or nonfinite times and suppresses the GPU aggregate if any measured non-warmup
interval is invalid. No device-specific wrap period is assumed. An independent
`host_call_s`/`host-call summary` uses perf_counter around the Python prediction
call; it includes existing waits but can exclude queued GPU work after the call,
so it must not be interpreted as GPU completion time. No additional per-step
barriers are introduced. The observed cooled second run had ~77s original versus
~77-78s new steps by tqdm elapsed intervals: no demonstrated sustained gain.
