# Iris Xe FFN experiments A–H — 2026-12-05

Diagnostic-only results for the Q5 cup workflow. These modes are not enabled
by default and are not an approved performance change. Hardware is Intel UHD
Xe-LP, torch 2.14.1+xpu, 4 torch CPU threads, 62 GiB shared RAM.

Reference workflow is LTX25_T2V_Cup_Q5_9f_Prefetch_AB.json:
Q5_K_XL, 640x384, 9 frames, 8 steps, 24 fps, seed 42, CFG 1, CPU VAE.
Keep seed fixed for paired comparisons. Disable seed randomization.

## Earlier modes

A is original GGUF FFN. B computes down as mm(weight, rows.T).T.
C materializes weight.T on each call before GEMM. D transposes the full FFN.

Six-sample instrumented A/B/C/D reports gave down GEMM medians 321/260/243/294
ms and FFN medians 612/594/595/652 ms. C pays about 35 ms per call to materialize
the transposed weight. D is slower. C/D changed the final latent (relative L2
0.00153 against A). B matched A exactly in the recorded latent.

An independent debug-off A/B pair in power-saver mode produced sampler progress
times 473 s (A) and 471 s (B), about 0.4% difference. This does not establish a
useful improvement.

## E and F crossover

E alternated A/B across predictions and timed individual up/down GEMMs with
XPU events. Warmed steps showed about 12.9% lower step time for B. E included
per-projection timing and a prediction-end synchronization. Some event intervals
were invalid, so part of the attribution was discarded.

F removed per-projection events and kept a prediction-end synchronization.
Across four completed seeds, warmed paired steps varied from B slower by 2.1%
to B faster by 8.4%. Median paired reduction was about 2%, and mean about 2.3%.
Final latents matched within each A/B seed. F did not reproduce E's 12.9% average.
Neither mode represents an unsynchronized production run exactly.

## G fused output

G uses torch.mm(weight, rows.t(), out=result.t()) to retain B's GEMM order and
write directly to a contiguous output buffer.

The first G run accidentally tested B and is not evidence for the fused output.
The corrected G run applied the out= path 192 times per render with no fallback.
For warmed steps the difference versus A was approximately -1.1% to +1.9% across
two seeds, with essentially zero median gain. Mixed-run final latent hashes
matched prior A renders for those seeds.

## H full-render crossover

H is intended to render A then G in the same process, without per-step or
per-projection synchronization, measuring one final synchronized sampler wall
time per request. A and G must use identical seed, sigmas, workflow and model.
Do not compare runs if their start.seed fields differ.

Two H attempts were made:
- Attempt 1 compared A seed 42 with G seed 43, and A used profiling barriers.
  Invalid comparison.
- Attempt 2 used G seed 42, which matched the older A seed-42 latent
  43cf47d2... However, the A renders in that H attempt used seeds 43 and 41,
  and profiling was enabled. The G render took 9:02 progress time while the
  earlier debug-off A seed-42 render took 7:53. Suggestive of no gain, but not a
  controlled comparison because seed/order and timing paths differ. G replaced
  336 calls, had zero fallback, and its latent matched the existing seed-42 ref.

Conclusion: no reproducible 10–15% full-render speedup is established.
B accelerates an isolated GEMM, but current full-render data does not show that
benefit reliably. Keep A as the stable path. Treat B/G as diagnostic candidates.
For a valid H rerun, both reports must say debug:false, use same seed, and report
matching workflow metadata. Compare synchronized sampler wall times, progress
time, exact latent hash, replacements, and fallbacks.

## Launchers

From the project root (not this nested ComfyUI repository):
- bash ./run-xpu-ffn-stages-local.sh A|B|C|D|E|F|G|H
- A/B/C/D profile selected blocks. E uses XPU events and end-of-prediction sync.
- F/G alternate full prediction variants with one end-of-prediction sync.
- H runs full A then full G requests and synchronizes at sampler completion.

These are diagnostic tools. An E result cannot be presented as an unprofiled
full-render speedup.
