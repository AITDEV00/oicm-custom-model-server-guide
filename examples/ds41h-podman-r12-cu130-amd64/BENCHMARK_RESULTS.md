# BENCHMARK_RESULTS.md — protocol, target arithmetic, and what has NOT been measured

**Status: no R12.1 benchmark has been run.** No four-H200 instance was available, and production
must not be restarted or reconfigured without authorization. This file records the measurement
definitions, the arithmetic that sets the target, and the protocol that will be run. The numbers
in §2 are from the *previous* image under live traffic and are labelled as such.

---

## 1. Measurement definitions (fix these before quoting any number)

| Quantity | Definition used here | Common wrong substitute |
|---|---|---|
| Generated tokens/step | committed tokens between two `ND_ACCSTAT` verification steps, from the same request | drafts issued |
| GPU step latency | `ND_EVPROF` median step time for the request's decode window | end-to-end time / tokens |
| Wall step latency | client-observed time between first and last token / steps | TTFT-inclusive average |
| Client decode tok/s | committed tokens after the first streamed token ÷ elapsed, from the same request | chunk count / s |
| Server decode tok/s | the engine's own committed-token counter ÷ decode-window time | client figure |
| Megakernel eligibility | `ds41h_megakernel_gate_total{gate="eligible_executed"}` over the window | "owner was selected" |
| k=3 vs k=7 share | draft-depth histogram for the same window | configured `FPR_SPEC_K` |

Streaming chunks are not tokens; a chunk may carry 0-8 tokens.

## 2. What has been measured so far (previous image, NOT isolated)

BRRR coding prompt, 8,225-8,227 prompt tokens, 2,048 max output, thinking off, T=1.0, top_p=1.0,
**2-3 other requests running on the engine**:

| Probe | Client tok/s | Acceptance (tok/step) | Step latency |
|---|---|---|---|
| 1 | 333.8 | 5.039 | 7.45-12.41 ms |
| 2 | 289.9 | 5.039 | 7.45-12.41 ms |
| 3 | 255.6 | 5.039 | 7.45-12.41 ms |

Target arithmetic, from the engine's own counters:

```
high-megakernel window:  7.45 ms/step  ×  5.039 tok/step  =  676 tok/s
maintainer reference:    727-805 tok/s at ~7.8 ms/step  =>  5.7-6.3 tok/step
```

So at the observed 7.45 ms the shortfall is **acceptance**, not latency: reaching 727 tok/s needs
5.42 tok/step, reaching 805 needs 6.00. The measured 5.039 is 7-16 % short. Also note the
maintainer's quoted ~7.8 ms/step is *slower* per step than our best window, which means the
reference achieves its rate with more tokens per step, not with a faster step.

These are not a C1 baseline: concurrency was non-zero, so neither acceptance nor latency is clean.

## 3. C1 protocol (to be run per arm, five repetitions minimum)

Exactly one active request, verified from the engine's running-request count:

- 8,192 actual prompt tokens (BRRR prompt, sized by a max_tokens=1 calibration call)
- 2,048 generated tokens, thinking disabled, sampling matching the reference
- engine warmed (`FPR_WARM=1` or an equivalent pre-warm), direct engine endpoint, no LiteLLM
- prompt-cache state recorded for each repetition
- five repetitions; report median and min/max, not the best

From the same request, record: committed tokens/step, GPU and wall step latency, gate class
counts, k=3/k=7 distribution, refusal reasons, graph replay coverage, CPU prep latency, GPU power
and clocks, server-side and client-side decode tok/s.

## 4. Arms (one variable at a time)

| Arm | Change from the arm above it |
|---|---|
| A | current production image (baseline) |
| B | R12.1, `ENG_PM_FUSED=0`, `ENG_MOE_CXX_FUSED=1` — packaging only |
| C | `ENG_PM_FUSED=1`, `ENG_MOE_CXX_FUSED=0` — production fused, native RSF |
| D | `ENG_PM_FUSED=1`, `ENG_MOE_CXX_FUSED=1` — full native fused |
| E | D + `FPR_WARM=1` (upstream's resolved warm-up) |
| F | E + CPU affinity to the 32 NUMA-1 CPUs (`48-79`) |
| G | F + NUMA-aware Engram (`membind=1` / interleave) |
| H | G + exact upstream adaptive speculation policy |
| I | benchmark-era `ff3d5a4` with the same build fixes (only if A-D are understood) |

For each: the packaging contribution is A→B, native fused is B→C→D, warm-up is D→E, and so on.
Report each delta in tok/s with the acceptance and latency that produced it.

## 5. Concurrency (after C1 is understood)

C8 / C32 / C64 / C128 / C256 at 8K, and 32K / 128K / 256K / 512K contexts where feasible.
Reference points to beat or explain: C64 ≈ 13,454-13,601; C128 ≈ 19,229-19,278;
C256 ≈ 24,396-24,528 tok/s; pure prefill ≈ 102,800 tok/s; mixed workload of 32 decoding
requests + two simultaneous 64K prefills.

Distinguish decode-window aggregate throughput from whole-run aggregate throughput, and physical
uncached prefill throughput from logical cached input throughput.

## 6. What would make a result invalid

- mixing acceptance from one workload with latency from another
- quoting a decode-window rate as sustained serving throughput
- benchmarking while another user is generating
- counting stream chunks as tokens
- reporting an arm whose greedy output differs from arm A (see `GPU_CORRECTNESS_RESULTS.md`)
