# BUILD_PERFORMANCE

All numbers measured on the same machine, same storage, same engine commit `07878ab4a91a`.
Raw data: `bench/results.json`. Nothing here is projected.

## Headline

| Case | Measured | vs 95-minute baseline |
|---|---|---|
| **No change** | **0.26 s** | — (0 compiler invocations, no container started) |
| **Script-only edit** | **0.27 s** compile, 19.2 s package | — |
| **CUDA translation-unit edit** | **23.4 s** | 244× |
| **C++ edit (`moe_decide.cpp`)** | **44.1 s** | 129× |
| **Full one-command build** | **69.3 s** | **82×** |
| Full compile, warm store | 20.1 s | — |
| Cold compile, empty build dirs, warm store | 29.0 s | — |
| Package (unchanged payload) | 1.7 s | — |
| Package (new payload, 7 800 files) | 6.3 s | — |
| Verify (4 fail-closed checks) | 11.1 s | — |

The baseline is the previously measured Dockerfile pipeline on this machine: ~95 min wall clock,
32 extension targets in 1204 s, 42 native targets in 2309 s, ~13 min building the venv.

## One-command build, end to end

```
build: total 69.3s -> compile 35.3s rc=0, package 21.8s rc=0, verify 12.1s rc=0
verify: PASS f28142cc5a2e
```

## What each edit actually rebuilds

A C++ edit inside the native core, phase by phase:

```
frontend 0.1s   xgr 0.0s   core 32.3s   nd 1.1s
ext 4.4s   native_ext 7.8s   moe 0.0s   c1 0.0s
```

Only `core` does work. `moe` and `c1` are untouched; `ext` and `native_ext` cost is Python and
engine import, not compilation.

## Cache behaviour

| Run | CAS hits | CAS builds |
|---|---|---|
| Warm run after the arch fix | 277 | 3 |
| Full wipe of build dirs + artifacts, rebuild | 83 | 0 |
| Before the arch-spelling fix | 0 | 226 |

The middle row is the important one: every artifact was restored from the store with **no compiler
invocation**, and restored bytes were identical (`head_mhc.so` = `38c6e9a9…` before and after).

## Concurrency

4 shards × 2 in-target jobs, 15 concurrent processes at peak (an `nvcc` invocation is itself
several processes). Budget is `min(visible CPUs, MemAvailable / 3 GiB)`, i.e. 8 on this host.
Earlier behaviour, for comparison: one compiler at a time and ~12% CPU.

## Honest gaps

* **True cold build not measured.** Empty CAS + empty ccache means deleting caches, which would
  destroy the only demonstration of the reuse path. Not done without authorization.
* **Image reproducibility not achieved.** Two consecutive packages of an identical payload produced
  different image ids (`a7922b5d…` vs `f28142cc…`) with an identical payload key, so the difference
  is assembly metadata rather than artifacts. Reported, not hidden.
* **No GPU numbers.** Build speed is not inference speed; nothing here says anything about tok/s.
