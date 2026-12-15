# GPU_INITIALIZATION_REPORT.md — what compiles when

Purpose: separate four things that all look like "it compiled":

1. **Image construction** — must exist in the image, must never happen at runtime.
2. **Hardware-dependent initialization** — legitimate, but must finish before readiness.
3. **CUDA graph capture / DeepGEMM shape cubins** — legitimate, GPU-only, GPU-timed.
4. **Unexpected compilation during a request** — the failure class that produced the
   fused-MoE stall and must be shown absent, not assumed absent.

Evidence here is from `r12.1-cu130-amd64` (engine `50111f1`) and from the source paths that
build each artifact. The GPU-only rows are marked *unverified on hardware*: this workstation
has no H200, so nothing below claims a GPU run.

---

## 1. Prebuilt in the image — no runtime compilation

| Artifact | Builder | Where the engine loads it |
|---|---|---|
| `mpf_pm_fused.so`, `mpf_pm_swiglu.so` | `prebuild-fused.sh` | `Engine.pmf()` → `pm_fused.Fused` |
| `agrs_pm_rs.so`, `agrs_pm_rs_ws.so` | `prebuild-fused.sh` | `agrs_pm.FusedRS` |
| `agrs_pmws_c.so` | `prebuild-fused.sh` | `agrs_pmws_cabi.FusedRSC` (ENG_AGRS_WS=2) |
| `eng_ds41h_moe.so` | `prebuild-fused.sh` | `prod_moe_ext.ext()` (ENG_PM_FUSED=0) |
| `c1mega_ext_c1mega_s8mc_fp8sh.so` | `prebuild_native.py` (`c1mega`) | narrow C1 verifier |
| `c1mega_ext_c1mega_s8mc_k7.so` | **`prebuild-served.sh`** (new) | wide C1 verifier, k=7 lane |
| `c1d3_ext_c1d_s8m3_r11_k3.so` | **`prebuild-served.sh`** (new) | main drafter (`ENG_HSDT c1d=`) |
| `c1d3_ext_c1d_s8m3_r11_k7.so` | **`prebuild-served.sh`** (new) | lane drafter (`HSDT_LANE_C1D`) |
| `ds41h_fp8_linear.so` | `prebuild_native.py` (**fixed root**) | `ds41h.linear.ext()`, dense FP8/W8A16 |
| `fpr_mixed_head.so` (H1) | `prebuild_native.py` (**fixed arch list**) | `mixed_cxx_head.ext()` |
| `kernel_capture_ext.so`, `triton_replay_ext.so` | `prebuild_native.py` (**fixed arch list**) | `mixed_cxx_attn` imports |
| `fpr_mixed_cxx.so` | `prebuild_native.py` | C++ mixed-step driver |
| rest of the 60+ extensions | `prebuild_ext.py` / `prebuild_native.py` | see `REQUIRED_ARTIFACTS.json` |

Loaders use `torch.utils.cpp_extension.load(..., build_directory=<image path>)`. With the file
present and newer than its sources, `load()` imports it and runs no compiler.

## 2. What each of the previously missing four cost at runtime

The code paths, in the order they run:

```
serve_fpr.sh
  └─ vLLM serve  (PID 1)
       └─ Engine.__init__
            ├─ Engine._preload_moe()        → prod_moe_ext.ext()            [eng_ds41h_moe]
            ├─ _install_agrs() → agrs_ws    → agrs_pmws_cabi.ext()          [agrs_pmws_c]
            ├─ Engine.c1m()  (first use)    → c1mega_eng.C1Mega(...)        [narrow + WIDE verifier]
            │                                    └─ C1Mega.__init__ → ext(C1M_WIDE_SRC, C1M_WIDE_BUILD)
            └─ HSDT.configure(c1d=...)      → c1d3.DrafterC1M               [r11_k3 + r11_k7 drafters]
```

`C1Mega` is constructed from `Engine.__init__` (the code notes "c1m()` runs in `__init__` before
`self.stats` exists"), so each absent artifact was an NVCC run **on the engine's own thread
during startup**, before the process could serve:

| Missing | Consequence measured or derivable |
|---|---|
| `fpr_mixed_head.so` | `head_h1.cpp` compile at init; `ENG_MIXED_HEAD_PRECAPTURE=1` cannot precapture until it loads |
| wide verifier + 2 drafters | two `c1mega` translation units and two drafter TUs at init. These are the largest single-TU builds in the tree (the narrow verifier alone is ~1.2 MB of .so) |
| `ds41h_fp8_linear.so` | built into a *writable* cache at init; on a read-only rootfs this is a write into the runtime mirror |
| `kernel_capture_ext`, `triton_replay_ext` | imported by `mixed_cxx_attn` during its setup |

With `FPR_WARM=0` (the wrapper's default `FPR_WARM="${WARM:-0}"`) the engine reports ready while
this is still not done, so the first request can arrive during compilation. That is the same
mechanism as the original fused-MoE stall, with a smaller blast radius.

**Not claimed:** that these compilations *caused* the measured 7.45 ms/step floor. They cost
startup time and readiness, not per-step latency, once loaded. The 727-805 tok/s gap needs the
GPU A/B in `BENCHMARK_RESULTS.md`.

## 3. Legitimately GPU-only (must NOT be prebuilt)

| Mechanism | Why it is GPU-only | Where it happens |
|---|---|---|
| CUDA graph capture/replay | needs a device and the real stream topology | `ENG_DECODE_PRECREATE`, `ENG_MIX_PRECREATE`, `ENG_C1_PRECAPTURE`, `ENG_MIXED_HEAD_PRECAPTURE` — during init, before readiness |
| DeepGEMM shape-specific cubins (`ENG_DG_FAST=1`) | `dg_fast.h` JITs per (M,N,K); the guard added upstream keeps it out of a collective | first use of each shape, i.e. during warm-up or early traffic |
| Triton JIT for fused-indexer kernels | no AOT export in CuTe DSL 4.8; hence `kernel_capture`/`triton_replay` | warm-up, replayed afterwards from records |
| Engram / KV pool sizing | depends on free VRAM | init |
| cuBLASLt plan selection | device-specific | warm-up (`FPR_LT_WARM=1`) |

`FPR_WARM=1` (with `FPR_WARM_URL`) is what moves the last three ahead of readiness. The wrapper
maps `FPR_WARM="${WARM:-0}"`; setting `FPR_WARM=1` in the environment does nothing unless `WARM`
is set — the resolved value comes from `WARM`.

## 4. How to prove no compilation during requests (GPU step)

Inside the running pod, with traffic flowing:

```bash
# any compiler or extension build during serving?
watch -n 2 'pgrep -a -f "nvcc|ninja|g\+\+|cc1plus|cicc" | grep -v pgrep || echo clean'
# extension roots must not gain entries after readiness
find /srv/ds41h/ds41h/fpr -name '*.so' -newer /srv/ds41h/run/READY 2>/dev/null
find /srv/ds41h/run -name '*.so' -newermt '-5 minutes' 2>/dev/null
```

Acceptance: both empty for a 10-minute window across prefill, decode and mixed steps, and for
each of the three MoE configurations. A DeepGEMM/Triton cubin appearing in `DG_JIT_CACHE_DIR` is
expected once per new shape; an `nvcc` process is not.

## 5. Outstanding

- GPU run of §4 — no H200 available to this session.
- Confirm that `mixed_cxx_attn` tolerates a missing `kernel_capture` / `triton_replay`; both are
  now prebuilt, so the question only matters for future builds.
- Time startup before/after with `FPR_WARM=0` to quantify the seconds these artifacts used to
  cost. That needs a GPU; the build-side evidence above establishes only that they are packed.
