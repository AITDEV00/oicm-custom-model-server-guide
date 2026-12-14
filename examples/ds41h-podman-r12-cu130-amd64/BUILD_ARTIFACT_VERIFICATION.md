# R12.1 — Build artifact verification

What this records: which native artifacts the shipped R12 serving profile selects,
how each is now built and checked, and what is still unproven. Numbers here are
from the runs on 2026-12-14 on the podman host; nothing in this file is inferred
from documentation alone.

---

## 1. The artifact set is not "the fused four"

The previous packaging fix built and asserted four fused extensions. The audit
found that this is **not** the set the configuration selects:

| Artifact | Selected by | Status before this repair |
|---|---|---|
| `mpf_pm_fused.so` | `ENG_PM_FUSED=1` → `pm_fused.Fused.layer` | built + asserted |
| `mpf_pm_swiglu.so` | `ENG_PM_FUSED=1` → `pm_fused.swiglu_ext` | built, **not asserted** |
| `agrs_pm_rs.so` | `ENG_AGRS_RSF=1` → `agrs_pm.FusedRS.layer_rs` | built + asserted |
| `agrs_pm_rs_ws.so` | `ENG_AGRS_WS=1` → `agrs_pmws.FusedRSWS` | built + asserted |
| `agrs_pmws_c.so` | **`ENG_AGRS_WS=2`** → `agrs_pmws_cabi.FusedRSC` | present (built by `prebuild_native.py`) but **exempted from failure and never asserted** |
| `eng_ds41h_moe.so` | **`ENG_PM_FUSED=0`** → `ds41h.moe` via `prod_moe_ext` | **absent from the image entirely** |

`fpr/config/h200_r11_dynk.env` — the `FPR_CONFIG` this image serves — puts
`ENG_AGRS_WS=2` in `FPR_FLAGS`, so mode 2 is part of the shipped profile.
Mode 2 is served by the C ABI table `fpr_agrs_pmws_table`, which the mixed-C++
MoE piece looks up (`pieces_moe.cpp`, registered from `mixed_cxx_moe.setup`).

Two concrete consequences of the gap:

- `build-native.sh` listed `agrs_pmws_c` in `KNOWN_UNBUILDABLE_NATIVE`. A
  build-host failure of that target was therefore ignored, and the image would
  ship without the table the served switch selects.
- `eng_ds41h_moe` was in no prebuild list at all. Verified by inspection of the
  built image: `find /srv/ds41h/ds41h -name 'eng_ds41h_moe*'` returns nothing.
  Under `ENG_PM_FUSED=0` — the setting production has been running — the engine
  pays NVCC at start instead of loading a prebuilt extension.

## 2. What changed

| File | Change |
|---|---|
| `prebuild-fused.sh` | builds all six from source with the restored `moe_route.cu`; removes each build dir first so a stale/empty directory cannot be reused; asserts six `.so`; for `agrs_pmws_c` also requires the `fpr_agrs_pmws_table` symbol and a matching `AGRS_PMWS_SRC_MD5` stamp |
| `build-native.sh` | `agrs_pmws` / `agrs_pmws_c` removed from `KNOWN_UNBUILDABLE_NATIVE`; `moe_x2` was already handled by fixing the checker (below) |
| `Dockerfile` step 8 | asserts the six extensions, the C ABI table symbol and the source stamp |
| `runtime.sh` | startup gate resolves `ENG_PM_FUSED` / `ENG_AGRS_WS` the way `serve_fpr.sh` does and names the missing file with the switch that needs it |
| `verify-loaders.py` | merges `NATIVE_SW` with `FPR_CONFIG`'s `FPR_FLAGS`; adds `agrs_pmws` / `agrs_pmws_c` loaders |
| `verify-artifacts.py` | new independent check of the finished root filesystem (see §4) |

The `moe_x2` known-unbuildable entry was a checker bug, not a build failure:
`prebuild_ext._moe_x2_targets()` rebuilt the build tag from six hand-copied
switches while `Engine.moe_x2()` tags its directory from every `MX_*`/`X2_*` one,
so the checker looked in `x2_<tag>` while the kernel wrote a different directory.
It now takes the artifact from the module the loader returns
(fork commit `4a7bd04`).

## 3. Evidence — prebuild runs all six from source

`prebuild-fused.sh` run inside `localhost/oicm/ds41h:r12-cu130-amd64`
(root, CPU only, `CUDA_VISIBLE_DEVICES=`), rc=0:

```
MoE extension: .../moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so (3876936 B)
MoE extension: .../moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so (255592 B)
MoE extension: .../agrs/build/agrs_pm_rs/agrs_pm_rs.so (3889568 B)
MoE extension: .../agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so (3950968 B)
MoE extension: .../agrs/build/agrs_pmws_c/agrs_pmws_c.so (4223264 B)
MoE extension: .../engine/build/eng_ds41h_moe/eng_ds41h_moe.so (3660624 B)
agrs_pmws_c: fpr_agrs_pmws_table present, source stamp 06cec23af6dd4a67581aad47ac6c01f6
```

The stamp is the point: a `.so` built from a different source revision is still a
valid ELF, so file presence proves nothing. The binary must carry the digest of the
sources it was built from.

## 4. Evidence — the check catches the real gap

`verify-artifacts.py` derives its required set from the switches that will serve
(native.env's `NATIVE_SW`, then `FPR_CONFIG`'s `FPR_FLAGS`, an exported name
winning) and reports presence, size, SHA-256, `sm_90a` code and the C ABI
contract.

Against the **unpatched** `r12-cu130` image with the production setting:

```
$ podman run --user 0:0 -e ENG_PM_FUSED=0 ... verify-artifacts.py
ARTIFACTS_FAILED 1 of 2
PRESENT     agrs_pmws_c     <- ENG_AGRS_WS=2  4223264 B sha256 2d0eecc9993ba68d… arch sm_90,sm_90a
MISSING     eng_ds41h_moe   <- ENG_PM_FUSED=0
rc=1
```

That MISSING line is the packaging defect stated as a test result.

Against the repo tree with the shipped `FPR_CONFIG`, the required set resolves to
the four that include mode 2:

```
default -> ['agrs_pm_rs', 'agrs_pmws_c', 'mpf_pm_fused', 'mpf_pm_swiglu']
```

### The R12.1 image

Full build `podman build --build-arg DS41H_COMMIT=50111f1 --build-arg DS41H_TAG=R12.1`,
rc=0, image `localhost/oicm/ds41h:r12.1-cu130-amd64`
(`1d6caa36329d88601abcde7c1c6c5b1e165ef20c0112bf75cb230310e4429f1e`).

Build-stage results:

```
prebuild_ext: 32 / 32 built in 1204 s            (incl. moe_x2  43.6 s  ok)
prebuild_native: 36 / 42 in 2309 s; failed
                 ['mixed_head', 'c1d', 'c1d_base', 'mixed_cxx_head2',
                  'kernel_capture', 'triton_replay']
native artifacts: OK (six MoE extensions, agrs_pmws_c table + stamp 06cec23af6dd4a67581aad47ac6c01f6)
```

`agrs_pmws` and `agrs_pmws_c` are **not** in that failure list, so removing them
from the allowlist was safe: they build, they were listed defensively. The six
that remain fail here for reasons that do not involve `moe_route.cu`.

Post-build, as the runtime uid, inside the finished image:

```
$ docker run --user 10000:0 … verify-artifacts.py            # upstream switches
ARTIFACTS_OK 4 required by ENG_PM_FUSED=1 ENG_AGRS_WS=2
  agrs_pm_rs     3889568 B  sha256 e8d5fd1a274aad59…  sm_90,sm_90a
  agrs_pmws_c    4223264 B  sha256 53de8d2091499b82…  sm_90,sm_90a
  mpf_pm_fused   3876936 B  sha256 90bce9051ce239e0…  sm_90,sm_90a
  mpf_pm_swiglu   255592 B  sha256 c6bb148f3b2b5311…  sm_90,sm_90a

$ docker run --user 10000:0 -e ENG_PM_FUSED=0 … verify-artifacts.py  # production
ARTIFACTS_OK 2 required by ENG_PM_FUSED=0 ENG_AGRS_WS=2
  agrs_pmws_c    4223264 B  sha256 53de8d2091499b82…  sm_90,sm_90a
  eng_ds41h_moe  3660624 B  sha256 8563f8bbc70e79c2…  sm_90,sm_90a
```

All six are present and readable by uid 10000:

```
3876936  mpf_pm_fused.so     3889568  agrs_pm_rs.so     4223264  agrs_pmws_c.so
 255592  mpf_pm_swiglu.so    3950968  agrs_pm_rs_ws.so  3660624  eng_ds41h_moe.so
```

## 5. What this does and does not establish

Established: every MoE extension the served switches name builds from source in a
clean CPU-only environment, and the image is now built to fail when one is absent,
stale or built from other sources.

Not established, and still requires the four-H200 instance:

- No GPU correctness run has been done on this image: route IDs, top-k ties,
  expert histogram/offsets, permutation, padding, quantization scales, W4A8
  variants, mixed prefill/decode, repeated graph replay, four-GPU collective
  ordering.
- `ENG_PM_FUSED=1` / `ENG_MOE_CXX_FUSED=1` / `ENG_AGRS_WS=2` have not been
  served together. `mixed_cxx_moe.py` states that PROD_FUSED in C++ "diverges
  late", so the numerical comparison matters before enabling the C++ fused path.
- The `moe_decide` row bound is unresolved as a performance question: the C++ now
  matches the Python reference at 1365 (fork commit `50111f1`), but which side is
  correct for Tall 1366..2048 is a GPU A/B, not a code reading.
- Startup and first-request JIT are only proven absent for the six extensions
  above; other extensions still on the known-unbuildable list have not been
  audited to the same standard.
