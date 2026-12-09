# Write-path inventory — ds41h R12 under OICM

Date: 2026-12-09. Applies to `r12-rofix-inputs-20261209-cu130-amd64`.
Manifest: `sha256:a6b3619f46f4e4fb2b33eb3ce327af8d3851e2832b1aa550006b641edc063a90`.

`runtime_paths.py` classifies absolute environment paths as write targets by
default. `READ_ONLY_ENV` declares only specific checkpoint, LoRA, certificate,
platform-token, interpreter, and input locations. Never make those paths
writable merely to satisfy that assertion. Test each new read-only input using
the real platform environment. Generated output must remain below `/tmp`.

Every path below is either **read-only** (never written at runtime) or **writable**
(under `/tmp`, or the approved `/dev/shm` Engram location). A path is writable only
because `runtime_paths.py` moved it, never because a permission was relaxed.

`<T>` is `/tmp/ds41h/tree`, the writable copy. `<IMG>` is `/srv/ds41h`, the
read-only image home.

## 1. Read-only (never written)

| Path | Contents | Why it stays read-only |
|---|---|---|
| `<IMG>/venv` | vLLM 0.32.0, torch 2.13.0, CUDA 13 wheels | Imported, never modified |
| `<IMG>/python` | Managed CPython 3.12.15 | Imported |
| `<IMG>/ds41h/DS41H_COMMIT`, `DS41H_TAG` | Immutable release identity | Read to stamp the copy |
| The model volume (`MODEL`) | Checkpoint | Platform delivery; inference artifacts must not land there |
| `/app` | `startup.sh`, `runtime.sh`, `runtime_paths.py`, `arg_normalizer.py`, `engram_ensure.py` | Copied in by `COPY --chown=10000:0` |

## 2. Writable: the runtime tree

The release derives build directories from `PHYS_ROOT` (the repository's `fpr/`)
and from relative names in the configuration. Listing those names is incomplete by
construction, so the whole writable-capable subtree is copied and every absolute
reference is remapped by prefix.

| Runtime path | Final value | Written by |
|---|---|---|
| `TORCH_EXTENSIONS_DIR` | `<T>/ds41h/fpr/build/torch_extensions` | torch's JIT loader (lock + build) — `route2_ext`, `ds41h_candidates`, `ds41h_sparse_decode`, `moe_raw_ext` |
| `IDX2F_BUILD` | `<T>/ds41h/fpr/engine/build/idx2f` | `kernels/indexer2f/idx2f.py`; prebuilt `.so` reused |
| `MOE_V4_BUILD` | `<T>/ds41h/fpr/engine/build/moe_v4` | `kernels/moe_v4/v4.py` |
| `MOE_X2_BUILD` (default) | `<T>/ds41h/fpr/engine/build/moe_x2` | `kernels/moe_x2/moe_x2.py` |
| `C1M_BUILD` | `<T>/ds41h/fpr/kernels/c1mega/srv8m/<C1M_BUILD>` | `c1mega_eng.ext()` (`makedirs`) |
| `C1M_WIDE_BUILD` | `<T>/ds41h/fpr/kernels/c1mega/srv8m/<C1M_WIDE_BUILD>` | `c1mega_eng.C1Mega` wide-k sub-object |
| `C1D3_BUILD` (default) | `<T>/ds41h/fpr/kernels/hsdtail/build` | `c1d3.ext3` (`makedirs`) for each lane kind |
| `DS41H_BUILD` | `<T>/build/native` | `build_native.sh` (`b2a`, `xgr/obj`), `b2a_r9 -> b2a` **symlink preserved** |
| `PHYS_CXX_CORE_DIR`, `PHYS_CXX_CORE2B_DIR`, `PHYS_CXX_SCHED_DIR`, `PHYS_CXX_BUILD` | `<T>/build/native/b2a_r9` | Read-only imports of `fpr_core2b`, `fpr_sched_py`, `fpr_kvtables` |
| `PHYS_CXX_ND_DIR` | `<T>/ds41h/packages/nd/fpr/core/src/nd` | `fpr_h1scan` prebuilt, read-only load |
| `nd` / `d13_cxx` / `mixed_cxx` builds | inside `<T>` | `os.makedirs` on first use; prebuilt `.so` reused |
| `fpr/engine/build/eng_prod_moe_src`, `eng_ds41h_moe` | inside `<T>` | `prod_moe_ext.sync_sources()` (`ENG_PM_FUSED=0` only) |
| `frontend_cxx/build/frontend_cxx` | `<T>/ds41h/frontend_cxx/build/frontend_cxx` | Not written; **executable bit preserved** |

## 3. Writable: harness state

| Runtime path | Final value | Written by |
|---|---|---|
| `DS41H_HOME` | `/tmp/ds41h/home` | `scripts/env.sh` cache tree |
| `DS41H_RUN` | `/tmp/ds41h/run` | `startup.sh` (`NO_FALLBACK`, native.env copy) |
| `DS41H_LOGS` | `/tmp/ds41h/logs` | weight log, empty-cache profile |
| `PHYS_WCACHE` | `/tmp/ds41h/wcache` | converted-weight cache (`~16 GB`) |
| `SITE_ENV` | `/tmp/ds41h/site.env` | `startup.sh` |
| `EXTRA_ARGS_NUL` | `/tmp/ds41h/extra_args.nul` | `arg_normalizer` |
| `TMPDIR`, `XDG_CACHE_HOME`, uv/pip/deepgemm/triton/torchinductor/CUDA/flashinfer/tilelang/humming/quack caches | under `/tmp/ds41h/home` | `env.sh` |

## 4. Approved exception: `/dev/shm`

| Runtime path | Final value | Written by |
|---|---|---|
| `DS41H_ENGRAM_HOST_DIR` | `/dev/shm` | `engram_ensure.py` packs `ds41h_engram_L{1,14}_packed_*.bin` (~195 GiB); memory-backed by design |

This is the only path outside `/tmp` that receives generated data. It is a
memory-backed `emptyDir`, declared in the deployment, and is deliberately not
moved into the cache tree.

## 5. Inherited processes

`runtime.sh` ends with `exec bash scripts/serve_fpr.sh`, and `serve_fpr.sh` with
`FPR_WARM=0` `exec`s `vllm serve`, so the API server is PID 1. `vLLM` then starts
`EngineCore` as a child process that inherits the exported environment. The mapping
is exported (`DS41H_REPO`, `DS41H_BUILD`, `TORCH_EXTENSIONS_DIR`, `IDX2F_BUILD`,
`MOE_V4_BUILD`) and every other build directory is derived from `PHYS_ROOT`, which
`serve_fpr.sh` exports as `$REPO/fpr`. No child sets its own `env=`, so there is a
single effective environment. The assertion and the loaders were run in both roles:
the API-side loaders and the `EngineCore`-side `route2_ext`.
