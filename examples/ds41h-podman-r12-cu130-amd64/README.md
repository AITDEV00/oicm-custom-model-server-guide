# ds41h R12 — OICM serving image (CUDA 13.0, amd64)

OICM serving image for **ds41h R12**, the native C++/CUDA serving stack for
DeepSeek-V4.1-Flash on **4× H200 NVL**.

ds41h is not SGLang and not stock vLLM. It keeps vLLM 0.32.0 as its HTTP/API
layer and replaces the scheduler and executor with native C++/CUDA code
(`adapter.phys_scheduler.PhysScheduler`, `adapter.phys_executor.PhysExecutor`).
There is no upstream image to derive from, so this image builds the runtime from
source.

## Pinned source

| Item | Value |
|---|---|
| Fork | `https://github.com/AITDEV00/ds41h` |
| Tag | `R12` |
| Commit | `9d6c9673ff42b770892dd8f5b29a5611c8bd370e` |
| Subject | *Raise H200 engine_reserve_bytes to 24.0 GB for sustained long-context graph headroom* |
| vLLM | 0.32.0 |
| torch | 2.13.0 (cu13) |
| Base | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04` @ `sha256:a85c9f5a…e8cdd4` |

The Dockerfile fetches by commit (`git fetch <commit>`), asserts the checked-out
SHA **and** asserts that tag `R12` points at the same commit. A moved tag fails
the build. Building from `main` is impossible: no `checkout main` exists.

### Mandatory R12 MoE restoration

R7 deleted `ds41h/kernels/moe_route.cu` while leaving both its consumers
(`pm_fused.ext()` and `prod_moe_ext.ext()`). `patches/moe-source/moe_route.cu`
restores the exact compatible upstream source; `buildctl apply_overlays()`
copies it into every worktree before compiling, and `verify-moe-sources.py`
refuses a tree without it. `verify-loaders.py` must not skip the default
PM-fused route if the source is absent.

See [BUILD-STATUS.md](BUILD-STATUS.md) for the current validation state. These
are compile/import and startup tests, not numerical-correctness proof.

## Build and publish

**Resume work:** read [BUILD-STATUS.md](BUILD-STATUS.md) first. It records the
current immutable image, the live H200 acceptance state, local test results,
the patch-overlay workflow, and the failure recovery playbook.

```bash
make -C examples doctor-ds41h-r12-cu130        # host, images, profile, caches
make -C examples build-ds41h-r12-cu130          # incremental compile -> package -> verify
make -C examples verify-ds41h-r12-cu130         # exact-variant verification of the final image
make -C examples push-ds41h-r12-cu130           # verified push of the immutable image ID
make -C examples verify-ds41h-r12-cu130-harbor  # registry manifest + config diff_ids vs local
# or, both in order:
make -C examples release-ds41h-r12-cu130
```

`release-ds41h-r12-cu130-clean` performs the cold release: a fresh isolated
build root with empty CAS/ccache and no binary seeding. The normal `build`
target is incremental (a no-op rebuild takes well under a second); only the
clean release pays the full cold-build cost, by design.

The historical full-build target is `…/mlops/mlops-serving/ds41h:r12-cu130-amd64`.
The current corrected image uses `r12-rofix-inputs-20261209-cu130-amd64` with
verified manifest `sha256:a6b3619f…`. See the handover for the complete digest.

## What the build does

1. **Toolchain.** `gcc`/`g++` 13.3, `cmake`, `ninja`, `libssl-dev`, `zlib1g-dev`,
   `python3`, `uv` (both pinned/verified). The cu130 devel tag ships GCC 13 but
   **not** cmake, ninja, python3 or the OpenSSL/zlib headers; all are installed
   and asserted.
2. **Source.** Cloned to `/srv/ds41h/ds41h` at the pinned commit (the layout the
   shipped `deploy/h200/site.env.example` defaults to, so the upstream scripts
   run unmodified).
3. **Third-party frontend sources.** `zeromq-4.3.5`, `onig-6.9.10`,
   `libjpeg-turbo-3.2.0`, `simdjson 3.12.3` into
   `frontend_cxx/third_party/dl/`, each SHA-256 checked. They are **not** git
   submodules.
4. **venv.** `setup/build-venv.sh` → the exact 209-package set, the
   `overrides-cuda13.txt` pins, the toolchain fixes and the three vLLM patches.
5. **Native stack.** `build-native.sh` drives `deploy/h200/build_native.sh` once
   per step (`frontend`, `xgr`, `core`, `nd`, `ext`), saving the persistent
   snapshot after each, then runs the two extension prebuild scripts. Result on
   this pin: **58 prebuilt `.so`** (`prebuild_ext` 29/32, `prebuild_native`
   33/42; see the build-performance section for what cannot build and why).
6. **Four R12 build compatibility fixes**, all verified with the image toolchain
   on 2026-12-08 and all leaving the pinned sources unmodified:
   `CMAKE_POLICY_VERSION_MINIMUM=3.5` (CMake 3.28 rejects ZeroMQ's legacy
   policy); `third_party/install/lib64 -> lib` (the frontend links `lib64` while
   ZeroMQ and libjpeg-turbo install to `lib`); `b2a_r9 -> b2a` **before** the
   build (`cxx_kv.py` imports `fpr_kvtables` from `$PHYS_CXX_BUILD`, which
   `native.env` points at `b2a_r9`); and `/usr/local/cuda/compat` on
   `LD_LIBRARY_PATH` (two extensions `dlopen` `libcuda.so.1` at import time).
7. **`weights` is NOT built here.** The converted-weight cache reads the
   checkpoint, which is not in the image; `startup.sh` builds it on the pod.

**No model weights are in the image.** The checkpoint stays on the existing OICM
PVC (`data-vol-deepseek-ai-deepseek-v4-1-flash-1017-model-hzj4l`).

## Build performance: what a later code change costs

The native stack is a multi-hour compile, so the recipe is ordered so that a
later change invalidates as little of it as possible. Layers are sorted from most
to least stable, and every expensive step caches the work it can reuse. Each
stage also prints what it reused, so a build log answers "what did this cost"
without guessing.

| # | Layer | Cache mount | Invalidated by |
|---|---|---|---|
| 1 | base image (digest-pinned) | — | a base bump |
| 2 | apt toolchain | `/var/cache/apt`, `/var/lib/apt` | a package-list change |
| 3 | `uv` binary | — | a `UV_VERSION` change |
| 4 | `COPY build-in-image.sh` | — | **`source`/`venv` logic changes** |
| 5 | source checkout | `/tree` | a `DS41H_COMMIT` change |
| 6 | third-party sources | — | a version bump |
| 7 | venv | `/srv/ds41h/cache/uv`, `/srv/ds41h/python` | a dependency/patch change |
| 8 | `COPY build-native.sh` | — | **native-logic changes** |
| 9 | native stack | `/tree`, `/native-tree`, `/ccache` | a source change (**incremental**) |
| 10 | `b2a_r9` + inventory | — | — |
| 11 | runtime user | — | — |
| 12 | harness `COPY` | — | `startup.sh` / `runtime.sh` / `arg_normalizer.py` |
| 13 | ENV / EXPOSE / LABEL / ENTRYPOINT | — | — |

### The build is split into two scripts, and that is the point

`build-in-image.sh` holds `source` and `venv`. `build-native.sh` holds the native
stack, and its `COPY` sits **after** the venv layer. Podman keys a layer on the
bytes of every instruction above it, so one shared script would mean that
editing native logic also re-runs the ~40-minute venv layer. Splitting the file
costs one extra `COPY` and removes that penalty.

Measured on 2026-12-08 on this host (12 cores, 45 GB RAM), same image tag:

```
edit startup.sh        (harness COPY)  ->  29 s, 40 layers from cache
edit build-native.sh   (native logic)  ->  65 s, venv layer FROM CACHE
```

The second row is the property that matters for iterating on the build itself.
Before the split, that edit re-ran the venv stage and cost tens of minutes.

### Editing the harness is cheap

`startup.sh`, `runtime.sh` and `arg_normalizer.py` are the files edited most
often, and they are the **last** `COPY`s. Rebuilding after changing one of them
re-runs only the harness `COPY` and the metadata steps above. The apt, uv, venv
and native layers are reused from cache untouched. Measured: **29 s**.

### The native stage persists after every step

Upstream `deploy/h200/build_native.sh` runs `frontend,xgr,core,nd,ext,weights` in
one shell. If a late step fails, nothing is saved and every earlier step's
objects are lost. This recipe drives the steps **one per invocation** and calls
`save_native_snapshot` after each success, so a failure costs one step instead
of the whole stage. The failure path saves too, so the extensions that did build
are kept. `weights` never runs here: it reads the checkpoint, which is not in the
build context.

### One known upstream bug is worked around, not patched

`fpr/core/src/py/cxx_kv.py` imports `fpr_kvtables` from `$PHYS_CXX_BUILD`, and
`deploy/h200/native.env` sets that to `${DS41H_BUILD}/b2a_r9`, but upstream
`build_native.sh` only ever writes `${DS41H_BUILD}/b2a`. On a cold build the
`ext` step therefore died with `ModuleNotFoundError: No module named
'fpr_kvtables'`. The recipe creates `b2a_r9 -> b2a` **before** the build. The R12
sources are not modified, and the link keeps one copy of the modules.

### Some extension targets cannot build here, and the log says so

`prebuild_ext.py` returns 1 if **any** target misses, and upstream aborts on that
status before running `prebuild_native.py`. That would have discarded ~25
extensions that do build. Both scripts are therefore run here directly, with the
serving configuration's environment, and their failures are classified:

| Target | Why it cannot build | Effect on serving |
|---|---|---|
| `agrs_pm_rs` | `moe_route.cu` is not in R12's `ds41h/kernels/`; this target is not restored by the narrow overlay | the full recipe restores this source; an exact full-build rerun is pending |
| `c1d`, `c1d_base` | `c1d.py` defaults to `kernels/c1mega/c1mega.cu`; R12 moved it to `srv8m/` | the config-driven `c1mega` target builds |
| `kernel_capture`, `triton_replay`, `mixed_head`, `mixed_cxx_head2` | `ext()` resolves a live CUDA device; this build is CPU-only | engine JITs on first GPU start |
| `moe_x2` | builds, but `prebuild_ext` predicts a stale directory tag | engine calls `Engine.moe_x2()`, which computes the correct tag |
| `w8a16_ext`, `engram_w8a16_ext` | need `libcuda.so.1` at import time | **built**, via the CUDA compat stub below |

Two real fixes came out of this. The CUDA image ships a stub at
`/usr/local/cuda/compat/libcuda.so.1` that is **not** on `LD_LIBRARY_PATH`;
a `dlopen` probe in the base image fails without it and succeeds with it, so the
path is prepended. And the `ext` step saves its output even when a known target
fails, so a re-run does not recompile 58 extensions.

Result on this pin: `prebuild_ext` **29/32**, `prebuild_native` **33/42**, and
**58 prebuilt `.so`** files in the image. Anything that fails and is *not* on the
allowlist fails the build, so a genuine regression cannot hide behind this.

### A new commit recompiles only what it changed

This is the property that matters for a code change, and it is **not** automatic.
Two mechanisms are needed:

1. **The build runs at the final path, not inside the cache mount.**
   `fpr/engine/prebuild_ext.py` writes `fpr/build/prebuilt.env` with **absolute**
   paths (`IDX2F_BUILD`, `MOE_V4_BUILD`, `TORCH_EXTENSIONS_DIR`) and the engine
   sources that file at run time. Compiling under `/tree` would bake `/tree/...`
   into it and every extension path would be wrong inside the image. So
   `build-native.sh` restores a coherent source + native-artifact snapshot
   from `/native-tree`, builds at `/srv/ds41h`, then saves the completed result.
   Its Git metadata stays in the separate `/tree` cache.
2. **The copy preserves mtimes.** `tar -cf - | tar -xpf -` in both directions.
   `ninja`, `make` and `cmake` compare timestamps, so a warm tree reports
   "nothing to do" for untouched translation units. On a commit bump, the
   script checks out exactly the new immutable pin before building. Unchanged
   sources and build products retain their timestamps. The sources and native
   artifacts are saved in one directory and swapped only after both copies end.
   No `weights` step runs here, and cache mounts never enter the final image.

Measured on 2026-12-08 with real `ninja`, editing one of two source files:

```
tar copy in/out (mtimes preserved)  ->  [1/1] CC b.o        incremental
cp -a          (mtimes preserved)  ->  [1/1] CC b.o        incremental
cp -r          (mtimes lost)       ->  [1/2] CC a.o [2/2] CC b.o   FULL rebuild
```

A plain recursive copy loses mtimes, and then **everything** recompiles. That is
the failure the `tar` round-trip exists to prevent.

### Image size: 18 GB, and why that number is real

The first complete image was **24.7 GB**. It is now **18 GB**, and the saving is
in the layers, not just hidden by a later `rm`.

That distinction matters. Deleting a file in a layer *above* the one that created
it does not remove its bytes: the earlier layer still carries them, and they are
still pushed to the registry. Measured here: a later-layer trim dropped the
container's rootfs to 16.5 GB while `podman images` still reported 24.7 GB.
Every removal below therefore happens **inside the layer that creates the
content** — the venv stage in `build-in-image.sh`.

| Removed | Size | Why it is safe |
|---|---|---|
| `flashinfer_cubin` | **6.3 GB** | Prebuilt cubins for **Blackwell only** |
| `/srv/ds41h/src` (FlashMLA + cutlass) | 243 MB | Build-only; made the sm_90a AOT cache |
| `__pycache__` / `*.pyc` | 435 MB | Regenerated on import |

`flashinfer_cubin` is the whole story. Counted across all **42,704** `.cubin`
files:

```
sm107a 17,999    sm100f 14,931    sm103a 4,742    sm100a 4,684
sm90a       0
```

There is no `sm_90` cubin in the package. flashinfer selects cubins from
`torch.cuda.get_device_capability()` (`flashinfer/jit/env.py`), so on this
`sm_90a` target they are never requested. With the package absent,
`has_flashinfer_cubin()` returns `False` and the AOT directory falls back to
`$FLASHINFER_CACHE_DIR/cubins`; flashinfer still imports and resolves, which the
build asserts. The `sm_90a` payload this deployment actually loads is the
separate **`flashinfer-jit-cache-sm90a`**, which is kept — and asserted present
at the end of the trim.

Four things are **deliberately kept**, and each would be a mistake to remove:

| Kept | Size | Reason |
|---|---|---|
| `flashinfer_jit_cache` | 537 MB | The `sm_90a` AOT payload this deployment loads |
| `nvidia_cutlass_dsl` | 468 MB | flashinfer imports `cutlass` **at import time** (338 submodules load eagerly; `sys.modules` contains `cutlass`) |
| `cmake`, `pybind11`, `ninja` | 100 MB | The engine JITs any extension still missing at first GPU start |
| `nvidia/cu13` (`nvcc`, `ptxas`, `nvlink`) | 2.0 GB | Same reason: that JIT needs a working toolchain |

The last two follow from the nine extension targets that cannot build CPU-only
(see above). Their `.so` files are produced on the first GPU start, so the
compiler and headers must ship. Removing them would trade image size for a
failed start-up.

### Two deliberate omissions

- **No recursive `chown`/`chmod` over `/srv/ds41h`.** The deployment sets
  `readOnlyRootFilesystem: true`, so the tree can never be written at runtime and
  group-write on it is unusable. A recursive `chmod` over ~30 GB is not free:
  overlayfs copies every touched inode **up into a new layer**, roughly doubling
  their contribution to the image filesystem unless old blobs are garbage-collected.
  The tree is built as root with normal
  `0644`/`0755` modes, which uid 10000 can read; `startup.sh` re-points every
  writable path (`DS41H_HOME`, all caches, `PHYS_WCACHE`) away from
  `/srv/ds41h`. Step 9 **fails the build** if any path under `/srv/ds41h` stops
  being world-readable.
- **`xgrammar` is skipped once built.** `build_native.sh` recompiles every `.cc`
  on each invocation and offers no incremental path, but yields exactly one
  archive (`$DS41H_BUILD/xgr/libxgrammar.a`). `build-native.sh` drops `xgr`
  from `STEPS` when that archive already exists in the warm tree. If the archive
  is stale (for example after an xgrammar version bump), rebuild once with
  `--build-arg FORCE_XGR=1`.

### What is still expensive

The **first** build pays full price: the venv resolve and the native compile have
no prior state to reuse. The optimisation makes **repeat** builds cheap, not the
first one. A cold build also downloads `flashinfer-cubin` (about 6.3 GiB unpacked,
several minutes) even though the venv stage then deletes it — the download is
unavoidable because `setup/build-venv.sh` installs it and the trim keeps the
sm_90a cache honest. With `/srv/ds41h/cache/uv` warm, those wheels are not
transferred again. Source checkout still verifies the exact immutable commit and
peeled R12 tag through GitHub whenever that layer runs. Building this image is
**not** an air-gapped operation; serving it is.

The relay's "re-delivery is only two layers" property from the SGLang image does
**not** transfer here: the venv is ~8.5 GB of installed packages and every
rebuild produces new diff_ids, so a re-delivery moves far more than two layers.
See [Relay, not direct push](#relay-not-direct-push).

## Runtime contract

Copied from the SGLang example so both images behave identically:

| Item | Value |
|---|---|
| User | `useradd --uid 10000 --gid 0 runner`, `USER 10000` |
| Root filesystem | read-only (`readOnlyRootFilesystem: true`) |
| Writable | only `/tmp` (the `emptyDir`); `/dev/shm` holds the Engram host tables |
| Read-only | the image, the venv, and the checkpoint PVC (`readOnly: true`) |
| Port | `EXPOSE 8080`, `GET /health` on plain HTTP |
| Air gap | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| CUDA forward-compat | decided at runtime by the `startup.sh` probe, never assumed |

### Why the harness does not run `run_native.sh`

`deploy/h200/run_native.sh` is a host script. Three of its properties are wrong
in a container:

| `run_native.sh` does | Why it breaks under OICM | What this image does |
|---|---|---|
| Binds HTTPS with `--ssl-keyfile/--ssl-certfile` and API keys | OICM probes `/health` over **plain HTTP on 8080**; an HTTPS listener never passes | Serves plain HTTP; authentication is the platform's job |
| Starts `watchdog.sh` and `mem_guard.sh` | A second supervisor inside the pod fights the kubelet's restart loop and makes pod state ambiguous | Neither is started |
| Recovers through `rollback_native.sh` / `switch_native.sh` | A container cannot roll its own Deployment back | Kubernetes owns recovery |

`runtime.sh` replaces it and **preserves every R12 setting** by sourcing the
same two files the release requires:

```text
deploy/h200/site.env            paths
deploy/h200/native.env          NATIVE_SEATS=256, FPR_CONFIG, NATIVE_SW
fpr/config/h200_r11_dynk.env    the R12 serving configuration
```

There is **no `h200_r12_dynk.env`**. R12 ships
`fpr/config/h200_r11_dynk.env` unchanged, and `runtime.sh` uses it exactly as
shipped. Every variable in `NATIVE_SW` is exported, plus the R12 engine exports
`run_native.sh` adds (`ENGINE=fpr`, `ASYNC=1`, `PHYS_KEEP_GRAPHS=1`,
`ENG_DG_FAST`, `ENG_MIXED_CXX_TGRAPH`, `ENG_MIXED_CXX_EMB_SHARED`, and the rest).

### Recovery is disabled, deliberately

`startup.sh` writes `$DS41H_RUN/NO_FALLBACK`. `mem_guard.sh` and `watchdog.sh`
both test for that file and stay passive, so even if one is started by accident
it cannot restart or swap anything. Reconciliation is the kubelet's job: the
engine's own death contract already answers `/health` with **503**, and the
liveness probe turns that into a container restart.

### PID 1

`runtime.sh` ends with `exec bash scripts/serve_fpr.sh`, and with the default
`WARM=0` that script `exec`s `vllm serve` in place. The API server is therefore
PID 1 and receives `SIGTERM` directly.

Setting `WARM=1` restores the release's warm-up, but `serve_fpr.sh` must then
fork the server to poll `/health`, so PID 1 becomes the shell. That is a real
trade-off, not a cosmetic one; keep `WARM=0` in Kubernetes.

## OICM environment → ds41h

| OICM variable | ds41h equivalent | Notes |
|---|---|---|
| `MODEL_DOWNLOAD_FOLDER` / `MODEL` | `MODEL`, `DS41H_MODEL_DIR` | Either spelling; the PVC directory holding `config.json` |
| `NUM_GPUS` | — | Informational. The engine is **TP=1** and owns all four GPUs |
| `EXTRA_ARGS` | `EXTRA` (tail of the `vllm serve` argv) | Normalised, filtered, then appended |
| `PVC_PATH` / `INIT_CONTAINER_USE_PVC` | model volume | Supplies `MODEL`; inference artifacts never write to it |
| `MODEL_ID` | served model name | Default `deepseek-v41-flash-h200` |
| — | `NATIVE_SEATS=256` | From `native.env` |
| — | `FPR_DYN_K=1` | From `NATIVE_SW`; override with `FPR_DYN_K_OVERRIDE` |
| — | `PREFILL_CAP` | `h200_r11_dynk.env` default 8192; env override honoured |
| — | `NATIVE_FE=cxx` | `frontend_cxx`, the C++ frontend |

### `--tensor-parallel-size` is rejected

The launcher is **TP=1 by design**; the custom `PhysExecutor` drives all four
GPUs from one process. `runtime.sh` therefore fails the start on
`--tensor-parallel-size`/`--tp-size` ≠ 1, and on
`--distributed-executor-backend`/`--scheduler-cls`, because those select vLLM's
own TP workers and scheduler. Setting them does not reduce performance — it
makes the engine wrong.

## shm: 256 GiB, memory-backed

The deployment example declares:

```yaml
volumes:
  - name: dshm
    emptyDir:
      medium: Memory
      sizeLimit: 256Gi
```

The Engram host tables are ~195 GiB and are mapped from `/dev/shm`
(`fpr/kernels/engram/engram.py` `HostTable`, `directory="/dev/shm"`). The
container default is 64 MiB; the OICM default for the SGLang images is 10 GiB.
Both are far too small. `medium: Memory` means the 256 GiB is charged to the
pod's memory limit, which is why the container asks for `memory: 1400Gi`
(256 GiB shm + the ~195 GiB the tables are pinned from + the checkpoint page
cache + working set).

`startup.sh` prints the mounted `/dev/shm` size and warns below 200 GiB.

## Deploy

```bash
# 1. NVLink pre-flight on the target node (mandatory before the engine starts)
KUBECONFIG=~/.kube/oicm-alain.conf kubectl -n adeo exec -i deploy/ds41h-r12-example -c main -- \
  bash /dev/stdin < ds41h-podman-r12-cu130-amd64/nvlink-preflight.sh

# 2. one replica
KUBECONFIG=~/.kube/oicm-alain.conf kubectl apply -f ds41h-podman-r12-cu130-amd64/deployment-example.yaml
KUBECONFIG=~/.kube/oicm-alain.conf kubectl -n adeo logs -f deploy/ds41h-r12-example -c main
```

`deployment-example.yaml` is the **example**, not the live object. OICM creates
the real Deployment (`j-<uuid>`) and owns its labels, tolerations and
`securityContext`. Apply this file only for a first, isolated replica on a node
you choose.

### One replica first

Do not raise `replicas` until the first pod is accurate and stable. In
particular **do not modify or restart `j-1f89ab83-0462-4fb5-87de-2d7cc60b2871`**,
the current production SGLang 1.0.0 deployment. The benchmark gate below is the
only reason to run a second ds41h replica, and it is created for that
measurement, not left running.

### First start is long

On a cold start the weight cache is built from the checkpoint (CPU only, tens of
minutes). The `startupProbe` in the example allows up to two hours
(`failureThreshold: 120` × `periodSeconds: 60`) so a slow but healthy boot is
not killed. The cache lives under `/tmp`, so it is reused for the life of the
container and rebuilt when the container is.

### Startup checks

```bash
kubectl -n adeo logs deploy/ds41h-r12-example -c main | grep -E 'runtime\]|warm|seats|EXTRA'
kubectl -n adeo logs deploy/ds41h-r12-example -c main | head -40   # startup.sh decisions
kubectl -n adeo exec deploy/ds41h-r12-example -c main -- cat /sys/fs/cgroup/memory.peak
kubectl -n adeo exec deploy/ds41h-r12-example -c main -- df -h /dev/shm
```

## Delivery to Al Ain Harbor

**Published** (2026-12-08):

```
registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/ds41h:r12-cu130-amd64
  manifest  sha256:fc2fba17180cea7dc9edcf7693df3732adf3511cfef24833331de7844d8dae20
  config    sha256:85cbbb58e456205dc2d99994e35cb403b3428f4a353c986e86918c8ab41f1031
  30 layers, 8.53 GiB compressed
```

`make verify-ds41h-r12-cu130-harbor` passes against it: the manifest is served,
the config blob matches the local build, and all 30 `rootfs.diff_ids` match.
Delivery is a runtime image only — no Deployment was changed.


Two names resolve to the same Harbor on **10.34.104.99**:

| Host | Notes |
|---|---|
| `registry.adeoaiengine.ecouncil.ae` | **Use this.** Every Make target uses it and podman's auth store is keyed to it |
| `harbor.adeoaiengine.ecouncil.ae` | Alias, same IP. `devops-custom-models/Makefile`'s `login` target uses it, so podman holds **no** credential under this name |

Log in with the matching name:

```bash
podman login --tls-verify=false -u custom-images registry.adeoaiengine.ecouncil.ae
```

### Relay, not direct push

`make deliver-ds41h-r12-cu130` runs `deliver-image.sh`: an `oci-dir` save, `mc
mirror` to MinIO, a per-blob ledger, fetch-missing-blobs in-cluster, then
`ctr import` + push from the node. The direct path (`make push-ds41h-r12-cu130`)
re-uploads every layer uncompressed with 0 % dedupe; for an image this size that
is hours, so it exists only as a recovery route.

**Honest difference from the SGLang relay.** The SGLang image is ~40 GB of which
almost all is one upstream layer Harbor already holds, so a harness edit moves
two tiny layers. ds41h is **not base-dominated**: the venv, the native build and
the prebuilt CUDA extensions are produced by this Dockerfile, so a genuine
rebuild produces new layers and a re-delivery really does move hundreds of MB to
a few GB. What still holds is that the largest layers (base, apt, uv) are stable
and that editing `startup.sh`/`runtime.sh` touches only the last two `COPY`
layers.

Relay prerequisites (all asserted before anything is touched): podman login for
`registry.adeoaiengine.ecouncil.ae` (or `REG_USER`/`REG_PASS`), the Al Ain
kubeconfig at `~/.kube/oicm-alain.conf`, the `mc` alias `adeo-oicm-alain`
(bucket `oi-deployment-files`), ~55 GB free under `/tmp`, and a reachable
cluster (`api.adeoaiengine.ecouncil.ae` is a hosts-file entry pointing at
127.0.0.1 through a bastion tunnel).

### Verification compares `diff_ids`, not layer digests

`verify-harbor.py` reads the expected digests from the **local** podman image
and, once the config digests match, fetches the registry **config blob** and
compares its `rootfs.diff_ids` against the local `RootFS.Layers`.

It deliberately does **not** compare the manifest's layer digests against the
local `RootFS.Layers`. The manifest lists **compressed** blob digests; the local
array holds **uncompressed** diff_ids. That comparison always fails, even on a
perfect push.

```bash
make verify-ds41h-r12-cu130-harbor                 # manifest + diff_ids (fast)
make verify-ds41h-r12-cu130-harbor ARGS=--check-blobs   # also hash every blob
```

## Benchmark gate

Required before declaring the migration viable.

**Question:** are **2 × 4-GPU ds41h replicas** faster than **1 × 8-GPU SGLang
1.0.0** at matched per-request context lengths?

| Field | Value |
|---|---|
| Concurrency | C1, C8, C32, C64, C128, C256 |
| Context | matched per request across the two arms |
| Metrics | TTFT, TPOT, aggregate tok/s |
| SGLang baseline logs | `bench-dsv41/` (`h200x8_sglang100_full.log`) |

Both arms must be measured with the same client, the same prompt distribution
and the same arrival pattern. If ds41h is not faster, that is the reported
result; the recommendation follows the measurement, not the other way round.

## Feature parity — what the native scheduler honours

**Successful CLI parsing is not evidence of support.** vLLM parses every flag
below; the question is whether the native `PhysScheduler`/`PhysExecutor` reads
it. Verified by reading `fpr/core/src/scheduler/`, `fpr/core/src/core2b/` and
`fpr/serve/`, not by observing the parser accept a value.

| vLLM flag | Status | Evidence / reason |
|---|---|---|
| `--tensor-parallel-size 1` | **honoured** (and the only legal value) | `serve_fpr.sh` hardcodes it; `PhysExecutor` owns all 4 GPUs |
| `--tensor-parallel-size >1` | **rejected** | `runtime.sh` fails the start; no TP worker exists |
| `--distributed-executor-backend` | **rejected** | Pinned to `adapter.phys_executor.PhysExecutor` |
| `--scheduler-cls` | **rejected** | Pinned to `adapter.phys_scheduler.PhysScheduler` |
| `--max-model-len` | **honoured** | `MAXLEN` default 655360 |
| `--max-num-seqs` | **honoured** | Mapped to `MAX_SEQS`/`FPR_SEATS` (256) |
| `--speculative-config` | **honoured** | `serve_fpr.sh` builds it from `FPR_SPEC_K` |
| `--kv-cache-dtype fp8_ds_mla` | **honoured** | Set by `serve_fpr.sh` |
| `--load-format dummy` | **honoured** | Engine loads the checkpoint itself via `fpr/tools/wcache.py` |
| `--enable-prefix-caching` | **honoured** | Radix cache in the native KV manager |
| `--served-model-name`, `--host`, `--port` | **honoured** | Consumed by the frontend / `EXTRA` |
| `--tool-call-parser`, `--reasoning-parser`, `--tokenizer-mode` | **honoured** | Python tokenizer/parser layer, untouched |
| `--schedule-policy` (fcfs/lpm/lof) | **ignored** | The scheduler is the native mixed prefill+decode scheduler; `FPR_SCHED` defines behaviour in `h200_r11_dynk.env` |
| `--enable-priority-scheduling` and its three companions | **unverified — needs a specific test** | Native C++ priority handling is not exercised by any test in the tree |
| `--default-priority-value`, `--priority-scheduling-preemption-threshold`, `--schedule-low-priority-values-first` | **unverified** | Same as above: no evidence the native scheduler reads them |
| `--chunked-prefill-size`, `--max-prefill-tokens` | **ignored** | Replaced by `PREFILL_CAP` and `FPR_SCHED` mixed-target settings |
| `--prefill-decode-interval` (+ `-min-bs`) | **ignored** | Native scheduler decides mixing per step |
| `--enable-hierarchical-cache`, `--hicache-*` | **ignored** | No HiCache in the native engine |
| `--radix-eviction-policy` | **ignored** | Native KV manager owns eviction (`FPR_SIZE_EMPTY_CACHE`, `ENG_FREE_CACHE_GB`) |
| `--cuda-graph-*` | **ignored** | The engine captures its own `T`-span / head graphs |
| `--enable-metrics` | **partly** | `/metrics` exists; the native step counters differ from vLLM's |
| `--enable-auto-tool-choice` | **honoured** | Python API layer |

`runtime.sh` prints every ignored flag it is given, so an operator never has to
guess whether a flag took effect.

### Priority scheduling: the test that is needed

Before claiming priority scheduling works on ds41h, run this specific test:

1. Start with the R12 configuration and `--enable-priority-scheduling
   --default-priority-value 100`.
2. Saturate the engine (≥256 concurrent streams) with low-priority work
   (`priority: 200`).
3. Submit one high-priority request (`priority: 10`) and measure its TTFT.
4. Repeat with `--enable-priority-scheduling` **removed**.
5. If the TTFT of the high-priority request does not improve, the native
   scheduler does not implement priority and the flag is decorative.

Report the two TTFT numbers, not the fact that the flag parsed.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Source build at the pinned commit, toolchain, third-party staging, venv, native stack, OICM user |
| `build-in-image.sh` | `source` + `venv` stages (below the source layer) |
| `build-native.sh` | native stack, one step per invocation, persisted after each (COPYed after the venv layer) |
| `startup.sh` | OICM entrypoint: volume/model discovery, caches to `/tmp`, CUDA forward-compat, writable runtime tree, site.env, writable-location assertion, weight cache, `/dev/shm` check, EXTRA_ARGS normalisation |
| `runtime.sh` | ds41h launch: sources `site.env` + `native.env`, exports the R12 switch set, translates OICM env, filters parallel flags, `exec`s `serve_fpr.sh` |
| `runtime_paths.py` | Single owner of the writable-path mapping: copies the build roots to `/tmp`, remaps the generated manifest, and asserts every write target |
| `test_runtime_paths.py` | Tests for that mapping, the copy fidelity and the value that survives the launch chain |
| `Dockerfile.readonly-fix` | Harness-only layer over the release image (no rebuild of venv or native stack) |
| `arg_normalizer.py` | Shared stdlib normaliser for `EXTRA_ARGS` (same file as the SGLang examples) |
| `deployment-example.yaml` | Example Deployment with the 256 GiB memory-backed `shm`, 4 GPUs, one replica |
| `nvlink-preflight.sh` | Read-only peer-access / NVLink check to run before the engine starts |
| `deliver-image.sh` | MinIO relay publisher (oci-dir → S3 → in-cluster `ctr` push) |
| `verify-harbor.py` | Read-only Harbor verifier (config `rootfs.diff_ids` vs local) |
| `img-staging-pod.yaml` | In-cluster staging pod for the relay |

## Writable runtime tree

The container root filesystem is read-only, so `/srv/ds41h` can never be
written. The release still compiles into directories **inside** that tree and
records them in `fpr/build/prebuilt.env`, which `scripts/serve_fpr.sh` sources
**after** `scripts/env.sh` — so its values win over every cache variable
`env.sh` sets. PyTorch creates a `lock` file in the build directory before its
up-to-date check, so a read-only build directory fails with
`OSError [Errno 30]` even when a valid prebuilt `.so` is present.

`runtime_paths.py` is the single owner of that mapping. It copies the roots that
can receive build output (`ds41h/`, `build/native/`) into `/tmp/ds41h/tree`,
preserving mtimes, permissions and symbolic links, then rewrites every absolute
reference to them in the generated manifests. One prefix rule therefore covers
every build directory the release derives — including ones added later, such as
`C1M_WIDE_BUILD`, the `c1d3` lane builds or `MOE_X2_BUILD` — instead of a list of
extension names that drifts from the code. The interpreter, the venv and the
pinned sources are never written, so they stay read-only and are not copied.

The copy is keyed by the image's `DS41H_COMMIT`: a restart reuses it, an image
change rebuilds it. `startup.sh` runs the assertion before the weight conversion,
so a read-only output is reported in seconds instead of after tens of minutes of
CPU work.

**Cost.** Two extensions managed by torch's own loader (`ds41h_candidates`,
`ds41h_sparse_decode`) recompile once per container, because they pass no
`build_directory` and torch therefore maps `TORCH_EXTENSIONS_DIR` directly;
`FPR_FAST_SO_LOAD` cannot short-circuit them and the mirrored source path changes
their command line. The other prebuilt `.so` files, and every kernel with an
explicit build directory (`route2_ext`, `moe_raw_ext`, `moe_v4`, `moe_x2`,
`idx2f`, the c1m/c1d3/nd lanes), are reused. The mirrored tree is ~333 MB and
appears once per container.

`verify-runtime-paths.sh` measures this instead of asserting it: it fingerprints
**every** `.so` under the mirrored build roots — the full set, not a subset —
before and after each loader pass, and fails if a **second** pass, or a pass in
a **second process**, rebuilds anything. A reuse figure quoted from a 17-file
subset of the 60-artifact tree would prove nothing; the counts below cover the
whole set.

In the recorded corrected-image run: pass 1 was `59 artifacts, 55 reused, 4
rebuilt, none missing`. Pass 2 and a fresh child process each reused all 59
artifacts with none rebuilt. Four rebuilds include the two explicit-directory
loaders exercised by the tests. Nothing rebuilds twice. `pmf` is not required
by the shipped switch set; R12 lacks its `moe_route.cu` input.

## What the verification harness runs

`verify-runtime-paths.sh` starts every role from `/app/startup.sh` — the shipped
entry point — rather than from a hand-built environment. That distinction
matters: an earlier version of the harness exported its own variables, so it
passed while the real start still wrote into the read-only image.
`startup.sh` decides `DS41H_HOME` and therefore every cache directory derived
from it, so running the script is the only way to test the real derivation.

Two verification-only switches make that possible on a host without an
accelerator:

| Switch | Effect | Why it cannot hide a defect |
|---|---|---|
| `STARTUP_STOP_AFTER=assert` | Exits 0 after the writable-location assertion, before the weight build | Every step that decides or checks a path has already run |
| `STARTUP_SKIP_CUDA_PROBE=1` | Skips the GPU visibility probe | The engine still has to initialise CUDA itself, so a deployment that set it fails later with a worse error |

A deployment never sets either one.

## Liveness and restart behaviour

`/health` is served by `frontend_cxx` (and by the Python frontend) and is exempt
from the route allowlist. It answers **503 when the engine dies**, which is the
intended restart trigger: the kubelet's `livenessProbe` then restarts the
container, and the restart reuses the prepared `/tmp` tree when the `/tmp`
`emptyDir` survives (it does not survive a pod reschedule, which is why the
tree is keyed by `DS41H_COMMIT` and recopied when the stamp changes).

`startupProbe` holds `livenessProbe` off for up to 120 × 60 s = 2 h, because a
cold start builds the weight cache and captures CUDA graphs. `FPR_WARM=0` is set
in the launch, so `vllm serve` is `exec`'d and the server is PID 1: it receives
SIGTERM from the kubelet directly and shuts down without a supervisor in
between.

## Known limits

- **4× H200 with NVLink is a hard requirement.** The kernels target exactly four
  GPUs; the peer-access test in `nvlink-preflight.sh` is the gate.
- **sm_90a only** (`TORCH_CUDA_ARCH_LIST=9.0a`). Not for H100 non-a, Blackwell or
  smaller GPUs.
- **Tied to vLLM 0.32.0, torch 2.13.0, CUDA 13.** The three patches in
  `patches/` and the toolchain fixes in `setup/` assume those exact versions.
- **`b2a_r9` is a symlink to `b2a`.** The shipped `native.env` names
  `${DS41H_BUILD}/b2a_r9` while `build_native.sh` writes `b2a`; nothing in the
  tree creates `b2a_r9`. The image creates the symlink rather than editing
  `native.env` (which ships as-is).
- **The first start builds the weight cache.** That is tens of minutes of CPU
  work before the engine starts. The cache is generated output, so it lives under
  `/tmp` and is rebuilt when the container is; the model volume stays read-only
  for inference artifacts.
- **Inactive flags in the shipped configuration may reference kernels not
  included in this tree** (upstream README "Known limits"). The R12 profile is
  the supported path.

## Failure modes this image reports

| Symptom | Cause | Where it is reported |
|---|---|---|
| `OSError [Errno 30]` on a `…/lock` path | A build directory resolved under the read-only image | `runtime_paths.py assert`, before the weight conversion |
| `extension unavailable; keeping stock kernels` | `ds41h_candidates` could not load | Engine log; the image must not report it |
| `keeping stock FlashMLA decode` | `ds41h_sparse_decode` could not load | Engine log; the image must not report it |
| `PermissionError` creating a `/tmp` state directory | An image baked a root-owned entry under `/tmp`, masking the emptyDir | The Dockerfile assertion, at build time |
| `[startup] FATAL: a generated-write location is outside /tmp` | A cache variable resolves into the read-only image | `runtime_paths.py assert`, before the weight conversion |
| `[runtime] FATAL: arg_normalizer failed to parse EXTRA_ARGS` | The operator's Model Server Arguments could not be tokenised | `runtime.sh`, before launch (it must not start with the flags silently dropped) |
| `RuntimeError: Engine core initialization failed` | Any of the above reached `EngineCore` | `vllm serve` log |
