# Accepted OICM launch note — DS41H R12 V2 / 4× H200

**Status observed 2026-12-10 and verified again 2026-12-14:** live Al Ain pod in
namespace `adeo` is Ready on `adeo-gpu-03`, **4× H200**, **zero container restarts**.
The model returned the exact public name `deepseek-ai/DeepSeek-V4.1-Flash` and
successfully generated tokens. This is the **final known-good V2 configuration**,
not a proposed candidate or the earlier historical staging YAML.

## Final immutable image and source contract

| Item | Accepted value |
|---|---|
| Image repository | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/ds41h` |
| **Verified immutable manifest** | **`sha256:71fba2b06a1cc482bd461b7a1ae4e995d0a624ddc6d60249540cdb7ae99d0f3e`** |
| Logical tag | `r12-moe-source-fix-v2-20261210-cu130-amd64` |
| Base source | `AITDEV00/ds41h` `R12` peeled commit `9d6c9673ff42b770892dd8f5b29a5611c8bd370e` |
| Source restoration | `patches/moe-source/moe_route.cu`, exact upstream donor `e251a4f4943a616c6332c925ce47b398a54e073f` on `pure-cxx` |
| Restored source SHA-256 | `edb7fe2ead84e5c04f456fed2b7f7bf5b085d2dedaec850a91045e7e10b24384` |
| Local NVIDIA variable contract | `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`; **no persistent blank `CUDA_VISIBLE_DEVICES`** |
| Image build / publication | [Dockerfile.moe-source-fix](Dockerfile.moe-source-fix), [verify-moe-sources.py](verify-moe-sources.py), [verify-loaders.py](verify-loaders.py), [verify-harbor.py](verify-harbor.py), [deliver-image.sh](deliver-image.sh), with pinned base and layer/diff_id verification |

**Build latest accepted V2 only from the known serving base; publish first,
then pin by manifest digest.** The old staging name
`r12-wcache-restart-fix-cu130-amd64` is build ancestry, not enough provenance for
new deployment. Read `BUILD-STATUS.md` for historical rejected candidates.
Use `deliver-image.sh`/`verify-harbor.py` with existing authenticated registry
mechanisms; they must not depend on skipped unbuildable targets or fake
model/PVC fixtures.

The important image fix narrows to missing CUDA source, its two real loaders,
and read-only/harness/package fixes—not an invented whole new native engine.
R7's deletion of `moe_route.cu` broke **both** production branches. It is not
acceptable to mark the `ENG_PM_FUSED=0` loader as unbuildable. The overlay
compiles and imports both `mpf_pm_fused` and `eng_ds41h_moe`, and the host gate
checks actual source content and R12 dependencies. Compilation/import alone is
not numerical proof; actual pod inference acceptance completed separately.

The rejected V1 blanked NVIDIA's CUDA device selector during build and persisted
it to runtime. H200 UUID allocation by Kubernetes **cannot** work after that;
the engine sees zero GPUs before reaching MoE code. V2 scopes blank selection
only to CPU-only JIT verification, then restores ordinary NVIDIA image settings.

## API launch relationship (unchanged native core)

The native stack uses vLLM's **API/server layer 0.32.0**. It is **not stock PyTorch
vLLM TP=4**. Deployment receives GPU resource **`nvidia.com/h200: 4`**, while
`--tensor-parallel-size 1` remains correct because one native `PhysExecutor`
coordinates four devices including owner-rank page allocation and native
collectives. If someone sets TP=4 the launcher fails closed rather than serving
invalid topology.

`startup.sh` finds the model from the PVC path then finds/builds its writable
converted-weight cache and startup environment. Its `exec /app/runtime.sh` and
runtime's `exec bash scripts/serve_fpr.sh` ultimately replace the shell with the
native vLLM API process. **There is no new OICM daemon/controller installed in
the workload; OICM's provided `OIP_WORKLOAD_ACCESS_KEY` stays in existing
platform-managed environment.**

`runtime.sh` reproduces the H200 `deploy/h200/native.env` and `h200_r11_dynk.env`
switches rather than stock host `run_native.sh`. It explicitly exports the
parent's selected settings so a *new* shell won't lose FPR_CONFIG, `NATIVE_SEATS`
and asymmetric `NATIVE_SW` flags. That prevents fallback to a default profile,
wrong API topology or missing production native scheduler.

Selected final process features:

- public `MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash` (existing physical checkpoint
  directory `DeepSeek-V4.1-Flash-1017` does **not** change).
- `--tokenizer-mode`, reasoning/tool parser `deepseek_v41`, the packaged
  `dsml_roundtrip.py` tool plugin.
- async `adapter.phys_scheduler.PhysAsyncScheduler` and
  `adapter.phys_executor.PhysExecutor`; **256 running seats**, 34,048 batch-token
  work budget; `--max-model-len=524288` effective after last-value-wins flag
  normalization. This visible bound includes prompt **plus** completion.
- native FPR config: `STATE_SLOTS=320`, `ENG_AGRS_WS=2`, C1 head/keys/graph
  precreate enabled, **MP/pre-capture deferred to first real request**.
- **`ENG_PM_FUSED=0` selected operational route**; this enables the sequential
  unfused `production_moe` compiler path after a previous fused-mode first-use
  stranding. This is a validated production compatibility recovery, not a claim
  fused kernels universally fail.
- `MIRROR=1` creates writable component/script/cache staging under `/tmp`,
  while immutable embedded checkout can remain read-only.
- `ENG_D13_LONG=1` and `ND_LONG=1` native handling support deep contexts.
  Normal mixed prefill row cap 8192/rank is not the full 512K context pool.
- `FPR_WARM=0` (run `WARM=0`) keeps PID1 semantics rather than forking a
  synthetic warm-up server and delaying Kubernetes health behavior.

## OICM `engram.py` and read-only disk fixes actually required

These changes are **not** merely performance tuning:

1. OICM's checkpoint mount goes to `/data-volume` **read-only** and to
   `/app/models/base_model`. It is external to the image; no model in the OCI
   layers. `MODEL_DOWNLOAD_FOLDER=/data-volume` (name in current workload) points
   at the mounted checkpoint; startup also correctly discovers `/data-volume`.
2. `ENGRAM_MODEL=/data-volume` explicitly points upstream Engram at the actual
   config instead of a non-existent writable mirrored checkpoint path.
3. `MIRROR=1` copies the runtime sources to a writable `/tmp` cache so the
   Engram tokenizer/token-map cache can be written even with image/rootfs/PVC
   read-only. Precompiled `.so` absolute path layout remains valid via runtime
   mapped tree rewriting.
4. Converted checkpoint cache under `/tmp` is **ephemeral**; it is rebuilt when
   a new pod is created. Heavy Engram packed host tables (~195 GiB) live in
   `/dev/shm` and startup's shared page construction is important; `/tmp` model
   caching is not a feature of persistent image storage.
5. `/dev/shm` must be a **256 GiB `emptyDir` medium: Memory** allocation.
   Default 64 MiB shm is unusable. That is charged **inside** the pod's memory
   limit, not extra free memory from the node.
6. Live OICM accepted resources are **32 CPU / 500 GiB host memory / 4× H200 /
   256 GiB `/dev/shm`**, compared to the staging YAML's older 48 CPU / 1400 GiB
   (different baseline temporarily permitted for early comparisons).
   **Do not suggest copying the staging YAML memory to reproduce the live
   accepted deployment.** The accepted controller modifications patch the
   existing OICM **j-… Deployment / ConfigMap**, not a separately onboarded
   unmanaged app.

The authoritative deployment updater is
[`deploy/AL_AIN/oicm1101/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh`](https://github.com/AITDEV00/devops-custom-models/blob/main/deploy/AL_AIN/oicm1101/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh)
in the deployment repo. It pins the exact immutable digest, sets public ID and
existing OICM mount semantics, merges last-value-wins context argument, applies
engine/memory/job configuration while **retaining readiness and no liveness**.

## Build/publication and lifecycle changes completed

| Layer/change | Acceptable OICM behavior after fix |
|---|---|
| Pinned Arm/CPU + CUDA 13 base support | Multi-hour C++/CUDA frontend/native/Engram source and extension toolchain compiles as amd64 content |
| Read-only runtime + `/tmp` mirror/write paths | UID 10000, no root/privilege/rootless build helpers in serving; cache error no longer silently suppressed |
| Cache build per-thread locking/publication | No shared `.tmp<PID>` loss caused by parallel layer build; persistent `lock` files no longer misrecognized and deleted |
| Engram robustness/platform path | Read-only PVC is used directly for checkpoint config; writable tmp tree hosts only generated state/data |
| Required R12 MoE source restore | Exact compatible upstream Δ from `pure-cxx`; both production JIT/compile consumers fail-closed required |
| Regression after image replacement | GPU rendering preserved, no environment-copied hide-GPU; source restore is exact `edb7fe2…` |
| H200 API memory/geometry | Four owner ranks, native FPR AST scheduler/executor—not vLLM TP4; no worker subprocess TP4 |
| Deployment behavior | Existing readiness probe and no liveness keep healthy first start alive; no startupProbe needed on current OICM object |
| Token/cache trace retained | 58 `.so` initial build and first-start converted-cache instrumented; deferred first-use JIT has actual `714.79 s`, no normal benchmark substitution |

Native readiness is **long and one-time work-heavy**. First pod's cold extension
conversion completed at relative second 1852 (~30m52s) with cache in writable
`/tmp`. Graph and first-use compile/route work happened afterward; the accepted
run attained HTTP native readiness about 15m12s and Deployment availability in
the following first-use period. Do not equate native first-start/JIT with normal
request latencies -- see the live evidence's own scope and raw trace.

## Tests/what to run when replacing the working image

- **Before changing pod: do not restart.** `MIRROR` uses /tmp, so **any
  replacement rebuilds converted weight cache**. Preserve the existing pod if
  promotion is only for a doc or audit wheel.
- Host: `python3 test_moe_source_restore.py` requires exact AITDEV00/ds41h clone
  at `/tmp/ds41h-upstream`, checks donor bytes/R12 dependencies and rejects
  placeholders/empty loader classes. This is a fixture/host test, not runtime
  acceptance. Don't replace it by pretending an absent checkout passed.
- Build: `Dockerfile.moe-source-fix` verifies import/final compilation fresh
  for both default `ENG_PM_FUSED=1` and selected `0` branch with NVCC/cu13 and
  CPU-scoped rendering; it then restores `NVIDIA_VISIBLE_DEVICES=all`.
- Publish and verify: don't use a success marker built from source scratch as
  image acceptance; verify Harbor manifest and every layer diff_id through
  `verify-harbor.py` and preserve pod image ID/digest before promotion.
- Controlled promotion: pin by manifest `sha256:71fba2…`, patch current OICM
  config with the authoritative updater (depending on recovery stage), verify
  same public-model ID only, readiness and actual streaming answers including
  usage/reasoning counts. Watch `/v1/models`, `/health` and real
  chat-completions—not `/health` alone.
  Evidence now records its native default paged-token pool derivation separately
  from anything claimed as a live full-512K maximum; exec-config counts ≤256 but
  the native pool's KV token geometry constrains long-context concurrency.

## Exactly why it worked in OICM

**Podman builds and verifies a source-pinned native C++/CUDA image with writable
cache layouts, a complete required MoE source, and no persistent GPU-selector
bug. OICM then supplies its normal generated `j-…` Deployment + namespaced
ConfigMaps + PVC mounts + 4 H200 allocation + API access environment. The
launcher consumes those rather than a discordant host HTTPS/key server setup,
mirrors writable pieces under `/tmp`, starts the native in-place server on plain
HTTP port 8080 for the platform, and lets the existing readiness probe hold off
traffic until the native engine says ready.**

Native C++/CUDA FPR handles all four devices even with TP=1. OICM read-only
checkpoint and runtime access keys are retained; the only public model-name
mapping is deployment config and does not rename physical weights. No external
privileged helper pod, cluster policy weakening, secret baking or a new synthetic
runtime sidecar is a prereq of the accepted service.

The accompanying live evidence folder records exact flags/environment, full
metrics, sanitized native startup/lifecycle, source hashes, and capacity/log
limitations:
[`ds41h-h200x4-20261214`](https://github.com/AITDEV00/devops-custom-models/blob/main/deploy/AL_AIN/oicm1101/llm/deepseek/evidence/ds41h-h200x4-20261214/README.md).
