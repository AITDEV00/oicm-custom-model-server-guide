# ds41h R12 build status and agent handover

Updated: **2026-12-09**. Read this file first when resuming work.
Treat the live checks in this file as a timestamped snapshot. Query Kubernetes
again before changing the pod.

## 2026-12-14: accepted V2 and OICM launch note

**The preceding candidates/prose below are historical, not the current accepted
state.** The final promoted artifact is
`r12-moe-source-fix-v2-20261210-cu130-amd64` at
`sha256:71fba2b06a1cc482bd461b7a1ae4e995d0a624ddc6d60249540cdb7ae99d0f3e`.
The artifact was promoted after both CPU/JIT consumers passed, empty
`CUDA_VISIBLE_DEVICES` was scoped only to build JIT, and normal NVIDIA
`NVIDIA_VISIBLE_DEVICES=all` was restored.

The active 4x H200 pod confirms image/model ID and real inference, no container
restarted after the V2 corrected deployment. Deployment selects
`ENG_PM_FUSED=0` for the accepted sequential unfused production MoE compatibility
route; no MoE source was removed, no new pure-CABI engine was used, and both
modes must remain tested by the image gate. `MIRROR=1` and `ENGRAM_MODEL=/data-volume`
are required for the OICM read-only model tree and writable `/tmp` runtime mirror.
No startupProbe or liveness was added to the OICM-deployed pod; standard one-way
readiness detects lifelong serving readiness without terminating legitimate
long first-use initialization. The first-time process launches in-place with
`FPR_WARM=0`, deferring expensive first-use graph/JIT work rather than forking a
separate synthetic warmup.

The **full launch/digest/source/deploy explanation** is now
[OICM-H200-LAUNCH.md](OICM-H200-LAUNCH.md), and retained pod
startup/environment/runtime evidence is pinned to
`ds41h-h200x4-20261214` in the deployment repository. Live OICM parameters are
`MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash` (physical checkpoint path unchanged),
effective context 524288, CPU32, MEM500Gi, SHM256Gi, H200x4, TP1-native coordinated.
No staging examples should be blindly applied for resource shape or loose signal
about baseline 48 CPU / 1400Gi; patch the known current OICM deployment with the
retained authoritative scripts rather than leaving an unmanaged new service.


## 2026-12-10: mandatory upstream MoE source repair (still under test)

The cache corrections described below worked through all 40 layers and four
H200s, but `_preload_moe()` then failed on **every** start. Upstream commit
`6e15689bb52481f5ec4593b400ec679e9e24227a` (R7 cleanup) deleted
`ds41h/kernels/moe_route.cu`, while retaining its consumers. R12 still has
this deletion. Missing this file is a hard failure, not a build-host
exemption:

- Default `ENG_PM_FUSED=1` JITs it through `pm_fused.ext()`.
- `ENG_PM_FUSED=0` is **not** a workaround: `prod_moe().ext()` consumes the
  same two source files. Both branches must be tested in isolated, fresh
  builds to exclude an old `.so` cache false-positive.
- Previous checks treated absence as a `note` and `build-native.sh` allowed
  the targets as `KNOWN_UNBUILDABLE`: an invalid false-success.

The narrow correction in `patches/moe-source/moe_route.cu` is the exact
upstream file from `e251a4f4943a616c6332c925ce47b398a54e073f` on
`origin/pure-cxx`: 569 lines, 29,324 bytes, SHA-256
`edb7fe2ead84e5c04f456fed2b7f7bf5b085d2dedaec850a91045e7e10b24384`.
Only that file enters R12. It retains the earlier host-call bindings behind
an inactive `FPR_PURE_CABI` guard. Kernel arithmetic also has one added macro
`#define SMEM_DEVICE0`, matching its R12 `common.cuh`/`host.cuh` dependencies.
It is NOT byte-identical to R6, and this is NOT the later pure-C++ engine.
Dependencies and both loaders are compared against R12 by
`test_moe_source_restore.py`; its host tests pass.

Current candidate recipe is `Dockerfile.moe-source-fix` with the recovered
base `r12-wcache-restart-fix-cu130-amd64`. Feed the existing protected
registry credentials from the environment. Old runtime-path, cache-race and
Engram byte-layout tests pass on the real base.

Both production-path CPU/JIT builds passed inside the serving base on
2026-12-10: `mpf_pm_fused.so` (3,876,936 bytes) and `eng_ds41h_moe.so`
(3,660,624 bytes), NVCC/C++20 for `sm_90a`, with `ALL_MoE_LOADERS_PASS`.
The full NVCC/import log is retained locally as `moe-source-build-4.log`.
The image has 49 layers, preserving all 42 base diff IDs, and its UID-10000
read-only-root execution tests passed. The final host regression suite and
Python/shell syntax checks also pass. These prove compilation and imports,
not mathematical equivalence or model-quality correctness.

**Rejected first candidate:** `r12-moe-source-fix-20261210-cu130-amd64`, manifest
`sha256:0723d01dc45f8e0e0e39e99fd1ba35a4f3ef007f9b94527eecc7edfc303f84d4`.
It persisted an empty `CUDA_VISIBLE_DEVICES=` from the JIT build into runtime
config. Even though kubelet allocated four valid H200 UUIDs, the legacy runtime
rendered `NVIDIA_VISIBLE_DEVICES=void`: a one-GPU independent probe returned
`cuInit=100`, exactly like the four-GPU serving pod. No MoE JIT was reached.
That CUDA selection change was reverted; do not reuse this tag for serving.

Corrected local candidate: `localhost/oicm/ds41h:r12-moe-source-fix-v2-20261210-cu130-amd64`.
Podman config ID `a85aabd22b23c7191778213825fa6c8816654c177bcd147afaee9290f4935869`.
It retains `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`,
with **no** persisted `CUDA_VISIBLE_DEVICES`. The empty selector is scoped only
to the verification RUN. It has 49 layers and preserves all 42 base diff IDs;
both fresh JIT consumers again passed. A host regression specifically rejects
any empty CUDA selection in an ENV instruction. Publication and a disposable
same-image GPU probe are required before promoting the four-GPU pod. Actual
MoE runtime startup and inference are still **not proven**. The deployment’s
speculative GPU-selection environment overrides have been removed.
The existing image's tmpfs/cache-loss from a Recreate replacement requires
weight-cache reconstruction again and does not imply a kernel regression.

## Resume here: deployed cache/restart correction

- **Applied image:** `r12-wcache-restart-fix-cu130-amd64`.
- **Verified manifest:** `sha256:6f7f75ec5cdb99a3a2b8709e6e3c80bcd5fbdad6225f70ae7c5b23fb9a708054`.
- **Config:** `sha256:02632f39b98a27d987a9b11782d3b2c34736784f7f70767ee4339609830e2ca3`.
- Registry config and all **42 uncompressed layer diff IDs match**.
- Deployment: `j-07894c12-b352-4ccb-a248-023acc041018`, namespace `adeo`.
- Replacement pod at 17:52Z: `j-07894c12-b352-4ccb-a248-023acc041018-85c64849f6-4hlxf`.
- It has four H200 GPUs on `adeo-gpu-03`. Other resources and topology are unchanged.
- Its live writable assertion passed all 35 targets, including one `/dev/shm` Engram exception.
- It is reconstructing `/tmp/ds41h/wcache` after a new pod. Conversion is pending.
- NVLink preflight passed: 72 links; all **12 ordered peer writes/reads verified**.
- Baked UID-10000/read-only-root tests: **all 12 path tests passed**.
- `test_overlay_patches.py` applies the exact cache recipe to a temporary upstream
  copy, checks idempotence, and runs four parallel `attn8_L0_v1` builders. Passed.
- Earlier-overlay full gate gave `59 55 4 0 -> 59 59 0 0`, child `59 59 0 0`.
  All seven required engine loaders, restart reuse and in-place rebuild passed.
- **Exact final image full gate passed:** `final-cache-repair-acceptance.log`
  ends with `all checks passed`. Counts are `59 55 4 0 -> 59 59 0 0`, child
  `59 59 0 0`. All seven engine loaders, restart reuse and rebuild passed.
- Live logs: `cache-repair-h200.log`. NVLink log: `cache-repair-nvlink.log`.
- **EngineCore, `/health`, `/v1/models` and actual inference remain pending.**
  Do not report production readiness yet.

Sections 1 and 1a below preserve the prior failure history. Their old pod status
and digest are not current. The cache and stale-lock defects are later failures
after the old read-only-write corrections; they are not the same root cause.

| Repository | Branch | Pushed revision |
|---|---|---|
| `oicm-custom-model-server-guide` | `oicm-jyao-podman` | `a78caf2`, plus the final validation update after this line |
| `devops-custom-models` | `main` | `edbf85d` |

The image commit includes this handover, the patch-overlay workflow, and the
read-only input correction. The deployment commit pins the immutable digest
below. No other operations-repository changes were committed.

## 1. Current production candidate

| Item | Current value |
|---|---|
| Registry repository | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/ds41h` |
| Tag | `r12-rofix-inputs-20261209-cu130-amd64` |
| **Verified immutable manifest** | **`sha256:a6b3619f46f4e4fb2b33eb3ce327af8d3851e2832b1aa550006b641edc063a90`** |
| Local config/image ID | `sha256:41ff342f39056f8c74baad6e6c5a4b854c5723936383b9dc5418253449aa03f6` |
| Local tag | `localhost/oicm/ds41h:r12-rofix-inputs-20261209-cu130-amd64` |
| Layers | 38; registry config and uncompressed diff IDs match exactly |
| Root filesystem size | 16.74 GiB |
| Base local image | `localhost/oicm/ds41h:r12-engram-fix-cu130-amd64`, image ID `52daa3a5d1c6…` |
| Earlier rejected image | `ds41h:r12-rofix-cu130-amd64`, manifest `0237380b…`; **do not use** |
| Original base image | `ds41h:r12-cu130-amd64`, manifest `fc2fba17…`; retained for rollback |

The **current image has passed the live write-path guard and CUDA probe**.
It is **not yet serving or validated for inference**. Do not call it production-ready.

## 1a. Stop: new failure after initial conversion

Weight conversion completed. Both Engram tables were created and announced
ready in `/dev/shm`: `L1` and `L14`. EngineCore then failed at **17:43:35**:

```text
fpr/engine/engine.py:1189: Wt.load(attn8_L0_v1, Wt.build_attn8)
fpr/tools/wcache.py:171: os.replace(tmp, p)
FileNotFoundError: attn8_L0_v1.pt.tmp601 -> attn8_L0_v1.pt
RuntimeError: Engine core initialization failed.
```

**Cause:** upstream `wcache.py` uses a shared `.tmp{PID}` file for all threads.
Several GPU-rank builders race on the same key. One worker's commit removes
another worker's temporary file. `Wt.entries()` does not prebuild `attn8`.

Pod restart **1** subsequently exposed a stale-lock false failure:

```text
CCACHE_DIR=.../ccache: [Errno 17] File exists: .../lock
HUMMING_TMP_DIR=.../humming/tmp: [Errno 17] File exists: .../lock
```

The probe must never reserve or delete a builder's conventional `lock` file.

Candidate `r12-wcache-restart-fix-cu130-amd64` under local validation:

- `patches/recipes/wcache/` replaces that staging pattern using an auditable
  exact-text image-build patch and public `overlay_patch.py`.
- Each same-process thread gets an exclusive temp path; publication remains
  atomic and cleanup runs on success and error.
- `runtime_paths.py probe` uses an owned temporary write/read file. It never
  calls `os.O_EXCL` on `lock`. Existing `lock` content is regression-tested.
- `test_overlay_patches.py` reconstructs upstream text in temporary storage,
  applies the recipe, and stresses the actual patched `wcache.cached()` function
  with four concurrent `attn8_L0_v1` builds. No production source is modified.

No new image is proven serving until this candidate passes its tests, direct
Harbor push, and fresh H200 engine-load acceptance. Do not roll back to the old
read-only lock issue: these are later startup phases.

## 2. Resume here: live H200 status

Saved after the corrected rollout:

```text
Namespace:  adeo
Deployment: j-07894c12-b352-4ccb-a248-023acc041018
Pod:        j-07894c12-b352-4ccb-a248-023acc041018-78c6bbd697-mtc2c
Node:       adeo-gpu-03
Replicas:   1, strategy Recreate
Resources:  4 H200, TP=1, CPU 32, memory 500 GiB
Shared RAM: /dev/shm memory emptyDir, 256 GiB
Model:      DeepSeek-V4.1-Flash-1017, 476 GiB on a read-only PVC mount
Context:    --max-model-len 524288
Status:     Running, READY=false, restart count 0 at snapshot time
Startup:    converted-weight-cache creation in /tmp/ds41h/wcache
Progress:   59 GiB cache written, /dev/shm empty at 16:35:32Z
Disk:       /tmp /dev/md1p1, approximately 692 GiB free at snapshot time
Live proof: repeated attention and expert-cache `wcache built` messages
```

The real entrypoint output was:

```text
runtime_paths: uid=10000 targets=35 writable=34 exceptions=1 failures=0
[startup] writable assertion passed (...); /dev/shm is a tmpfs mount
[startup] building the converted-weight cache in /tmp/ds41h/wcache ...
```

**Weight conversion is in progress. EngineCore has not yet been accepted.**
`Running` is not readiness. `/health`, `/v1/models`, real inference, CUDA-graph
capture, loader evidence, and Engram population remain acceptance gates.

## 3. Immediate safe commands

```bash
export KUBECONFIG=~/.kube/oicm-alain.conf
export DEP=j-07894c12-b352-4ccb-a248-023acc041018

kubectl -n adeo get deployment "$DEP" -o wide
kubectl -n adeo get pods -l oip/app="$DEP" -o wide
kubectl -n adeo logs deployment/"$DEP" --tail=300
kubectl -n adeo get events --sort-by=.lastTimestamp

# Only while the main container is running:
kubectl -n adeo exec deployment/"$DEP" -- sh -c \
  'du -sh /tmp/ds41h/wcache /dev/shm; cat /sys/fs/cgroup/memory.current; df -h /tmp /dev/shm'
kubectl -n adeo exec deployment/"$DEP" -- \
  python3 /app/runtime_paths.py assert \
  --manifest /tmp/ds41h/tree/ds41h/fpr/build/prebuilt.env \
  --env-file /tmp/ds41h/run/effective-env.txt \
  --allow-root /tmp --allow-exact DS41H_ENGRAM_HOST_DIR=/dev/shm
```

Check the deployment's service and endpoint slice before an HTTP health test.
Use an in-cluster service URL or a port-forward to the running pod. Do not infer
readiness from process state. A successful gate requires all of:

- `curl http://localhost:8080/health` returns HTTP 200 through port-forward.
- `/v1/models` returns the expected served model name.
- A bounded deterministic chat completion returns a numeric correct result.
- Candidate and sparse-decoder optimized kernels are loaded, not stock fallback.
- `route2_ext` and `moe_raw_ext` load from `/tmp/ds41h/tree`.
- Engram tables for layers 1 and 14 are complete and registered.
- A deliberate pod restart reaches healthy inference again.

## 4. Failure playbook

### A. A path says `FAIL ... outside the approved writable roots (/tmp)`

- **Read-only input?** Name its precise semantics in `READ_ONLY_ENV` in
  `runtime_paths.py`. Add a regression test to `test_runtime_paths.py`.
- **Generated output?** Remap it into `/tmp` through the mirrored source/build
  roots or its explicit output variable. Do not add `/app`, `/etc`, `/data-volume`
  or `/srv/ds41h` to `--allow-root`.
- Keep unrecognized generated-write variables rejected. A blanket outside-root
  exception recreates the original defect.

The first deployed rofix rejected nine genuine read-only inputs:

```text
ENGRAM_MODEL=/data-volume
HF_HOME=/app/models/base_model
LORA_DOWNLOAD_PATH=/app/models/loras
MODEL_DOWNLOAD_PATH=/app/models/base_model
NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca.crt
PIP_CERT=/etc/ssl/certs/ca.crt
PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH=/projected-volume-lease-service-account/...
REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca.crt
SSL_CERT_FILE=/etc/ssl/certs/ca.crt
```

The current image classifies exactly those inputs read-only and validates
normal generated-write targets. Its local exact-OICM-entrypoint test passed
32 targets with zero failures and all 12 path tests. Its actual deployment
passed 35 targets with zero failures.

### B. `Read-only file system`, `Errno 30`, `lock`, `ccache`

Inspect `prebuilt.env` **after** `scripts/env.sh` has run. That manifest overrides
the initial writable cache settings. Reuse `runtime_paths.py`; do not maintain a
list of extension names. Keep `CCACHE_DIR=/tmp/ds41h/home/cache/ccache`.

### C. OOM or eviction

- `/dev/shm` is **memory-backed**. Its 256 GiB counts inside the 500 GiB limit.
- `/tmp` is disk-backed and has no ephemeral-storage quota in this deployment.
- Read `/sys/fs/cgroup/memory.current` and `memory.peak`.
- Inspect `kubectl describe pod` for OOMKilled versus ephemeral-storage eviction.
- A converted-weight-cache rebuild happens after a pod replacement. The `/tmp`
  volume is not persistent across pods.
- Engram tables survive a container restart only while the same pod keeps its
  memory-backed `emptyDir`. They do not survive a new pod.

### D. Kernel source absent

`pmf` is intentionally excluded because R12 does not ship `moe_route.cu`.
The shipped switch set reports `pmf` and `pmf8` not required. Do not silently
disable another required prefill path to make a loader test succeed.
Check `build-native.sh` KNOWN_UNBUILDABLE notes and `verify-loaders.py`.

## 5. Local evidence and running processes

Workspace evidence, not a portable path on another machine:

```text
/home/jyao/ADEO/llm/crashlogs/ds41h-r12-rofix-20261209-live/
```

Important files:

- `corrected-startup.log`: continuously captured live pod logs.
- `current.log` and `current-attempt.log`: point-in-time pod log snapshots.
- `input-correction-tests.log`: exact OICM-input startup plus all 12 passed tests.
- `local-acceptance.log` and `local-acceptance/`: complete verification driver
  and its startup, loader, restart, and rebuild results.

The complete corrected-image verification **finished with `all checks passed`**.
It shows patched candidates, sparse decode, all seven required engine loaders,
no stock fallback, successful in-place rebuild and restart reuse. Full
fingerprints: pass 1 `59 55 4 0`, pass 2 `59 59 0 0`, child `59 59 0 0`.
These are artifacts, reused, rebuilt, missing. It does not cover optional
`pmf`; its source is not included by R12 and it is not required by the switches.

**Source-only overlay after `a6b3619f…`:** startup preserves
`MODEL_DOWNLOAD_PATH` after `env.sh`, the driver reads
`verify-oicm-inputs.env` in every role, and its subprocesses always import
`/app/test_runtime_paths.py`. The full `a6b3619f…` image does not carry these
last changes. Its empty-overlay contract passed with UID 10000 and a read-only
root. Candidate `localhost/oicm/ds41h:r12-overlay-next-20261209` passed its
full loader suite with the real OICM-input fixture. It has not been deployed.
No new Harbor digest exists for this candidate. `next-source-acceptance.log`
ends with `all checks passed`; its reuse counts are identical to the deployed
image: first `59 55 4 0`, second `59 59 0 0`, child `59 59 0 0`.

The exact source package used for commit `40a097e` was built as
`localhost/oicm/ds41h:r12-source-handover-20261209`. It then passed **all 12
in-image tests with no skips** as UID 10000 on a read-only root filesystem.
Its result is in `source-handover-unit-tests.log`.

Local logs may contain a `FATAL` line from **expected negative tests**.
Always read the final `all 12 tests passed` result rather than selecting a
single line out of context.

## 6. Extend the image without another full native build

### Default: harness-only overlay

Use `Dockerfile.overlay`. It inherits a preserved base, replaces known harness
files, and does not rebuild the venv or CUDA kernels. The overlay make targets
are in `../Makefile`.

At the repository root:

```bash
cd examples
make build-ds41h-r12-overlay \
  DS41H_BASE=localhost/oicm/ds41h:r12-rofix-inputs-20261209-cu130-amd64 \
  DS41H_PATCH_TAG=r12-next-cu130-amd64
```

From elsewhere, use `make -f examples/Makefile ...` in the repository root.
`DS41H_BASE` may be a full `registry/...@sha256:...` reference. Pin a digest for
another workstation.

### Optional added files

Create a `patches/` directory in this example directory:

```text
patches/
  README.md             # purpose, source, assumptions, rollback
  patch-site/           # optional additional importable Python modules
  files/                # optional immutable read-only payloads
```

The entire optional context is copied to `/opt/ds41h/patches` in the image.
Its `patch-site/` contents become `/opt/ds41h/patch-site`, which is included
on `PYTHONPATH`. Files under the payload's `files/` directory are read-only
inputs. Code that uses them must resolve that path explicitly.
Do not write to read-only Python source directories in production.
Generated files belong in `/tmp` or the named Engram `/dev/shm` location.

For R12 `.cu`/`.cuh` source changes or compiled artifacts, extend an **image
build stage**, not a production startup. Preserve timestamps and executable
bits. Rebuild required artifacts before baking them. Then run the loader suite.

### Validate, publish, deploy

```bash
export MODEL=/path/to/a/minimal/local/config/checkpoint-test
export EXAMPLE=examples/ds41h-podman-r12-cu130-amd64

podman build --no-cache --platform=linux/amd64 \
  -t localhost/oicm/ds41h:r12-next-cu130-amd64 \
  -f "$EXAMPLE/Dockerfile.readonly-fix" "$EXAMPLE"

LOG_DIR=/tmp/ds41h-verify-next \
  "$EXAMPLE/verify-runtime-paths.sh" \
  localhost/oicm/ds41h:r12-next-cu130-amd64 "$MODEL"

# Run all 12 tests inside the image, with adequate /tmp capacity:
podman run --rm --read-only --user 10000:0 --cap-drop=ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,size=1G \
  --entrypoint bash localhost/oicm/ds41h:r12-next-cu130-amd64 \
  -c 'cd /app && python3 test_runtime_paths.py'

make -f examples/Makefile push-ds41h-r12-overlay \
  DS41H_PATCH_TAG=r12-next-cu130-amd64
cat /tmp/ds41h-overlay-manifest-digest.txt
make -f examples/Makefile verify-ds41h-r12-overlay-harbor \
  DS41H_PATCH_TAG=r12-next-cu130-amd64
```

**Push directly over the corporate network. Do not use the MinIO relay by
default.** `deliver-image.sh` remains an optional historical recovery path.

Deploy the printed digest explicitly, not the mutable tag:

```bash
DS41H_DIGEST=sha256:<verified-manifest> bash \
  ../devops-custom-models/deploy/AL_AIN/oicm1101/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh
```

The path above is relative to this example directory. From the shared workspace
root, run the script by its full path. Its current default is the immutable
`a6b3619f…` digest.

The Make `build-ds41h-r12-overlay` target uses the same local alias as the full
build for historical reasons. Set an explicit local image name in a manual build
when publishing several candidates. Never adopt mutable `latest`.

## 7. Source and deployment revision rules

- R12 upstream commit: `9d6c9673ff42b770892dd8f5b29a5611c8bd370e`.
- vLLM `0.32.0`, torch `2.13.0`, CUDA 13.0, GCC 13, sm_90a.
- Four H200s controlled by one process. **TP remains 1.**
- No upstream R12 source edits are present in this overlay.
- The deployment script is the only authorized live deployment change.
- Do not change unrelated model deployments.
- Do not set `STARTUP_SKIP_CUDA_PROBE=1` or `STARTUP_STOP_AFTER=assert` in the
  Deployment. Those are verification-only controls.
- Commit the harness and deployment separately in their own repositories.
- Bind a release to the tested local image ID **and** registry manifest digest.
- Keep the old image digests for rollback. Do not mutate the published tag.

Before committing, preserve the current live Specification and logs. Inspect
both `git status` listings. **Unrelated modified GLM and Kimi scripts in the
operations repository are excluded from this work.**

Await these checks before calling the deployment accepted: Engram registration;
`EngineCore` initialization; `/health`; model metadata; real inference; a
working restart; NVLink peer access. Local optimized loaders have passed.
