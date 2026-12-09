# SGLang v1.0.0 CUDA 13.0 OICM image

OICM serving image for SGLang **v1.0.0** on CUDA 13.0. Build once, push to
Harbor, reuse across models. The model arrives at runtime on the OICM PVC.

## Build and publish

```bash
make build-sglang-podman-1.0.0-cu130
make deliver-sglang-podman-1.0.0-cu130     # MinIO relay; preferred
make verify-sglang-podman-1.0.0-cu130-harbor
```

## Delivery to Al Ain Harbor

Target: `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:1.0.0-cu130-amd64`

### Registry hostname

Two names resolve to the same Harbor instance on **10.34.104.99**:

| Host | Notes |
|------|-------|
| `registry.adeoaiengine.ecouncil.ae` | **Use this one.** Every target in `examples/Makefile` uses it, and podman's auth store is keyed to it. |
| `harbor.adeoaiengine.ecouncil.ae` | Alias, same IP. Used by the `devops-custom-models/Makefile` `login` target. Podman has **no** credential stored under this name, so a push here would prompt or fail. |

Both answer `/v2/` with `HTTP 401` unauthenticated, so they are the same
registry, not two. Prefer the `registry.` spelling; it is what the stored
credential and every existing example use.

### Authentication

`custom-images` is a Harbor **system administrator** and can already read and
push `openinnovationai/platform/mlops/...`. The scripts take the credential from
the first source available, and never print or write it:

1. `REG_USER` / `REG_PASS` in the environment.
2. The credential podman already holds for the registry — i.e. after
   `podman login` / `make login`. This is the normal case.

`devops-custom-models/Makefile`'s `login` target runs
`podman login -u custom-images ... harbor.adeoaiengine.ecouncil.ae`. That works,
but it stores the credential under the **`harbor.`** name while the push targets
use **`registry.`**. Because the scripts above key on `registry.`, log in with
the matching name:

```bash
podman login --tls-verify=false -u custom-images registry.adeoaiengine.ecouncil.ae
```

### Routes

Two routes exist. Use the relay.

| Route | Target | When |
|-------|--------|------|
| MinIO relay | `make deliver-sglang-podman-1.0.0-cu130` | Normal publication |
| Direct push | `make push-sglang-podman-1.0.0-cu130` | Recovery only |

**Why the relay.** The image is ~37 GiB (39.5 GB) on disk. `podman push`
re-uploads every layer uncompressed even when Harbor already holds it as gzip —
measured 2.2 MB/s and 0% dedupe, roughly 5 hours cold. The relay splits the work
across three networks that each behave well: dev box → MinIO (~8 MB/s, 64
threads), MinIO → node (~117 MB/s in-cluster), node → Harbor (27 s, containerd
inside the cluster). Because this Dockerfile keeps the two harness files as the
last `COPY` layers, a harness-only edit changes 2 of 75 layers and the relay
moves only the changed blobs.

**Relay prerequisites**, all asserted before anything is touched:

| Requirement | Default |
|---|---|
| Registry auth | podman login for `registry.adeoaiengine.ecouncil.ae`, or `REG_USER`/`REG_PASS` |
| Al Ain kubeconfig | `~/.kube/oicm-alain.conf` (`KUBECONFIG_FILE`) |
| `mc` alias | `adeo-oicm-alain` (`MC_ALIAS`), bucket `oi-deployment-files` |
| Free space under `/tmp` | at least 55 GB |
| Staging node | `adeo-gpu-02`, ~563 GB free |
| Reachability | the Al Ain API must be up on this workstation |

The last row matters: the registry itself is reachable on 10.34.104.99, but
`api.adeoaiengine.ecouncil.ae` resolves to `127.0.0.1` through a hosts-file
entry, and `kubectl` reaches the cluster through a bastion tunnel. If that
tunnel is not running, the relay fails at the staging-pod step. Confirm before
starting:

```bash
KUBECONFIG=~/.kube/oicm-alain.conf kubectl get nodes
```

**Verification is read-only and takes no hardcoded digests.** The v0.5.23
verifier embedded exact config/manifest hashes for one tag. This example's
`verify-harbor.py` reads the expected digests from the *local* podman image and
compares the registry manifest against them, so it works for any tag:

```bash
# manifest + layer digests only (fast)
make verify-sglang-podman-1.0.0-cu130-harbor

# also hash every blob, reading the whole image back (~37 GiB)
make verify-sglang-podman-1.0.0-cu130-harbor ARGS=--check-blobs
```

Sanity check performed 2026-12-08: with the local 1.0.0 image, this verifier
reported `HTTP 404` for tag `1.0.0-cu130-amd64` before the push and, when
pointed at the existing `0.5.23-cu130-amd64` tag, reproduced the config digest
`sha256:ab8fc368...2cf5` that the old hardcoded verifier lists. That confirmed the
hostname, the credential and the comparison all work.

### Published 2026-12-08 (direct push)

`1.0.0-cu130-amd64` was published by a direct `podman push` from the dev box,
not by the MinIO relay. Verified result:

| Field | Value |
|---|---|
| Manifest digest | `sha256:8b431a78d43c7954471c7bb6265a8cef72771fa010e918ef1280aa8d055b3600` |
| Config digest | `sha256:81deea810073c294f2d3805c625bdaaab4d2d93b7016e31c5b15d1ff6253a154` |
| Layers | 75, all `diff_ids` identical to the local image |
| Compressed transfer | ~17.7 GB |
| Throughput | 4.7 MB/s sustained |
| Duration | ~19 min |

```text
PASS: manifest served, Docker-Content-Digest=sha256:8b431a78...3600
PASS: config matches local image
PASS: all 75 layer diff_ids match local image
```

The relay remains the better route for future large pushes (it measured far
higher aggregate throughput), but direct push is proven working and is fine at
this size when the link is idle.

**Note on how layers are compared.** A registry manifest lists *compressed*
blob digests. `podman image inspect` exposes *uncompressed* `RootFS.Layers`
diff_ids. Comparing those two arrays directly always fails, even for a perfect
push. The verifier therefore fetches the registry config blob and compares
`config.rootfs.diff_ids` against the local `RootFS.Layers`. An earlier version
of this script compared the wrong pair and produced a false
`layer digests differ` failure on a correct push.

## File map

| Path | Role |
|------|------|
| `Dockerfile` | Non-root, read-only-rootfs serving image on `lmsysorg/sglang:v1.0.0-cu130` |
| `startup.sh` | OICM entrypoint: model discovery, cache pins, CUDA compat probe, launch |
| `arg_normalizer.py` | Pure-stdlib normalizer for the OICM `EXTRA_ARGS` field |
| `deliver-image.sh` | MinIO relay publisher (`deliver-*` target) |
| `img-staging-pod.yaml` | In-cluster staging pod for the relay (node `adeo-gpu-02`) |
| `verify-harbor.py` | Read-only registry check against the local image |


## What changed from the v0.5.23 example

The harness is version-agnostic in structure. Four things differ for 1.0.0, and
each one is checked in the comments at the point of use.

| Area | v0.5.23 | v1.0.0 |
|------|---------|--------|
| Entrypoint | `python3 -m sglang.launch_server` (LLM) / `sglang serve` (diffusion) | `sglang serve --model-type=<llm\|diffusion>` for both |
| Backend routing | Manifest-name branch in `startup.sh` | `MODEL_CLASS` env → `--model-type`, explicit, no sniffing |
| Diffusion `--enable-metrics` | Rejected by the diffusion argparser | Accepted; both backends take the flag |
| Diffusion `--served-model-name` | Not accepted | Accepted; sent together with `--model-id` |
| Legacy SMG gRPC | `--smg-grpc-mode` + `srt/entrypoints/grpc_server.py` present | Removed upstream. Not used here |
| Cache wiring | Each cache var set by hand | `redirect_third_party_caches()` at `import sglang`, `setdefault` so pins still win |

`python3 -m sglang.launch_server` still runs on 1.0.0, but it prints a
`UserWarning` on every boot. This image uses `sglang serve` to keep logs clean.

## Environment variables the harness reads

| Variable | Default | Purpose |
|----------|---------|---------|
| `INIT_CONTAINER_USE_PVC` | unset | `True` → model base is `/pvc-home` (OICM init container) |
| `USE_DATA_VOLUME` | unset | `True` → model base is `/data-volume` |
| `PVC_PATH` | `/pvc-home` or `/data-volume` | Override the model base path |
| `MODEL_DOWNLOAD_FOLDER` | auto-discovered | Exact model root. Set this to skip the manifest crawl |
| `MODEL_CLASS` | auto | `llm` or `diffusion`. **Required** for native diffusion pipelines with no `model_index.json` |
| `MODEL_ID` | unset | OICM-visible model name → `--served-model-name` (+ `--model-id` for diffusion) |
| `NUM_GPUS` | 1 | Auto-injects `--tp-size` (llm) or `--num-gpus` (diffusion) |
| `EXTRA_ARGS` / `SGLANG_EXTRA_ARGS` | empty | Operator flags; normalized then appended last (last wins) |
| `DIFFUSION_OUTPUT_PATH` | `/tmp/sglang/outputs` | Writable output dir for the diffusion server |
| `DEBUG_DUMP` | `0` | `1` → full env/GPU/disk/version dump before exec |

The harness never overrides a parallelism flag you set yourself. If any of
`--tp-size`, `--dp-size`, `--pp-size`, `--ep-size`, `--num-gpus`, `--sp-degree`,
`--ulysses-degree`, `--ring-degree`, `--cfg-parallel-size`, `--attn-cp-size` or
`--dcp-size` appears in `EXTRA_ARGS`, auto-injection is skipped so a TP × DP
allocation that the node cannot satisfy is never created.

## Runtime contract

* Runs as **uid 10000 / gid 0**. The root filesystem is **read-only**; only
  `/tmp` is writable, so every cache is pinned there.
* Listens on **`:8080`**. Both backends serve `/health`, which is what the k8s
  liveness and readiness probes call.
* **CUDA forward compatibility is decided at runtime.** The image ships CUDA
  13.0.3. `startup.sh` probes the host driver with `libcuda` and prepends
  `/usr/local/cuda/compat` only when the node driver is older than the image
  CUDA. Forcing compat on a new-enough node loads an older user-mode `libcuda`
  than the kernel module and produces CUDA error 803.
* **Air-gapped.** `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are defaulted
  so nothing blocks on the Hub at startup.

## Base tag choice

Docker Hub publishes two cu130 tags for 1.0.0:

| Tag | Size (amd64) | Contents |
|-----|--------------|----------|
| `v1.0.0-cu130` | 15.0 GiB | `BUILD_TYPE=all`, diffusion extras included |
| `v1.0.0-cu130-runtime` | 13.7 GiB | Slimmer runtime variant |

The Dockerfile pins `v1.0.0-cu130` so this image has the same capabilities as
the v0.5.23 example. Switch the `FROM` line to `-runtime` only after you confirm
your models need no build tooling.

## Verification performed

Run against the v1.0.0 source tree, not assumed from v0.5.x:

```text
Flags verified present in 1.0.0
  --enable-metrics            srt/arg_groups/fields/observability.py:72
                              multimodal_gen/.../server_args.py:3170
  --served-model-name         srt/arg_groups/fields/serving.py:163
                              multimodal_gen/.../server_args.py:2357
  --model-id                  multimodal_gen/.../server_args.py:2346
  --output-path               multimodal_gen/.../server_args.py:3195
  --tp-size                   srt/arg_groups/fields/parallel.py:49
  --num-gpus                  multimodal_gen/.../server_args.py:2469
  --model-type                sglang/cli/serve.py (_extract_model_type_override)

JSON-valued flags still present
  --json-model-override-args  --model-loader-extra-config
  --kv-events-config          --preferred-sampling-params

Removed in 1.0.0 (not referenced by this harness)
  --smg-grpc-mode, srt/entrypoints/grpc_server.py

Environment variables verified present in 1.0.0
  SGLANG_CACHE_DIR            srt/environ.py:1558
  SGLANG_DG_CACHE_DIR         srt/environ.py:1546
  PROMETHEUS_MULTIPROC_DIR    srt/entrypoints/server_utils.py:43
                              multimodal_gen/.../metrics.py:20
                              srt/rust_server/config.py:421
```

`startup.sh` passes `bash -n`. `arg_normalizer.py` passes `ast.parse` and a
functional test:

```text
EXTRA_ARGS='--tp-size 8 --mem-fraction-static=0.85 --json-model-override-args={"a":1}'
  -> --tp-size=8 --mem-fraction-static=0.85 --json-model-override-args={"a":1}
```

Launch argv was exercised with a stubbed `sglang` binary and a stubbed CUDA
probe. Confirmed paths:

| Case | Emitted but last three args |
|------|------------------------------|
| LLM, `NUM_GPUS=8`, `MODEL_ID` | `--served-model-name=<id> --tp-size=8 <extra>` |
| Diffusion via `model_index.json`, `NUM_GPUS=4` | `--model-id=<id> --served-model-name=<id> --num-gpus=4` |
| MIG slice, LLM | `--tp-size=1` |
| `MODEL_CLASS=diffusion` on a `config.json` model | `--num-gpus=<n>` |
| `EXTRA_ARGS='--dp-size 2'`, `NUM_GPUS=8` | `--dp-size=2` only (no `--tp-size`) |
| Native diffusion, no manifest, `MODEL_CLASS=diffusion` | `--model-id=… --served-model-name=… --num-gpus=2` |
| `MODEL_CLASS=bogus` | FATAL before exec |

### Build and in-image verification (performed 2026-12-07)

The image was built on this workstation from `docker.io/lmsysorg/sglang:v1.0.0-cu130`.

```text
podman build --platform=linux/amd64 -t oicm/sglang:1.0.0-cu130-amd64 …   SUCCESS
  sglang.__version__                      -> 1.0.0
  sglang serve --model-type llm --help    -> ok (210 KB help)
  sglang serve --model-type diffusion --help -> ok (59 KB help)
  bash -n /app/startup.sh                 -> ok
```

Every flag the harness emits was checked against the in-image argparse surface:

| Flag | llm backend | diffusion backend |
|------|-------------|-------------------|
| `--host`, `--port`, `--model-path` | present | present |
| `--enable-metrics` | present | **present** (new in 1.0.0) |
| `--served-model-name` | present | **present** (new in 1.0.0) |
| `--tp-size` | present | — |
| `--model-id`, `--output-path`, `--num-gpus` | — | present |
| `--model-type` | dispatcher flag, stripped before backend parsing (shown by `sglang serve --help`) | same |

Both complete argv sets were then fed to the real binary. Each parsed every
argument and failed only at the next stage, which proves the flag surface:

* LLM argv → `RuntimeError: No accelerator available` (no GPU on this host).
* Diffusion argv → `ValueError: model_index.json does not contain
  _diffusers_version` (the test manifest was a stub).

The real `ENTRYPOINT` was also run under `--read-only` with `/tmp` on tmpfs, a
PVC-mounted model, and `INIT_CONTAINER_USE_PVC=True`. Model discovery, cache
pinning, and the CUDA probe all ran. On this GPU-less host the harness correctly
reports `CUDA is usable but no GPU is visible to this pod (rc=100); check the
accelerator allocation`.

No GPU, no cluster and no registry were touched during the build and flag
verification above. The image has **not** been pushed to Harbor and **not**
been deployed. Run `deliver-sglang-podman-1.0.0-cu130` to publish it, then
`verify-sglang-podman-1.0.0-cu130-harbor` to confirm, then validate on a GPU
node before production use.

## Model-class routing rules

`MODEL_CLASS` wins when set. Otherwise the harness decides from the manifest it
found:

| Manifest found | Class | Parallelism flag |
|----------------|-------|------------------|
| `model_index.json` | diffusion | `--num-gpus` |
| `config.json` | llm | `--tp-size` |
| `params.json` | llm | `--tp-size` |
| none, `MODEL_CLASS` set | operator value | follows the class |
| none, no `MODEL_CLASS` | FATAL | — |

Speculative decoding warning: a draft model is a separate directory with its own
`config.json`. When the target and draft models share a PVC tree at the same
depth, the manifest crawl can select the wrong one. Set
`MODEL_DOWNLOAD_FOLDER` explicitly for EAGLE/MTP deployments so discovery is
bypassed.
