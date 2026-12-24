# Custom Model Server Examples

## Prerequisites

- `make` or `cmake`
- `docker` runtime
- internet connection


## Build Custom vLLM Model Server

```bash 
make build-vllm
```


## Build Custom SGLang Model Server

```bash 
make build-sglang
```


## Build Custom SGLang-Omni Model Server

SGLang-Omni is a **separate product** from SGLang: it serves omni-modality
pipelines (TTS / ASR / audio-vision) with `sgl-omni serve`, its own CLI, and
dotted per-stage flags. See
[`SGLang-podman-omni-dev-cu130-amd64/`](SGLang-podman-omni-dev-cu130-amd64/README.md)
for the image and its OICM configuration.

```bash
make build-sglang-podman-omni-dev
make push-sglang-podman-omni-dev
```

## Build Custom NVIDIA NIM ASR Model Server (Nemotron Transcribe)

Vendor image `nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0` is wrapped by a
small streaming OICM edge. It listens on `:8080` (OICM contract), aliases
`/health`, streams model-name mapping without buffering audio or engine
responses, and forwards everything else to the native NIM on a loopback port.
A live 768-way burst passed 768/768 distinct audio requests with no tracebacks
or restarts. Add `--max-num-seqs`,
`--kv-cache-memory-bytes`, `--tensor-parallel-size` etc. via `EXTRA_ARGS`;
`MODEL_ID` is the OICM-visible identifier, NOT the native NIM checkpoint path
(repeated backend `--model-dir`, `--served-model-name`, `--host`, `--port`
and `--internal-port` are rejected by the launcher — they are NIM-owned).

Vendor model-loading semantics are preserved: **the NIM workspace is a full,
profile-matched, materialized artifact** (NVIDIA `prepare_cached_workspace`
validation), not a raw HuggingFace shard directory. Place the workspace on a
PVC as `nim-workspace/checkpoint/checksums.blake3` (plus the full tree) and
mount it read-only. The image runs `USER 10000:10000` on a read-only root fs;
`/tmp` is the only writable area (cache/journals/NIM tmpfs).

```bash
make build-nim-podman-nemotron-transcribe-1.0.0
make validate-nim-nemotron-transcribe   # offline unit tests + cap-drop preflight
```

See [`NIM-podman-nemotron-transcribe-1.0.0-amd64/README.md`](NIM-podman-nemotron-transcribe-1.0.0-amd64/README.md)
for PVC layout, FP8/H200 workspace preparation, and the explicit GPU
validation status. The H200 path is the intended target; B300 (`nvfp4`) is
possible but not the validated profile at this time. Container/model
redistribution licenses are independent of this OICM adapter work.

## Versioned SGLang examples

Each named version/variation is documented in its own directory. In particular,
[v1.0.0 CUDA 13.0](SGLang-podman-v1.0.0-cu130-amd64/README.md) is the current
release example. It keeps the same three-file harness as v0.5.23 and changes two
things for 1.x: the base becomes `lmsysorg/sglang:v1.0.0-cu130`, and `startup.sh`
launches through `sglang serve --model-type=<llm|diffusion>` instead of two
separate entrypoints. Its README records the verified flag and env-var table,
the base-tag choice between `-cu130` and `-cu130-runtime`, and the offline
verification that was run before any build.

[v0.5.23 CUDA 13.0](SGLang-podman-v0.5.23-cu130-amd64/README.md) separates
non-root image build files (`Dockerfile`, `startup.sh`, `arg_normalizer.py`)
from relay helpers under `scripts/` and declarative private-cluster configs.
Its raw transfer archive, upload logs and Python caches stay local and ignored.
The optional `.dockerignore` here applies only to builds that use the entire
`examples/` tree. Named version builds pass a single image's directory as their
context and retain their normal three input files; inspect each image's own
`Dockerfile` for extra archived patches or assets it intentionally includes.

```bash
# Run from this examples directory.
make build-sglang-podman-1.0.0-cu130
make -n verify-sglang-podman-1.0.0-cu130

# Previous release, still supported.
make build-sglang-podman-0.5.23-cu130
make -n verify-sglang-podman-0.5.23-cu130
```

Use `-n` for a dry-run; make without `-n` calls the corresponding image or
transfer workflow. Registry verification stays read-only and no model workload
is changed by the published SGLang relay documentation.

## k2moe FP8 vLLM image (H200 / CUDA 13)

[`k2moe-h200-fp8/`](k2moe-h200-fp8/README.md) holds the sources for an Enroot
squashfs image serving the block-FP8 `k2moe375B` checkpoint on one 8x H200 node
from `vllm/vllm-openai:v0.33.0`. It carries a reviewable vLLM patch set
(`patches/vllm/*` with diffs), a bundled `serve.sh` tuned for FP8 expert
parallelism, and unit tests that run without a GPU.

Only sources are tracked. The 7.53 GB `.sqsh` artifact lives on Hugging Face and
is verified against the tracked `SHA256SUMS`; there is no `.sqsh` in the repo.

## Nemotron Transcribe NIM Kubernetes starter

[`nemotron-nim-kubernetes/`](nemotron-nim-kubernetes/README.md) is a kustomize
scaffold (Dockerfile, base and persistent overlays, inspection scripts) for
running the vendor `nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0` image under
the OICM non-root contract (`10000:10000`, read-only root, writable `/tmp`).

It is an explicitly **unvalidated starting point**: NVIDIA documents this image
as `1000:1000`, and the `NIM_WRITABLE_ROOT` variable is documented for a
different product. Complements the streaming OICM adapter in
[`NIM-podman-nemotron-transcribe-1.0.0-amd64/`](NIM-podman-nemotron-transcribe-1.0.0-amd64/README.md).

## Flide 0.2.5 OICM image (H200 / CUDA 13 / System One)

[`Flide-podman-0.2.5-cu130-amd64/`](Flide-podman-0.2.5-cu130-amd64/README.md)
is the generic Flide 0.2.5 System One serving image for OICM. It runs as
UID 10000 on port 8080, resolves the model from `$PVC_PATH` (or
`MODEL_DOWNLOAD_FOLDER`), maps `MODEL_ID` to `--name`, and auto-detects stored
compressed-tensors FP8 so `vllm-sr/d3-turbo-FP8` is served with `--quantize fp8`
on H200. The Dockerfile is layered for fast rebuilds and Harbor re-delivery:
stable OS/user setup, torch/torchvision, flide/transformers, and smoke checks are
separate cached layers, and the harness files are the last COPY layers. See its
[`OICM-H200-LAUNCH.md`](Flide-podman-0.2.5-cu130-amd64/OICM-H200-LAUNCH.md)
for the 1× H200 deployment and verification runbook.

```bash
# Run from this examples directory.
make build-flide-podman-0.2.5-cu130
make verify-flide-podman-0.2.5-cu130
make deliver-flide-podman-0.2.5-cu130
make verify-flide-podman-0.2.5-cu130-harbor
```

Onboarding catalog entry: [`../onboarding/flide-0.2.5/`](../onboarding/flide-0.2.5/README.md).

## SGLang GLM-5.4 OICM image (B300 / CUDA 13.4)

[`SGLang-podman-glm-5.4-cu134-amd64/`](SGLang-podman-glm-5.4-cu134-amd64/README.md)
wraps the upstream `lmsysorg/sglang:glm-5.4` day-0 image in the OICM harness.
The base is pinned by amd64 digest and carries the GLM-5.4 Blackwell Ultra
kernels (CUDA 13.4.1, FlashInfer 0.7.8); the Dockerfile adds only the uid-10000
runtime user, port 8080, and the `startup.sh` / `arg_normalizer.py` harness.
Weights stay on the OICM PVC.

```bash
# Run from this examples directory.
make build-sglang-podman-glm-5.4
make verify-sglang-podman-glm-5.4
make deliver-sglang-podman-glm-5.4
make verify-sglang-podman-glm-5.4-harbor
```

Onboarding catalog entry: [`../onboarding/sglang-glm-5.4/`](../onboarding/sglang-glm-5.4/README.md).

## Getting Help

```bash 
make help 

# OR 

make
```