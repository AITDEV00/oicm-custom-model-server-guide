# Karpo Decision 31B FP8 on H200 — OICM serving image

Native `karpo_decision.serve.server` image for
`MachinePulseAI/karpo-decision-31B-FP8` on Hopper/H200 (SM90), wrapped in the
standard OICM contract: port `8080`, UID `10000`, read-only root filesystem,
model from `$PVC_PATH`/DataVolume, `/health` probe, and `MODEL_ID`.

## Contents

- **Base:** `pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime`, digest pinned.
- **Karpo source:** `machinepulse-ai/karpo-decision` at
  `12e2e686cd67b9a0a7028b342134c10ea885408a`, verified at build time.
- **Deps:** the exact serving pins from upstream `deploy/31b/Dockerfile`
  (`transformers==5.21.0`, `accelerate==1.15.0`, etc.); `gcc`/`libc6-dev` for
  Triton JIT and `nginx` as the OICM HTTP edge.
- **Harness:** `startup.sh` discovers the checkpoint from the DataVolume,
  starts nginx on `$PORT` (default `8080`) and runs `torchrun` + native server
  on loopback `$INTERNAL_PORT` (default `18440`). `KARPO_SERVE_MODE=batch`
  switches the backend to the baked adapted `batch_serve.py` dynamic
  BatchRunner; `KARPO_SERVE_MODE=native` remains the default.
- **Baked BatchRunner:** `batch_serve.py` adapts `karpo-accelerate`'s
  cross-request batching policy to the pinned Karpo `12e2e68` server and is
  controlled by `KARPO_BATCH_REQUESTS`, `KARPO_BATCH_TOKENS` and
  `KARPO_BATCH_WAIT_MS`.
- **No weights** are baked into the image.

## H200 serving defaults

The published 31B checkpoint is **pre-quantized FP8**. Do not pass upstream's
`deploy/31b` default `--fp8` (the pre-quantized path refuses it), and do not
pass `--triton-attention` on H200 (SM120-only). The image therefore ships
`EXTRA_ARGS=""`.

`--graphs` is opt-in (`EXTRA_ARGS="--graphs"`); it accelerates single-question,
text-only requests up to the capture limit and falls back to non-graph passes
for other request shapes.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `karpo-decision-31b` | OICM model id; passed to server `--name` |
| `PVC_PATH` | `/data-volume` | Checkpoint volume path |
| `USE_DATA_VOLUME` / `INIT_CONTAINER_USE_PVC` | unset | Match OICM volume conventions |
| `MODEL_DOWNLOAD_FOLDER` | unset | Optional explicit checkpoint directory |
| `EXTRA_ARGS` | empty | Model Server Arguments (e.g. `--graphs`) |
| `MAX_LENGTH` | `32768` | Server `--max-length` |
| `PORT` / `INTERNAL_PORT` | `8080` / `18440` | nginx public port / backend port |
| `PROXY_READ_TIMEOUT` | `65` | nginx proxy read timeout, seconds |
| `KARPO_NPROC` | `1` | `torchrun --nproc_per_node` (match allocated GPUs) |
| `KARPO_SERVE_MODE` | `native` | Backend mode: `native` or `batch` |
| `KARPO_BATCH_REQUESTS` | `16` | Batch mode: max requests packed per forward |
| `KARPO_BATCH_TOKENS` | `8192` | Batch mode: max tokens per packed forward (capped at 32768) |
| `KARPO_BATCH_WAIT_MS` | `5` | Batch mode: request collection window, milliseconds |
| `MASTER_PORT` | `29500` | torchrun master port |
| `KARPO_MAX_REQUEST_TOKENS` | upstream 120000 | Server request token limit |
| `KARPO_MAX_REQUEST_IMAGES` | upstream 64 | Server request image limit |

Runtime caches (`HF_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`,
`TORCH_HOME`, `CUDA_CACHE_PATH`, `XDG_CACHE_HOME`) are redirected under `/tmp`
and HF/Transformers are forced offline. A driver probe uses bundled CUDA
forward-compat libraries only when the host driver is older than the image's
CUDA 13.0.

## Build and verify

The base image must already be present locally because the build uses
`--pull=never` after digest pinning:

```bash
skopeo inspect --raw docker://docker.io/pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime \
  > /tmp/base-manifest.json   # digest recorded in Dockerfile
podman pull --platform linux/amd64 \
  docker.io/pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44
cd oicm-custom-model-server-guide/examples
make build-karpo-decision-31b-h200
make verify-karpo-decision-31b-h200
```

`verify-karpo-decision-31b-h200` runs offline as UID `10000` with a read-only
root and checks imports/versions, the server CLI, startup syntax + checkpoint
discovery, non-root `nginx -t`, UID, and that no model weights are baked in.

## Publish to Al Ain Harbor

First publication uses the OCI-directory MinIO relay (not direct `podman push`,
which is measured slow and re-uploads layers). The script recreates a stale
`pause-push/img-staging` pod if it is not `Running`, mirrors only missing blobs,
imports on `adeo-gpu-02`, pushes with host `ctr`, and verifies the config digest.
`REG_USER`/`REG_PASS` must come from the existing protected credential store;
the script does not print them.

```bash
cd oicm-custom-model-server-guide/examples
make deliver-karpo-decision-31b-h200-oci
make verify-karpo-decision-31b-h200-harbor ARGS=--check-blobs
```

Target (native):
`registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64`.

### Baked BatchRunner tag

The updated recipe also publishes a new immutable tag without overwriting the
native tag:

```bash
cd oicm-custom-model-server-guide/examples
make build-karpo-decision-31b-h200-batch
make verify-karpo-decision-31b-h200-batch
make deliver-karpo-decision-31b-h200-batch
make verify-karpo-decision-31b-h200-batch-harbor ARGS=--check-blobs
```

Target (batch):
`registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64-batch`.

## OICM contract notes

- `/health` on `8080` proxies to the native `/healthz`; `/v1/systemone` is
  proxied byte-verbatim with `Server-Timing` preserved.
- nginx keeps a persistent upstream keepalive pool (`keepalive 64`,
  `Connection ""`); the upstream template's per-request `Connection "close"`
  measured ~28 ms extra latency at c1 (~95 ms/10.5 req/s vs ~64 ms/15 req/s).
- nginx buffers request bodies so chunked POSTs become `Content-Length` for
  the native server, with a 32 MiB body limit.
- `startup.sh` accepts checkpoints either directly under `/data-volume` or in
  a subdirectory such as `MachinePulseAI/karpo-decision-31B-FP8` by scanning
  for `decision_config.json` (shallowest match).
