# Flide 0.2.5 CUDA 13.0 OICM image

OICM-compliant serving image for the **Flide 0.2.5** System One inference
server, built for Al Ain H200 nodes (CUDA 13.0 / driver 580, compute capability
9.0, amd64). The image is generic: the model is mounted on the OICM PVC at
runtime, and the startup harness resolves it, selects stored FP8 automatically,
and serves on the OICM contract port 8080.

Primary target for the first release: **`vllm-sr/d3-turbo-FP8`** (compressed-
tensors FP8 W8A8, 31.9 GB) on a single H200 (143.8 GB VRAM, `tp=1`).

## Pinned runtime

| Component | Version | Notes |
|---|---|---|
| Flide | `0.2.5` | PyPI wheel with prebuilt `sm90` kernel bundles |
| Python / base | `3.12-slim-bookworm` | Matches upstream Flide Dockerfile |
| PyTorch | `2.14.1+cu130` | CUDA 13.0 wheels; satisfies Flide `torch>=2.14,<2.16` |
| torchvision | `0.29.1+cu130` | Image preprocessing support |
| transformers | `5.17.0` | Matches `vllm-sr/d3-turbo-FP8` model card |
| Triton | Bundled with PyTorch | Flide requires 3.8/3.9; build logs print the resolved version |

The build uses `python:3.12-slim-bookworm` with PyTorch cu130 wheels (matching
the upstream Flide Dockerfile). If a node ever lacks driver/libcuda injection,
switch only the `FROM` line to an `nvidia/cuda:13.0.x-runtime` base and rebuild.

## OICM contract

| Requirement | Implementation |
|---|---|
| Port | `8080` (`--host=0.0.0.0 --port=8080` appended last in `startup.sh`) |
| User | Numeric `USER 10000`, GID 0, root account locked |
| Model path | Resolves `$PVC_PATH` with `INIT_CONTAINER_USE_PVC` / `USE_DATA_VOLUME`; scans for shallowest `config.json` (depth ≤10); optional `MODEL_DOWNLOAD_FOLDER` override |
| Served name | `MODEL_ID` → `--name` (omitted if unset so Flide derives it from `--model`) |
| Health | `/health` (Flide returns 200 ready, 503 while loading) |
| API | `/v1/models`, `/v1/systemone`, `/stats` (no `/metrics`) |
| Read-only rootfs | All caches under `/tmp`: `HOME`, `HF_HOME`, `TRITON_CACHE_DIR`, `FLIDE_CACHE`, `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR` |
| Operator args | `EXTRA_ARGS` / `FLIDE_EXTRA_ARGS` normalized by `/app/arg_normalizer.py` (supports `=`, space, quoted, and JSON forms; last-wins dedupe) |
| Entry point | `/app/startup.sh` (execs `flide serve` as PID 1) |

## FP8 / d3-turbo handling

- Flide 0.2.5 accepts stored FP8 checkpoints only when `--quantize fp8` is
  passed; for compressed-tensors FP8 (`vllm-sr/d3-turbo-FP8`, `format:
  float-quantized`, 8-bit weights) `Qwen35.load` does not auto-enable it.
- `startup.sh` checks for explicit `--quantize` in `EXTRA_ARGS`, then
  `FLIDE_QUANTIZE`, then auto-detects stored FP8 from `config.json` (including
  nested `text_config.quantization_config`) and injects `--quantize=fp8`.
  BF16 checkpoints are left in native dtype unless the operator opts in.
- For `d3-turbo-FP8` the OICM deployment should set `EXTRA_ARGS="--quantize=fp8"`
  explicitly (belt-and-braces; startup logs the final argv).
- Known limitation from the Flide 0.2.5 assessment: with `--quantize fp8`,
  Flide also online-quantizes `in_proj_qkv/z` even though the published FP8
  checkpoint keeps them BF16; small answer divergence from the reference
  checkpoint is possible. Flide 0.2.5 has no NVFP4/W4A8/W4A16 support, and H200
  (Hopper cc 9.0) cannot execute NVFP4/W4A4 anyway.
- Optional escape hatch: pass `--no-cuda-graphs` in `EXTRA_ARGS` if graph
  capture causes issues; `--tp` defaults to 1 and fits comfortably on one H200.

## Runtime environment variables

| Variable | Meaning |
|---|---|
| `PVC_PATH` | OICM model volume path (with `USE_DATA_VOLUME`/`INIT_CONTAINER_USE_PVC`) |
| `MODEL_DOWNLOAD_FOLDER` | Explicit model directory override (must contain `config.json`) |
| `MODEL_ID` | Model name reported by `/v1/models`; mapped to `--name` |
| `FLIDE_QUANTIZE` | Optional `fp8` or `int8`; overrides auto-detection |
| `EXTRA_ARGS` / `FLIDE_EXTRA_ARGS` | Operator arguments, normalized via `arg_normalizer.py` |
| `HF_HUB_OFFLINE` | Defaults to `1` (model should be on PVC; override to `0` for Hub fallback) |
| `FLIDE_SKIP_GPU_CHECK` | `1` only for offline smoke tests; skips the CUDA probe |
| `FLIDE_DRY_RUN` | `1` for offline tests: print the final `flide serve` argv and exit before launching |

## Build and offline verification

The image build needs no GPU:

```bash
cd examples
make build-flide-podman-0.2.5-cu130
make verify-flide-podman-0.2.5-cu130
```

`verify-flide-podman-0.2.5-cu130` checks package versions/imports, `pip check`,
`flide serve --help`, `bash -n /app/startup.sh`, the arg normalizer, and the
image's `User=10000` / `ExposedPorts=8080/tcp` / entrypoint contract.

### Rebuild and push performance (layer-cache design)

The Dockerfile is ordered for fast incremental rebuilds and fast Harbor
re-delivery:

1. **Minimal context**: `.dockerignore` sends only `Dockerfile`,
   `arg_normalizer.py`, and `startup.sh` to podman. Editing this README, the
   runbook, or delivery helpers never invalidates image layers.
2. **Stable setup first**: build `ENV`, apt (`findutils`, `libgomp1`), and the
   UID 10000 user creation are early layers and rarely change.
3. **Separate dependency layers**: `torch/torchvision` (`2.14.1+cu130` /
   `0.29.1+cu130`) is installed in its own large layer; `flide==0.2.5` and
   `transformers==5.17.0` are installed in a separate smaller layer; `pip check`
   + import smoke test is another small layer. Changing Flide/transformers or
   the harness never rebuilds the PyTorch layer.
4. **Harness copies last**: `arg_normalizer.py` then `startup.sh` are the final
   `COPY` layers (both mode 0755, no chmod layer). A `startup.sh`-only edit
   rebuilds just one tiny top layer.
5. **Fast push**: `podman build --pull=missing` reuses the local base and cache.
   The MinIO relay (`deliver-image.sh`) is content-addressed and resumable, so a
   harness-only rebuild uploads/imports only the new tiny top layer(s); the
   multi-GB CUDA/torch/Flide layers are skipped because their blobs are already
   delivered. A no-change rebuild should report all cached steps.

## Delivery to Al Ain Harbor

Target:

```
registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64
```

Use the MinIO relay for publication (resumable, layer-deduplicated, much faster
than direct push from the dev box):

```bash
cd examples
make deliver-flide-podman-0.2.5-cu130
make verify-flide-podman-0.2.5-cu130-harbor
# Full readback (downloads and hashes every blob):
make verify-flide-podman-0.2.5-cu130-harbor ARGS=--check-blobs
```

Relay prerequisites: `mc` alias `adeo-oicm-alain`, kubeconfig
`$HOME/.kube/oicm-alain.conf` (writable cluster access for the
`pause-push/img-staging` pod on `adeo-gpu-02`), podman login for
`registry.adeoaiengine.ecouncil.ae` (or `REG_USER`/`REG_PASS`), and enough free
disk locally and on the staging node. Direct push is a recovery-only fallback:

```bash
make push-flide-podman-0.2.5-cu130
```

Published digests are recorded in `OICM-H200-LAUNCH.md` after delivery.

Measured layer/delivery behavior (2026-12-21):

- No-change rebuild: `make build-flide-podman-0.2.5-cu130` completed in
  **7 seconds** with all 20 build steps reporting `Using cache`.
- First delivery (MinIO relay): 13 blobs / 3023.67 MiB transferred to MinIO in
  **68 s** (45.0 MiB/s); Harbor manifest `sha256:8f11e593…`, config
  `sha256:67c428eb…`, 11 layers / 2.97 GiB compressed (local image 5.47 GiB).
- No-change re-delivery (MinIO relay): **0 B** transferred to MinIO; full
  end-to-end relay (podman save, node import/push, digest verify) completed in
  ~1 min 6 s.
- Direct push from the office network (`make push-flide-podman-0.2.5-cu130`)
  completed in **4.9 s** with the registry already holding the layer blobs;
  `verify-harbor.py` still reports the same manifest/config/layer digests.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Pinned Flide 0.2.5 + PyTorch cu130 OICM image, layered for fast rebuild/push |
| `.dockerignore` | Restricts build context to `Dockerfile`, `startup.sh`, `arg_normalizer.py` |
| `startup.sh` | OICM contract harness, model discovery, cache fix, FP8 auto-detect, launch |
| `arg_normalizer.py` | Pure-stdlib `EXTRA_ARGS` normalizer (shared harness) |
| `deliver-image.sh` | MinIO relay `podman save` → S3 → in-cluster `ctr push` → Harbor |
| `img-staging-pod.yaml` | Privileged staging pod pinned to `adeo-gpu-02` |
| `verify-harbor.py` | Read-only Harbor manifest/config/diff-id/blob verification |
| `OICM-H200-LAUNCH.md` | H200 deployment, verification, and rollback runbook |
| `README.md` | This file |

## Related documentation

- OICM contract: `../../docs/contract.md`
- Onboarding catalog entry: `../../onboarding/flide-0.2.5/`
- Flide 0.2.5 × d3-turbo FP8/NVFP4 assessment report:
  `/home/jyao/ADEO/llm/flide-d3-turbo-quant-report.md`
