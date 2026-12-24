# SGLang GLM-5.4 (CUDA 13.4) — OICM serving image

OICM-compliant wrapper around the upstream **`lmsysorg/sglang:glm-5.4`** day-0
image for serving **GLM-5.4 NVFP4** (`GlmLoopForConditionalGeneration` +
NextN/MTP) on 4× B300. The image is the serving runtime only; the checkpoint is
injected at runtime on the OICM PVC (`$PVC_PATH`).

## Pinned base

| Field | Value |
|---|---|
| Tag | `docker.io/lmsysorg/sglang:glm-5.4` |
| amd64 manifest digest | `sha256:6c4fadbd01157be28aa5b98fa62254d1f6e403881658bb5bdaba9d96cdaf073d` |
| Config digest | `sha256:ce605b85d3aca77930f3fc4c6c263216d86f875f674fbfc318252d14b0016ef7` |
| Upstream build | `lmsysorg/sglang:nightly-dev-20261215-2e64d25d` |
| Public commit | `4d20da00217ff520dfe4f4448879d2e93f342cad` |
| SGLang version | `0.0.0.dev1+g2e64d25d1` |
| CUDA / cuDNN / NCCL | 13.4.1 / 9.26 / 2.31.2 |
| FlashInfer | 0.7.8 |
| Compressed size | ~19.6 GiB (81 base layers, 51.2 GiB on disk) |

The base is pinned by amd64 digest in the Dockerfile so the mutable tag cannot
change under the build.

## OICM contract

| Requirement | Implementation |
|---|---|
| Port | `8080` (`EXPOSE 8080`; `startup.sh` passes `--host=0.0.0.0 --port=8080`) |
| User | numeric `USER 10000`, GID 0, root locked (`passwd -l root`) |
| Model path | `$PVC_PATH` with `INIT_CONTAINER_USE_PVC` / `USE_DATA_VOLUME`; shallowest-manifest discovery; `MODEL_DOWNLOAD_FOLDER` override |
| Served name | `MODEL_ID` → `--served-model-name` (omitted when unset) |
| Health | `/health` (native to SGLang) |
| Read-only rootfs | caches under `/tmp`: `HOME`, `TMPDIR`, `XDG_CACHE_HOME`, `HF_HOME`, `TRITON_CACHE_DIR`, `TORCH_HOME`, `FLASHINFER_WORKSPACE_BASE`; startup pins `SGLANG_CACHE_DIR`, `SGLANG_DG_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `PROMETHEUS_MULTIPROC_DIR` |
| Air-gap | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` by default |
| Operator args | `EXTRA_ARGS` / `SGLANG_EXTRA_ARGS` normalized by `/app/arg_normalizer.py` (last wins) |
| Entry point | `/app/startup.sh` (execs `sglang serve --model-type=llm ...`) |

`startup.sh` auto-injects `--tp-size=$NUM_GPUS` only when no parallelism flag
(`--tp-size`, `--dp-size`, `--ep-size`, `--dcp-size`, `--attn-dp-size`, …) is
present in `EXTRA_ARGS`.

## Two fixes this base needs (already in the Dockerfile)

1. **`--help` is broken upstream in this nightly.** `sglang serve --model-type
   llm --help` raises `TypeError: must be real number, not dict` from argparse
   on a dict-defaulted option. The build gate therefore inspects the real
   `ServerArgs` parser object (`glm54_flags_check.py`) instead of scraping
   help text. It asserts every GLM-5.4 recipe flag, the backend value choices
   (`flashinfer_trtllm`, `megamoe`, `flashinfer_cutlass`, `fp8_e4m3`,
   `modelopt_fp4`, `modelopt_mixed`), and importability of
   `GlmLoopForConditionalGeneration` / `GlmLoopForConditionalGenerationNextN`.
2. **The editable-install source tree is `0700 root:root`.** The base points
   `import sglang` at `/sgl-workspace/sglang/python/sglang/` (editable finder),
   which uid 10000 cannot read (`PermissionError`). The user layer runs
   `chmod -R a+rX` on that package tree (~177 MB) so the server can import
   under the OICM non-root contract.

### CUDA forward compatibility

The image is CUDA **13.4.1**. The B300 nodes run driver **580.95.05**
(CUDA **13.0**). `startup.sh` probes the host `libcuda`; when the driver is
older than `IMAGE_CUDA_VERSION=13040`, it prepends the base's
`/usr/local/cuda/compat` (libcuda 615.71) to `LD_LIBRARY_PATH`. On a newer node
it uses the host driver natively. This dynamic decision avoids loading an older
user-mode `libcuda` on a newer kernel module.

## Layer layout (optimized rebuild + Harbor relay)

| Layer | Size | Contents |
|---|---|---|
| Base | 51.2 GiB | 81 digest-pinned upstream layers |
| Build gate | ~11 kB | `glm54_flags_check.py` + `python3 -B` run |
| Runtime user | ~181 MB | `useradd`, source `chmod -R a+rX`, `/app` setup |
| Harness | ~45 kB | `arg_normalizer.py` then `startup.sh` (last) |

A harness-only edit rebuilds ~30 kB (one top layer). `RUN chmod` is avoided:
`COPY --chmod=0755` sets the mode in the copy's own layer. The build context is
restricted by `.dockerignore` to `Dockerfile`, `startup.sh`,
`arg_normalizer.py`, and `glm54_flags_check.py`.

## Build and verify (no GPU, no registry writes)

```bash
cd examples
make build-sglang-podman-glm-5.4
make verify-sglang-podman-glm-5.4
```

`verify-sglang-podman-glm-5.4` checks the sglang version, the parser gate,
`sglang serve --model-type llm --dry-run` dispatch, `bash -n /app/startup.sh`,
the arg normalizer, and the OICM contract (`User=10000`, `ExposedPorts=8080/tcp`,
`Entrypoint=/app/startup.sh`).

## Publish to Al Ain Harbor

Target:
`registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:glm-5.4-cu134-amd64`

```bash
# Preferred: MinIO relay (resumable, blob-deduplicated)
make deliver-sglang-podman-glm-5.4
# Read-only digest check against the local image
make verify-sglang-podman-glm-5.4-harbor
# Full readback (downloads and hashes every blob)
make verify-sglang-podman-glm-5.4-harbor ARGS=--check-blobs
```

Direct push is a recovery-only fallback:
`make push-sglang-podman-glm-5.4`.

Relay prerequisites: `mc` alias `adeo-oicm-alain`, kubeconfig
`$HOME/.kube/oicm-alain.conf`, podman login for
`registry.adeoaiengine.ecouncil.ae` (or `REG_USER`/`REG_PASS`), and a healthy
staging pod (`pause-push/img-staging` on `adeo-gpu-02`). Delete a stale
Completed staging pod before a run.

## Published

Published **2026-12-24** by direct `podman push` from the office network
(`make push-sglang-podman-glm-5.4`), verified read-only in Harbor:

| Field | Value |
|---|---|
| Tag | `glm-5.4-cu134-amd64` |
| Manifest digest | `sha256:59c015b1f16b69e7be0b9fbbe53736cf2d2bcbf8736475a9ed992b131428cef6` |
| Config digest | `sha256:b1779a17be1a6d0916c7a6e28304fff57fc4801c5f2d0bb3abf7aa906f7fb43f` |
| Layers | 86 (all `diff_ids` identical to the local image) |
| Compressed size | 20.24 GiB |
| Local size | 51.37 GiB |
| Harbor target | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:glm-5.4-cu134-amd64` |

OICM catalog entry onboarded from [`../../onboarding/sglang-glm-5.4/`](../../onboarding/sglang-glm-5.4/README.md)
(`SGLang` / `glm-5.4-cu134-amd64`, id `0eecea18-fa2f-48cb-b34d-99aeaf5f737c`).

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Digest-pinned base + OICM runtime user, flags gate, harness |
| `startup.sh` | OICM entrypoint (model discovery, `/tmp` caches, CUDA probe, `sglang serve`) |
| `arg_normalizer.py` | Pure-stdlib normalizer for `EXTRA_ARGS` |
| `glm54_flags_check.py` | Build/verify gate over `ServerArgs`, backend choices, GLM Loop classes |
| `deliver-image.sh` | MinIO relay publisher |
| `img-staging-pod.yaml` | In-cluster staging pod (`adeo-gpu-02`) |
| `verify-harbor.py` | Read-only registry verification against the local image |
