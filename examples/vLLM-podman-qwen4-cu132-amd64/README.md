# vLLM Qwen4 CUDA 13.2 OICM image

OICM serving image for the Qwen4 preview runtime. Build once, push to Harbor,
reuse across models. The model (for example `Qwen/Qwen4-35B-A3B-FP8`) is
injected at runtime by OICM; this image contains no model weights.

## Base image

`docker.io/vllm/vllm-openai:qwen4` — official Qwen4 release image:

- vLLM `0.1.dev26393+gf247de72b` (`f247de72ba79b767ef778ec3b8ae042f77f56c13`)
- CUDA `13.2.1`, Torch `2.14.0+cu132`, Python `3.14`
- local base image ID `35f69816aef3` / repo digest
  `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`
  (verified 2026-12-18; the Dockerfile asserts the vLLM version and Qwen4 model
  class at build time, and builds with `--pull=never`)

## Build and verify

```bash
make build-vllm-podman-qwen4
make verify-vllm-podman-qwen4
```

`build` tags `oicm/vllm:qwen4-cu132-amd64` and
`localhost/oicm/vllm:qwen4-cu132-amd64`. `verify` runs offline (no GPU/model):
checks the vLLM version, Qwen4Exp model class, `vllm serve --help`, startup bash
syntax, arg normalizer, and UID 10000 runtime user.

## Runtime contract

- **Patch (DP idle MTP):** the image backports upstream vLLM commit
  `89baea19a4` (PR #64878, MRV2 preserve MTP query lengths in idle DP batches).
  Without it, DP+MTP dummy warmup raises `AssertionError: reusing a DP sync
  taken over a different batch`. The patch is in
  `qwen4-dp-idle-mtp.patch` and applied in the Dockerfile; the build gate
  checks the patched `make_dummy` signature and `model_runner.py` call.
- **Patch (parser drop-info memoization):** the image backports upstream vLLM
  commit `254f5daec0` (PR #63161, memoize parser-engine drop info across
  requests) adapted to the deployed `f247de72b` source. Without it, enabling
  the `qwen4` tool/reasoning parsers rebuilds ~19 special-token regexes and
  `LexerShape` for every request's parser engines, adding API-server
  event-loop latency at 1,000 concurrent requests. The patch is in
  `qwen4-parser-dropinfo-memoize.patch` and applied after the DP patch; the
  build gate checks `_compute_drop_info.cache_info` and imports the patched
  module.
- **Port:** 8080, OpenAI-compatible server (`/health`, `/v1/...`).
- **User:** numeric `10000:0`, read-only rootfs, writable `/tmp`.
- **Model discovery:** `MODEL_DOWNLOAD_FOLDER` if set and valid, otherwise the
  newest `config.json`/`params.json` under `/pvc-home` (or `/data-volume`, or
  `/tmp/oicm` when no volume flag is set).
- **Entrypoint:** `/app/startup.sh` redirects caches to `/tmp`, enforces
  `HF_HUB_OFFLINE=1`, probes the host CUDA driver against CUDA 13.2 and uses
  `/usr/local/cuda/compat` only when needed, normalizes `EXTRA_ARGS` (or
  `VLLM_EXTRA_ARGS`) through `/app/arg_normalizer.py`, and runs:
  `vllm serve <model> --host=0.0.0.0 --port=8080 [--served-model-name=MODEL_ID] ...`
- **Parallelism:** if `EXTRA_ARGS` carries no TP/DP/PP flag, startup injects
  `--tensor-parallel-size=NUM_GPUS` (or `1` for a MIG slice). Operators should
  pass explicit parallel flags for Qwen4 DP+EP or TP layouts.
- **Qwen4-specific flags:** the image does not hardcode model flags; pass
  `--trust-remote-code`, `--enable-prefix-caching`, KV/cache settings, and
  topology flags through OICM Model Server Arguments. Qwen4's native
  `tokenizer_mode` is selected automatically by vLLM for
  `Qwen4MoeForConditionalGeneration`.
- **Vision / driver note:** Qwen4's vision encoder expects a CUDA 13.2-era
  driver (R595+). On older H200 nodes, startup tries the bundled compat libs;
  confirm GPU viability on the target node.

## Files

| Path | Role |
|------|------|
| `Dockerfile` | Derives the Qwen4 OICM image from the pinned upstream base; applies `qwen4-dp-idle-mtp.patch` and `qwen4-parser-dropinfo-memoize.patch`; adds UID 10000 and the harness |
| `qwen4-dp-idle-mtp.patch` | Backport of upstream commit `89baea19a4` (PR #64878) |
| `qwen4-parser-dropinfo-memoize.patch` | Backport of upstream commit `254f5daec0` (PR #63161) |
| `startup.sh`, `arg_normalizer.py` | OICM entrypoint and EXTRA_ARGS normalizer |
| `scripts/deliver-image.sh` | OCI-directory MinIO → staging node containerd → Harbor relay |
| `scripts/verify-harbor.py` | Read-only Harbor manifest/config/layer verification against the local image |
| `img-staging-pod.yaml` | In-cluster staging pod for the relay (`img-staging-vllm-qwen4`, node `adeo-gpu-02`) |

## Push to Harbor

Target:

```text
registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/vllm:qwen4-cu132-amd64
```

Direct `podman push` is avoided: it recompresses and re-uploads every layer
with different compressed digests, so Harbor cannot dedupe the existing base
layers. Since the base image is already published in Harbor, the low-delta path
is to copy only the changed/new OCI files into the existing staging-node cache
(`pause-push/img-staging-vllm-qwen4` on `adeo-gpu-02`, cache
`/host/tmp/vllm-qwen4-cu132-amd64.oci`), import/tag in node containerd, and push
the tag from containerd. A rebuild that adds one small patch layer transfers
only the new manifest, config, index/layout, and layer blobs.

The MinIO OCI-directory relay remains an optional fallback for a cold/off-site
publisher:

```bash
make deliver-vllm-podman-qwen4       # optional MinIO OCI-dir relay
make verify-vllm-podman-qwen4-harbor # read-only manifest/config/diff_id check
```

It requires the existing `adeo-oicm-alain` `mc` alias, the Al Ain kubeconfig
(`~/.kube/alain-oicm.conf`), and registry credentials in the standard Podman
auth store (or `REG_USER`/`REG_PASS`). Neither path prints or writes
credentials or alters any deployment or model server.

### Delivered artifact (2026-12-18)

```text
Harbor tag            registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/vllm:qwen4-cu132-amd64
Manifest digest       sha256:5ed63ac993646ef375fb90beb4149969d2c7263cc9d60fa98b2bbd78ac523798
Config digest         sha256:34032d36f8e1c4bbce02a3b03f6234ca662e7c1a6e3b4a217c2d7e0c043804d1
Layers                49 (9.28 GiB compressed)
Local size            23.27 GiB (24,986,657,102 bytes)
Registry verification PASS: config and all 49 rootfs.diff_ids match local image
```

`delivery-evidence.json` records the transport provenance. For this rebuild,
`podman push` was avoided because it recompresses and re-uploads every layer;
instead, only the 5 changed/new OCI files (~85 KB: index, manifest, config, two
patch-layer blobs) were copied to the existing staging node cache and
imported/tagged/pushed through node containerd (push 0.3 s; base layers reused
in Harbor). The staging pod `pause-push/img-staging-vllm-qwen4` on
`adeo-gpu-02` and its `/host/tmp` OCI-directory blob cache are intentionally
left in place for future low-delta re-delivery.

## Delivery contract

- Image contains the upstream CUDA/vLLM runtime plus the OICM harness only; no
  model weights, secrets, or deployment state.
- `scripts/verify-harbor.py` compares the registry manifest/config and all
  `rootfs.diff_ids` with the local Podman image; `--check-blobs` additionally
  hashes every layer.
