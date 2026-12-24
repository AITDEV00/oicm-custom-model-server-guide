# OICM H200 launch runbook: Flide 0.2.5 + `vllm-sr/d3-turbo-FP8`

This runbook covers deploying and verifying the Flide 0.2.5 image from Al Ain
Harbor on a single H200 in OICM. It assumes the image has been delivered and
verified, and that the OICM catalog entry exists.

## Preconditions

1. **Image in Al Ain Harbor**
   - Target:
     `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64`
   - Verify from the workstation:
     ```bash
     cd examples
     make verify-flide-podman-0.2.5-cu130-harbor
     ```
   - Record the manifest/config digests printed by `verify-harbor.py` in the
     “Published digests” section below.

2. **OICM catalog entry**
   - Onboard `onboarding/flide-0.2.5/` (see its `README.md` and
     `onboard.sh --config flide-0.2.5 --dry-run`).
   - Catalog entry: `flide` / `0.2.5-cu130-amd64`, family `OICM Default`,
     devices `nvidia=openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64`,
     tasks routed to `/v1/systemone`. Onboarded 2026-12-21 (HTTP 200).

3. **Model artifacts on the OICM PVC / DataVolume**
   - The deployment needs the full `vllm-sr/d3-turbo-FP8` repository on the
     attached model volume (`$PVC_PATH`), including:
     - `config.json` (with `quantization_config` for compressed-tensors FP8),
     - `decision_config.json`,
     - `readout.safetensors`,
     - `d3_runtime.py`,
     - the tokenizer files and FP8 safetensors shards.
   - **Model ingest/PVC staging is out of scope for this plan** (no `hfs3`
     config is created here). If the artifacts are not already on a DataVolume,
     stop and stage them separately before deploying.
   - `startup.sh` discovers the root `config.json` under `$PVC_PATH` (such as
     `$PVC_PATH/app/download/base_model`), but you can set
     `MODEL_DOWNLOAD_FOLDER` to override.

4. **H200 capacity**
   - Request **1 × H200** (`nvidia.com/h200`) on an H200 node. At inspection
     time `adeo-gpu-02` was the H200 node with free capacity (7/8 allocated);
     confirm a free GPU at deploy time.
   - Node profile observed: `NVIDIA-H200`, 143.8 GB VRAM, compute capability
     9.0, driver 580.95.05, CUDA runtime 13.0. The image's cu130 stack and
     Flide's prebuilt `sm90` kernel bundles target this environment.

## Deployment configuration

In the OICM UI (or the equivalent deployment API):

| Field | Value |
|---|---|
| Deployment type | Custom Docker Image |
| Model server / catalog entry | `flide`, tag `0.2.5-cu130-amd64` |
| Image | `openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64` (tenant-relative; OICM prepends its registry) |
| Task type | `Zero-Shot Classification` (or `Generic`; all tasks route to `/v1/systemone`) |
| Accelerator | 1 × H200 (`nvidia.com/h200: 1`) |
| Replicas | 1 |
| DataVolume / PVC | Existing volume containing `vllm-sr/d3-turbo-FP8` |
| Health check | HTTP GET `/health` on port `8080` |
| Startup command | **Empty** — use the image entrypoint `/app/startup.sh` |

Environment variables to set:

```dotenv
MODEL_ID=vllm-sr/d3-turbo-FP8
EXTRA_ARGS=--quantize=fp8
```

- `MODEL_ID` is mapped by `startup.sh` to `flide serve --name=...`; it is the
  model name returned by `/v1/models` and expected in request `model` fields.
  Flide also accepts the `jev-latest` default alias if a client omits or uses
  the default model name.
- `EXTRA_ARGS=--quantize=fp8` is the explicit setting for `d3-turbo-FP8`.
  `startup.sh` also auto-detects stored compressed-tensors FP8 and injects
  `--quantize=fp8` when no flag is supplied, so a missing flag is a visible
  configuration issue rather than a hard failure if auto-detection works.
- Optional overrides in `EXTRA_ARGS`: `--tp=1` (default), `--no-cuda-graphs`
  (eager execution if graph capture causes issues), `--max-media-mb=64`.
- Do not pass `--port` or `--host` in `EXTRA_ARGS`; the harness appends
  `--host=0.0.0.0 --port=8080` last to guarantee the OICM contract.
- Do not set `MODEL_ID` to an empty string; startup omits `--name` when unset.

## Post-deploy verification

1. **Pod startup and logs**
   - Confirm the pod is Running and that startup logs include:
     - `discovered model root: ...` (or the `MODEL_DOWNLOAD_FOLDER` path);
     - CUDA probe showing H200 / `cc=9.0` and ~`mem=143.8GiB`;
     - kernel seed log for the prebuilt `sm90` bundle under `/tmp/triton`
       (first cold start seeds kernels; later starts reuse `/tmp` if the pod
       keeps it, otherwise they reseed);
     - the final exec command containing `--model=...`,
       `--name=vllm-sr/d3-turbo-FP8`, `--quantize=fp8`,
       `--host=0.0.0.0 --port=8080`.
   - Flide loads the ~31.9 GB FP8 checkpoint and may warm CUDA graphs; give the
     startup/liveness probe a generous grace period. `/health` returns **HTTP
     503** while loading and **200** once ready.

2. **Health and model metadata**
   ```bash
   # From inside the cluster or a port-forwarded pod:
   curl -fsS http://127.0.0.1:8080/health
   curl -fsS http://127.0.0.1:8080/v1/models
   ```
   Expect `/health` HTTP 200 JSON and `/v1/models` to list
   `vllm-sr/d3-turbo-FP8` (plus `jev-latest` if Flide exposes its default
   alias).

3. **System One smoke request**
   - Send a small `POST /v1/systemone` request with `model` set to
     `vllm-sr/d3-turbo-FP8` (or omit / use `jev-latest`) and a simple `choice`
     or `noul` question over a text `state`:
     ```json
     {
       "model": "vllm-sr/d3-turbo-FP8",
       "state": "This is a smoke test.",
       "questions": {
         "q1": {
           "type": "choice",
           "question": "Is this a smoke test?",
           "options": ["yes", "no"]
         }
       }
     }
     ```
   - Expect HTTP 200 with a `q1` answer of type `choice`. Adjust `state` /
     question fields to the d3 card examples if you want a known-answer check.
   - Optional image request: d3 supports image inputs through Flide; videos and
     Box/Track questions are unsupported by Flide 0.2.5's d3 plugin.

4. **GPU and runtime sanity**
   - Check `nvidia-smi` inside the pod/node: the FP8 weights (~32 GB) should be
     resident with ample headroom on the 143.8 GB H200; no OOM.
   - Confirm `/tmp` caches are populated (`/tmp/triton`, `/tmp/flide`,
     `/tmp/hf`) and no writes were attempted under `/app` or `/home/runner`.
   - Note: Flide exposes `/stats` but not Prometheus `/metrics`; the OICM
     catalog entry sets `ENABLE_METRICS="false"` and an empty
     `supported_auto_scaling_metrics`.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `404` `model ... is not served` | Request `model` does not match `MODEL_ID` / `--name` and is not an alias | Set `MODEL_ID` to the client model name, or send `model: "vllm-sr/d3-turbo-FP8"` / `jev-latest`; check `/v1/models` |
| Loader error about stored float8 / `--quantize fp8` | FP8 checkpoint loaded without quantization flag and auto-detect missed it | Verify `config.json` has `quantization_config`; set `EXTRA_ARGS=--quantize=fp8` or `FLIDE_QUANTIZE=fp8` |
| `/health` 503 for a long time | Normal during weight load / CUDA graph capture | Wait for load; if it never becomes ready, inspect logs for CUDA/graph errors and try `EXTRA_ARGS=--quantize=fp8 --no-cuda-graphs` |
| CUDA probe fails / `torch.cuda.is_available() is False` | Wrong accelerator allocation or driver injection | Request an H200 (`nvidia.com/h200`); verify node driver 580/CUDA 13; do not use `FLIDE_SKIP_GPU_CHECK=1` in production |
| Permission denied writing cache/model | Rootfs read-only or PVC not writable | Ensure startup sets caches under `/tmp`; check container didn't override `HOME`/`TRITON_CACHE_DIR` to a read-only path |
| OOM or graph capture failure | Unusual sequence lengths/media or CUDA graph memory overhead | Add `--no-cuda-graphs` to `EXTRA_ARGS`; keep `--tp=1` on one H200 |
| No metrics in OICM | Flide has no `/metrics` endpoint | Expected: `ENABLE_METRICS="false"`; use `/health`, `/v1/models`, `/stats` for manual checks |

## Rollback / offboarding

- To roll back: redeploy the previous known-good OICM deployment/catalog entry
  (or image tag) from the OICM UI; no PVC changes are needed for an image-only
  rollback.
- To remove the catalog entry:
  ```bash
  cd onboarding
  ./offboard.sh --config flide-0.2.5 --list
  ./offboard.sh --config flide-0.2.5
  ```
- Keep the delivery digests and staging pod note: `deliver-image.sh` leaves
  `pause-push/img-staging` running on `adeo-gpu-02` as a blob cache for
  resumable re-delivery. Delete the pod only when its `/host/tmp` scratch space
  is no longer needed.

## Known limitations / model caveats

- Flide 0.2.5 supports `quantize` choices `fp8` and `int8` only; there is no
  W4A8/W4A16/NVFP4 path, and H200 (Hopper cc 9.0) cannot run NVFP4 FP4 tensor
  core kernels.
- For `d3-turbo-FP8`, Flide's `--quantize fp8` path online-quantizes
  `in_proj_qkv/z` although the published checkpoint keeps those projections
  BF16; expect small numerical differences from the reference d3 runtime.
- Flide 0.2.5's d3 plugin supports `choice`, `noul`, and `score` questions and
  images; video and Box/Track are not implemented in the plugin.
- Published speed numbers for d3-turbo-FP8 were measured on MI300X, not H200;
  validate latency/throughput on the target H200 deployment before setting SLOs.

## Published digests

Recorded from `make deliver-flide-podman-0.2.5-cu130` and verified with
`make verify-flide-podman-0.2.5-cu130-harbor` on 2026-12-21:

```text
Harbor ref:    registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64
Manifest:      sha256:8f11e5937221440576bc876d0cf919565368cae4f6d2f51fb3b6ae3d8bd88816
Config:        sha256:67c428ebe60db9afb7f3ebbeca4739a5134b9082c880810d5b69aba77ba5bfba
Layers:        11 (2.97 GiB compressed; local image 5.47 GiB)
Delivered:     2026-12-21
```
