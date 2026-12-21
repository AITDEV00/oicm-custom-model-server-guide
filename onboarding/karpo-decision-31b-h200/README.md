# Karpo Decision 31B FP8 on H200 — OICM Onboarding Bundle

Registers the Karpo Decision 31B FP8 H200 serving image (native + baked
BatchRunner) as a model server in the OICM catalog with **Zero-Shot
Classification**, **Text Classification**, and **Generic** task types.

This is one engine folder in the shared `onboarding/` collection; `onboard.sh`
and `offboard.sh` live in the parent folder.

| Field | Value |
|-------|-------|
| Name | `karpo-decision` |
| Version / tag | `31b-fp8-cu130-amd64-batch` |
| Family | `OICM Default` |
| Devices | `nvidia=openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64-batch` |
| Task types | `Zero-Shot Classification`, `Text Classification`, `Generic` |
| Task routing | all -> `/v1/systemone` |
| Health check | `/health` (nginx alias to native `/healthz`) |
| Metrics scraping | off (native server has no `/metrics`) |
| Multi-node | `false` |
| Startup command | empty (image entrypoint `/app/startup.sh` runs) |
| Report | [karpo-h200-serving-report.md](../../../evidence/decision-models/karpo-h200-serving-report.md) |

## Why `Zero-Shot Classification` + `Text Classification` + `Generic` and `/v1/systemone`

Karpo's native server exposes only:

- `POST /v1/systemone` — System One JSON API (`{state, questions}` in,
  `{id, model, answers, usage}` out)
- `GET /healthz` — native health probe

It does not implement OpenAI chat/completions or embeddings routes, so
advertising Text Generation / Image-Text-to-Text would send traffic to routes
that do not exist.

OICM's helper task list (`GET /api/v1/model_servers/tasks`) does **not** list
`Zero-Shot Classification`, but the model-server API itself accepts it and
persists it: a temporary create/readback/delete probe on **2026-12-18**
returned HTTP 200 with `task_types: ["Zero-Shot Classification"]`. The model
server therefore registers **Zero-Shot Classification** explicitly as the
zero-shot capability, while retaining **Text Classification** and the existing
**Generic** arbitrary-JSON task. All three `tasks_base_url` entries point to
`/v1/systemone`, which forwards the JSON body unchanged. Keep `Generic` so
existing `/predict` clients keep working.

`health_check_endpoint` is `/health`, which the image's nginx proxies to
`/healthz`.

## Image provenance

- Harbor target:
  `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64-batch`
- Tenant-relative devices value (what OICM stores):
  `openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64-batch`
- Published manifest:
  `sha256:e5ecc055c9839bbdac11f377d48ebcc91e83b27f48fe7cc351eaa674ccdfca07`
- Published config:
  `sha256:3f3acfc1d9cab192250dec549ecee76d27e345c821b7f753de3918c05307259c`
- 13 layers (3.24 GiB compressed), all rootfs diff_ids identical to the local
  image.
- Recipe: `examples/karpo-decision-31b-h200-cu130-amd64/` (Dockerfile includes
  the baked BatchRunner `batch_serve.py`; `KARPO_SERVE_MODE=native` remains the
  image default, and the batch deployment manifests set `KARPO_SERVE_MODE=batch`
  with `16 req / 8192 tok / 5 ms`).
- Previous native image tag `31b-fp8-cu130-amd64` remains in Harbor for
  provenance/rollback, but its OICM catalog entry was unregistered.
- Checkpoint: `MachinePulseAI/karpo-decision-31B-FP8` @
  `8ad00de488988e848fb9723f05d627c5f0a82846`; pre-quantized FP8, no `--fp8`,
  no `--triton-attention` on H200.

## Model-server arguments

| Label | Type | Default | Why |
|---|---|---|---|
| `--max-length` | integer | 32768 | Sequence ceiling; startup also defaults `MAX_LENGTH=32768`. Override via this argument or the deployment env. |
| `--graphs` | boolean | false | CUDA graphs for single-question text requests: H200 c1 34.7 ms / 26.3 req/s vs 87.7 ms / 11.3 req/s eager; adds ~20 s load and ~5.3 GiB VRAM. Opt-in only. |

Do **not** expose or pass `--fp8` (pre-quantized checkpoint refuses it) or
`--triton-attention` (SM120-only). Both are omitted deliberately.

## Setup and onboard

```bash
cd oicm-custom-model-server-guide/onboarding
cp karpo-decision-31b-h200/example.env karpo-decision-31b-h200/.env
# fill OICM_HOST, AUTH_BASE_URL, APPLICATION_ADMIN_USERNAME/PASSWORD in .env
./onboard.sh --config karpo-decision-31b-h200 --dry-run
./onboard.sh --config karpo-decision-31b-h200
```

`onboard.sh` authenticates against Keycloak realm `admin` with the application
admin account, matches existing entries by `name` + `tag` (PATCH instead of
duplicate), and POSTs `/api/v1/model_servers`.

## Scope

Onboarding adds the **catalog entry only**. It does not create a deployment,
mount the DataVolume, or start a pod. A running workload still needs a
deployment using the Karpo image with the DataVolume
`data-vol-machinepulseai-karpo-decision-31b-fp8-model-7mwt8`.

## Verification status

Re-registered on **2026-12-18** after adding the Zero-Shot Classification
capability. OICM's PATCH schema rejects `tasks_base_url`, so the previous entry
`4a03f8e9-be9b-4776-9ad5-24dceea1b3a8` was deleted (`HTTP 200`) and the model
server was re-created (`HTTP 200`). Read back from the platform
(`/api/v1/model_servers/cf0c1bf4-db38-46f6-869b-c7bb6f338237`):

| Field | Value |
|-------|-------|
| id | `cf0c1bf4-db38-46f6-869b-c7bb6f338237` |
| name / tag | `karpo-decision` / `31b-fp8-cu130-amd64-batch` |
| enabled | `true` |
| family | `OICM Default` |
| devices | `nvidia: openinnovationai/platform/mlops/mlops-serving/karpo-decision:31b-fp8-cu130-amd64-batch` |
| task_types | `Zero-Shot Classification`, `Text Classification`, `Generic` |
| tasks_base_url | `Zero-Shot Classification -> /v1/systemone`; `Text Classification -> /v1/systemone`; `Generic -> /v1/systemone` |
| health_check_endpoint | `/health` |
| enable_metrics | `false` |
| server_arguments | 2 (`--max-length`, `--graphs`) |
| supported_auto_scaling_metrics | `ml_model_concurrent_requests`, `num_of_requests_waiting_in_queue` |
| startup_command | `null` (image entrypoint runs) |
| multinode_inference_support | `false` |

The OICM catalog `summary` shows exactly one Karpo entry and includes
`Zero-Shot Classification` in its `task_types`; the old ID is absent.
