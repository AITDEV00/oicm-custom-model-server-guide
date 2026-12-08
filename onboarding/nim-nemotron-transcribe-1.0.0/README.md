# NVIDIA NIM Nemotron Transcribe 1.0.0 — OICM Onboarding Bundle

Registers **NVIDIA NIM nemotron-transcribe 1.0.0** as a model server (inference
engine) on the OICM platform with the **Automatic Speech Recognition** task type.

This is one engine folder in the generic `onboarding/`
collection. The `onboard.sh` / `offboard.sh` scripts live in the **parent**
folder and are shared by every engine; only the configuration here
(`example.env`, `config.json`) is specific to this engine.

See [`../README.md`](../README.md) for the shared usage and the payload
contract.

| Field | Value |
|-------|-------|
| Name | NVIDIA NIM Nemotron Transcribe |
| Version | 1.0.0 |
| Family | _(empty — see note)_ |
| Devices | `nvidia` |
| Task Types | **Automatic Speech Recognition** only |
| Health check | `/health` (OICM adapter on :8080) |
| Multi-node | `false` |
| Image | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64` |

## `onboard.sh` does exactly this

```
POST /api/v1/model_servers      (Bearer token from Keycloak)
  { id, name, tag, family, devices: {device: image}, task_types: [...],
    startup_command, server_arguments, inference_arguments, tasks_base_url,
    enabled, health_check_endpoint, enable_metrics,
    supported_auto_scaling_metrics, lora_config, lora_modules_separator,
    supported_tasks_with_lora_adapters, supported_models_architectures,
    multinode_inference_support }
```

Verified against the live platform: the payload passes Pydantic validation
(a probe with a deliberately invalid token returns **401**, not 400 — meaning
the schema is accepted and only authentication is missing).

## Why this bundle is not a copy of the vLLM one

Four deliberate differences, each with a reason:

1. **`TASK_TYPES` is ASR only.** The vLLM bundle advertises Text Generation,
   Embedding, Ranking and Image-Text-to-Text as well. This NIM serves
   `/v1/audio/transcriptions` and `/v1/models`; claiming a chat capability it
   does not have means every chat request routed to it fails.

2. **`MODEL_SERVER_FAMILY` is empty.** The platform's family enum is
   `vLLM | SGLang | TGI | Llama CPP | Ray Serve | text-embeddings-inference |
   OI Serve | OICM Default`. None describes a NVIDIA NIM, so the field is left
   blank and the script sends JSON `null`. Inventing `vLLM` would mis-advertise
   the engine to anything that reads the catalog.

3. **`server_arguments` are NIM resource flags, not the vLLM CLI.** The NIM
   rejects `--model-dir`, `--host`, `--port`, `--served-model-name` and
   `--internal-port` (the image entrypoint exits 65 on them), and
   `--pipeline-parallel-size > 1` is incompatible with the profile's MTP heads.
   The 12 arguments here are the ones NVIDIA documents as safe, and the two
   parallel-size entries are pinned to 1 with that constraint stated.

4. **`MULTINODE_INFERENCE_SUPPORT=false`.** The upstream vLLM bundle sets
   `true`. This engine runs one whole H200 with the single-node fp8/low profile.

## Prerequisites

`bash` 3.2+, `curl`, `jq`, `uuidgen` — all present on this workstation.

## Setup

```bash
cp example.env .env
# edit .env: OICM_HOST, AUTH_BASE_URL, APPLICATION_ADMIN_USERNAME/PASSWORD
```

## Onboard

```bash
cd ..                                      # the shared folder
./onboard.sh --config nim-nemotron-transcribe-1.0.0 --dry-run   # preview
./onboard.sh --config nim-nemotron-transcribe-1.0.0             # prompts, then POSTs
```

## Offboard

```bash
./offboard.sh --config nim-nemotron-transcribe-1.0.0 --list   # list, delete nothing
./offboard.sh --config nim-nemotron-transcribe-1.0.0          # interactive delete
```

## Verification after onboarding

```bash
# The catalog entry should now list the ASR task type:
curl -sk -H "Authorization: Bearer $TOKEN" \
  https://oicm.adeoaiengine.ecouncil.ae/api/v1/model_servers/summary \
  | jq '.data[] | select(.name | test("Nemotron Transcribe"))'

# OICM's own record of the create:
curl -sk -H "Authorization: Bearer $TOKEN" \
  https://oicm.adeoaiengine.ecouncil.ae/api/v1/model_servers/tasks
```

## Important: onboarding registers the engine, it does not deploy it

`POST /api/v1/model_servers` adds the **serving-image catalog entry** — the
record that makes the image selectable in OICM with the ASR capability. A
running deployment is a separate object (`/api/v1/workspaces/{ws}/deployments`,
`deployment_type: "Custom Docker Image"`), created when someone deploys.

Neither step makes the engine able to serve. That still requires a
**materialized NIM workspace** on the PVC
(`nim-workspace/checkpoint/checksums.blake3`); a raw HuggingFace checkpoint
directory is rejected and the pod exits 70. See
`oicm-custom-model-server-guide/examples/NIM-podman-nemotron-transcribe-1.0.0-amd64/RESEARCH.md`.

No GPU boot of this engine has been performed. The resource defaults
(16 CPU / 80Gi / whole H200) are a starting point, not measurements.

## Files

```
example.env       # tracked template: ASR-only, empty family, Harbor image, no startup command
.env              # YOUR credentials (gitignored; never commit)
config.json       # 12 NIM server arguments + 4 ASR inference arguments + ASR base_url
README.md         # this file
```

The `onboard.sh` / `offboard.sh` scripts are shared and live in the parent
folder — do not copy them here.
