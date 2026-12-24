# SGLang GLM-5.4 (CUDA 13.4) — OICM engine config

Catalog entry for the GLM-5.4 day-0 SGLang serving image
(`examples/SGLang-podman-glm-5.4-cu134-amd64`). The image wraps
`docker.io/lmsysorg/sglang:glm-5.4` (amd64 digest
`sha256:6c4fadbd01157be28aa5b98fa62254d1f6e403881658bb5bdaba9d96cdaf073d`,
CUDA 13.4.1, FlashInfer 0.7.8) in the OICM harness. Weights stay on the PVC.

| Field | Value |
|---|---|
| Name | SGLang |
| Version | `glm-5.4-cu134-amd64` |
| Family | `SGLang` |
| Devices | `nvidia` |
| Task Types | Text Generation, Image-Text-to-Text, Text Embedding |
| LoRA | Text Generation |
| Multi-node | `true` |
| Health check | `/health` |
| Metrics | `true` |
| Startup command | empty (the image entrypoint runs) |

Image (tenant-relative, as OICM pulls it):

```
openinnovationai/platform/mlops/mlops-serving/sglang:glm-5.4-cu134-amd64
```

## Onboard

```bash
cd onboarding
cp sglang-glm-5.4/example.env sglang-glm-5.4/.env   # then fill in credentials
./onboard.sh --config sglang-glm-5.4 --dry-run
./onboard.sh --config sglang-glm-5.4
```

Offboard:

```bash
./offboard.sh --config sglang-glm-5.4 --list
./offboard.sh --config sglang-glm-5.4
```

## What changed from the `sglang-1.0.0` profile

`config.json` holds 72 server arguments derived from the 1.0.0 list and
re-validated against the real `ServerArgs` parser in the built image (the
nightly's `--help` output is broken upstream, so every flag and option was
checked against the parser object).

Changes for this image:

| 1.0.0 entry | GLM-5.4 image status | Action |
|---|---|---|
| `fp4_gemm_runner_backend` | Flag removed; renamed `--fp4-gemm-backend` | Replaced with `fp4_gemm_backend` |
| `schedule_policy` option `priority` | Not in parser choices | Removed; choices refreshed |
| `load_format` options | New values | Refreshed from parser |
| `quantization` / `kv_cache_dtype` / `moe_runner_backend` / `moe_a2a_backend` / `attention_backend` options | Expanded | Refreshed from parser |

New GLM-5.4-relevant arguments added:

| Flag | Why |
|---|---|
| `--dcp-size` | DSA-DCP decode context parallelism (latent KV striping) |
| `--cuda-graph-backend-decode` / `--cuda-graph-backend-prefill` | Explicit CUDA-graph backends (`full` / `disabled`) |
| `--speculative-moe-runner-backend` / `--speculative-moe-a2a-backend` | Draft-layer MoE backend selection for native MTP |
| `--speculative-adaptive` / `--speculative-adaptive-config` | Adaptive MTP step ladder |
| `--enable-priority-scheduling`, `--default-priority-value`, `--priority-scheduling-preemption-threshold`, `--schedule-low-priority-values-first` | Priority scheduling |
| `--detokenizer-worker-num` | Detokenizer worker pool |

## Scope reminder

Onboarding adds the **catalog entry** only. It does not deploy, and it does not
make the engine serve requests. Those still need `RadixArk/GLM-5.4-NVFP4` on
the PVC, a deployment referencing this image, and a successful pod boot on B300.

`onboard.sh` matches an existing entry by `name` + `tag` and `PATCH`es it, so
re-running is safe.

## Verification status

Onboarded to Al Ain OICM on **2026-12-24**. Read back from the platform:

| Field | Value |
|---|---|
| Model server id | `0eecea18-fa2f-48cb-b34d-99aeaf5f737c` |
| name / tag | `SGLang` / `glm-5.4-cu134-amd64` |
| enabled | `true` |
| devices | `nvidia: openinnovationai/platform/mlops/mlops-serving/sglang:glm-5.4-cu134-amd64` |
| task_types | Text Generation, Image-Text-to-Text, Text Embedding |
| server_arguments | 72, all unique, `model_path` required |
| inference_arguments | Text Generation, Image-Text-to-Text |
| tasks_base_url | `/v1`, `/v1`, `/v1/embeddings` |
| health_check_endpoint / metrics | `/health`, `true` |
| startup_command | `null` (image entrypoint runs) |

Offline checks before the POST: all 72 flags and every `options` value exist in
the built image's `ServerArgs` parser, and a `POST` with an invalid token
returned `401 Invalid token` rather than `400 Validation error` (schema valid).
