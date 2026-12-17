# SGLang Qwen4 — OICM engine config

Catalog entry for the Qwen4 SGLang serving image (upstream
`lmsysorg/sglang:qwen4`, SGLang `0.5.24.dev1+gcd1dc28`, CUDA 13.0, Al Ain,
amd64). This is a **separate engine entry** — the Qwen4 upstream build is not a
version bump of the 0.5.23 or 1.0.0 releases; it carries the unified
`sglang serve --model-type llm` surface and the `qwen4` reasoning/tool parsers.

| Field | Value |
|-------|-------|
| Model server id | `ce9248da-a7c9-45c4-9419-92a97b9d7776` |
| Name | SGLang |
| Version | `qwen4-cu130-amd64` |
| Family | SGLang |
| Devices | `nvidia` |
| Task Types | Text Generation, Image-Text-to-Text, Text Embedding |
| LoRA | Text Generation |
| Multi-node | `true` |
| Health check | `/health` |
| Startup command | empty (the image entrypoint runs) |

Image (tenant-relative, as OICM pulls it):

```
openinnovationai/platform/mlops/mlops-serving/sglang:qwen4-cu130-amd64
```

Published 2026-12-17 via the HF → MinIO → containerd → Harbor relay. Verified
in Harbor: manifest
`sha256:46b341b37c375cae306e90f0b6dfe69b2c2a7af11f18472d3531b785c101be7e`,
config `sha256:6a1cd173d9b503d0e653d8b6975a401322f6b8cdf8b5435749af36f6f73e884a`,
74 layers, all diff_ids identical to the local image.

## Why the 1.0.0 `config.json`

All 60 flags of the 1.0.0 profile were verified present in the Qwen4 image
(`sglang serve --model-type llm --help`): zero missing, zero duplicates. The
0.5.23 profile does not fit — `--enable-ep` does not exist in this build
(`--ep-size` is the knob), and the 1.0.0 split CUDA-graph and `--attn-dp-size`
knobs do exist. So the profile is the 1.0.0 surface, checked flag-by-flag
against the actual image, including the same two startup conflicts
(`lpm` + priority scheduling, and two-batch-overlap without `--attn-dp-size`
under `--moe-a2a-backend none`).

## Onboard

```bash
cd ..
cp sglang-qwen4/example.env sglang-qwen4/.env   # then fill in the credentials
./onboard.sh --config sglang-qwen4 --dry-run
echo y | ./onboard.sh --config sglang-qwen4
```

Offboard:

```bash
./offboard.sh --config sglang-qwen4 --list   # list, delete nothing
./offboard.sh --config sglang-qwen4          # interactive delete
```

Re-running is safe: `onboard.sh` matches on name + tag and `PATCH`es instead
of creating a duplicate.

## Verification status

Onboarded to Al Ain OICM on **2026-12-17**. Read back from the platform
(`/api/v1/model_servers/{id}`):

| Field | Value |
|-------|-------|
| id | `ce9248da-a7c9-45c4-9419-92a97b9d7776` |
| name / tag | `SGLang` / `qwen4-cu130-amd64` |
| enabled | `true` |
| devices | `nvidia: openinnovationai/platform/mlops/mlops-serving/sglang:qwen4-cu130-amd64` |
| task_types | Text Generation, Image-Text-to-Text, Text Embedding |
| server_arguments | 60, all unique, `model-path` required |
| tasks_base_url | `/v1`, `/v1`, `/v1/embeddings` |
| startup_command | `null` (image entrypoint runs) |
| health_check_endpoint | `/health` |

## Scope reminder

Onboarding adds the **catalog entry** only. It does not deploy, and it does not
make any engine serve requests. A deployment still needs the Qwen4 model
artifacts on the PVC and a successful pod boot.
