# vLLM Qwen4 — OICM engine config

Catalog entry for the Qwen4 vLLM serving image built from the upstream
`docker.io/vllm/vllm-openai:qwen4` base (vLLM `0.1.dev26393+gf247de72b`,
commit `f247de72`, CUDA 13.2.1, Python 3.14, Torch `2.14.0+cu132`, amd64).
This is a dedicated Qwen4 build and therefore a separate entry from the
existing vLLM `0.27.1-cu129` / `nightly` tags.

| Field | Value |
|-------|-------|
| Model server id | `b657df26-07ca-4e33-99d0-155aed44fa77` |
| Name | vLLM |
| Version | `qwen4-cu132-amd64` |
| Family | vLLM |
| Devices | `nvidia` |
| Task Types | Text Generation, Image-Text-to-Text, Text Embedding, Text Ranking |
| LoRA | same four task types |
| Multi-node | `false` |
| Health check | `/health` |
| Startup command | empty (the image entrypoint runs) |

Image (tenant-relative, as OICM pulls it):

```
openinnovationai/platform/mlops/mlops-serving/vllm:qwen4-cu132-amd64
```

Published 2026-12-18 via the OCI-directory MinIO → containerd → Harbor relay.
Verified in Harbor: manifest
`sha256:7e9ffcbababa8298dc5af3a5f3105da6c0577537f63e1c6c4fe35e42ceb2c19d`,
config `sha256:6c49c6319c917e003c76a720148f6c846f92f72acf107071c5281a3fc95147b1`,
45 layers, all rootfs.diff_ids identical to the local image.

## Why this `config.json`

The Qwen4 image is not an older vLLM release. Its CLI surface removed four
flags carried by the older reference config (`--max-seq-len-to-capture`,
`--preemption-mode`, `--disable-mm-preprocessor-cache`,
`--scheduler-delay-factor`) and added Qwen4/throughput knobs. The 54
`server_arguments` here were checked one-by-one against
`vllm serve --help=all` inside the exact image: zero missing, zero duplicate
names or labels. `supported_models_architectures` is the image's complete
436-entry `ModelRegistry` list, including `Qwen4ExpForConditionalGeneration`,
`Qwen4MoeForConditionalGeneration`, `Qwen4ExpForCausalLM` and `Qwen4ExpMTP`.

Qwen4-relevant additions over the older vLLM entry:

- `--quantization-config` for MXFP4 W4A8 (`{"moe":"mxfp4"}`), beside
  `--enable-expert-parallel`, `--tensor-parallel-size`, `--data-parallel-size`
  and `--pipeline-parallel-size`
- `--engram-config` for host PLE offload / DP shared memory
- `--attention-config` for the compressed indexer KV dtype
- `--use-replayssm`, `--replayssm-buffer-len`, `--mamba-backend` for the
  Qwen4Exp Gated DeltaNet path
- `--mm-encoder-tp-mode`, `--mm-processor-cache-gb` for vision memory control
- `--compilation-config`, `--enable-hc-sp`, `--async-scheduling`,
  `--max-num-active-seqs`, `--max-num-queued-reqs` for high-concurrency tuning

ASR is deliberately not registered: the image has no `librosa`/`soundfile`
installed and Qwen4 is a vision-language model, not an audio model.

`gpu-memory-utilization` defaults to unset: this vLLM build sizes an extensible
KV cache from measured memory, and pinning a lower fraction would reduce KV
capacity. The Qwen4 H200 profiles in
`experiments/qwen4-h200-engine-selection/configs/` can be passed as model-server
arguments or `EXTRA_ARGS`.

## Onboard

```bash
cd ..
cp vllm-qwen4/example.env vllm-qwen4/.env   # then fill in the credentials
./onboard.sh --config vllm-qwen4 --dry-run
echo y | ./onboard.sh --config vllm-qwen4
```

Offboard:

```bash
./offboard.sh --config vllm-qwen4 --list   # list, delete nothing
./offboard.sh --config vllm-qwen4          # interactive delete
```

Re-running is safe: `onboard.sh` matches on name + tag and `PATCH`es instead
of creating a duplicate.

## Verification status

Onboarded to Al Ain OICM on **2026-12-18**. Read back from the platform
(`/api/v1/model_servers/b657df26-07ca-4e33-99d0-155aed44fa77`):

| Field | Value |
|-------|-------|
| id | `b657df26-07ca-4e33-99d0-155aed44fa77` |
| name / tag | `vLLM` / `qwen4-cu132-amd64` |
| enabled | `true` |
| devices | `nvidia: openinnovationai/platform/mlops/mlops-serving/vllm:qwen4-cu132-amd64` |
| task_types | Text Generation, Image-Text-to-Text, Text Embedding, Text Ranking |
| server_arguments | 54, all unique names/labels; every flag verified against `vllm serve --help=all` in the image |
| inference_arguments | Text Generation 15, Image-Text-to-Text 15 |
| tasks_base_url | `/v1`, `/v1`, `/v1/embeddings`, `/v1/rerank` |
| supported_models_architectures | 436 (includes `Qwen4MoeForConditionalGeneration`, `Qwen4ExpForConditionalGeneration`) |
| startup_command | `null` (image entrypoint runs) |
| health_check_endpoint | `/health` |
| multinode_inference_support | `false` |

The payload was also schema-probed before creation: an invalid bearer token
returned 401, confirming the POST body passed API validation.

## Scope reminder

Onboarding adds the **catalog entry** only. It does not deploy, and it does not
make any engine serve requests. A deployment still needs the Qwen4 model
artifacts on the PVC and a successful pod boot.
