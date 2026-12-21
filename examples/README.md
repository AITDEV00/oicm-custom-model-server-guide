# Custom Model Server Examples

Each directory holds one OICM image recipe (Dockerfile + startup harness) and its
build/delivery targets in `Makefile`. Check the Makefile first: `make help`.

Prerequisites: `make`, `podman` (rootless), registry credentials in the existing
config (`custom-images` on the Al Ain registry), and network access for base pulls.

## SGLang family

| Example directory | Image | Notes |
|---|---|---|
| `SGLang-podman-v0.5.20-cu130-amd64` | `sglang:0.5.20-cu130-amd64` | deployed |
| `SGLang-podman-v0.5.21-cu130-amd64` | `sglang:0.5.21-cu130-amd64` | build + push targets |
| `SGLang-podman-v0.5.22-cu130-amd64` | `sglang:0.5.22-cu130-amd64` | build + push targets |
| `SGLang-podman-v0.5.23-cu130-amd64` | `sglang:0.5.23-cu130-amd64` | build/push + HF relay delivery |
| `SGLang-podman-v1.0.0-cu130-amd64` | `sglang:1.0.0-cu130-amd64` | `sglang serve --model-type=...` harness |
| `SGLang-podman-kimi-k31-pro-cu130-amd64` | `sglang:kimi-k31-pro-cu130-amd64` | DFLASH, K3.1-Pro |
| `SGLang-podman-omni-dev-cu130-amd64` | `sglang-omni:0.2.0-cu130-amd64` | SGLang-Omni (separate product, `sgl-omni serve`) |
| `SGLang-podman-glm-5.3-flash-cu129-amd64` | `sglang:glm-5.3-flash-cu129-amd64` | GLM-5.3-Flash |
| `SGLang-podman-qwen4-cu130-amd64` | `sglang:qwen4-cu130-amd64` | Qwen4; export/relay scripts |
| `SGLang-podman-dev-dsv41-cu130-amd64` | `sglang:dev-dsv41-cu130-amd64` | dev base for DeepSeek V4.1 |

Older `0.5.14`–`0.5.19` SGLang examples, the legacy non-podman `SGLang/`
baseline and their targets were removed in the 2026-12-17 cleanup (not
deployed; recoverable from git history).

## vLLM family

| Example directory | Image | Notes |
|---|---|---|
| `vLLM-podman-0.24.0-cu129-amd64` | `oicm/vllm:0.24.0-cu129` | matches deployed `adeo-vllm:0.24.0-cu129` |
| `vLLM-podman-0.27.1-cu129-amd64` | `oicm/vllm:0.27.1-cu129` | matches deployed `adeo-vllm:0.27.1-cu129` |
| `vLLM-podman-qwen4-cu132-amd64` | `oicm/vllm:qwen4-cu132-amd64` | Qwen4; official `vllm/vllm-openai:qwen4` base + DP-idle-MTP fix `89baea19a4` and parser drop-info memoization `254f5daec0`, OCI/MinIO relay |
| `vLLM-podman-vibevoice-awq-0.27.1-cu129-amd64` | `oicm/vllm:vibevoice-awq` | VibeVoice ASR (AWQ int4) on vLLM 0.27.1 |
| `vLLM-m2-vendor-fp8patch-cu128-amd64` | vendor fp8 patch recipe | |

Older vLLM `0.22.0`/`0.23.0`/`0.25.x`/`minimaxm3`/`nightly` examples, the
legacy non-podman `vLLM/` and `vLLM-fundorch/` baselines and their targets were
removed in the 2026-12-17 cleanup (not deployed; recoverable from git history).

## Other models

| Example directory | Notes |
|---|---|
| `ds41h-podman-r12-cu130-amd64` | ds41h R12 serving image (source build at pinned commit) |
| `ds41h-build` | ds41h incremental build/verification harness used by the R12 gates; canonical tracked copy is `oicm-custom-deploy/examples/ds41h-build` (identical), this copy stays because `releases/ds41h/1214/v9/ssot/BUILD.md` §4 points here |
| `k2moe-h200-fp8` | K2MoE H200 FP8 build example (canonical project: `../../k2moe-h200-fp8`) |
| `nemotron-nim-kubernetes`, `NIM-podman-nemotron-transcribe-1.0.0-amd64` | NVIDIA NIM ASR (Nemotron Transcribe) |
| `cputests`, `diagnostics` | CPU + Silero-VAD diagnostic image; lightweight OICM diagnostics |

## Conventions

- OICM contract: port 8080, `/health`, `MODEL_ID` is the public identifier (not
  the checkpoint path), `EXTRA_ARGS` carries engine flags.
- Images run `USER 10000:10000`, read-only root filesystem, writable `/tmp` only.
- Delivery to Al Ain Harbor uses the resumable MinIO relay (`deliver-*`) where
  available; direct `push-*` is slow and has no dedupe.
