---
license: apache-2.0
tags:
  - vllm
  - enroot
  - k2-horizon
  - fp8
  - h200
---

# k2moe FP8 vLLM Enroot image (H200 / CUDA 13)

## OICM runner variant (r3)

The current Dockerfile builds a local OCI candidate for the platform's non-root
execution model (`USER 10000:10000`, `HOME=/tmp`, `WORKDIR=/tmp`) in addition
to the originally supplied Enroot image. It does not infer a GPU capability
test from a local python import. Every mutable Python/CUDA/vLLM/HF cache is
explicitly bound to `/tmp`; installed FlashInfer cubins and AOT providers are
not discarded by changing HOME. These remain read-only image assets.

The serving Pod must include `runAsUser: 10000`, `runAsGroup: 10000`,
`runAsNonRoot: true`, `readOnlyRootFilesystem: true`,
`allowPrivilegeEscalation: false` and `capabilities: {drop: ["All"]}`.
Keep the platform device supplemental groups and supply a temporary writable
`/tmp` plus `/dev/shm`, with size limits appropriate for your workload:

```yaml
volumeMounts:
- {name: runtime-tmp, mountPath: /tmp}
- {name: dshm, mountPath: /dev/shm}
volumes:
- {name: runtime-tmp, emptyDir: {}}
- name: dshm
  emptyDir: {medium: Memory, sizeLimit: 5Gi}
```

Use `tests/verify-rootless-local.sh` against the built local tag; it exercises
this contract and actual FlashInfer package/provider discovery. H200 inference,
256K/512K KV matching, n-gram, EOS and kernel benchmark behavior still need
an isolated, authorized GPU/model acceptance run. No deployment or license gate
is implied by the container USER/cache layer.


A dedicated [Enroot](https://github.com/NVIDIA/enroot) squashfs image for serving the **FP8
checkpoint `K2P-LLM/k2moe375B-0624-FP8`** on **one 8x H200 node**. It is built on the official
`vllm/vllm-openai:v0.33.0` container (the latest vLLM release), patched so that upstream vLLM
serves the pre-release K2-Horizon checkpoints published under `K2P-LLM/` without
`--trust-remote-code`. Kernel selection, memory budget and the bundled `serve.sh` defaults are
tuned for Hopper (sm_90) and the block-FP8 expert layout; the image was validated end-to-end on
8x H200 (see [Validation](#validation)).

| File | Size |
|------|------|
| `vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh` | 7.53 GB (zstd squashfs; sha256 `b7e22491de5d…c83c78b`, full value in `SHA256SUMS`) |
| `Dockerfile`, `patches/`, `tests/`, `scripts/` | sources to rebuild the image |

!!! note "The `.sqsh` image is not stored in this repository"
    Only the sources (`Dockerfile`, `patches/`, `scripts/`, `tests/`) are
    tracked here. The 7.53 GB squashfs artifact is published separately:

    ```bash
    hf download K2P-LLM/k2moe-vllm-image-h200-fp8 \
      vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh --local-dir .
    ```

    Verify it against `SHA256SUMS` after download. `SHA256SUMS` is kept as the
    integrity record for that artifact, not as a tracking entry for a local file.

## The FP8 checkpoint

`K2P-LLM/k2moe375B-0624-FP8` (390.6 GB, 90 safetensors shards) is the bf16 `k2moe375B-0624`
quantized with llm-compressor's `FP8_BLOCK` recipe (`compressed-tensors` 0.16), the same scheme as
the official `IFM/K2-Horizon-375B-A23B-FP8`:

- **Routed experts only** (`model.layers.3..60.mlp.experts.*`, 11,136 expert MLPs): weights static
  FP8 with one scale per 128x128 block, activations dynamic FP8 with one scale per 1x128 group.
- Everything else stays **bf16**: attention, routers (`mlp.gate`), shared experts, the three dense
  layers (0–2) and `lm_head`.
- Architecture, tokenizer and chat template are identical to the bf16 checkpoint
  (`XllmForCausalLM`, `model_type: xllm`, `<think>`-family tokens, `tool_format` chat template).
- **Expert parallelism is required**: the experts' intermediate size 1792 is not divisible into
  128-wide blocks when sharded 8-way under tensor parallelism (1792 / 8 = 224). With
  `--enable-expert-parallel` each expert stays whole (1792 = 14 x 128). `serve.sh` always enables it.
- Memory: ~49 GB of weights per GPU at TP=8 (vs ~89 GB for bf16), leaving ~75 GB per H200 for KV
  cache at `--gpu-memory-utilization 0.9` (~0.25 MB per token, i.e. ~2.4M cached tokens across
  the node, ~4 concurrent requests at the full 524,288 context).

## What's inside

- Base: `vllm/vllm-openai:v0.33.0` — Ubuntu 24.04, **CUDA 13.0**, torch 2.14.0+cu130,
  transformers 5.20.2, compressed-tensors 0.17.0, FlashInfer 0.7.2 with the prebuilt `sm90a`
  (Hopper) JIT kernel cache, nvcc available for JIT fallbacks.
- vLLM entrypoint: `/usr/local/bin/vllm`. The container entrypoint
  (`/opt/k2moe/scripts/entrypoint.sh`, also Enroot's `/etc/rc`) runs the bundled `serve.sh` with no
  arguments, runs an executable when given one (`bash`, `python3`, a script), and otherwise behaves
  like the upstream image (`vllm serve <args>`).
- The **k2moe patch** (`patches/vllm/*`, reviewable diffs in `patches/diffs/`):

| Change | File | Why |
|---|---|---|
| `K2HorizonConfig` vLLM-side config class, registered for `model_type` `k2_horizon` **and** `xllm` | `vllm/transformers_utils/configs/k2_horizon.py`, `configs/__init__.py`, `transformers_utils/config.py` | The checkpoint's `config.json` uses the transformers-4 schema (`rope_theta`, no `rope_parameters`, no `mova_*`/`attention_gate_func`). The class normalises it and passes `quantization_config` through, so **no `--trust-remote-code`** is needed. |
| `XllmForCausalLM` → `K2HorizonForCausalLM` alias | `vllm/model_executor/models/registry.py` | Same weights, tensor names and architecture as `IFM/K2-Horizon-375B-A23B`. vLLM's native block-FP8 compressed-tensors MoE path loads the expert `weight`/`weight_scale` tensors. |
| `k2_horizon` reasoning parser auto-detects the token family and accepts any effort level's end tag | `vllm/reasoning/k2_horizon_reasoning_parser.py` | Pre-release tokenizer uses `<think>`/`<think_fast>`/`<think_faster>`; the model sometimes closes a `<think_faster>` trace with `</think>` (upstream fix in flight: vllm-project/vllm#62744). `k2_v3` kept as alias. |
| TRTLLM bf16 MoE kernels decline non-bf16 dtypes | `vllm/model_executor/layers/fused_moe/experts/trtllm_bf16_moe.py` | Clean fallback instead of a crash after weight loading when `--dtype float16` is requested (float16 is still not usable for these checkpoints: activations overflow). |
| `multi_format` tool parser | `vllm/tool_parsers/multi_format_tool_parser.py`, `tool_parsers/__init__.py` | The chat template selects the tool-call syntax via `chat_template_kwargs.tool_format` (`default`, `qwen3`, `minimax`, `glm`, `dsv32`, `gptoss`, `python`); `default` is Hermes JSON, so `--tool-call-parser hermes` also works. |

Unit tests: `K2MOE_MODEL=/model K2MOE_FP8_MODEL=/model python3 -m pytest -q /opt/k2moe/tests` (no GPU needed).

## Requirements (H200 node)

- 8x H200 (141 GB). Validated kernel paths below; 8x H100 80 GB does **not** fit the full context.
- NVIDIA driver **≥ 580** (CUDA 13). All 2026 AWS Deep Learning AMIs for p5e/p5en ship 580/595.
  On R535/R570 hosts add `--env VLLM_ENABLE_CUDA_COMPATIBILITY=1` (the image bundles the CUDA
  forward-compat libraries, supported by NVIDIA for datacenter GPUs); the entrypoint prints a hint
  when it detects a driver older than 580.
- `enroot` ≥ 3.4 with `unsquashfs`; ~8 GB for the image + ~12 GB extracted.
- The checkpoint: `hf download K2P-LLM/k2moe375B-0624-FP8 --local-dir /path/to/k2moe375B-0624-FP8`
  (391 GB).

## Quick start (Enroot)

```bash
# 1. Download the image
hf download K2P-LLM/k2moe-vllm-image-h200-fp8 vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh --local-dir .

# 2. Point enroot at local disk (many clusters leave XDG_RUNTIME_DIR unset)
export ENROOT_DATA_PATH=/tmp/enroot-data-$(id -u)
export ENROOT_RUNTIME_PATH=/tmp/enroot-rt-$(id -u)
export ENROOT_CACHE_PATH=/tmp/enroot-cache-$(id -u)
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$ENROOT_CACHE_PATH"

# 3. Extract once
enroot create --name k2moe-fp8 vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh

# 4. Serve: bind-mount the checkpoint at /model
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
enroot start --rw \
  --env CUDA_VISIBLE_DEVICES --env HF_HUB_OFFLINE=1 \
  --mount /path/to/k2moe375B-0624-FP8:/model \
  k2moe-fp8 /opt/k2moe/scripts/serve.sh
```

`serve.sh` expands to (override with env vars `MODEL`, `TP`, `PORT`, `MAX_MODEL_LEN`, `GPU_MEM_UTIL`,
`TOOL_PARSER`, `MOE_BACKEND`, `ATTN_BACKEND`, or append extra `vllm serve` flags):

```bash
vllm serve /model \
  --served-model-name k2moe375B-0624-FP8 \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 \
  --hf-overrides '{"max_position_embeddings": 524288}' \
  --max-model-len 524288 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser k2_horizon \
  --tool-call-parser multi_format --enable-auto-tool-choice
```

The quantization scheme is read from the checkpoint (no `--quantization` flag). `--dtype bfloat16`
is the activation dtype. No `--trust-remote-code`, no `--chat-template`. OpenAI-compatible endpoint
at `http://<node>:8000/v1`. Running the container with no command is equivalent to `serve.sh`;
Docker: `docker run --gpus all --ipc=host -p 8000:8000 -v /path/to/k2moe375B-0624-FP8:/model <image>`.

### One-command validation

```bash
enroot start --rw --env HF_HUB_OFFLINE=1 \
  --mount /path/to/k2moe375B-0624-FP8:/model \
  k2moe-fp8 /opt/k2moe/scripts/validate.sh
```

Starts the server, waits until ready (retrying at `MAX_MODEL_LEN=262144` if the KV cache does not
fit), runs the smoke test (reasoning split at three efforts, a tool call), needle retrieval at 32k /
131k / 520k tokens, a short throughput benchmark, and prints a summary with the selected attention
and MoE kernels and the server log path.

## Context length: 524288

The checkpoint's `config.json` says `max_position_embeddings: 8192`, but the model was trained for
**524288** with the same RoPE setup as the released K2-Horizon (`rope_theta 1e7`, default type, no
scaling). `serve.sh` passes `--hf-overrides '{"max_position_embeddings": 524288}'` with
`--max-model-len 524288`. Editing the value in a local copy of `config.json` is equivalent.

## Usage notes

- **Reasoning effort** per request: `chat_template_kwargs={"reasoning_effort": "high" | "medium" | "low"}`
  (default `high`). The `k2_horizon` parser returns the trace as `reasoning` / `reasoning_content`.
- **Tool calls**: with `tool_format` unset the model emits Hermes-style `<tool_call>{json}</tool_call>`;
  `multi_format` (or `hermes`) parses it, including streaming. Other `tool_format` values are
  parsed in non-streaming mode only.
- **Kernel backends** are chosen automatically per GPU (see validation). To force one for
  diagnostics: `MOE_BACKEND=flashinfer_cutlass|triton`, `ATTN_BACKEND=FLASHINFER|FLASH_ATTN|TRITON_ATTN`.
- **Weight loading** is fast (safetensors): ~1 minute on NVMe; 4–6 minutes when the checkpoint sits on a
  network file system (Weka, measured on H200), which then dominates the time to ready.
- **Freeing GPUs**: workers show up as `VLLM::Worker_TP*`; kill via
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader`.

## Validation

### 8x H200, enroot end-to-end, 2026-11-09

Node `fs-mbz-gpu-921` (8x H200 141 GB, driver 595.91.07, no compat libs), the published `.sqsh`
(sha256 `b7e22491…`) extracted with `enroot create`, checkpoint on a network file system (Weka),
`enroot start --rw ... /opt/k2moe/scripts/validate.sh` with `serve.sh` defaults (TP=8, EP, bf16
activations, `max_model_len` 524288). Patch unit tests 27/27 inside the container. **`RESULT: PASS`**,
`errors: 0`, no kernel-image errors, `JIT kernel warmup finished in 0.00s` (no runtime JIT).

| Component | Automatic selection on H200 (sm_90) |
|---|---|
| Attention | `FLASH_ATTN` (vLLM picks it over `FLASHINFER` on Hopper; FlashInfer remains available via `ATTN_BACKEND=FLASHINFER`) |
| Routed-expert MoE (FP8 block) | `FLASHINFER_CUTLASS` FP8 MoE (vLLM 0.33's first choice for the block-FP8 scheme with expert parallelism on compute capability 9.0; `MOE_BACKEND=triton` is the generic fallback) |
| TP all-reduce | FlashInfer all-reduce + RMSNorm fusion (`backend=mnnvl`); EP all-to-all `PYNCCL` |
| Weight load | 269–329 s from Weka (network FS; expect ~1 min from local NVMe); model memory **45.73 GiB per GPU** |
| Engine init (profile, KV cache, warm-up, CUDA graphs) | 160 s first start (32 s compilation); 55 s on a later start of the same `--rw` container (compile cache warm) |
| Time to ready | ~7.5 min on first start (dominated by the network-FS weight read) |
| GPU KV cache | 2,504,672 tokens → **4.78** concurrent requests at 524,288 tokens (~0.25 MB/token) |
| GPU memory while serving | 127.7 GB of 143.8 GB per GPU |

Functional (`smoke.sh`): reasoning split at `reasoning_effort` high / medium / low (answer "Tokyo",
no leaked tags); tool call parsed into `get_weather({"city": "Tokyo"})`; needle retrieval found at
32,800 / 131,110 / 520,040 prompt tokens (1.3 s / 6.4 s / 59.1 s wall, cold prefix cache).

Throughput (`vllm bench serve`, random 1024 in / 512 out, 64 prompts, concurrency 32):

| Metric | 8x H200 |
|---|---|
| Output token throughput | 2,121 tok/s (peak 2,571) |
| Total token throughput | 6,363 tok/s |
| Request throughput | 4.14 req/s |
| TTFT mean / p99 | 663 / 1,124 ms |
| TPOT mean / p99 | 13.8 / 14.9 ms |

Notes from the H200 run:

- The checkpoint's `config.json` was written by transformers 4.57 and carries `"scale_dtype": null` /
  `"zp_dtype": null` inside `quantization_config.config_groups`. This image (transformers 5.20.2,
  compressed-tensors 0.17.0) loads it **unchanged**; deleting those keys is not required (a copy
  without them was also verified to load identically).
- The exact validation command used (`LOG_DIR` bind-mounted so the summary and server log land on the host):

```bash
export ENROOT_DATA_PATH=/tmp/enroot-data-$(id -u) ENROOT_RUNTIME_PATH=/tmp/enroot-rt-$(id -u) ENROOT_CACHE_PATH=/tmp/enroot-cache-$(id -u)
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH" "$ENROOT_CACHE_PATH"
enroot create --name k2moe-fp8 vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh
enroot start --rw --env HF_HUB_OFFLINE=1 --env SERVED_NAME=k2moe375B-0624-FP8 --env LOG_DIR=/validate-logs \
  --mount /path/to/k2moe375B-0624-FP8:/model --mount "$PWD/validate-logs":/validate-logs \
  k2moe-fp8 /opt/k2moe/scripts/validate.sh        # add --env VLLM_ENABLE_CUDA_COMPATIBILITY=1 if driver < 580
```

- Sampling: on a short arithmetic prompt at `temperature 0` (and 0.6) with `reasoning_effort` high or
  medium, the model repeatedly re-checked its own addition inside the `<think>` trace until
  `max_tokens`; at `temperature 1.0`, or at `reasoning_effort: low`, it closed the trace and
  answered correctly. This is model behaviour, not an image issue (the bf16 checkpoint was not
  compared on this prompt). When a trace is cut off by `max_tokens` (`finish_reason: length`) the
  `k2_horizon` parser returns the partial trace in `content` with an empty `reasoning` field, so
  check `finish_reason` before trusting `content`.

## Example request

```bash
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "k2moe375B-0624-FP8",
  "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
  "max_tokens": 2048,
  "chat_template_kwargs": {"reasoning_effort": "low"}
}'
# -> message.content = answer ; message.reasoning_content = <think_faster> trace
```

## Rebuilding the image

```bash
docker build --build-arg README=README-h200-fp8.md --build-arg IMAGE_TITLE=k2moe-vllm-h200-fp8 \
  -t k2moe-vllm:v0.33.0-h200-fp8 .
enroot import -o vllm-v0.33.0_k2moe_h200-fp8_cu130.sqsh dockerd://k2moe-vllm:v0.33.0-h200-fp8
```
