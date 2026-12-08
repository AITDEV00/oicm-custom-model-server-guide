#!/usr/bin/env bash
# Serve a k2moe (pre-release K2-Horizon) checkpoint with the patched vLLM.
#
#   MODEL=/model TP=8 PORT=8000 /opt/k2moe/scripts/serve.sh [extra vllm args...]
#
# Works for the bf16 checkpoint (K2P-LLM/k2moe375B-0624) and the FP8 one
# (K2P-LLM/k2moe375B-0624-FP8, compressed-tensors FP8_BLOCK) on one 8x B300 or
# 8x H200 node. Expert parallelism is always on: the FP8 experts' intermediate
# size (1792) cannot be split into 128-wide quantization blocks under TP.
#
# Env knobs (all optional):
#   MODEL, TP, PORT, HOST, SERVED_NAME, MAX_MODEL_LEN (default 524288),
#   GPU_MEM_UTIL (default 0.90), DTYPE (default bfloat16), TOOL_PARSER
#   (multi_format | hermes), MOE_BACKEND (e.g. flashinfer_cutlass, triton),
#   ATTN_BACKEND (e.g. FLASHINFER, FLASH_ATTN, TRITON_ATTN), HF_OVERRIDES.
set -euo pipefail

MODEL="${MODEL:-/model}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
SERVED_NAME="${SERVED_NAME:-$(basename "${MODEL}")}"
TOOL_PARSER="${TOOL_PARSER:-multi_format}"   # or: hermes
DTYPE="${DTYPE:-bfloat16}"                     # activation dtype; keep bfloat16 (float16 overflows to NaN)
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MOE_BACKEND="${MOE_BACKEND:-}"                 # empty = vLLM auto (TRTLLM on Blackwell, CUTLASS on Hopper+EP)
ATTN_BACKEND="${ATTN_BACKEND:-}"               # empty = vLLM auto (FlashInfer)

# The checkpoint's config.json still says max_position_embeddings=8192, but the
# model was trained for 524288 (same RoPE as IFM/K2-Horizon-375B-A23B); lift the
# limit without touching the checkpoint.
HF_OVERRIDES="${HF_OVERRIDES:-{\"max_position_embeddings\": ${MAX_MODEL_LEN}\}}"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
QUANT="$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print((c.get("quantization_config") or {}).get("quant_method","none"))' "${MODEL}" 2>/dev/null || echo unknown)"
echo "[serve.sh] gpu='${GPU_NAME}' model='${MODEL}' quant=${QUANT} tp=${TP} ep=on dtype=${DTYPE} max_model_len=${MAX_MODEL_LEN} moe_backend=${MOE_BACKEND:-auto} attn_backend=${ATTN_BACKEND:-auto}" >&2

EXTRA=()
[ -n "${MOE_BACKEND}" ] && EXTRA+=(--moe-backend "${MOE_BACKEND}")
[ -n "${ATTN_BACKEND}" ] && EXTRA+=(--attention-backend "${ATTN_BACKEND}")

exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" --port "${PORT}" \
  --tensor-parallel-size "${TP}" \
  --enable-expert-parallel \
  --dtype "${DTYPE}" \
  --hf-overrides "${HF_OVERRIDES}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --reasoning-parser k2_horizon \
  --tool-call-parser "${TOOL_PARSER}" \
  --enable-auto-tool-choice \
  "${EXTRA[@]}" \
  "$@"
