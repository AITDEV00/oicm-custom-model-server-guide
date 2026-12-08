#!/usr/bin/env bash
# One-command validation of this image + a mounted checkpoint on the current node.
#
#   enroot start --rw --mount /path/to/ckpt:/model k2moe-fp8 /opt/k2moe/scripts/validate.sh
#
# Starts the server (serve.sh, same env knobs), waits until ready, runs the smoke
# test (reasoning split at 3 efforts + tool call), needle retrieval at 32k/131k/520k
# tokens, a short throughput benchmark, then prints a summary block to paste back.
# If the KV cache does not fit at MAX_MODEL_LEN it retries once at 262144.
set -uo pipefail

MODEL="${MODEL:-/model}"
PORT="${PORT:-8000}"
export MODEL PORT
export SERVED_NAME="${SERVED_NAME:-$(basename "${MODEL}")}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
LOG_DIR="${LOG_DIR:-/tmp/k2moe-validate}"
mkdir -p "${LOG_DIR}"
BASE="http://127.0.0.1:${PORT}"
HERE="$(cd "$(dirname "$0")" && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${LOG_DIR}/serve-${STAMP}.log"
SUMMARY="${LOG_DIR}/summary-${STAMP}.txt"

say() { echo "[validate] $*" | tee -a "${SUMMARY}" >&2; }

cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    sleep 5
    pkill -9 -f 'VLLM::|EngineCore' 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_server() {
  say "starting server (MAX_MODEL_LEN=${MAX_MODEL_LEN}) -> ${LOG}"
  "${HERE}/serve.sh" "$@" >"${LOG}" 2>&1 &
  SERVER_PID=$!
  local t0=$SECONDS
  while kill -0 "${SERVER_PID}" 2>/dev/null; do
    if grep -q "Application startup complete" "${LOG}"; then
      say "server ready after $((SECONDS - t0)) s"
      return 0
    fi
    if grep -qE "No available memory for the cache blocks|ValueError: To serve at least one request" "${LOG}"; then
      say "KV cache does not fit at MAX_MODEL_LEN=${MAX_MODEL_LEN}"
      kill "${SERVER_PID}" 2>/dev/null || true
      wait "${SERVER_PID}" 2>/dev/null || true
      return 2
    fi
    sleep 5
  done
  say "server exited before becoming ready; see ${LOG}"
  return 1
}

start_server "$@"
rc=$?
if [ "${rc}" -eq 2 ] && [ "${MAX_MODEL_LEN}" -gt 262144 ]; then
  export MAX_MODEL_LEN=262144
  start_server "$@" || { say "FAILED to start"; exit 1; }
elif [ "${rc}" -ne 0 ]; then
  grep -E "Error|Traceback" "${LOG}" | head -5 | tee -a "${SUMMARY}" >&2
  say "FAILED to start"
  exit 1
fi

RESULT=0
say "== smoke (reasoning split x3, tool call)"
if BASE="${BASE}" MODEL="${SERVED_NAME}" LONG_CTX_TOKENS=0 "${HERE}/smoke.sh" 2>&1 | tee -a "${SUMMARY}"; then
  say "smoke: PASS"
else
  say "smoke: FAIL"; RESULT=1
fi

for n in 32768 131072 520000; do
  if [ "${n}" -ge "${MAX_MODEL_LEN}" ]; then
    say "longctx ${n}: skipped (MAX_MODEL_LEN=${MAX_MODEL_LEN})"; continue
  fi
  if out=$(python3 "${HERE}/longctx.py" --base "${BASE}" --model "${SERVED_NAME}" --tokens "${n}" 2>&1); then
    say "longctx ${n}: PASS  ${out}"
  else
    say "longctx ${n}: FAIL  ${out}"; RESULT=1
  fi
done

say "== bench (1024 in / 512 out, 64 prompts, concurrency 32)"
vllm bench serve --host 127.0.0.1 --port "${PORT}" --model "${SERVED_NAME}" --tokenizer "${MODEL}" \
  --dataset-name random --random-input-len 1024 --random-output-len 512 --num-prompts 64 \
  --max-concurrency 32 --ignore-eos --percentile-metrics ttft,tpot,itl,e2el 2>&1 \
  | sed -n '/Serving Benchmark Result/,/====$/p' | grep -E 'throughput|TTFT|TPOT|Successful|Failed' | tee -a "${SUMMARY}"

say "== environment / kernel paths"
{
  echo "gpu:        $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) x$(nvidia-smi -L | wc -l)"
  echo "driver:     $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)  compat=${VLLM_ENABLE_CUDA_COMPATIBILITY:-unset}"
  echo "image:      vllm $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null) patch v${K2MOE_PATCH_VERSION:-?}"
  echo "model:      ${MODEL} ($(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print((c.get("quantization_config") or {}).get("quant_method","unquantized"))' "${MODEL}"))"
  echo "max_len:    ${MAX_MODEL_LEN}"
  grep -oE "Using [A-Z_]+ attention backend" "${LOG}" | sort -u | sed 's/^/attention:  /'
  grep -oE "Using [A-Za-z0-9_ ]+ MoE backend" "${LOG}" | sort -u | sed 's/^/moe:        /'
  grep -oE "FlashInfer resolved query dtypes:.*" "${LOG}" | head -1 | sed 's/^/flashinfer: /'
  grep -oE "Loading weights took [0-9.]+ seconds" "${LOG}" | head -1 | sed 's/^/load:       /'
  grep -oE "GPU KV cache size: [0-9,]+ tokens.*" "${LOG}" | head -1 | sed 's/^/kv:         /'
  grep -cE "no kernel image|cudaErrorNoKernelImageForDevice|Traceback" "${LOG}" | sed 's/^/errors:     /'
} | tee -a "${SUMMARY}"

say "== RESULT: $([ ${RESULT} -eq 0 ] && echo PASS || echo FAIL)   (summary: ${SUMMARY}, server log: ${LOG})"
exit "${RESULT}"
