#!/bin/bash
# =============================================================================
# OICM entrypoint for Karpo Decision 31B FP8 on H200.
#
# Fixed by OICM: UID 10000, read-only rootfs, writable /tmp (and /dev/shm),
# model mounted on a DataVolume at $PVC_PATH, health probe /health on 8080.
#
# Operator-controlled: MODEL_ID, PVC_PATH, USE_DATA_VOLUME, EXTRA_ARGS,
# MAX_LENGTH, PORT, INTERNAL_PORT, PROXY_READ_TIMEOUT, KARPO_NPROC,
# KARPO_SERVE_MODE (native|batch), KARPO_BATCH_REQUESTS,
# KARPO_BATCH_TOKENS, KARPO_BATCH_WAIT_MS,
# KARPO_MAX_REQUEST_TOKENS, KARPO_MAX_REQUEST_IMAGES, MASTER_PORT.
#
# The published 31B FP8 checkpoint is pre-quantized: do NOT pass --fp8, and
# --triton-attention is SM120-only. Keep EXTRA_ARGS empty on H200 unless opting
# into a verified flag such as --graphs.
# =============================================================================
set -eo pipefail

# --- 1. Writable runtime paths -------------------------------------------------
export HOME=/tmp
export TMPDIR="${TMPDIR:-/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}"
export HF_HOME="${HF_HOME:-/tmp/hf}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor}"
export TORCH_HOME="${TORCH_HOME:-/tmp/torch}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/tmp/nv}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" \
    /tmp/nginx_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi

# --- 2. Base volume and checkpoint discovery ----------------------------------
if [[ "${INIT_CONTAINER_USE_PVC:-}" == "True" ]]; then
    BASE_PATH="${PVC_PATH:-/pvc-home}"
    echo "[startup] INIT_CONTAINER_USE_PVC=True -> model base: ${BASE_PATH}"
elif [[ "${USE_DATA_VOLUME:-}" == "True" ]]; then
    BASE_PATH="${PVC_PATH:-/data-volume}"
    echo "[startup] USE_DATA_VOLUME=True -> model base: ${BASE_PATH}"
else
    BASE_PATH="${PVC_PATH:-/data-volume}"
    if [[ ! -d "$BASE_PATH" ]]; then
        BASE_PATH=/tmp/oicm
        mkdir -p "$BASE_PATH"
    fi
    echo "[startup] no volume flag -> model base: ${BASE_PATH}"
fi
export BASE_PATH

if [[ -n "${MODEL_DOWNLOAD_FOLDER:-}" ]] && \
   [[ -f "${MODEL_DOWNLOAD_FOLDER}/decision_config.json" ]] && \
   [[ -f "${MODEL_DOWNLOAD_FOLDER}/config.json" ]]; then
    MODEL_DIR="$MODEL_DOWNLOAD_FOLDER"
    echo "[startup] Operator MODEL_DOWNLOAD_FOLDER: ${MODEL_DIR}"
else
    # A Karpo checkpoint contains decision_config.json at its root. Pick the
    # shallowest match so nested config.json files in subdirectories cannot win.
    TARGET_MANIFEST=$(find "$BASE_PATH" -maxdepth 8 -type f -name decision_config.json \
        -printf '%d %T@ %p\n' 2>/dev/null | sort -k1,1n -k2,2nr | head -n 1 | cut -d' ' -f3 || true)
    if [[ -z "$TARGET_MANIFEST" ]]; then
        echo "[startup] FATAL: no decision_config.json found under ${BASE_PATH}" >&2
        find "$BASE_PATH" -maxdepth 3 -mindepth 1 -print 2>/dev/null | head -40 >&2 || true
        exit 1
    fi
    MODEL_DIR="$(dirname "$TARGET_MANIFEST")"
    echo "[startup] Discovered Karpo checkpoint: ${MODEL_DIR}"
fi
export MODEL_DIR

for required in decision_config.json config.json readout.safetensors; do
    if [[ ! -f "${MODEL_DIR}/${required}" ]]; then
        echo "[startup] FATAL: checkpoint is missing ${required}: ${MODEL_DIR}" >&2
        exit 1
    fi
done
echo "[startup] checkpoint files:"
find "$MODEL_DIR" -maxdepth 1 -type f -printf '  %f %s bytes\n' 2>/dev/null | sort

# Offline image-verification hook: stop after checkpoint discovery.
if [[ "${KARPO_VALIDATE_ONLY:-0}" == "1" ]]; then
    echo "[startup] KARPO_VALIDATE_ONLY=1 -> discovery complete; exiting"
    exit 0
fi

# --- 3. CUDA forward-compatibility probe --------------------------------------
# Use the image's native CUDA when the host driver is new enough; prepend the
# bundled compat libcuda only when the host driver is older.
IMAGE_CUDA_VERSION="${IMAGE_CUDA_VERSION:-13000}"
export IMAGE_CUDA_VERSION
_cuda_probe() {
    python3 - <<'PY'
import ctypes, os, sys
need = int(os.environ.get("IMAGE_CUDA_VERSION", "13000"))
try:
    lib = ctypes.CDLL("libcuda.so.1")
except OSError:
    sys.exit(201)
drv = ctypes.c_int(0)
if lib.cuDriverGetVersion(ctypes.byref(drv)) != 0:
    sys.exit(204)
sys.stderr.write("[probe] libcuda max CUDA=%d, image needs=%d\n" % (drv.value, need))
rc = lib.cuInit(0)
if rc != 0:
    sys.exit(rc if rc < 256 else 202)
if drv.value < need:
    sys.exit(10)
n = ctypes.c_int()
rc = lib.cuDeviceGetCount(ctypes.byref(n))
if rc != 0:
    sys.exit(rc if rc < 256 else 203)
sys.exit(0 if n.value > 0 else 100)
PY
}

_HOST_CUDA="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9.]+' | head -1 || true)"
if _cuda_probe; then
    echo "[startup] native host driver is sufficient (${_HOST_CUDA:-unknown}); forward-compat not needed"
else
    _probe_rc=$?
    if [[ "$_probe_rc" -eq 100 ]]; then
        echo "[startup] FATAL: CUDA initialized but no GPU is visible (rc=100)" >&2
        exit 1
    fi
    echo "[startup] native libcuda insufficient (rc=${_probe_rc}; host=${_HOST_CUDA:-unknown}); trying forward-compat" >&2
    for COMPAT in /usr/local/cuda/compat /usr/local/cuda-13.0/compat /usr/local/cuda-13/compat; do
        if compgen -G "${COMPAT}/libcuda.so*" >/dev/null 2>&1; then
            export LD_LIBRARY_PATH="${COMPAT}:${LD_LIBRARY_PATH:-}"
            echo "[startup] forward-compat enabled via ${COMPAT}"
            break
        fi
    done
fi

# --- 4. nginx edge on OICM port 8080 -------------------------------------------
PORT="${PORT:-8080}"
INTERNAL_PORT="${INTERNAL_PORT:-18440}"
PROXY_READ_TIMEOUT="${PROXY_READ_TIMEOUT:-65}"
if [[ ! "$PORT" =~ ^[0-9]+$ ]] || [[ ! "$INTERNAL_PORT" =~ ^[0-9]+$ ]]; then
    echo "[startup] FATAL: PORT and INTERNAL_PORT must be numeric" >&2
    exit 1
fi
if [[ ! "$PROXY_READ_TIMEOUT" =~ ^[0-9]+$ ]] || (( 10#$PROXY_READ_TIMEOUT == 0 )); then
    echo "[startup] FATAL: PROXY_READ_TIMEOUT must be a positive whole number of seconds" >&2
    exit 1
fi
export PORT INTERNAL_PORT PROXY_READ_TIMEOUT

echo "=== [startup] diagnostics ==="
date -u
uname -a
nvidia-smi || true
free -h || true
python3 --version
python3 -c 'import torch; avail=torch.cuda.is_available(); cap=torch.cuda.get_device_capability() if avail else None; print(f"torch={torch.__version__} cuda_available={avail} capability={cap}")' || true

echo "=== [startup] rendering nginx ${PORT} -> 127.0.0.1:${INTERNAL_PORT} (read timeout ${PROXY_READ_TIMEOUT}s) ==="
sed -e "s/__PORT__/${PORT}/g" \
    -e "s/__INTERNAL_PORT__/${INTERNAL_PORT}/g" \
    -e "s/__PROXY_READ_TIMEOUT__/${PROXY_READ_TIMEOUT}/g" \
    /app/nginx.conf.template > /tmp/nginx.conf
nginx -t -c /tmp/nginx.conf
nginx -c /tmp/nginx.conf
NGINX_PID="$(cat /tmp/nginx.pid)"

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "${NGINX_PID:-}" ]]; then
        kill "$NGINX_PID" 2>/dev/null || true
    fi
}
on_signal() {
    cleanup
    exit 0
}
trap on_signal TERM INT
trap cleanup EXIT

# --- 5. Native Karpo server via torchrun ---------------------------------------
MAX_LENGTH="${MAX_LENGTH:-32768}"
if [[ ! "$MAX_LENGTH" =~ ^[0-9]+$ ]] || (( 10#$MAX_LENGTH == 0 )); then
    echo "[startup] FATAL: MAX_LENGTH must be a positive whole number" >&2
    exit 1
fi
KARPO_NPROC="${KARPO_NPROC:-1}"
if [[ ! "$KARPO_NPROC" =~ ^[0-9]+$ ]] || (( 10#$KARPO_NPROC == 0 )); then
    echo "[startup] FATAL: KARPO_NPROC must be a positive whole number" >&2
    exit 1
fi
MASTER_PORT="${MASTER_PORT:-29500}"
MODEL_NAME="${MODEL_ID:-${MODEL_NAME:-karpo-decision-31b}}"
KARPO_SERVE_MODE="${KARPO_SERVE_MODE:-native}"
case "$KARPO_SERVE_MODE" in
    native|batch) ;;
    *)
        echo "[startup] FATAL: KARPO_SERVE_MODE must be native or batch, got '${KARPO_SERVE_MODE}'" >&2
        exit 1
        ;;
esac

if [[ "$KARPO_SERVE_MODE" == "batch" ]]; then
    for var in KARPO_BATCH_REQUESTS KARPO_BATCH_TOKENS; do
        val="${!var:-}"
        if [[ ! "$val" =~ ^[1-9][0-9]*$ ]]; then
            echo "[startup] FATAL: ${var} must be a positive whole number, got '${val}'" >&2
            exit 1
        fi
    done
    if [[ ! "${KARPO_BATCH_WAIT_MS:-}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "[startup] FATAL: KARPO_BATCH_WAIT_MS must be a non-negative number, got '${KARPO_BATCH_WAIT_MS:-}'" >&2
        exit 1
    fi
    if [[ ! -f /app/batch_serve.py ]]; then
        echo "[startup] FATAL: batch mode requires /app/batch_serve.py" >&2
        exit 1
    fi
fi

set -f
# shellcheck disable=SC2206
extra_args=(${EXTRA_ARGS})
set +f

if [[ "$KARPO_SERVE_MODE" == "batch" ]]; then
    SERVER_CMD=(/app/batch_serve.py)
    echo "=== [startup] launching karpo_decision.serve.server with BatchRunner ==="
    echo "batch_requests=${KARPO_BATCH_REQUESTS} batch_tokens=${KARPO_BATCH_TOKENS} wait_ms=${KARPO_BATCH_WAIT_MS}"
else
    SERVER_CMD=(-m karpo_decision.serve.server)
    echo "=== [startup] launching karpo_decision.serve.server ==="
fi
echo "checkpoint=${MODEL_DIR} host=127.0.0.1 internal_port=${INTERNAL_PORT} public_port=${PORT}"
echo "name=${MODEL_NAME} max_length=${MAX_LENGTH} nproc=${KARPO_NPROC} extra_args=${EXTRA_ARGS:-<empty>}"

KARPO_BATCH_REQUESTS="${KARPO_BATCH_REQUESTS:-}" \
KARPO_BATCH_TOKENS="${KARPO_BATCH_TOKENS:-}" \
KARPO_BATCH_WAIT_MS="${KARPO_BATCH_WAIT_MS:-}" \
torchrun --standalone --nproc_per_node "$KARPO_NPROC" --master_port "$MASTER_PORT" \
    "${SERVER_CMD[@]}" \
    --checkpoint "$MODEL_DIR" \
    --host 127.0.0.1 \
    --port "$INTERNAL_PORT" \
    --name "$MODEL_NAME" \
    --max-length "$MAX_LENGTH" \
    ${extra_args[@]+"${extra_args[@]}"} &
SERVER_PID=$!

wait "$SERVER_PID"
