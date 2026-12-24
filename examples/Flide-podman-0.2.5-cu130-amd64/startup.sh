#!/usr/bin/env bash
# =============================================================================
# OICM startup harness for the Flide 0.2.5 inference image.
#
# Responsibilities:
#   1. Resolve the model volume/path from OICM's PVC env vars.
#   2. Discover the model root (or honor MODEL_DOWNLOAD_FOLDER), so a dirty PVC
#      containing app/download/base_model or nested model folders still works.
#   3. Point HOME and all caches at writable /tmp (OICM rootfs is read-only).
#   4. Probe CUDA and log the H200 device/capability (fail fast on bad runtime).
#   5. Normalize OICM's EXTRA_ARGS with the shared arg_normalizer.py.
#   6. Select --quantize: explicit EXTRA_ARGS > FLIDE_QUANTIZE > auto-detect
#      stored FP8.  d3-turbo-FP8 is compressed-tensors FP8 and Flide 0.2.5
#      needs --quantize fp8 explicitly.
#   7. Exec `flide serve` on the OICM contract port 8080 with MODEL_ID as
#      --name.  OICM owns host/port, so those flags are appended last.
#
# Operator-controlled env (all optional):
#   PVC_PATH, USE_DATA_VOLUME, INIT_CONTAINER_USE_PVC   OICM volume contract
#   MODEL_DOWNLOAD_FOLDER                               explicit model dir override
#   MODEL_ID                                            served model name -> --name
#   FLIDE_QUANTIZE                                      fp8 | int8
#   EXTRA_ARGS / FLIDE_EXTRA_ARGS                       OICM server arguments
#   FLIDE_SKIP_GPU_CHECK=1                              offline smoke tests only
#   FLIDE_DRY_RUN=1                                     print final argv and exit
# =============================================================================

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { printf '[startup] %s\n' "$*"; }
die() { printf '[startup] FATAL: %s\n' "$*" >&2; exit 1; }

has_flag() {
    local flag="$1"
    shift
    local token
    for token in "$@"; do
        case "$token" in
            "$flag"|"$flag"=*) return 0 ;;
        esac
    done
    return 1
}

# --- 1. Base volume resolution ----------------------------------------------
if [[ "${INIT_CONTAINER_USE_PVC:-}" == "True" ]]; then
    BASE_PATH="${PVC_PATH:-/pvc-home}"
    log "INIT_CONTAINER_USE_PVC=True -> model base: ${BASE_PATH}"
elif [[ "${USE_DATA_VOLUME:-}" == "True" ]]; then
    BASE_PATH="${PVC_PATH:-/data-volume}"
    log "USE_DATA_VOLUME=True -> model base: ${BASE_PATH}"
else
    if [[ -n "${PVC_PATH:-}" ]]; then
        BASE_PATH="${PVC_PATH}"
    else
        BASE_PATH="/tmp/oicm"
        mkdir -p "${BASE_PATH}" || die "cannot create ${BASE_PATH}"
    fi
    log "no volume flag -> model base: ${BASE_PATH}"
fi
export BASE_PATH

# --- 2. Model root discovery ------------------------------------------------
MODEL_MANIFEST=""
if [[ -n "${MODEL_DOWNLOAD_FOLDER:-}" && -f "${MODEL_DOWNLOAD_FOLDER}/config.json" ]]; then
    MODEL_ROOT="${MODEL_DOWNLOAD_FOLDER}"
    MODEL_MANIFEST="${MODEL_DOWNLOAD_FOLDER}/config.json"
    log "operator MODEL_DOWNLOAD_FOLDER -> ${MODEL_ROOT}"
else
    # Sort by shallowest depth first (so a component/vision config.json does
    # not win over the model root), newest mtime as tiebreaker.
    TARGET_MANIFEST=$(
        find "${BASE_PATH}" -maxdepth 10 -type f -name config.json \
            -printf '%d %T@ %p\n' 2>/dev/null \
        | sort -k1,1n -k2,2nr \
        | head -n 1 \
        | cut -d' ' -f3- \
        || true
    )
    [[ -n "${TARGET_MANIFEST}" ]] || die "no config.json found under ${BASE_PATH} (up to depth 10); set MODEL_DOWNLOAD_FOLDER to override or mount the model PVC"
    MODEL_ROOT="$(dirname "${TARGET_MANIFEST}")"
    MODEL_MANIFEST="${TARGET_MANIFEST}"
    log "discovered model root: ${MODEL_ROOT} (manifest: ${MODEL_MANIFEST})"
fi
[[ -f "${MODEL_MANIFEST}" ]] || die "model config.json missing: ${MODEL_MANIFEST}"
export MODEL_DOWNLOAD_FOLDER="${MODEL_ROOT}"

if [[ -f "${MODEL_DOWNLOAD_FOLDER}/decision_config.json" ]]; then
    [[ -f "${MODEL_DOWNLOAD_FOLDER}/readout.safetensors" ]] || die "d3 model at ${MODEL_DOWNLOAD_FOLDER} is missing readout.safetensors"
    [[ -f "${MODEL_DOWNLOAD_FOLDER}/d3_runtime.py" ]] || die "d3 model at ${MODEL_DOWNLOAD_FOLDER} is missing d3_runtime.py"
    log "d3 model files present (decision_config.json, readout.safetensors, d3_runtime.py)"
fi

# --- 3. Writable caches -----------------------------------------------------
# OICM runs with a read-only rootfs and HOME=/home/runner; all runtime writes
# (HF cache, Triton JIT cache/bundles, Flide scratch) must go to /tmp.
export HOME=/tmp
export TMPDIR=/tmp
export XDG_CACHE_HOME=/tmp/.cache
export HF_HOME=/tmp/hf
export HF_HUB_CACHE=/tmp/hf/hub
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRITON_CACHE_DIR=/tmp/triton
export TRITON_HOME=/tmp
export FLIDE_CACHE=/tmp/flide
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor

mkdir -p \
    "${HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" \
    "${HF_HOME}" "${HF_HUB_CACHE}" \
    "${TRITON_CACHE_DIR}" "${FLIDE_CACHE}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    || die "cannot create writable runtime cache directories under /tmp"

# --- 4. CUDA diagnostic -----------------------------------------------------
if [[ "${FLIDE_SKIP_GPU_CHECK:-0}" == "1" ]]; then
    log "FLIDE_SKIP_GPU_CHECK=1 -> skipping CUDA probe (offline validation only)"
else
    python3 - <<'PY' || die "CUDA probe failed; check GPU allocation/driver injection (set FLIDE_SKIP_GPU_CHECK=1 only for offline tests)"
import torch

print(
    f"[startup] torch={torch.__version__} cuda={torch.version.cuda} "
    f"available={torch.cuda.is_available()}"
)
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is False")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(
        f"[startup] gpu{i}: {props.name} "
        f"cc={props.major}.{props.minor} "
        f"mem={props.total_memory / 2**30:.1f}GiB"
    )
PY
fi

# --- 5. Normalize operator EXTRA_ARGS ---------------------------------------
EXTRA_ARGS_ARR=()
if [[ -n "${EXTRA_ARGS:-}${FLIDE_EXTRA_ARGS:-}" ]]; then
    while IFS= read -r -d '' _tok; do
        EXTRA_ARGS_ARR+=("${_tok}")
    done < <(cd "${SCRIPT_DIR}" && python3 -m arg_normalizer --argv-nul)
fi
if [[ "${#EXTRA_ARGS_ARR[@]}" -gt 0 ]]; then
    log "operator extra args (${#EXTRA_ARGS_ARR[@]} tokens): ${EXTRA_ARGS_ARR[*]}"
fi

# --- 6. Quantization selection ----------------------------------------------
# Explicit --quantize in EXTRA_ARGS always wins.  Otherwise FLIDE_QUANTIZE if
# set, otherwise auto-detect stored FP8 from the checkpoint config.  Flide
# 0.2.5 requires --quantize fp8 for compressed-tensors FP8 checkpoints such as
# vllm-sr/d3-turbo-FP8.
QUANT_ARGS=()
if [[ -n "${FLIDE_QUANTIZE:-}" ]]; then
    case "${FLIDE_QUANTIZE}" in
        fp8|int8) ;;
        *) die "FLIDE_QUANTIZE must be 'fp8' or 'int8', got '${FLIDE_QUANTIZE}'" ;;
    esac
fi

if has_flag --quantize "${EXTRA_ARGS_ARR[@]}"; then
    log "using --quantize from EXTRA_ARGS"
else
    DETECTED_QUANT=""
    DETECTED_QUANT=$(
        python3 - "${MODEL_DOWNLOAD_FOLDER}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
try:
    cfg = json.loads((root / "config.json").read_text())
except Exception:
    print("")
    raise SystemExit(0)


def find_quantization(obj):
    if isinstance(obj, dict):
        qc = obj.get("quantization_config")
        if isinstance(qc, dict):
            return qc
        for value in obj.values():
            found = find_quantization(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_quantization(value)
            if found:
                return found
    return None


qc = find_quantization(cfg)
if not qc and "quant_method" in cfg:
    qc = cfg
if not isinstance(qc, dict):
    print("")
    raise SystemExit(0)

method = str(qc.get("quant_method", "")).lower()
blob = json.dumps(qc).lower()
if method == "fp8":
    print("fp8")
    raise SystemExit(0)

# compressed-tensors FP8: format/config_groups describe float-quantized with
# 8-bit weights (d3-turbo-FP8 uses "format": "float-quantized", num_bits 8).
def collect_bits(obj, out):
    if isinstance(obj, dict):
        if isinstance(obj.get("num_bits"), (int, float)):
            out.append(obj["num_bits"])
        for value in obj.values():
            collect_bits(value, out)
    elif isinstance(obj, list):
        for value in obj:
            collect_bits(value, out)

bits = []
collect_bits(qc, bits)
is_float8 = ("float-quantized" in blob or "float_quantized" in blob or
             "float8" in blob or "\"fp8\"" in blob or "fp8" in method)
if is_float8 and (not bits or all(b <= 8 for b in bits)):
    print("fp8")
else:
    print("")
PY
    )

    QUANT_VALUE="${FLIDE_QUANTIZE:-${DETECTED_QUANT}}"
    if [[ -n "${QUANT_VALUE}" ]]; then
        QUANT_ARGS=(--quantize="${QUANT_VALUE}")
        if [[ -n "${FLIDE_QUANTIZE:-}" ]]; then
            log "using FLIDE_QUANTIZE=${QUANT_VALUE}"
        else
            log "auto-detected stored ${QUANT_VALUE^^} checkpoint -> adding --quantize=${QUANT_VALUE}"
        fi
    else
        log "no stored 8-bit quantization detected; leaving Flide's native dtype unchanged"
    fi
fi

# --- 7. Launch --------------------------------------------------------------
LAUNCH_ARGS=(serve "--model=${MODEL_DOWNLOAD_FOLDER}")

if [[ -n "${MODEL_ID:-}" ]]; then
    LAUNCH_ARGS+=("--name=${MODEL_ID}")
    log "served model name from MODEL_ID: ${MODEL_ID}"
else
    log "MODEL_ID unset -> omitting --name (Flide derives the name from --model)"
fi

LAUNCH_ARGS+=("${QUANT_ARGS[@]}")
LAUNCH_ARGS+=("${EXTRA_ARGS_ARR[@]}")

# OICM contract: always serve on 0.0.0.0:8080.  Appended last so a stray
# --host/--port in EXTRA_ARGS cannot break OICM's health/routing probes.
LAUNCH_ARGS+=(--host=0.0.0.0 --port=8080)

log "===== exec command ====="
printf '[startup]   %q' flide
printf ' %q' "${LAUNCH_ARGS[@]}"
printf '\n'
log "========================="

if [[ "${FLIDE_DRY_RUN:-0}" == "1" ]]; then
    log "FLIDE_DRY_RUN=1 -> not executing flide serve"
    exit 0
fi

exec flide "${LAUNCH_ARGS[@]}"
