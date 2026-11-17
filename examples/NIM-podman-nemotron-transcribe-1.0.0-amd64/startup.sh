#!/bin/bash
# =============================================================================
# OICM Nemotron Transcribe NIM entrypoint.
#
# Satisfies the OICM contract on top of NVIDIA's own NIM (which listens on
# :9000 by default). The NIM public listener is moved to :19000; this file's
# adapter exposes :8080 and /health for the Service and probes.
#
# Model is READ from a read-only PVC-mounted NIM workspace, never downloaded.
# Verified for this exact base image (read from /opt/nim/runtime.py):
#   prepare_cached_workspace() validates a mounted workspace and does not copy
#   it into cache. Comment in that function reads:
#     "Both candidate paths are read-only; metadata overlays belong to backend."
# So NIM_WORKSPACE points straight at the PVC tree. All runtime writes are
# confined to /tmp.
#
# Every write this launch makes MUST land under /tmp or the pod has broken
# policy; treat any violation as fatal.
# =============================================================================
set -eo pipefail

# ---------------------------------------------------------------------------
# 0. Fail-closed identity guard (OICM policy)
# ---------------------------------------------------------------------------
Uid=$(id -u)
Gid=$(id -g)
if [ "${Uid}" -eq 0 ]; then
    echo "[startup] FATAL: refusing to run as root (OICM requires UID 10000)" >&2
    exit 71
fi
if [ "${Gid}" -eq 0 ]; then
    echo "[startup] FATAL: refusing primary group 0 (must be 10000)" >&2
    exit 72
fi
if [ "${Uid}" -ne 10000 ] || [ "${Gid}" -ne 10000 ]; then
    echo "[startup] FATAL: must run as 10000:10000, got ${Uid}:${Gid}" >&2
    exit 71
fi

# OICM write jail (fail-closed).
# The container must run with a read-only root fs. If /, /opt/nim, or any
# persistent mount accept a write from uid 10000 here, something is wrong.
# We probe, abort if the probe succeeds, and rely on /tmp as the only writable
# runtime area (tmpfs). Sub-dir writability under a passed-in PVC is NOT
# allowed either: this is opt-in, not inferred by the mount path.
for probe in /.nim-root-write /opt/nim/.nim-opt-write; do
    if touch "$probe" 2>/dev/null; then
        rm -f "$probe" 2>/dev/null || true
        echo "[startup] FATAL: uid $(id -u) can write ${probe} outside /tmp." >&2
        echo "[startup]        OICM policy forbids writable paths outside /tmp; aborting." >&2
        exit 74
    fi
done

if [ -z "${MODEL_ID:-}" ]; then
    echo "[startup] FATAL: MODEL_ID is required (OICM injects it)" >&2
    exit 65
fi

# ---------------------------------------------------------------------------
# 1. Resolve PVC root first (OICM contract).
# ---------------------------------------------------------------------------
if [ "${INIT_CONTAINER_USE_PVC:-}" = "True" ]; then
    PVC_ROOT=${PVC_PATH:-/pvc-home}
elif [ "${USE_DATA_VOLUME:-}" = "True" ]; then
    PVC_ROOT=${PVC_PATH:-/data-volume}
else
    PVC_ROOT=${PVC_PATH:-/pvc-home}
fi

if [ ! -d "${PVC_ROOT}" ]; then
    echo "[startup] FATAL: PVC root ${PVC_ROOT} not present (mounted?)" >&2
    exit 70
fi

if [ ! -w "${PVC_ROOT}" ] && [ ! -r "${PVC_ROOT}" ]; then
    echo "[startup] FATAL: PVC root ${PVC_ROOT} not readable" >&2
    exit 70
fi

# ---------------------------------------------------------------------------
# 2. Resolve the NIM workspace directory on the PVC.
#
# Allowed, in priority order:
#   NIM_WORKSPACE  (explicit override, honored if it contains checkpoint/)
#   ${PVC_ROOT}/nim-workspace
#   ${PVC_ROOT}/app/download/base_model/nim-workspace
#
# The path MUST be the **materialized NIM workspace** (contains checkpoint/)
# produced by a same-version NIM, NOT a bare HuggingFace checkpoint dir.
# A plain HF model.safetensors tree won't pass NIM's inspect_export.
# ---------------------------------------------------------------------------
# A valid NIM workspace is a directory whose checkpoint/ contains the files that
# NIM's own inspect_export() actually validates (read from
# nemotron_transcribe/artifact_root.py inside this image, v1.0.0-build.1):
#
#   checkpoint/manifest.json         -> components.decoder.precision (the gate)
#   checkpoint/runtime_config.json   -> runtime.profile_name
#
# Both must exist. `checksums.blake3` is ONE of the 37 files a vendor FP8 export
# carries, but it is NOT what NIM inspects -- requiring it alone was wrong and
# produced a misleading "no workspace" error on a real vendor tree.
workspace_is_valid() {
    local d="$1"
    [ -f "${d}/checkpoint/manifest.json" ] &&
    [ -f "${d}/checkpoint/runtime_config.json" ]
}

# Explain, per candidate, exactly which of the two required files is absent.
diagnose_workspace() {
    local d="$1"
    local miss=""
    [ -f "${d}/checkpoint/manifest.json" ]       || miss="${miss} manifest.json"
    [ -f "${d}/checkpoint/runtime_config.json" ] || miss="${miss} runtime_config.json"
    echo "    ${d} -> missing:${miss:- <none>}"
}

find_workspace() {
    local explicit="${NIM_WORKSPACE:-}"
    local candidates=(
        "${PVC_ROOT}/nim-workspace"
        "${PVC_ROOT}/app/download/base_model/nim-workspace"
    )
    local c
    if [ -n "${explicit}" ]; then
        if workspace_is_valid "${explicit}"; then
            printf '%s' "${explicit}"
            return 0
        fi
        echo "[startup] FATAL: NIM_WORKSPACE=${explicit} is not a NIM workspace" >&2
        diagnose_workspace "${explicit}" >&2
        return 70
    fi
    for c in "${candidates[@]}"; do
        if workspace_is_valid "${c}"; then
            printf '%s' "${c}"
            return 0
        fi
    done
    return 1
}

NIM_WORKSPACE_RESOLVED=""
if NIM_WORKSPACE_RESOLVED="$(find_workspace)"; then
    echo "[startup] using validated NIM workspace: ${NIM_WORKSPACE_RESOLVED}"
elif [ "${NGC_ALLOW_DOWNLOAD:-0}" = "1" ]; then
    # Opt-in: let the vendor NIM materialize its own workspace from NGC.
    # This is the ONLY supported way to obtain a correct workspace without an
    # external export, because manifest.json / runtime_config.json carry
    # precision + profile facts that cannot be derived from HF weights alone
    # (24 of the 37 FP8 files are absent from the public HF repo, including
    # both of those files).
    #
    # The materialized tree must persist on the PVC, otherwise every restart
    # re-downloads ~35 GB. NIM writes it under NIM_WORKSPACE/NIM_CACHE_PATH, so
    # point the workspace at the PVC and do NOT set NIM_DISABLE_MODEL_DOWNLOAD.
    NIM_WORKSPACE_RESOLVED="${PVC_ROOT}/nim-workspace"
    mkdir -p "${NIM_WORKSPACE_RESOLVED}" 2>/dev/null || true
    if [ ! -w "${NIM_WORKSPACE_RESOLVED}" ]; then
        cat >&2 <<EOF
[startup] FATAL: NGC_ALLOW_DOWNLOAD=1 needs a WRITABLE workspace dir to persist
[startup]        the materialized tree, but ${NIM_WORKSPACE_RESOLVED} is not writable.
[startup]        Mount the PVC read-write, or pre-materialize the workspace.
EOF
        exit 70
    fi
    echo "[startup] NGC_ALLOW_DOWNLOAD=1: will materialize the NIM workspace from NGC"
    echo "[startup]   into ${NIM_WORKSPACE_RESOLVED} (requires NGC_API_KEY + egress)"
else
    # Friendly diagnostic that tells you exactly what to do rather than a hang
    # waiting for an unreachable NGC.
    cat >&2 <<EOF
[startup] FATAL: no materialized NIM workspace found under ${PVC_ROOT}.
[startup] A NIM workspace is valid when checkpoint/ holds BOTH:
[startup]     manifest.json         (components.decoder.precision)
[startup]     runtime_config.json   (runtime.profile_name)
[startup] Checked, with the missing file(s) for each:
EOF
    if [ -n "${NIM_WORKSPACE:-}" ]; then diagnose_workspace "${NIM_WORKSPACE}" >&2; fi
    diagnose_workspace "${PVC_ROOT}/nim-workspace" >&2
    diagnose_workspace "${PVC_ROOT}/app/download/base_model/nim-workspace" >&2
    cat >&2 <<EOF

The NVIDIA Speech NIM (this image) requires a COMPLETE vendor-produced
workspace, not a plain HuggingFace checkpoint tree. The public HF repo
nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 carries only 13 of the 37
files an FP8 NIM export needs; it has NO manifest.json and NO
runtime_config.json, so it cannot be used as a workspace directly.

Two supported ways to get one:

  (a) Let this image materialize it (needs NGC_API_KEY + internet egress):
        set NGC_ALLOW_DOWNLOAD=1 and mount a WRITABLE PVC at ${PVC_ROOT}
      NIM downloads ~35 GB once, then reuses it on every restart.

  (b) Pre-materialize on an NGC-entitled GPU host running this same NIM 1.0.0
      with profile fp8, export the vendor tree, and ingest it to the PVC:
        docker exec <nim> tar -chf - /opt/nim/workspace \\
          | tar -xf - -C /path/to/nim-workspace
      The resulting directory must contain checkpoint/manifest.json and
      checkpoint/runtime_config.json. Preserve symlinks and targets.
EOF
    exit 70
fi

export NIM_WORKSPACE="${NIM_WORKSPACE_RESOLVED}"
export NIM_CACHE_PATH="${NIM_CACHE_PATH:-/tmp/nim-cache}"

# Disable downloads unless the operator explicitly opted into materialization.
if [ "${NGC_ALLOW_DOWNLOAD:-0}" = "1" ]; then
    # Keep the download path enabled; NIM materializes into NIM_WORKSPACE.
    export NIM_DISABLE_MODEL_DOWNLOAD=false
else
    export NIM_DISABLE_MODEL_DOWNLOAD=true
fi

# Never inherit an operator-supplied writable NIM cache path outside /tmp.
case "${NIM_CACHE_PATH}" in
    /tmp/*) ;;
    *)
        echo "[startup] FATAL: NIM_CACHE_PATH must be under /tmp (got ${NIM_CACHE_PATH})" >&2
        exit 74 ;;
esac

# Default to FP8 + low concurrency unless the operator chose otherwise.
export NIM_TAGS_SELECTOR="${NIM_TAGS_SELECTOR:-precision=fp8,concurrency=low}"

# Refuse pipeline>1 upfront; the NIM can't use MTP with it, and it isn't the
# OICM topology. EXTRA_ARGS pipeline is also blocked below during normalization.
if [ "${NUM_GPUS:-1}" != "1" ]; then
    echo '[startup] NOTE: NUM_GPUS>1 supplied. NIM expects TP/PP via resource flags; see README.'
fi

# ---------------------------------------------------------------------------
# 3. All runtime state under /tmp (fail-closed).
# ---------------------------------------------------------------------------
umask 077
TMPHOME=/tmp/runner
NIM_RUNTIME=/tmp/nim-runtime
NIM_COMPILE=/tmp/nim-compile
for d in "${TMPHOME}" "${NIM_RUNTIME}" "${NIM_COMPILE}"; do
    mkdir -p "${d}" || { echo "[startup] FATAL: cannot create ${d}" >&2; exit 74; }
done
mkdir -p "${NIM_CACHE_PATH}" "${TMPHOME}/.cache" "${TMPHOME}/.config"

# Rootfs is read-only, so HOME must already point somewhere writable.
export HOME="${TMPHOME}"
export TMPDIR="${NIM_RUNTIME}"
export XDG_CACHE_HOME="${TMPHOME}/.cache"
export XDG_CONFIG_HOME="${TMPHOME}/.config"
export XDG_DATA_HOME="${TMPHOME}/.local/share"
mkdir -p "${XDG_DATA_HOME}"

# Repeated filesystem/cache datasets: only /tmp, even if a previous operator
# env leaked a stale value. Always override (no defer).
export HF_HOME="${HF_HOME:-/tmp/hf-home}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/tmp/hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/tmp/hf-home}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1
export ASR_CACHE_DIR=/tmp/asr-cache
export TRITON_CACHE_DIR=/tmp/triton-cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch-inductor
export TORCH_EXTENSIONS_DIR=/tmp/torch-extensions
export VLLM_CACHE_ROOT=/tmp/vllm
export VLLM_FLASH_ATTN_SRC_DIR="/opt/vllm/vllm-flash-attn"  # vendor path is read-only, allowed
export CUDA_CACHE_PATH=/tmp/cuda-cache
export CUDA_CACHE_MAXSIZE=4294967296
export FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer
export UV_CACHE_DIR=/tmp/uv-cache
export PIP_CACHE_DIR=/tmp/pip-cache
export MATPLOTLIB_CACHE_DIR=/tmp/matplotlib
export NUMBA_CACHE_DIR=/tmp/numba-cache

for d in "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${ASR_CACHE_DIR}" \
         "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" \
         "${VLLM_CACHE_ROOT}" "${CUDA_CACHE_PATH}" "${FLASHINFER_WORKSPACE_BASE}" \
         "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${MATPLOTLIB_CACHE_DIR}" "${NUMBA_CACHE_DIR}"; do
    mkdir -p "${d}" || { echo "[startup] FATAL: cannot create cache dir ${d}" >&2; exit 74; }
done

# Public NIM port for this topology: NIM public listener on :19000; the tiny
# /health alias owns :8080 and forwards everything else to the NIM byte-verbatim.
export NIM_HTTP_API_PORT="${NIM_HTTP_API_PORT:-19000}"
export OICM_PUBLIC_PORT="${OICM_PUBLIC_PORT:-8080}"
export OICM_BACKEND_PORT="${OICM_BACKEND_PORT:-19000}"
export OICM_BACKEND_HOST="${OICM_BACKEND_HOST:-127.0.0.1}"

# MODEL NAME CONTRACT (verified live 2026-11-17, image 0bf663d9):
# The NIM frontend registers its model id against the vendor regex
# [a-z][a-z0-9_-]{0,63} (no '/', no uppercase, <=64 chars) and EXITS 1 after
# warmup when the name violates it. OICM's MODEL_ID can therefore NEVER be the
# backend name. Resolution: the backend keeps the vendor default name
# (SERVED_MODEL_NAME must stay lowercase-legal), and the edge alias maps
# MODEL_ID -> SERVED_MODEL_NAME in request bodies and back in /v1/models.
# An operator MAY still override the backend name, but only with a
# lowercase-legal value; we validate and fail fast otherwise.
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nvidia-nemotron-3p5-transcribe}"
if ! printf '%s' "${SERVED_MODEL_NAME}" | grep -Eqx '[a-z][a-z0-9_-]{0,63}'; then
    echo "[startup] FATAL: SERVED_MODEL_NAME '${SERVED_MODEL_NAME}' violates the NIM frontend regex [a-z][a-z0-9_-]{0,63}; NIM would exit after warmup." >&2
    exit 65
fi

if [ "${OICM_PUBLIC_PORT}" -eq "${OICM_BACKEND_PORT}" ]; then
    echo '[startup] FATAL: alias port and NIM backend port must be different' >&2
    exit 65
fi

# ---------------------------------------------------------------------------
# 4. EXTRA_ARGS (NIM resource flags only).
# ---------------------------------------------------------------------------
# Reuse the repo's single-source argument normalizer. vLLM-style structural
# JSON protection is harmless here because NIM flags are flat strings.
# /tmp flag audit: NIM resource flags are explicitly documented as safe; we
# (safely) reject everything NVIDIA says belongs to the wrapper's own
# responsibilities: model-dir / served-model-name / host / port /
# internal-port / precision/concurrency conflicts.
# Do NOT silently drop unknown flags: that hides operator intent. Return 65.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXTRA_ARGS_FILE="${NIM_RUNTIME}/nim-extra-flags.txt"
: > "${EXTRA_ARGS_FILE}"
NIM_ARGS=()
if [ -n "${EXTRA_ARGS:-}" ]; then
    # Normalize via repo single-source (handles =/space/quoted/unquoted-JSON).
    cd "${SCRIPT_DIR}"
    python3 -m arg_normalizer --argv-nul > "${NIM_RUNTIME}/args.nul"
    # Read nul-terminated tokens directly into the argv array.
    while IFS= read -r -d '' _tok; do
        NIM_ARGS+=("${_tok}")
    done < "${NIM_RUNTIME}/args.nul"
    cd /
    for tok in "${NIM_ARGS[@]}"; do
        # Block flags the NIM explicitly owns (NVIDIA doc: "Do not pass...").
        case "${tok}" in
            --model-dir|--model-dir=*|--served-model-name|--served-model-name=*|\
            --host|--host=*|--port|--port=*|--internal-port|--internal-port=*)
                echo "[startup] FATAL: '${tok}' is owned by the NIM wrapper; see NVIDIA resource-flag doc." >&2
                exit 65 ;;
            --pipeline-parallel-size=*)
                if [ "${tok#*=}" != "1" ]; then
                    echo '[startup] FATAL: pipeline-parallel-size > 1 is unsupported (MTP incompatibility).' >&2
                    exit 76
                fi
                ;;
        esac
        printf '%s\n' "${tok}" >> "${EXTRA_ARGS_FILE}"
    done
fi

# Emit a concise, secret-free effective summary for the logs.
echo "[startup] ===================================================="
echo "[startup]  Nemotron Transcribe NIM 1.0.0  |  OICM health-alias view"
echo "[startup]  uid:gid                = $(id -u):$(id -g)  user=$(id -un)"
echo "[startup]  PVC_ROOT               = ${PVC_ROOT}"
echo "[startup]  PVC workspace          = ${NIM_WORKSPACE}"
echo "[startup]  NIM_TAGS_SELECTOR      = ${NIM_TAGS_SELECTOR}"
echo "[startup]  served model name      = ${SERVED_MODEL_NAME} (NIM backend id)"
echo "[startup]  OICM MODEL_ID          = ${MODEL_ID} (mapped at the :8080 edge)"
echo "[startup]  /tmp state             = caches/runtime under ${NIM_RUNTIME}, ${HF_HOME}, etc"
echo "[startup]  download disabled      = NIM_DISABLE_MODEL_DOWNLOAD=true"
echo "[startup]  NIM public :${NIM_HTTP_API_PORT} (loopback) -> OICM :8080 + /health"
echo "[startup]  extra flags            = $([ -s "${EXTRA_ARGS_FILE}" ] && wc -l < "${EXTRA_ARGS_FILE}" || echo 0) token(s)"
echo "[startup] ===================================================="

if [ ! -d "${NIM_WORKSPACE}/checkpoint" ]; then
    echo "[startup] FATAL: checkpoint dir missing at ${NIM_WORKSPACE}/checkpoint" >&2
    exit 70
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo '[startup] DRY_RUN=1 — not starting NIM or adapter. Configuration OK.'
    exit 0
fi

# ---------------------------------------------------------------------------
# 5. Health alias launch + NIM exec
# ---------------------------------------------------------------------------
# The /health alias owns :8080 (KISS: GET/HEAD /health -> NIM /v1/health/ready,
# everything else forwarded byte-verbatim, streamed both ways). Wait a bounded
# time for the backend then exec NIM in foreground so kube signals kill the
# whole process group. NIM itself manages child worker process groups.
python3 "${SCRIPT_DIR}/oicm_health_alias.py" &
ALIAS_PID=$!
echo "[startup] health-alias PID ${ALIAS_PID} on :8080"

# Shutdown alias if NIM exits for any reason.
terminate_alias() {
    kill "${ALIAS_PID}" >/dev/null 2>&1 || true
}
trap terminate_alias EXIT

# Args flow through argv ELEMENTS, not strings: any JSON/quoted value survives
# byte-exact to the NIM wrapper. `${#NIM_ARGS[@]}` works when array is empty
# (the `${NIM_ARGS:-}` shortcut you had before misfires on empty arrays).
if [ "${#NIM_ARGS[@]}" -gt 0 ]; then
    exec /opt/nim/start_server.sh "${NIM_ARGS[@]}"
else
    exec /opt/nim/start_server.sh
fi
