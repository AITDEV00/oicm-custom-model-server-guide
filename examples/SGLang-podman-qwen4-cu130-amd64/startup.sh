#!/bin/bash
# =============================================================================
# OICM SGLang serving entrypoint -- hardened against the REAL OICM runtime.
# Grounded in the live diagnostic + verified follow-ups (mirrors the vLLM
# podman variant; adjusted for SGLang's CLI and env vars):
#
# CURRENT HARNESS NOTES (shared with the v1.0.0 example and verified against
# the qwen4 preview base):
#   1. Launch through `sglang serve` (the recommended entrypoint).
#      `python3 -m sglang.launch_server` still works, but v1.0.0 prints a
#      UserWarning on every boot pointing at `sglang serve`.
#   2. `sglang serve` owns backend routing: it auto-detects LLM vs diffusion
#      from the model. This script passes --model-type explicitly so routing
#      never depends on filesystem sniffing.
#   3. The diffusion server gained --enable-metrics in 1.0.0, so the LLM and
#      diffusion paths now share one metrics flag (v0.5.x could not).
#   4. v1.0.0 moved cache wiring into redirect_third_party_caches(), called at
#      `import sglang`. It uses os.environ.setdefault, so the pins below still
#      win; it only fills the vars this script leaves unset (TILELANG_CACHE_DIR,
#      HUMMING_CACHE_DIR, HUMMING_TMP_DIR, FLASHINFER_WORKSPACE_BASE).
#   5. SGLang 1.0.0 dropped the legacy SMG gRPC server (--smg-grpc-mode and
#      srt/entrypoints/grpc_server.py are gone). Nothing here references it.
#   6. Native diffusion pipelines may have NO model_index.json (e.g. FLUX.3's
#      package directory). Set MODEL_DOWNLOAD_FOLDER or MODEL_CLASS explicitly
#      for those; the manifest crawl below cannot see them.
#
# Fixed by OICM (so handled here, in the image):
#   * Runs as uid 10000 / gid 0, HOME=/home/runner -> OICM RESPECTS the image
#     UID (not an arbitrary UID), but / and /home/runner are READ-ONLY.
#   * Root filesystem is read-only. /tmp is a large, writable, NODE-LOCAL ext4
#     disk (ephemeral: wiped on pod restart/reschedule). The model arrives on
#     the NFS PVC at /pvc-home via OICM's init container (object storage -> PVC).
#   * OICM already exports HF_HOME, TRITON_CACHE_DIR, TORCH_HOME,
#     FLASHINFER_WORKSPACE_BASE, XDG_CACHE_HOME, XDG_CONFIG_HOME, TMPDIR -> /tmp.
#     We DEFER to those and only fill the gaps OICM missed.
#   * Cluster is air-gapped (HF / PyPI unreachable) -> must run fully offline.
#   * CUDA forward-compat is DECIDED AT RUNTIME, never assumed. The GPU fleet is
#   mixed: nodes on R580 / CUDA 13.0 run the cu130 image NATIVELY, while older
#   nodes (R575 / CUDA 12.9, R570 / CUDA 12.8) need the forward-compat libs the
#   base image ships at /usr/local/cuda/compat. We probe the native driver and
#   prepend compat ONLY when the host actually needs it -- forcing compat on a
#   driver that is already new enough loads an OLDER user-mode libcuda than the
#     kernel module and triggers CUDA error 803 at init. See the compat section.
#   * k8s liveness/readiness probes /health, which SGLang serves natively (8080).
#
# Operator-controlled in the OICM UI (so NOT hard-coded here):
#   * Accelerator + slice (MIG slice vs full H200 vs multi-H200), Memory, CPU,
#     Storage/PVC size (can be raised well beyond the diagnostic's 8 GiB),
#     replicas/autoscaling, Task Type, Model Server Arguments (-> EXTRA_ARGS),
#     and arbitrary Environment Variables. This script adapts to those at runtime
#     (e.g. tensor-parallelism follows the allocation; see below).
# =============================================================================

# Abort on any error or failed pipe stage, but do not treat unset vars as
# errors -- OICM legitimately leaves some of its optional flags unset.
set -eo pipefail

# --- 1. Base Volume Resolution ---
# Determine where OICM mounted the storage volume.
if [[ "${INIT_CONTAINER_USE_PVC:-}" == "True" ]]; then
    BASE_PATH=${PVC_PATH:-"/pvc-home"}
    echo "[startup] INIT_CONTAINER_USE_PVC=True -> model base: ${BASE_PATH}"
elif [[ "${USE_DATA_VOLUME:-}" == "True" ]]; then
    BASE_PATH=${PVC_PATH:-"/data-volume"}
    echo "[startup] USE_DATA_VOLUME=True -> model base: ${BASE_PATH}"
else
    BASE_PATH="/tmp/oicm"
    mkdir -p "${BASE_PATH}" || { echo "[startup] FATAL: cannot create ${BASE_PATH}"; exit 1; }
    echo "[startup] no volume flag -> temporary base: ${BASE_PATH}"
fi
export BASE_PATH

# --- 2. Dynamic Model Discovery (Dirty PVC & Subfolder Safe) ---
# First, check if the operator explicitly provided a valid path via environment
# variables. A path is accepted when it holds a recognised manifest, OR when the
# operator also set MODEL_CLASS -- that covers native diffusion pipelines (for
# example FLUX.3) whose package directory ships no model_index.json at all.
if [ -n "${MODEL_DOWNLOAD_FOLDER:-}" ] && { [ -f "${MODEL_DOWNLOAD_FOLDER}/config.json" ] || [ -f "${MODEL_DOWNLOAD_FOLDER}/params.json" ] || [ -f "${MODEL_DOWNLOAD_FOLDER}/model_index.json" ] || [ -n "${MODEL_CLASS:-}" ]; }; then
    # Capture which manifest type the operator's path contains, so section 8
    # can pick the model class (diffusion vs llm) and thus the right
    # parallelism flag. "none" = no manifest on disk; MODEL_CLASS decides.
    if [ -f "${MODEL_DOWNLOAD_FOLDER}/model_index.json" ]; then
        MANIFEST_BASENAME="model_index.json"
    elif [ -f "${MODEL_DOWNLOAD_FOLDER}/config.json" ]; then
        MANIFEST_BASENAME="config.json"
    elif [ -f "${MODEL_DOWNLOAD_FOLDER}/params.json" ]; then
        MANIFEST_BASENAME="params.json"
    else
        MANIFEST_BASENAME="none"
        echo "[startup] No known manifest in ${MODEL_DOWNLOAD_FOLDER}; MODEL_CLASS=${MODEL_CLASS} supplied by the operator, continuing."
    fi
    export MANIFEST_BASENAME
    echo "[startup] Operator explicitly provided valid MODEL_DOWNLOAD_FOLDER: ${MODEL_DOWNLOAD_FOLDER} (manifest: ${MANIFEST_BASENAME})"
else
    # Otherwise, safely scan for the model root manifest.
    #
    # Recognized root manifests:
    #   config.json      -- HuggingFace transformers models (has "model_type")
    #   model_index.json -- diffusers models (ideogram, SDXL, Flux, etc.)
    #   params.json      -- Mistral/GGUF-style models
    #
    # CRITICAL: sort by SHALLOWEST depth first, NOT newest mtime. A diffusers
    # model root has model_index.json (not config.json), and its component
    # subfolders (vae/, transformer/, scheduler/) each have their OWN config.json
    # -- those are component configs, NOT the main model manifest. If we sorted by
    # mtime, a freshly-touched vae/config.json would win and SGLang would try to
    # load the VAE as the main model ("Should have a `model_type` key"). The model
    # root is always at a SHALLOWER depth than its components, so depth-first
    # sorting picks the root manifest and stops before crawling into the model's
    # internal directory structure. Mtime is only a tiebreaker (newest first) for
    # the case where multiple models coexist on a reused PVC at the same depth.
    #
    # CAUTION for speculative-decoding deployments (EAGLE/MTP roadmap): a draft
    # model is a separate model dir with its OWN config.json, pointed to by
    # --speculative-draft-model-path. If the target and draft models share a PVC
    # tree at the same depth, this heuristic can still pick the wrong one. For any
    # speculative-decoding deployment, have OICM set MODEL_DOWNLOAD_FOLDER
    # explicitly so this discovery is bypassed entirely.
    #
    # Note: '|| true' prevents SIGPIPE from crashing the script when head closes
    # the pipe early. find -printf '%d' = depth from start point; sort -k1,1n
    # = depth ascending, -k2,2nr = mtime descending as tiebreaker.
    TARGET_MANIFEST=$(find "${BASE_PATH}" -maxdepth 10 -type f \( -name "config.json" -o -name "params.json" -o -name "model_index.json" \) -printf '%d %T@ %p\n' 2>/dev/null | sort -k1,1n -k2,2nr | head -n 1 | cut -d' ' -f3 || true)

    if [ -z "${TARGET_MANIFEST}" ]; then
        echo "[startup] FATAL: Crawled ${BASE_PATH} (up to 10 levels) but found no config.json, params.json or model_index.json." >&2
        echo "[startup] If this is a native diffusion pipeline with no model_index.json, set MODEL_DOWNLOAD_FOLDER and MODEL_CLASS=diffusion explicitly." >&2
        exit 1
    fi

    # Extract the exact directory containing the manifest to pass to SGLang.
    MODEL_DOWNLOAD_FOLDER=$(dirname "${TARGET_MANIFEST}")
    # Capture which manifest type was found. Section 8 uses it to pick the model
    # class (llm vs diffusion) and therefore the correct parallelism flag.
    # A MODEL_CLASS env value overrides this decision when set.
    MANIFEST_BASENAME="$(basename "${TARGET_MANIFEST}")"
    export MODEL_DOWNLOAD_FOLDER MANIFEST_BASENAME
    echo "[startup] Discovered active model root at: ${MODEL_DOWNLOAD_FOLDER} (manifest: ${MANIFEST_BASENAME})"
fi
export MODEL_DOWNLOAD_FOLDER


# --- 3. Writable HOME + TMPDIR ---
# OICM leaves HOME=/home/runner, which is READ-ONLY. Force to /tmp.
export HOME=/tmp

# Pin TMPDIR defensively. SGLang's inter-process ZMQ sockets are AF_UNIX files
# built via tempfile.NamedTemporaryFile() (PortArgs.init_new: scheduler_input_ipc,
# tokenizer_ipc, detokenizer_ipc, rpc_ipc, metrics_ipc) -- all honor TMPDIR, then
# fall back to /tmp. OICM exports TMPDIR=/tmp already, but a cluster variant that
# doesn't would leave socket creation to Python's default (still /tmp, writable).
# Pinning removes the ambiguity and keeps every transient write on local ext4.
export TMPDIR="${TMPDIR:-/tmp}"

# --- 4. Cache Configurations ---
# Point SGLang and CUDA caches to local ephemeral ext4 (/tmp) to avoid NFS lock
# contention. RE-VERIFIED against the v1.0.0 source
# (python/sglang/srt/environ.py:1558 SGLANG_CACHE_DIR, :1546
# SGLANG_DG_CACHE_DIR, :2791 third_party_cache_defaults):
#   * SGLANG_CACHE_DIR (default ~/.cache/sglang) is SGLang's own cache root.
#     Pinning it to /tmp makes the whole tree (incl. the JIT kernel cache) land
#     predictably.
#   * SGLANG_DG_CACHE_DIR (default ~/.cache/sglang/deep_gemm in 1.0.0 -- it now
#     tracks SGLANG_CACHE_DIR lazily instead of a fixed ~/.cache/deep_gemm) holds
#     the DeepGEMM JIT cache, which fires on Hopper (H200 = SM90) at startup.
#   * TORCHINDUCTOR_CACHE_DIR is the REAL torch.compile cache var (PyTorch's, not
#     a SGLANG_* name). 1.0.0's redirect_third_party_caches() sets it by
#     setdefault, so this explicit pin still wins.
#   * TILELANG_CACHE_DIR / HUMMING_CACHE_DIR / HUMMING_TMP_DIR /
#     FLASHINFER_WORKSPACE_BASE are redirected under SGLANG_CACHE_DIR by
#     1.0.0 automatically. They are left unset on purpose so the redirect owns
#     them and they stay co-located with the rest of the cache tree.
#   * CUDA_CACHE_PATH is NVIDIA's PTX-JIT cache var (genuine NVIDIA env var).
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/tmp/sglang}"
export SGLANG_DG_CACHE_DIR="${SGLANG_DG_CACHE_DIR:-/tmp/sglang/deep_gemm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/sglang/inductor}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/tmp/nv}"
mkdir -p "${SGLANG_CACHE_DIR}" "${SGLANG_DG_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${CUDA_CACHE_PATH}"

# Prometheus multiprocess dir for --enable-metrics. SGLang uses multiprocess
# collection (tokenizer/scheduler/detokenizer are separate processes), so the
# /metrics handler calls prometheus_client.multiprocess.MultiProcessCollector,
# which requires a writable PROMETHEUS_MULTIPROC_DIR.
# RE-VERIFIED against v1.0.0:
#   * LLM: set_prometheus_multiproc_dir() (srt/entrypoints/server_utils.py:43)
#     handles the unset case itself via tempfile.TemporaryDirectory(), which
#     lands under TMPDIR -> /tmp.
#   * Diffusion: configure_metrics() (multimodal_gen/runtime/observability/
#     metrics.py:20) does the same with prefix="sglang-diffusion-metrics-".
#   * The native Rust server (srt/rust_server/config.py:421) does a hard
#     os.environ["PROMETHEUS_MULTIPROC_DIR"] lookup, so an explicit value is
#     still the safest contract.
# We set it explicitly to (a) keep the location predictable and co-located with
# the other SGLang caches, and (b) satisfy the Rust-server path.
# When set, SGLang creates a sub-TemporaryDirectory *inside* this dir, so it
# must exist and be writable -- hence the mkdir. Set BEFORE the server imports
# prometheus_client (it does, via add_prometheus_middleware at startup).
export PROMETHEUS_MULTIPROC_DIR="${PROMETHEUS_MULTIPROC_DIR:-/tmp/sglang/prom}"
mkdir -p "${PROMETHEUS_MULTIPROC_DIR}"

# --- 5. Air-gap Enforcements ---
# Prevent HF/transformers from trying to reach the Hub and hanging at startup.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"


# --- 6. CUDA Forward-Compatibility ---
# CUDA the IMAGE was built for, encoded as 1000*major + 10*minor (cu130 -> 13000).
# This is a property of THIS image's base (FROM ...cu130..., CUDA 13.0.3), not a
# node guess; bump it only when the base image's CUDA changes.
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
    echo "[startup] native host driver is sufficient for the image's CUDA (${_HOST_CUDA:-version unknown}); forward-compat NOT needed -> using host libcuda directly."
else
    _probe_rc=$?
    if [ "${_probe_rc}" -eq 100 ]; then
        echo "[startup] FATAL: CUDA initialized but no GPU is visible to this pod (rc=100); check the accelerator allocation, not forward-compat." >&2
        exit 1
    fi
    echo "[startup] native libcuda not sufficient (rc=${_probe_rc}; 10=driver older than image CUDA); host driver=${_HOST_CUDA:-version unknown} -> attempting forward-compat."
    _compat_applied=0
    for COMPAT in /usr/local/cuda/compat /usr/local/cuda-13.0/compat /usr/local/cuda-13/compat; do
        if ls "${COMPAT}"/libcuda.so* >/dev/null 2>&1; then
            export LD_LIBRARY_PATH="${COMPAT}:${LD_LIBRARY_PATH:-}"
            _compat_applied=1
            echo "[startup] forward-compat enabled via ${COMPAT}"
            break
        fi
    done
    if [ "${_compat_applied}" -eq 0 ]; then
        echo "[startup] FATAL: native libcuda insufficient and no forward-compat dir was found; cannot start." >&2
        exit 1
    fi
    if _cuda_probe; then
        echo "[startup] forward-compat CUDA check OK -> proceeding."
    else
        _probe_rc=$?
        # rc=100 means CUDA initialized fine but zero devices are visible. That
        # is a scheduling/allocation problem, not a driver problem, so say so
        # instead of blaming a driver/runtime mismatch.
        if [ "${_probe_rc}" -eq 100 ]; then
            echo "[startup] FATAL: CUDA is usable but no GPU is visible to this pod (rc=100); check the accelerator allocation, not forward-compat." >&2
            exit 1
        fi
        echo "[startup] FATAL: CUDA still not usable WITH forward-compat (rc=${_probe_rc}); driver/runtime mismatch is beyond what these compat libs can bridge." >&2
        exit 1
    fi
fi

# --- 7. Operator-supplied Extra Flags ---
# OICM "Model Server Arguments" -> EXTRA_ARGS (and SGLANG_EXTRA_ARGS as an alias).
# /app/arg_normalizer.py accepts every form an operator might type (=/space/
# quoted/unquoted JSON/scalar/dot-notation), auto-protects unquoted JSON values,
# folds space form into = form, and dedups repeated flags last-wins. Pure stdlib.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRA_ARGS_ARR=()
if [ -n "${EXTRA_ARGS:-}${SGLANG_EXTRA_ARGS:-}" ]; then
    while IFS= read -r -d '' _tok; do
        EXTRA_ARGS_ARR+=("${_tok}")
    done < <(cd "${_SCRIPT_DIR}" && python3 -m arg_normalizer --argv-nul)
fi

# --- 8. Tensor Parallelism ---
# Model class routing first: `sglang serve` in v1.0.0 auto-detects LLM vs
# diffusion, but this script decides explicitly so the flag choice below and the
# argv log never depend on filesystem sniffing. Order of precedence:
#   1. MODEL_CLASS env ("llm" or "diffusion") -- operator override, required for
#      native diffusion pipelines that ship no model_index.json (e.g. FLUX.3).
#   2. model_index.json present -> diffusion (diffusers layout).
#   3. anything else (config.json / params.json) -> llm.
if [ -n "${MODEL_CLASS:-}" ]; then
    case "${MODEL_CLASS}" in
        llm|diffusion) MODEL_CLASS="${MODEL_CLASS}" ;;
        *) echo "[startup] FATAL: MODEL_CLASS must be 'llm' or 'diffusion', got '${MODEL_CLASS}'" >&2; exit 1 ;;
    esac
    echo "[startup] MODEL_CLASS explicitly set -> ${MODEL_CLASS}"
elif [ "${MANIFEST_BASENAME}" = "model_index.json" ]; then
    MODEL_CLASS="diffusion"
else
    MODEL_CLASS="llm"
fi
export MODEL_CLASS

# SGLang has TWO backends with DISJOINT parallelism flags (v1.0.0 verified):
#   * llm backend:  --tp-size / --tensor-parallel-size (alias)
#     --dp-size / --data-parallel-size (alias)
#     --pp-size / --pipeline-parallel-size (alias)   -- NOTE: bare --pp is
#     REJECTED ("ambiguous option" against --pp-max-micro-batch-size /
#     --pp-async-batch-depth), so never use the short form here.
#     --ep-size / --expert-parallel-size / --ep      (MoE expert parallelism)
#   * diffusion backend: --num-gpus is the documented knob. v1.0.0 ALSO accepts
#     --tp-size, --dp-size/--dp, --sp-degree, --ulysses-degree, --ring-degree,
#     --cfg-parallel-size, so the detection list below covers all of them.
# Scan the NORMALIZED tokens so =, space, and short forms are all covered. The
# DP case is the dangerous one: if an operator passes only --dp-size, injecting
# --tp-size on top would create a TP x DP allocation the node can't satisfy, so
# any parallel flag disables the auto-injection entirely.
_has_parallel_flag() {
    local t
    for t in "${EXTRA_ARGS_ARR[@]}"; do
        case "$t" in
            --tp-size|--tp-size=*|\
            --tensor-parallel-size|--tensor-parallel-size=*|\
            --dp-size|--dp-size=*|--dp|--dp=*|\
            --data-parallel-size|--data-parallel-size=*|\
            --pp-size|--pp-size=*|\
            --pipeline-parallel-size|--pipeline-parallel-size=*|\
            --ep-size|--ep-size=*|\
            --expert-parallel-size|--expert-parallel-size=*|--ep|--ep=*|\
            --num-gpus|--num-gpus=*|\
            --sp-degree|--sp-degree=*|\
            --ulysses-degree|--ulysses-degree=*|\
            --ring-degree|--ring-degree=*|\
            --cfg-parallel-size|--cfg-parallel-size=*|\
            --attn-cp-size|--attn-cp-size=*|\
            --dcp-size|--dcp-size=*)
                return 0 ;;
        esac
    done
    return 1
}

TP_ARGS=()
if ! _has_parallel_flag; then
    if [[ "${NVIDIA_VISIBLE_DEVICES:-}" == MIG-* ]]; then
        # MIG slice = 1 GPU, regardless of backend. Choose the correct
        # parallelism flag for the model class.
        if [ "${MODEL_CLASS}" = "diffusion" ]; then
            TP_ARGS=(--num-gpus=1)
            echo "[startup] MIG slice + diffusion model -> num-gpus=1"
        else
            TP_ARGS=(--tp-size=1)
            echo "[startup] MIG slice + LLM/embedding model -> tp-size=1"
        fi
    elif [[ "${NUM_GPUS:-1}" =~ ^[0-9]+$ ]] && [ "${NUM_GPUS:-1}" -gt 1 ]; then
        if [ "${MODEL_CLASS}" = "diffusion" ]; then
            TP_ARGS=(--num-gpus="${NUM_GPUS}")
            echo "[startup] ${NUM_GPUS} GPUs + diffusion model -> num-gpus=${NUM_GPUS}"
        else
            TP_ARGS=(--tp-size="${NUM_GPUS}")
            echo "[startup] ${NUM_GPUS} GPUs + LLM/embedding model -> tp-size=${NUM_GPUS}"
        fi
        echo "[startup] NOTE: multi-GPU needs adequate /dev/shm; raise it in OICM if you see 'Bus error'."
    fi
else
    echo "[startup] operator set a parallelism flag -> leaving parallelism to operator args"
fi

echo "[startup] launching SGLang (class:${MODEL_CLASS} tp:${TP_ARGS[*]:-default} extra:${EXTRA_ARGS_ARR[*]:-none})"

# --- 8a. Debug Dump (OPT-IN) ---
# The old always-on dump ran nvidia-smi/ldconfig/du + ~10 Python imports
# (torch, flashinfer, triton, ...) + TWO full `--help` crawls of the SGLang
# argparsers — each help call imports the whole framework, adding minutes to
# every boot (painful in CrashLoopBackOff where it fires per restart).
# It is now opt-in: set DEBUG_DUMP=1 when post-mortem detail is actually
# needed; default OFF for fast, quiet boots. The pre-exec summary line above
if [[ "${DEBUG_DUMP:-0}" == "1" ]]; then
    _debug_dump_main() {
        echo "[debug] ===== STARTUP DEBUG DUMP @ $(date -u '+%Y-%m-%dT%H:%M:%SZ') ====="
        echo "[debug] identity: $(id 2>/dev/null) hostname=$(hostname) bash=${BASH_VERSION:-?}"
        echo "[debug] env (secrets redacted):"
        env 2>/dev/null | sort | while IFS='=' read -r _k _v; do
            case "${_k}" in
                *KEY*|*SECRET*|*TOKEN*|*PASSWORD*|*PASS*|*CREDENTIAL*|*ACCESS_KEY*)
                    echo "[debug]   ${_k}=<REDACTED>" ;;
                *) echo "[debug]   ${_k}=${_v}" ;;
            esac
        done
        echo "[debug] TP_ARGS=[${TP_ARGS[*]:-}] SERVED_ARGS=[${SERVED_ARGS[*]:-}] EXTRA_ARGS_ARR=[${EXTRA_ARGS_ARR[*]:-}]"
        echo "[debug] gpu:"; nvidia-smi 2>/dev/null | head -30 | sed 's/^/[debug]   /'
        echo "[debug] disk:"; df -h /tmp /dev/shm "${BASE_PATH:-/}" 2>/dev/null | sed 's/^/[debug]   /'
        echo "[debug] model dir:"; ls -lah "${MODEL_DOWNLOAD_FOLDER:-}" 2>/dev/null | head -20 | sed 's/^/[debug]   /'
        echo "[debug] versions:"; python3 -c 'import sglang; print("sglang", sglang.__version__)' 2>&1 | sed 's/^/[debug]   /'
        echo "[debug] cache writability:"
        for _d in "${SGLANG_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${CUDA_CACHE_PATH}" "${HOME}" "${TMPDIR}"; do
            [ -w "${_d}" ] && echo "[debug]   ${_d}: WRITABLE" || echo "[debug]   ${_d}: NOT-WRITABLE/MISSING"
        done
        echo "[debug] ===== end dump ====="
    }
    _debug_dump_main
fi

# --- 9. Launch ---
# v1.0.0 consolidates both model classes behind ONE entrypoint: `sglang serve`.
# That command owns backend dispatch (llm vs diffusion) and, by design, spans
# both argparsers. `python3 -m sglang.launch_server` still works but emits a
# deprecation UserWarning on every boot, so this harness uses `sglang serve`
# and passes --model-type explicitly (no auto-detection surprises).
#
# Backend-specific flags (verified against the v1.0.0 sources):
#   * --enable-metrics exists on BOTH backends in 1.0.0 (llm:
#     srt/arg_groups/fields/observability.py:72, diffusion:
#     multimodal_gen/runtime/server_args/server_args.py:3170). The v0.5.x
#     restriction (diffusion rejected it) is gone.
#   * --served-model-name exists on BOTH (llm: fields/serving.py:163,
#     diffusion: multimodal_gen .../server_args.py:2357).
#   * --model-id is diffusion-only and drives pipeline config resolution; it
#     matters because OICM downloads to /pvc-home/app/download/base_model, a
#     generic path that matches no registered HF repo name. Passing the repo
#     name lets the pipeline resolve config, tokenizer and text encoders.
#   * --output-path is diffusion-only. Its default "outputs/" is relative to
#     CWD=/app, which is READ-ONLY under OICM, and the image API calls
#     os.makedirs() on it -> OSError [Errno 30]. Point it at /tmp.
#   * Parallelism: --tp-size (llm) vs --num-gpus (diffusion), from section 8.
#
# --served-model-name is OMITTED when MODEL_ID is unset (we are on `set -eo`,
# not `-u`, so an unset MODEL_ID would expand to `--served-model-name=`, an
# empty string that registers the model under "" and rejects every real client
# model name). SGLang defaults the served name to the model path, which is the
# correct fallback.
SERVED_ARGS=()
if [ -n "${MODEL_ID:-}" ]; then
    if [ "${MODEL_CLASS}" = "diffusion" ]; then
        # --model-id also seeds served_model_name (diffusion ServerArgs defaults
        # served_model_name to model_id when unset), so one flag does both.
        SERVED_ARGS=(--model-id="${MODEL_ID}" --served-model-name="${MODEL_ID}")
    else
        SERVED_ARGS=(--served-model-name="${MODEL_ID}")
    fi
else
    echo "[startup] MODEL_ID unset -> omitting model name flag (SGLang defaults to model path)"
fi

# Build the full argv into one array so we can log the EXACT command before exec.
# (Quote-print each token so a value with spaces/quotes is visible -- rare for
# flags, but the JSON-valued ones like --json-model-override-args={...} benefit.)
LAUNCH_ARGS=(
  --host=0.0.0.0
  --port=8080
  --model-type="${MODEL_CLASS}"
  --model-path="${MODEL_DOWNLOAD_FOLDER}"
  --enable-metrics
)
if [ "${MODEL_CLASS}" = "diffusion" ]; then
    # Diffusion-only: writable output dir (CWD is read-only under OICM).
    DIFFUSION_OUTPUT_PATH="${DIFFUSION_OUTPUT_PATH:-/tmp/sglang/outputs}"
    mkdir -p "${DIFFUSION_OUTPUT_PATH}"
    LAUNCH_ARGS+=(--output-path="${DIFFUSION_OUTPUT_PATH}")
fi
LAUNCH_ARGS+=("${SERVED_ARGS[@]}")
LAUNCH_ARGS+=("${TP_ARGS[@]}")
LAUNCH_ARGS+=("${EXTRA_ARGS_ARR[@]}")

echo "[startup] model class: ${MODEL_CLASS^^} (manifest=${MANIFEST_BASENAME}) -> using 'sglang serve --model-type=${MODEL_CLASS}'"
echo "[startup] ===== exec command ====="
printf '  %q\n' sglang serve "${LAUNCH_ARGS[@]}"
echo "[startup] ----- on one line -----"
# shellcheck disable=SC2086
echo "[startup] $ sglang serve ${LAUNCH_ARGS[*]}"
echo "[startup] ========================="

exec sglang serve "${LAUNCH_ARGS[@]}"
