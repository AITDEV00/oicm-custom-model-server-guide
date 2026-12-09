#!/bin/bash
# =============================================================================
# OICM entrypoint for the ds41h R12 serving image.
#
# Contract handled here (the same one the SGLang examples handle):
#   * OICM runs this process as uid 10000 / gid 0.
#   * The container root filesystem is READ-ONLY. Only the mounts OICM provides
#     are writable: /tmp (node-local, ephemeral), /dev/shm (an emptyDir, sized by
#     the deployment) and the model PVC.
#   * OICM's init container copies the checkpoint from object storage onto the
#     PVC. The path arrives as MODEL_DOWNLOAD_FOLDER / PVC_PATH.
#   * k8s probes /health over PLAIN HTTP on 8080. The server must therefore bind
#     plain HTTP: ds41h's own run_native.sh binds HTTPS with API keys, which the
#     probe cannot satisfy. runtime.sh explains that decision in detail.
#   * The cluster is AIR-GAPPED. HuggingFace and PyPI are unreachable, so the
#     whole runtime must resolve from the image.
#   * CUDA forward-compat is DECIDED AT RUNTIME, never assumed: the GPU fleet is
#     mixed and loading an older user-mode libcuda than the kernel module
#     triggers CUDA error 803. The probe below is copied from the SGLang
#     examples so both images make the same decision the same way.
#
# What this script does NOT do: start watchdog.sh, mem_guard.sh,
# rollback_native.sh or switch_native.sh. Kubernetes owns recovery in this
# image. $DS41H_RUN/NO_FALLBACK is created so any of them started by accident
# stays passive (both scripts test for that file).
#
# Debug dump is opt-in: DEBUG_DUMP=1.
# =============================================================================
set -eo pipefail

say() { echo "[startup] $*"; }
fatal() { echo "[startup] FATAL: $*" >&2; exit 1; }

# --- 1. Base volume ------------------------------------------------------------
# Same precedence as the SGLang harness, so an operator moving between the two
# images sees one behaviour.
if [[ "${INIT_CONTAINER_USE_PVC:-}" == "True" ]]; then
    BASE_PATH=${PVC_PATH:-"/pvc-home"}
    say "INIT_CONTAINER_USE_PVC=True -> base: ${BASE_PATH}"
elif [[ "${USE_DATA_VOLUME:-}" == "True" ]]; then
    BASE_PATH=${PVC_PATH:-"/data-volume"}
    say "USE_DATA_VOLUME=True -> base: ${BASE_PATH}"
else
    BASE_PATH=${PVC_PATH:-"/tmp/oicm"}
    mkdir -p "${BASE_PATH}" || fatal "cannot create ${BASE_PATH}"
    say "no volume flag -> temporary base: ${BASE_PATH}"
fi
export BASE_PATH

# --- 2. Model discovery --------------------------------------------------------
# ds41h needs a full HF-format checkpoint directory (config.json plus the
# safetensors shards). Unlike SGLang it has ONE manifest shape, so the crawl is
# simpler: find config.json, shallowest first.
if [ -n "${MODEL_DOWNLOAD_FOLDER:-}" ] && [ -f "${MODEL_DOWNLOAD_FOLDER}/config.json" ]; then
    say "operator MODEL_DOWNLOAD_FOLDER=${MODEL_DOWNLOAD_FOLDER}"
elif [ -n "${MODEL:-}" ] && [ -f "${MODEL}/config.json" ]; then
    MODEL_DOWNLOAD_FOLDER="$MODEL"
    say "operator MODEL=${MODEL}"
else
    # Sort by DEPTH first, then newest mtime as a tiebreaker. Depth-first is
    # what keeps a component directory (a speculative drafter's own config.json,
    # a nested vae/) from winning over the model root on a reused PVC.
    TARGET_MANIFEST=$(find "${BASE_PATH}" -maxdepth 10 -type f -name config.json \
        -printf '%d %T@ %p\n' 2>/dev/null | sort -k1,1n -k2,2nr | head -n 1 | cut -d' ' -f3 || true)
    [ -n "${TARGET_MANIFEST}" ] || fatal "crawled ${BASE_PATH} but found no config.json; set MODEL_DOWNLOAD_FOLDER"
    MODEL_DOWNLOAD_FOLDER=$(dirname "${TARGET_MANIFEST}")
    say "discovered model root: ${MODEL_DOWNLOAD_FOLDER}"
fi
export MODEL_DOWNLOAD_FOLDER
export MODEL="$MODEL_DOWNLOAD_FOLDER"
export DS41H_MODEL_DIR="$MODEL_DOWNLOAD_FOLDER"

# A ds41h checkpoint is hundreds of GB. A config.json with no weight files is a
# half-finished PVC copy, not a model, and the native weight loader would fail
# much later with a confusing error. Catch it here.
if ! compgen -G "${MODEL}/*.safetensors" >/dev/null && [ ! -f "${MODEL}/model.safetensors.index.json" ]; then
    say "WARNING: no *.safetensors in ${MODEL}; the weight loader will fail unless the checkpoint is sharded differently"
fi
say "model: ${MODEL}"

# --- 3. Writable HOME / TMPDIR ------------------------------------------------
#
# An operator can override TMPDIR and the runtime tree root. An invalid override
# (a path inside the read-only image, or on the read-only PVC) is rejected HERE,
# before anything is derived from it: env.sh re-derives TMPDIR from DS41H_HOME,
# and a bad value would otherwise surface only as Errno 30 deep inside a build.
export HOME=/tmp
export TMPDIR="${TMPDIR:-/tmp}"
case "${TMPDIR}" in
    /tmp|/tmp/*) : ;;
    *) fatal "TMPDIR=${TMPDIR} is not under /tmp; the only writable mount is /tmp" ;;
esac
mkdir -p "${TMPDIR}" || fatal "TMPDIR ${TMPDIR} is not writable"

# The compiler cache. torch's _wrap_compiler() prepends ccache to every ninja
# compile line (verified: cxx = ccache /usr/bin/g++ in the shipped build.ninja),
# and ccache's default directory is $XDG_CACHE_HOME/ccache. env.sh sets
# XDG_CACHE_HOME from DS41H_HOME, which is under /tmp, but that is an INDIRECT
# dependency: nothing in the release names ccache, so an env.sh change would
# silently repoint it at the read-only image. Pin it by declaration.
export CCACHE_DIR="${CCACHE_DIR:-/tmp/ds41h/home/cache/ccache}"
mkdir -p "${CCACHE_DIR}" || fatal "cannot create CCACHE_DIR ${CCACHE_DIR}"

# --- 4. Runtime directories ----------------------------------------------------
# DS41H_RUN holds the active native.env copy, the state file and the pause flag.
# DS41H_LOGS holds the endpoint log and the empty-cache profile.
export DS41H_RUN="${DS41H_RUN:-/tmp/ds41h/run}"
export DS41H_LOGS="${DS41H_LOGS:-/tmp/ds41h/logs}"
mkdir -p "${DS41H_RUN}" "${DS41H_LOGS}" || fatal "cannot create runtime dirs"

# Disable every ds41h self-healing action. Kubernetes restarts the container and
# rolls back the Deployment; two supervisors fighting over one pod produce
# ambiguous state. Both guard scripts honour this flag.
touch "${DS41H_RUN}/NO_FALLBACK"

# --- 5. Caches on local disk ---------------------------------------------------
# scripts/env.sh assigns the cache tree from $DS41H_HOME with PLAIN assignment:
#
#   export XDG_CACHE_HOME="$DS41H_HOME/cache/xdg"
#   export TMPDIR="$DS41H_HOME/tmp"
#   export TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / CUDA_CACHE_PATH /
#          FLASHINFER_WORKSPACE_BASE / TORCH_EXTENSIONS_DIR / VLLM_CACHE_ROOT ...
#
# `-` (not `:-`), so exporting those individually BEFORE env.sh is sourced does
# NOT win -- verified in scripts/env.sh lines 27-45. The only lever that works
# is DS41H_HOME itself, so the runtime home moves to /tmp and every derived
# cache follows.
#
# DS41H_HOME is not where the venv comes from (VIRTUAL_ENV is exported
# explicitly by the Dockerfile), and PHYS_WCACHE is set explicitly below, so
# nothing the release needs is lost by moving it.
export DS41H_HOME=/tmp/ds41h/home
export UV_CACHE_DIR="$DS41H_HOME/cache/uv"
export PIP_CACHE_DIR="$DS41H_HOME/cache/pip"
export DG_JIT_CACHE_DIR="$DS41H_HOME/cache/deepgemm"
export HUMMING_CACHE_DIR="$DS41H_HOME/cache/humming/cache"
export HUMMING_TMP_DIR="$DS41H_HOME/cache/humming/tmp"
export QUACK_CACHE_DIR="$DS41H_HOME/cache/quack"
export TILELANG_CACHE_DIR="$DS41H_HOME/cache/tilelang"
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
# Every directory is created and checked. `mkdir ... || true` would turn a
# read-only location into a silent failure that surfaces much later as a JIT
# error inside a worker, so each one fails the start instead.
for _cache_dir in "$DS41H_HOME" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
                  "$DG_JIT_CACHE_DIR" "$HUMMING_CACHE_DIR" \
                  "$HUMMING_TMP_DIR" "$QUACK_CACHE_DIR" "$TILELANG_CACHE_DIR"; do
    mkdir -p "${_cache_dir}" \
        || fatal "cannot create cache directory ${_cache_dir}"
    [ -w "${_cache_dir}" ] \
        || fatal "cache directory ${_cache_dir} is not writable"
done
unset _cache_dir

# HF_HOME and TMPDIR are re-derived by env.sh from DS41H_HOME, which is now
# writable. HF_HOME is only used for tokenizer/config reads on an air-gapped
# cluster; TMPDIR must be local ext4 because vLLM builds UNIX sockets in it.
#
# TORCH_EXTENSIONS_DIR is NOT set here, on purpose. The final value is decided
# below by the runtime-tree mapping, because env.sh assigns it with a plain
# `=` and serve_fpr.sh then sources fpr/build/prebuilt.env on top of that. A
# value set at this point would be overwritten by both, so it would only look
# correct. Section 8 is the single place that decides where build output goes.

# --- 6. Air-gap and read-only checkpoint inputs ---------------------------------
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY=1
# env.sh supplies default writable HF caches with plain assignments. Restore
# explicit OICM inputs after env.sh so OICM's MODEL_DOWNLOAD_PATH survives.
# HF_HOME remains a Hugging Face cache, not a checkpoint destination. A
# checkpoint-mapped HF_HOME needs HF_HUB_OFFLINE already set (above).
DS41H_CHECKPOINT_MODEL_PATH="${MODEL_DOWNLOAD_PATH:-}"

# --- 7. CUDA forward-compatibility --------------------------------------------
# IMAGE_CUDA_VERSION is baked into the image (cu130 -> 13000). The probe reports
# 201 no libcuda, 204 cuDriverGetVersion failed, 10 driver older than the image,
# 100 no GPU visible, otherwise cuInit's error code.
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

# STARTUP_SKIP_CUDA_PROBE=1 skips the GPU check and is ONLY for the verification
# harness on a host without an accelerator. It cannot hide a real failure: the
# engine still has to initialise CUDA itself, so a deployment that set it would
# fail later with a worse error. Every other startup step still runs.
if [ "${STARTUP_SKIP_CUDA_PROBE:-0}" = "1" ]; then
    say "WARNING: STARTUP_SKIP_CUDA_PROBE=1 -- the CUDA probe is skipped (verification only)"
elif _cuda_probe; then
    say "native host driver is sufficient for the image CUDA (${_HOST_CUDA:-unknown}); forward-compat NOT needed"
else
    _probe_rc=$?
    if [ "${_probe_rc}" -eq 100 ]; then
        fatal "CUDA initialised but no GPU is visible (rc=100); check the accelerator allocation, not forward-compat"
    fi
    if [ "${_probe_rc}" -eq 201 ]; then
        say "WARNING: libcuda.so.1 not loadable. On a GPU node this is a driver-injection problem."
    fi
    say "native libcuda not sufficient (rc=${_probe_rc}; 10=driver older than image CUDA); host=${_HOST_CUDA:-unknown} -> forward-compat"
    _compat=0
    for COMPAT in /usr/local/cuda/compat /usr/local/cuda-13.0/compat /usr/local/cuda-13/compat; do
        if ls "${COMPAT}"/libcuda.so* >/dev/null 2>&1; then
            export LD_LIBRARY_PATH="${COMPAT}:${LD_LIBRARY_PATH:-}"
            _compat=1
            say "forward-compat via ${COMPAT}"
            break
        fi
    done
    [ "${_compat}" -eq 1 ] || fatal "native libcuda insufficient and no forward-compat dir found"
    if _cuda_probe; then
        say "forward-compat CUDA check OK"
    else
        _probe_rc=$?
        [ "${_probe_rc}" -eq 100 ] && fatal "CUDA usable but no GPU visible (rc=100); check the accelerator allocation"
        fatal "CUDA still unusable WITH forward-compat (rc=${_probe_rc})"
    fi
fi

# --- 8. Writable runtime tree --------------------------------------------------
# The container root filesystem is read-only, so /srv/ds41h can never be written.
# The release nevertheless compiles into directories inside that tree and records
# them in fpr/build/prebuilt.env, which serve_fpr.sh sources AFTER scripts/env.sh
# (so its values win over every cache env.sh sets). PyTorch creates a `lock` file
# in a build directory before its up-to-date check, which fails with
# OSError [Errno 30] even when a valid prebuilt .so is already there.
#
# runtime_paths.py owns that mapping: it copies the roots that can receive build
# output into a writable tree under /tmp and rewrites every absolute reference to
# them in the generated manifests. Its output is a set of shell assignments, so
# the mapping has exactly one definition and this script only consumes it.
IMAGE_HOME="${DS41H_IMAGE_HOME:-/srv/ds41h}"
RUNTIME_TREE="${DS41H_RUNTIME_TREE:-/tmp/ds41h/tree}"
# Reject an invalid runtime-tree override before anything is written to it.
case "${RUNTIME_TREE}" in
    /tmp/*) : ;;
    *) fatal "DS41H_RUNTIME_TREE=${RUNTIME_TREE} is not under /tmp; the only writable mount is /tmp" ;;
esac
RUNTIME_PATHS=/app/runtime_paths.py
[ -f "${RUNTIME_PATHS}" ] || fatal "missing ${RUNTIME_PATHS}"

# The stamp is the immutable release identity. A restart after an image change
# rebuilds the copy instead of running against stale sources.
_remap=$(python3 "${RUNTIME_PATHS}" mirror \
            --image-root "${IMAGE_HOME}" \
            --dest-root "${RUNTIME_TREE}" \
            --stamp-file "${IMAGE_HOME}/DS41H_COMMIT" \
            --emit "DS41H_REPO=${IMAGE_HOME}/ds41h" \
            --emit "DS41H_BUILD=${IMAGE_HOME}/build/native" \
            --emit "TORCH_EXTENSIONS_DIR=${IMAGE_HOME}/ds41h/fpr/build/torch_extensions" \
            --emit "IDX2F_BUILD=${IMAGE_HOME}/ds41h/fpr/engine/build/idx2f" \
            --emit "MOE_V4_BUILD=${IMAGE_HOME}/ds41h/fpr/engine/build/moe_v4") \
    || fatal "cannot prepare the writable runtime tree ${RUNTIME_TREE}"
eval "${_remap}"
export DS41H_REPO DS41H_BUILD TORCH_EXTENSIONS_DIR IDX2F_BUILD MOE_V4_BUILD
export DS41H_RUNTIME_TREE="${RUNTIME_TREE}"
say "runtime tree: ${RUNTIME_TREE} (repo ${DS41H_REPO})"

# --- 9. site.env ---------------------------------------------------------------
# The image ships deploy/h200/site.env with build-time tool paths. Here it is
# RE-GENERATED from the mapped tree, so every path the engine reads is either the
# read-only image (interpreter, venv, checkpoint) or the writable tree.
#
# PHYS_WCACHE is the converted-weight cache (~16 GB). It is generated output, so
# it lives under /tmp: the model volume is the platform's read-only delivery
# point and must not receive inference artifacts. The cost is that it is rebuilt
# on a cold container; that is a startup-time cost, not a correctness defect.
REPO="${DS41H_REPO}"
SITE_ENV="${SITE_ENV:-/tmp/ds41h/site.env}"
# SITE_ENV is a file this script GENERATES on every start, so it is a write
# target by definition; the assertion must see it as one (it is exported by
# runtime.sh's caller and read by runtime.sh, and it lives under /tmp).
export SITE_ENV
PHYS_WCACHE="${PHYS_WCACHE:-/tmp/ds41h/wcache}"
export PHYS_WCACHE
mkdir -p "${PHYS_WCACHE}" || fatal "cannot create PHYS_WCACHE=${PHYS_WCACHE}"

# DS41H_DEPLOY: the directory whose ds41h/ holds the production kernel package.
# pm_fused reads $DS41H_DEPLOY/ds41h/cuext.py and $DS41H_DEPLOY/ds41h/kernels/,
# and build_native.sh exports DS41H_DEPLOY=$R where R=$DS41H_REPO -- i.e. the
# REPOSITORY root, not its parent. The build also derives it from `import
# ds41h` (prebuild_ext.py:165-170), which yields the same place: the repo root
# that contains ds41h/. Deriving it here, the same way, keeps the runtime and
# the build agreeing; the case below then proves it landed inside the mirror.
if [ -z "${DS41H_DEPLOY:-}" ]; then
    DS41H_DEPLOY=$(python3 - <<'PY'
import os, sys
sys.path.insert(0, os.environ.get("DS41H_REPO", ""))
try:
    import ds41h
except Exception:                        # noqa: BLE001 - reported by the fatal below
    sys.exit(1)
from pathlib import Path
for p in list(ds41h.__path__):
    if (Path(p) / "cuext.py").exists():
        print(Path(p).parent)            # the repo root that contains ds41h/
        break
PY
    ) || fatal "cannot derive DS41H_DEPLOY: the ds41h kernel package is not importable from DS41H_REPO=${DS41H_REPO:-<unset>}"
    export DS41H_DEPLOY
fi
[ -f "${DS41H_DEPLOY}/ds41h/cuext.py" ] \
    || fatal "DS41H_DEPLOY=${DS41H_DEPLOY} does not contain ds41h/cuext.py; pm_fused would fail"
case "${DS41H_DEPLOY}" in
    /tmp/*) : ;;
    *) fatal "DS41H_DEPLOY=${DS41H_DEPLOY} resolves outside /tmp; the mirrored tree must own the production kernels" ;;
esac

cat > "${SITE_ENV}" <<EOF
# Generated by /app/startup.sh -- container runtime paths.
export DS41H_HOME=${DS41H_HOME}
export DS41H_REPO=${REPO}
export DS41H_DEPLOY=${DS41H_DEPLOY}
export VIRTUAL_ENV=${VIRTUAL_ENV}
export MODEL=${MODEL}
export DS41H_MODEL_DIR=${MODEL}
export PHYS_WCACHE=${PHYS_WCACHE}
export DS41H_BUILD=${DS41H_BUILD}
export DS41H_RUN=${DS41H_RUN}
export DS41H_LOGS=${DS41H_LOGS}
export MAX_JOBS=${MAX_JOBS:-8}
export PORT=${PORT:-8080}
export TLS_DIR=${TLS_DIR:-/tmp/ds41h/tls}
export AUTH_CONFIG=${AUTH_CONFIG:-/tmp/ds41h/endpoint_auth.yaml}
export SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-deepseek-v41-flash-h200}
export NATIVE_FE=${NATIVE_FE:-cxx}
export FRONTEND_BIN=${FRONTEND_BIN:-${REPO}/frontend_cxx/build/frontend_cxx}
export FE_WEBP_LIB_DIR=${VIRTUAL_ENV}/lib/python3.12/site-packages/pillow.libs
export FE_IO_THREADS=${FE_IO_THREADS:-4}
export SWITCH_BLOCK_UTC=
EOF
export SITE_ENV
say "site.env: ${SITE_ENV}"

# The Engram host tables are the ONE approved exception: they are memory-backed
# and ~195 GiB, so they belong in /dev/shm and not in the cache tree. Defining it
# here lets the assertion verify the exception instead of assuming it.
export DS41H_ENGRAM_HOST_DIR="${DS41H_ENGRAM_HOST_DIR:-/dev/shm}"

# --- 9b. Writable-location assertion -------------------------------------------
# Runs BEFORE the weight conversion and before any JIT work: both are long, and a
# generated-write location outside /tmp must not be discovered after them.
#
# The targets are read from the environment the ENGINE will see, not from this
# script's own exports. That matters because scripts/env.sh and
# fpr/build/prebuilt.env both overwrite cache variables after startup.sh has
# finished, and a local `[ -w ... ]` test on an earlier value proves nothing.
# Sourcing happens in a subshell so no switch file can change this process.
_ENV_SNAPSHOT="${DS41H_RUN}/effective-env.txt"
(
    set -e
    # The exact order serve_fpr.sh uses.
    # shellcheck disable=SC1090
    source "${REPO}/scripts/env.sh"
    # shellcheck disable=SC1090
    [ -f "${REPO}/fpr/build/prebuilt.env" ] && source "${REPO}/fpr/build/prebuilt.env"
    if [ -n "${DS41H_CHECKPOINT_MODEL_PATH}" ]; then
        export MODEL_DOWNLOAD_PATH="${DS41H_CHECKPOINT_MODEL_PATH}"
    fi
    unset DS41H_CHECKPOINT_MODEL_PATH
    # TMPDIR and every cache variable must also survive a child process, so make
    # the resolved value visible and machine-readable.
    env
) > "${_ENV_SNAPSHOT}" || fatal "cannot capture the effective environment"

python3 "${RUNTIME_PATHS}" assert \
    --manifest "${REPO}/fpr/build/prebuilt.env" \
    --env-file "${_ENV_SNAPSHOT}" \
    --allow-root /tmp \
    --allow-exact "DS41H_ENGRAM_HOST_DIR=/dev/shm" \
    --writable "${DS41H_RUN}" \
    --writable "${DS41H_LOGS}" \
    --writable "${PHYS_WCACHE}" \
    || fatal "a generated-write location is outside /tmp or is not writable (see above)"

# The Engram exception is validated by the MOUNT, not by a write probe at the
# root of /dev/shm: a generic probe would only prove that SOME directory is
# writable, not that the memory-backed emptyDir the deployment declares is
# what is actually mounted (the container default is 64 MB, which truncates a
# table much later with an EFAULT). The mount type is the property that matters,
# so it is what is checked.
if [ "$(stat -f -c %T /dev/shm 2>/dev/null)" != "tmpfs" ]; then
    fatal "DS41H_ENGRAM_HOST_DIR=/dev/shm is not on a tmpfs mount; the Engram host tables need the memory-backed emptyDir (stat -f -c %T says '$(stat -f -c %T /dev/shm 2>/dev/null || echo unavailable)')"
fi
say "writable assertion passed (log ${_ENV_SNAPSHOT}); /dev/shm is a tmpfs mount"


# STARTUP_STOP_AFTER=assert runs everything above -- the real DS41H_HOME and
# cache derivation, the tree mirror, site.env and the effective-environment
# assertion -- and then exits 0. The verification harness uses it so it exercises
# THIS script instead of a hand-built environment that can drift from it. It must
# never be set in a deployment.
if [ "${STARTUP_STOP_AFTER:-}" = "assert" ]; then
    say "STARTUP_STOP_AFTER=assert: stopping after the writable assertion (verification mode)"
    exit 0
fi

# --- 10. Optional: build the converted-weight cache ----------------------------
# WEIGHTS=auto (default) builds it when PHYS_WCACHE has no entries yet. It is
# CPU-only and reads the checkpoint, which is why it cannot happen at image
# build time. On the PVC it runs once; on /tmp it runs on every restart.
_need_weights=0
if ! compgen -G "${PHYS_WCACHE}/*.pt" >/dev/null; then _need_weights=1; fi
case "${WEIGHTS:-auto}" in
    1|yes|true)  _need_weights=1 ;;
    0|no|false)  _need_weights=0 ;;
    auto) ;;
    *) say "WARNING: WEIGHTS='${WEIGHTS}' not understood; treating as auto" ;;
esac
if [ "${_need_weights}" -eq 1 ]; then
    say "building the converted-weight cache in ${PHYS_WCACHE} (CPU only, reads the checkpoint; this is the long first start)"
    # pipefail is set, but `tee` alone would still report its own status; the
    # explicit PIPESTATUS check makes a build failure fail the start.
    # shellcheck disable=SC1090
    ( set -e; source "${SITE_ENV}"; cd "${REPO}";
      STEPS=weights MAX_JOBS="${MAX_JOBS:-8}" bash deploy/h200/build_native.sh ) \
        2>&1 | tee "${DS41H_LOGS}/build_weights.log"
    _weight_rc=${PIPESTATUS[0]}
    [ "${_weight_rc}" -eq 0 ] || fatal "weight-cache build failed rc=${_weight_rc} (log ${DS41H_LOGS}/build_weights.log)"
    say "weight cache ready"
else
    say "weight cache already present: ${PHYS_WCACHE}"
fi

# --- 11. /dev/shm check --------------------------------------------------------
# The Engram host tables need a large /dev/shm (the deployment declares a 256Gi
# memory emptyDir). The container default is 64 MB, which fails much later with
# a truncated table or an EFAULT. Report the mounted size up front.
_shm_kb=$(df -k /dev/shm 2>/dev/null | awk 'NR==2{print $2}')
_shm_gb=$(( ${_shm_kb:-0} / 1024 / 1024 ))
say "/dev/shm: ${_shm_gb} GiB"
if [ "${_shm_gb}" -lt 200 ]; then
    say "WARNING: /dev/shm is ${_shm_gb} GiB. The Engram host tables need ~195 GiB."
    say "         Raise the shm emptyDir in the deployment (256Gi, medium: Memory)."
fi

# --- 12. OICM EXTRA_ARGS -------------------------------------------------------
# The operator's "Model Server Arguments" text becomes a NUL-separated token
# file. runtime.sh reads it, filters flags the native engine cannot honour and
# appends the rest to the launch command. Pure stdlib (shlex/json).
#
# arg_normalizer.py reads EXTRA_ARGS (and SGLANG_EXTRA_ARGS, kept for parity
# with the SGLang examples). NATIVE_EXTRA_ARGS is accepted as an operator alias
# and folded into EXTRA_ARGS here, because the normalizer itself only knows the
# two names above.
if [ -n "${NATIVE_EXTRA_ARGS:-}" ] && [ -z "${EXTRA_ARGS:-}" ]; then
    export EXTRA_ARGS="$NATIVE_EXTRA_ARGS"
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
    export EXTRA_ARGS_NUL=/tmp/ds41h/extra_args.nul
    mkdir -p /tmp/ds41h
    ( cd /app && python3 -m arg_normalizer --argv-nul > "${EXTRA_ARGS_NUL}" ) \
        || fatal "arg_normalizer rejected EXTRA_ARGS"
    say "EXTRA_ARGS normalized: $(tr -cd '\0' < "${EXTRA_ARGS_NUL}" | wc -c) token(s)"
fi

# --- 13. Debug dump (opt-in) ---------------------------------------------------
if [[ "${DEBUG_DUMP:-0}" == "1" ]]; then
    echo "[debug] ===== STARTUP DEBUG DUMP @ $(date -u '+%Y-%m-%dT%H:%M:%SZ') ====="
    echo "[debug] identity: $(id 2>/dev/null) hostname=$(hostname)"
    env 2>/dev/null | sort | while IFS='=' read -r _k _v; do
        case "${_k}" in
            *KEY*|*SECRET*|*TOKEN*|*PASSWORD*|*PASS*|*CREDENTIAL*) echo "[debug]   ${_k}=<REDACTED>" ;;
            *) echo "[debug]   ${_k}=${_v}" ;;
        esac
    done
    echo "[debug] gpu:"; nvidia-smi 2>/dev/null | head -20 | sed 's/^/[debug]   /'
    echo "[debug] nvlink:"; nvidia-smi nvlink --status 2>/dev/null | head -12 | sed 's/^/[debug]   /'
    echo "[debug] disk:"; df -h /tmp /dev/shm "${BASE_PATH}" "${PHYS_WCACHE}" 2>/dev/null | sed 's/^/[debug]   /'
    echo "[debug] model dir:"; ls -lah "${MODEL}" 2>/dev/null | head -10 | sed 's/^/[debug]   /'
    echo "[debug] commit: $(cat "${IMAGE_HOME}/DS41H_COMMIT" 2>/dev/null)"
    echo "[debug] runtime tree: ${RUNTIME_TREE}"
    echo "[debug] build dirs: TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR} IDX2F_BUILD=${IDX2F_BUILD} MOE_V4_BUILD=${MOE_V4_BUILD}"
    echo "[debug] versions:"; python3 -c 'import vllm,torch;print("vllm",vllm.__version__,"torch",torch.__version__)' 2>&1 | sed 's/^/[debug]   /'
    echo "[debug] ===== end dump ====="
fi

# --- 14. Packed Engram host tables --------------------------------------------
# The phys engine has a reader only. The removed stock loader cannot create real
# tables under its --load-format dummy path. Read the real checkpoint instead.
# Rows are byte-identical: this is packing, not dequantization or quantization.
# /dev/shm is tmpfs: the conversion needs size plus the working memory.
if ! compgen -G '/dev/shm/ds41h_engram_L*_packed_*.bin' >/dev/null && [ "${ENGRAM_ENSURE:-1}" = 1 ]; then
    say "creating the R12 packed Engram host tables from ${MODEL} (CPU only)"
    "${VIRTUAL_ENV}/bin/python" /app/engram_ensure.py "${MODEL}" --destination /dev/shm \
        || fatal "Engram host-table creation failed"
fi

# --- 15. Launch ----------------------------------------------------------------
# runtime.sh sources site.env and native.env, exports the R12 switch set and
# execs scripts/serve_fpr.sh, which in turn execs `vllm serve`. The server is
# therefore PID 1 and receives SIGTERM from the kubelet directly.
say "handing over to /app/runtime.sh"
exec /app/runtime.sh
