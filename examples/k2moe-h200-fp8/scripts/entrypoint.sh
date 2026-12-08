#!/usr/bin/env bash
# Container entrypoint (Docker ENTRYPOINT and Enroot /etc/rc).
#   no arguments                 -> bundled serve script (configured via env vars)
#   first argument is executable -> run it as-is (bash, python3, /opt/k2moe/scripts/serve.sh, ...)
#   anything else                -> `vllm serve <args>` (same as the upstream vllm-openai image)
set -eu

# OICM can enforce readOnlyRootFilesystem and an arbitrary non-root UID even
# when the OCI image already declares USER 10000. Do not enable a root path,
# privilege escalation, an opt-in bypass, or mutate /etc/passwd for a cosmetic
# hostname. HOME/cache scratch is explicit so those settings remain harmless.
export HOME="${HOME:-/tmp}"
export TMPDIR="${TMPDIR:-$HOME}"
export TMP="${TMP:-$TMPDIR}"
export TEMP="${TEMP:-$TMPDIR}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
export K2_SCRATCH_REQUIRED="${K2_SCRATCH_REQUIRED:-1}"

export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$TMPDIR}"
export FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-$XDG_CACHE_HOME/flashinfer}"
export VLLM_CONFIG_ROOT="${VLLM_CONFIG_ROOT:-$HOME/.config/vllm}"
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="${VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR:-$XDG_CACHE_HOME/flashinfer/autotune}"
# These two are immutable installed assets, NOT writable runtime caches.
# Do not force FLASHINFER_CUBIN_DIR to empty /tmp, which hides installed Cubins.
export FLASHINFER_CUBIN_DIR="${FLASHINFER_CUBIN_DIR:-/usr/local/lib/python3.12/dist-packages/flashinfer_cubin/cubins}"
export FLASHINFER_JIT_CACHE_DIR="${FLASHINFER_JIT_CACHE_DIR:-/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/providers}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XDG_CACHE_HOME/torch_extensions}"
export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-$XDG_CACHE_HOME/tvm-ffi}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet/cache}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HF_HOME/token}"
export HF_STORED_TOKENS_PATH="${HF_STORED_TOKENS_PATH:-$HF_HOME/stored_tokens.json}"

for name in \
  HF_HOME HF_HUB_CACHE HF_XET_CACHE HF_TOKEN_PATH HF_STORED_TOKENS_PATH \
  VLLM_CACHE_ROOT VLLM_CONFIG_ROOT UV_CACHE_DIR PIP_CACHE_DIR \
  FLASHINFER_WORKSPACE_BASE FLASHINFER_CACHE_DIR VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR \
  TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR TVM_FFI_CACHE_DIR \
  TIKTOKEN_RS_CACHE_DIR CUDA_CACHE_PATH; do
  eval "value=\${${name}:-}"
  if [ "${K2_SCRATCH_REQUIRED}" = 1 ]; then
    case "${value}" in
      "$HOME"/*|"$TMPDIR"/*|/tmp/*) ;;
      # FlashInfer's workspace-base is a parent, not the writable Cache Root.
      # Its sole permitted direct-on-tmpfs exception is explicitly named.
      "$HOME"|"$TMPDIR"|/tmp)
        [ "$name" = FLASHINFER_WORKSPACE_BASE ] ;;
      *)
        echo "[entrypoint] unsafe scratch ${name}=${value-<unset>}: expected under ${TMPDIR}/ or /tmp/" >&2
        exit 70 ;;
    esac
  fi
done

if [ "$(id -u)" -eq 0 ]; then
  echo '[entrypoint] root is not allowed by the OICM runtime contract.' >&2
  echo '[entrypoint] run with USER 10000:10000 or an assigned nonzero UID/GID.' >&2
  exit 71
fi
if [ "${K2_SCRATCH_REQUIRED}" = 1 ] && [ "$(id -g)" -eq 0 ]; then
  echo '[entrypoint] root group 0 is not permitted by default.' >&2
  echo '[entrypoint] use runAsGroup=10000 + fsGroup=10000, or explicitly audit K2_SCRATCH_REQUIRED=0 for an unprivileged alternate platform.' >&2
  exit 72
fi
[ -r /opt/k2moe/scripts/serve.sh ] || { echo '[entrypoint] serve.sh not readable' >&2; exit 73; }
for asset in "$FLASHINFER_CUBIN_DIR" "$FLASHINFER_JIT_CACHE_DIR/sm90a"; do
  [ -r "$asset" ] || { echo "[entrypoint] missing immutable FlashInfer asset: $asset" >&2; exit 76; }
done
umask 0077
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$HF_HUB_CACHE" "$VLLM_CACHE_ROOT" \
  "$FLASHINFER_WORKSPACE_BASE" "$VLLM_CONFIG_ROOT" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
  "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TVM_FFI_CACHE_DIR" \
  "$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" "$FLASHINFER_CACHE_DIR" \
  "$(dirname "$HF_XET_CACHE")" "$(dirname "$HF_TOKEN_PATH")" \
  "$(dirname "$HF_STORED_TOKENS_PATH")" "$TIKTOKEN_RS_CACHE_DIR" "$CUDA_CACHE_PATH" || {
  echo '[entrypoint] provide writable /tmp and /dev/shm volumes for cache setup' >&2
  exit 74
}
for d in "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$HF_HUB_CACHE" \
          "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
          "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" \
          "$TVM_FFI_CACHE_DIR" "$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" "$FLASHINFER_CACHE_DIR" \
          "$(dirname "$HF_XET_CACHE")" "$(dirname "$HF_TOKEN_PATH")" \
          "$(dirname "$HF_STORED_TOKENS_PATH")" "$TIKTOKEN_RS_CACHE_DIR" "$CUDA_CACHE_PATH"; do
  [ -w "$d" ] || { echo "[entrypoint] unwritable cache directory: $d" >&2; exit 74; }
done
probe="$(mktemp "${TMPDIR}/k2-write-probe.XXXXXX")"
printf '%s\n' 'OICM runtime scratch write OK' > "$probe"
grep -c 'scratch write OK' "$probe" >/dev/null
rm -f "$probe"

keep_staged_caches() {
  # Worker processes inherit this temporary isolation. Moving whole root trees
  # after Python starts causes root-group ownership surprises; don't do that.
  for p in /opt/uv/cache/shaders-v0 /opt/uv/archive-v0; do
    [ ! -e "$p" ] || { echo "[entrypoint] shared staging cache exists in $p; only read-only preinstalled assets may live there" >&2; }
  done
}
keep_staged_caches

# Rootless NVIDIA PPCI device access stays host-scoped. The image injects no
# /dev/fuse into containers. Workers use native FA3 CUTLASS MoE on Hopper.
# Previously CUDA-utils tried /dev/fuse for stacks we don't force on M2.

# Default only for older drivers with a data-center (Hopper+) GPU: the bundled
# user-mode driver compat libs supplement, not replace, the host kernel driver.
# Override VLLM_ENABLE_CUDA_COMPATIBILITY=0 explicitly when appropriate (e.g.
# Consumer GeForce); never advertise vendor-independent compatibility.
if [ -z "${VLLM_ENABLE_CUDA_COMPATIBILITY:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  # Datacenter Hopper has no RTX/GeForce/etc consumer branch names. Absent an
  # NVIDIA query, leave native semantics alone: no fabricated host GPU result.
  if [ -n "$gpu" ] && ! printf '%s' "$gpu" | grep -E 'GeForce|[[:space:]]RTX|NVIDIA RTX|Quadro|TITAN' >/dev/null; then
    VLLM_ENABLE_CUDA_COMPATIBILITY=1
    export VLLM_ENABLE_CUDA_COMPATIBILITY
  fi
fi
if [ -z "${VLLM_ENABLE_CUDA_COMPATIBILITY:-}" ]; then
  VLLM_ENABLE_CUDA_COMPATIBILITY=0
  export VLLM_ENABLE_CUDA_COMPATIBILITY
fi
drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
major="${drv%%.*}"
if [ -n "$major" ] && [ "$major" -lt 580 ] 2>/dev/null && [ "$VLLM_ENABLE_CUDA_COMPATIBILITY" = 0 ]; then
  echo "[entrypoint] host driver ${drv} < 580 requires compat for this CUDA 13 image. Current mode=0 will not use bundled compat libs; refusing to mask a driver mismatch." >&2
  exit 75
fi

if [ "$#" -eq 0 ]; then
  exec /opt/k2moe/scripts/serve.sh
fi
if { [ -f "$1" ] && [ -x "$1" ]; } || command -v -- "$1" >/dev/null 2>&1; then
  exec "$@"
fi
exec vllm serve "$@"
