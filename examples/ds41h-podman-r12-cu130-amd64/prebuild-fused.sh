#!/bin/bash
# prebuild-fused.sh -- compile the fused production-MoE extensions into the image.
#
# Why: R12's default is ENG_PM_FUSED=1 (fpr/engine/engine.py). The fused Python
# fallback (Engine.p_moe_prod -> pm_fused.Fused.layer) and the native C ABI
# (agrs_pmws.layer / layer_rs) are separate torch extensions. If any of them is
# absent, the first mixed step calls torch.utils.cpp_extension.load() and runs
# NVCC on the engine's main thread while the request is in flight. With the
# OICM image's FPR_WARM=0 this is the "second mixed step hangs" failure: the
# first step returns, the next one waits for a multi-minute JIT while the
# request has no token. Build them at image time, with the restored
# moe_route.cu, and fail the build if a required .so is missing.
set -euo pipefail

SRC="${DS41H_REPO:-/srv/ds41h/ds41h}"
VENV="${VIRTUAL_ENV:-/srv/ds41h/venv}"
PY="$VENV/bin/python"
export DS41H_REPO="$SRC" VIRTUAL_ENV="$VENV"
[ -x "$PY" ] || { echo "FATAL: no venv python at $PY" >&2; exit 1; }
[ -f "$SRC/ds41h/kernels/moe_route.cu" ] || {
  echo "FATAL: restored moe_route.cu is missing under $SRC" >&2; exit 1; }

# shellcheck disable=SC1091
. "$SRC/deploy/h200/native.env"
# shellcheck disable=SC1091
. "$FPR_CONFIG"
for kv in ${FPR_FLAGS:-}; do export "$kv"; done
for kv in ${NATIVE_SW:-}; do export "$kv"; done

export PHYS_ENGINE="$FPR_ENGINE" PHYS_ROOT="$SRC/fpr" DS41H_DEPLOY="$SRC"
export CUDA_VISIBLE_DEVICES= MAX_JOBS="${MAX_JOBS:-8}" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SRC/fpr:$SRC:$SRC/runtime"
if [ -d /usr/local/cuda/compat ]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
cd "$SRC/fpr"

# A previous failed/partial build leaves an empty directory that torch's loader
# may treat as an up-to-date build root. The three targets below are exactly the
# fused paths; the unfused eng_ds41h_moe is built by prebuild_native.py already.
rm -rf kernels/moe_prefill/build/mpf_pm_fused \
       kernels/agrs/build/agrs_pm_rs \
       kernels/agrs/build/agrs_pm_rs_ws

"$PY" - <<'PY'
import os
import sys

root = os.environ["PHYS_ROOT"]
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "kernels"))
sys.path.insert(0, os.path.join(root, "kernels", "moe_prefill"))
sys.path.insert(0, os.path.join(root, "kernels", "agrs"))

from moe_prefill import pm_fused
pm_fused.build()

import agrs_pm
agrs_pm.build()

import agrs_pmws
agrs_pmws.build()
PY

check() {
  local f="$1"
  [ -s "$f" ] || { echo "FATAL: fused MoE extension missing: $f" >&2; exit 1; }
  echo "fused MoE extension: $f"
}
check "$SRC/fpr/kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so"
check "$SRC/fpr/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so"
check "$SRC/fpr/kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so"
check "$SRC/fpr/kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so"
