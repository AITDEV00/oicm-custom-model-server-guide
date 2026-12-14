#!/bin/bash
# prebuild-fused.sh -- compile every production-MoE extension the SHIPPED
# serving configuration selects, and fail the image build if any is missing.
#
# Why: none of these are built at request time in production. Each is a
# torch.utils.cpp_extension.load() target, so a missing .so makes the engine run
# NVCC on its own thread when the first mixed step arrives. With FPR_WARM=0 that
# is the "second mixed step hangs" failure: the first step returns, the next one
# sits in a multi-minute JIT with no token produced.
#
# The artifact set is NOT "the four fused ones". It is whatever the resolved
# switches name:
#
#   ENG_PM_FUSED=1 (R12 default)  pm_fused.Fused.layer          -> mpf_pm_fused
#                                 pm_fused.swiglu_ext           -> mpf_pm_swiglu
#                                 agrs_pm.FusedRS.layer_rs      -> agrs_pm_rs
#   ENG_PM_FUSED=0               ds41h.moe (prod_moe_ext)      -> eng_ds41h_moe
#   ENG_AGRS_WS=1                agrs_pmws.FusedRSWS           -> agrs_pm_rs_ws
#   ENG_AGRS_WS=2                agrs_pmws_cabi.FusedRSC       -> agrs_pmws_c
#
# ENG_AGRS_WS=2 is what fpr/config/h200_r11_dynk.env -- the FPR_CONFIG this
# image serves -- puts in FPR_FLAGS, so agrs_pmws_c (the C ABI table, symbol
# fpr_agrs_pmws_table) is mandatory here, not optional. The wrapper's build
# allowlist used to exempt it; that exemption is gone (build-native.sh) and this
# script builds and verifies it explicitly.
#
# Every target below is built with the restored moe_route.cu so the sources are
# the production ones; a target that fails fails the image.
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
# may treat as an up-to-date build root. Remove every directory this script is
# responsible for, so each target below is compiled from source in this image.
rm -rf kernels/moe_prefill/build/mpf_pm_fused \
       kernels/moe_prefill/build/mpf_pm_swiglu \
       kernels/agrs/build/agrs_pm_rs \
       kernels/agrs/build/agrs_pm_rs_ws \
       kernels/agrs/build/agrs_pmws_c \
       engine/build/eng_ds41h_moe

"$PY" - <<'PY'
import os
import sys

root = os.environ["PHYS_ROOT"]
sys.path.insert(0, root)
sys.path.insert(0, os.path.dirname(root))          # the repo root: fpr.engine.prod_moe_ext
sys.path.insert(0, os.path.join(root, "kernels"))
sys.path.insert(0, os.path.join(root, "kernels", "moe_prefill"))
sys.path.insert(0, os.path.join(root, "kernels", "agrs"))

from moe_prefill import pm_fused
pm_fused.build()

import agrs_pm
agrs_pm.build()

import agrs_pmws
agrs_pmws.build()

import agrs_pmws_cabi          # ENG_AGRS_WS=2: the C ABI the mixed-C++ MoE piece calls
agrs_pmws_cabi.ext()

from fpr.engine import prod_moe_ext   # ENG_PM_FUSED=0: production's ds41h.moe kernels
prod_moe_ext.build()
PY

check() {
  local f="$1"
  [ -s "$f" ] || { echo "FATAL: MoE extension missing: $f" >&2; exit 1; }
  echo "MoE extension: $f ($(stat -c%s "$f") B)"
}
SRC_SO="$SRC/fpr"
check "$SRC_SO/kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so"
check "$SRC_SO/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so"
check "$SRC_SO/kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so"
check "$SRC_SO/kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so"
check "$SRC_SO/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"
check "$SRC_SO/engine/build/eng_ds41h_moe/eng_ds41h_moe.so"

# The C ABI is a symbol contract, not just a file: the driver's MoE piece looks
# up fpr_agrs_pmws_table and refuses to run if the entry points do not match.
# A .so built from a different source revision would still be a valid ELF, so
# check the table symbol and the source digest stamp baked into the binary.
CABI="$SRC_SO/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"
grep -aq 'fpr_agrs_pmws_table' "$CABI" || {
  echo "FATAL: $CABI has no fpr_agrs_pmws_table symbol" >&2; exit 1; }
STAMP=$(sed -n 's/.*AGRS_PMWS_SRC_MD5 "\([0-9a-f]*\)".*/\1/p' \
          "$SRC_SO/kernels/agrs/build/pmc_src/agrs_pmws_md5.h" 2>/dev/null | head -1)
[ -n "$STAMP" ] || { echo "FATAL: agrs_pmws_md5.h source stamp missing" >&2; exit 1; }
grep -aq "$STAMP" "$CABI" || {
  echo "FATAL: $CABI does not carry its source stamp $STAMP (stale binary)" >&2; exit 1; }
echo "agrs_pmws_c: fpr_agrs_pmws_table present, source stamp $STAMP"
