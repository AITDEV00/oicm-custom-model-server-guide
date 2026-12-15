#!/bin/bash
# prebuild-served.sh -- build the C1 fast-path megakernels the RESOLVED switches select.
#
# Why this is separate from prebuild-fused.sh: that script covers the production-MoE
# family. These four are the C1 decode path, and they are not all built by
# deploy/h200/prebuild_native.py:
#
#   narrow verifier   c1mega target          C1M_SRC / C1M_BUILD            built
#   wide verifier     NOT in prebuild_native  C1M_WIDE_SRC / C1M_WIDE_BUILD  built lazily by
#                     c1mega_eng.C1Mega.__init__ (src=wide_src) -- i.e. at engine start
#   drafter k=3       c1d3 target builds only s8m_nox2, never ENG_HSDT's c1d=<kind>
#   drafter k=7       same, and HSDT_LANE_C1D (the wide-k lane) is not built at all
#
# With FPR_SPEC_K=3 FPR_C1_KMAX=7 ENG_HSDT=...,c1d=s8m_r11_k3 HSDT_LANE_C1D=s8m_r11_k7 the
# served drafters are c1d_s8m3_r11_k3.cu and c1d_s8m3_r11_k7.cu; neither was in the image.
# A missing one costs a multi-minute NVCC build on the engine's own thread at start (or,
# with FPR_WARM=0 and a cold build root, during the first request), which is the same
# failure class as the fused-MoE stall.
#
# Kinds are read from the switches, never hardcoded: change ENG_HSDT / HSDT_LANE_C1D and
# this script builds what the engine will ask for.
set -euo pipefail

SRC="${DS41H_REPO:-/srv/ds41h/ds41h}"
VENV="${VIRTUAL_ENV:-/srv/ds41h/venv}"
PY="$VENV/bin/python"
export DS41H_REPO="$SRC" VIRTUAL_ENV="$VENV"
[ -x "$PY" ] || { echo "FATAL: no venv python at $PY" >&2; exit 1; }

# shellcheck disable=SC1091
. "$SRC/deploy/h200/native.env"
# shellcheck disable=SC1091
. "$FPR_CONFIG"
for kv in ${FPR_FLAGS:-}; do export "$kv"; done
for kv in ${NATIVE_SW:-}; do export "$kv"; done

export PHYS_ENGINE="$FPR_ENGINE" PHYS_ROOT="$SRC/fpr" DS41H_DEPLOY="$SRC"
export CUDA_VISIBLE_DEVICES= MAX_JOBS="${MAX_JOBS:-8}" PYTHONDONTWRITEBYTECODE=1
# prebuild_native.py pins this too (fork commit "build: pin the arch list"); repeated here so
# this script does not depend on which order the two run in.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0a}"
export PYTHONPATH="$SRC/fpr:$SRC:$SRC/runtime"
if [ -d /usr/local/cuda/compat ]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
cd "$SRC/fpr"

"$PY" - <<'PY'
import json
import os
import sys

root = os.environ["PHYS_ROOT"]
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "kernels"))
sys.path.insert(0, os.path.join(root, "kernels", "c1mega", "srv8m"))
sys.path.insert(0, os.path.join(root, "kernels", "hsdtail"))

out = []

# --- C1 verifiers: narrow (C1M_SRC / C1M_BUILD) and wide (C1M_WIDE_SRC / C1M_WIDE_BUILD) ---
import c1mega_eng as CM

narrow = CM.ext(os.environ.get("C1M_SRC"), os.environ.get("C1M_BUILD"))
out.append(("c1mega_narrow", os.environ.get("C1M_SRC", "c1mega.cu"), narrow.__file__))
wide_src = os.environ.get("C1M_WIDE_SRC", "")
if wide_src:
    wide = CM.ext(wide_src, os.environ.get("C1M_WIDE_BUILD"))
    out.append(("c1mega_wide", wide_src, wide.__file__))
else:
    print("prebuild-served: C1M_WIDE_SRC empty: no wide verifier in this profile")

# --- drafters: c1d3 kinds named by ENG_HSDT's c1d= and by HSDT_LANE_C1D ---
import c1d3 as D3


def c1d_kind_of(spec: str) -> str | None:
    for item in spec.replace("+", ",").split(","):
        item = item.strip()
        if item.startswith("c1d="):
            return item.split("=", 1)[1]
    return None


kinds = []
main_kind = c1d_kind_of(os.environ.get("ENG_HSDT", ""))
if main_kind:
    kinds.append(("c1d_main", main_kind))
lane_kind = os.environ.get("HSDT_LANE_C1D", "").strip()
if lane_kind and lane_kind != main_kind:
    kinds.append(("c1d_lane", lane_kind))
for name, kind in kinds:
    if kind not in D3.KINDS3:
        raise SystemExit(f"prebuild-served: {name} kind {kind!r} is not a c1d3 kind {sorted(D3.KINDS3)}")
    ext = D3.ext3(D3.KINDS3[kind][0])
    out.append((name, os.path.basename(D3.KINDS3[kind][0]), ext.__file__))

missing = [(n, p) for n, _, p in out if not (p and os.path.exists(p) and os.path.getsize(p) > 0)]
for name, src, path in out:
    size = os.path.getsize(path) if os.path.exists(path) else 0
    print(f"ARTIFACT {name:14s} {src:28s} {path} ({size} B)")
json.dump([{"name": n, "source": s, "artifact": p} for n, s, p in out],
          open(os.path.join(root, "build", "c1_artifacts.json"), "w"), indent=2)
if missing:
    raise SystemExit(f"prebuild-served: missing artifacts {missing}")
PY

echo "prebuild-served: C1 fast-path artifacts above; manifest fpr/build/c1_artifacts.json"
