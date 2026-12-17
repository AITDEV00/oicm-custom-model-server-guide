#!/bin/bash
# Real staged startup environment and loader check, passed directly to bash -c.
# No model weights are read and no GPU operation is attempted by this phase.
set -euo pipefail
export MODEL_DOWNLOAD_FOLDER=/model STARTUP_SKIP_CUDA_PROBE=1 STARTUP_STOP_AFTER=assert
/app/startup.sh
set -a
. /tmp/ds41h/site.env
. "$DS41H_REPO/scripts/env.sh"
. "$DS41H_REPO/fpr/build/prebuilt.env"
. /tmp/ds41h-adapter/native.env
set +a
for kv in ${NATIVE_SW:-}; do export "$kv"; done
export NATIVE_ENV=/tmp/ds41h-adapter/native.env
export DS41H=1 CUDA_VISIBLE_DEVICES=""
export DS41H_RUNTIME_TREE="${DS41H_RUNTIME_TREE:-/tmp/ds41h/tree}"
export PHYS_ROOT="$DS41H_REPO/fpr"
export PYTHONPATH="/app:$PHYS_ROOT:$DS41H_REPO:$DS41H_REPO/runtime"
cd /app
printf 'NATIVE_SW=%s\n' "$NATIVE_SW"
echo 'MOUNT_PROOF: /tmp must be disk-backed; the loader is not started otherwise.'
test "$(findmnt -n -o FSTYPE --target /tmp)" != 'tmpfs'
stat /tmp/ds41h-adapter/native.env
test "$(id -u)" = 10000
test "$(id -g)" = 10000
printf 'OICM_ADAPTER_SHA256 '
/usr/bin/sha256sum /tmp/ds41h-adapter/native.env
grep -E "(^|[[:space:]])ND_DECODE_COPIES=0([[:space:]]|$)" /tmp/ds41h-adapter/native.env
printf 'LOADER_EXECUTABLE=%s\n' "$VIRTUAL_ENV/bin/python"
ls -l "$VIRTUAL_ENV/bin/python"
echo START_REAL_LOADER
"$VIRTUAL_ENV/bin/python" /app/verify-loaders.py --passes 2 --cross-process \
    --fingerprint /tmp/ds41h/fingerprint.json
