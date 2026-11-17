#!/usr/bin/env bash
# Offline safety/identity validation for the OICM NIM profile.
# This does NOT start the NIM or download anything (network-isolated), so it
# proves identity, root-read-only, /tmp-write scoping and source-file syntax,
# not H200 model serving.
#
# Pass: Podman 4+, image `oicm/nim:nemotron-transcribe-1.0.0-amd64` built locally
# (or override with IMAGE=nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0 for the
# notes-only vendor run, which won't have the adapter).
# =============================================================================
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

IMAGE=${1:-${IMAGE:-localhost/oicm-nim:nemotron-transcribe-1.0.0-amd64}}
NS=$(podman info --format '{{.Store.GraphRoot}}' 2>/dev/null || true)

printf '%s\n' "==> static syntax / unit contract"
bash -n ./startup.sh
bash -n ./validate-rootless-local.sh
python3 -m py_compile ./oicm_health_alias.py ./arg_normalizer.py
python3 ./tests/test_health_alias.py 2>&1 | tail -3
python3 ./tests/test_contract.py 2>&1 | tail -3

printf '%s\n' "==> verify build metadata: configured account, root-locked, no NIM rebuild"
podman inspect "${IMAGE}" --format '{{json .Config.User}} {{json .Config.Entrypoint}}' \
    | grep -q '"10000:10000" \["/app/startup.sh"\]'

printf '%s\n' "==> negative test: refuse to run as root (no GPU needed)"
if_RC=$(podman run --rm \
        --user 0:0 --entrypoint /app/startup.sh \
        -e MODEL_ID=nvidia/nemotron-transcribe \
        "${IMAGE}" >/dev/null 2>&1; echo $?)
[ "${if_RC}" = "71" ] && echo "PASS refused root uid 71" \
    || { echo "FAIL root guard rc=${if_RC}, want 71" >&2; exit 1; }

printf '%s\n' "==> non-temp writes are denied as uid 10000 even with '--read-only=false'"
# We must not be able to write outside /tmp (the offline read-only test below
# also covers the stronger rootfs read-only case).
podman run --rm \
        --user 10000:10000 --read-only=false \
        --entrypoint sh -e MODEL_ID=nvidia/nemotron-transcribe \
        "${IMAGE}" -c 'touch /.nim-write-probe; rc=$?; [ ${rc} -ne 0 ] && echo "PASS non-temp write refused by fs policy" || { echo "FAIL / unexpectedly writable by uid 10000" >&2; exit 1; }; exit 0'


printf '%s\n' "==> offline, read-only, cap-drop, --network none preflight"
wsdir=$(mktemp -d)
trap 'rm -rf "${wsdir}"' EXIT
mkdir -p "${wsdir}/pvc/nim-workspace/checkpoint"
# NIM's inspect_export validates these two files; checksums.blake3 is not the
# startup gate. Keep the fixture minimal so this test proves the intended gate.
printf '{}\n' > "${wsdir}/pvc/nim-workspace/checkpoint/manifest.json"
printf '{}\n' > "${wsdir}/pvc/nim-workspace/checkpoint/runtime_config.json"
chmod -R a+rwX "${wsdir}/pvc"

podman run --rm \
    --user 10000:10000 \
    --read-only \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --network none \
    --tmpfs /tmp:rw,size=2g \
    --tmpfs /run:rw,size=64m \
    -e MODEL_ID=nvidia/nemotron-transcribe \
    -e NIM_WRITABLE_ROOT=/tmp/nim-runtime \
    -e PVC_PATH=/pvc-home -e INIT_CONTAINER_USE_PVC=True \
    -e DRY_RUN=1 \
    -v "${wsdir}/pvc:/pvc-home:ro" \
    "${IMAGE}"

printf '%s\n' "PASS offline, read-only, cap-drop preflight completed exit 0"

printf '\nDONE: inspected image %s passed housekeeping checks.\n' "${IMAGE}"
printf '%s\n' 'These do NOT prove a complete NIM startup or model load. Run'
printf '%s\n' 'NIM on a spare H200 with a pre-materialized FP8 workspace to finish.'
