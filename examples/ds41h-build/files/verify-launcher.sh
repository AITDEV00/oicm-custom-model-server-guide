#!/bin/bash
# This tests only PID1/argv normalization, not loading or inference.
set -euo pipefail
IMAGE=${1:?candidate image}
OUT=${2:?private output directory}
mkdir -p "$OUT"
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Only the verification drivers are mounted over their test-data directory.
# The image's launcher and adapter are untouched and are what actually runs.
run_case() {
    local role=$1 temp stub
    temp=$(mktemp -d "$OUT/.emptydir-$role.XXXXXX")
    chmod 0777 "$temp"
    stub="$temp/vllm"
    { printf '#!/srv/ds41h/venv/bin/python3\n'; cat "$HERE/verify-argv-stub.py"; } >"$stub"
    chmod 0555 "$stub"
    podman run --rm --network=none --read-only --user 10000:10000 \
         --cap-drop=ALL --security-opt no-new-privileges \
         --shm-size=256g \
         --mount "type=bind,source=$temp,destination=/tmp,rw" \
         --mount "type=bind,source=$HERE,destination=/opt/ds41h-build/files,readonly" \
         --mount "type=bind,source=$HERE/model-stub,destination=/data-volume,readonly" \
         --mount "type=bind,source=$stub,destination=/srv/ds41h/venv/bin/vllm,readonly" \
         --env DS41H_PROFILE=fused --entrypoint /srv/ds41h/venv/bin/python3 "$IMAGE" -B \
         "/opt/ds41h-build/files/$2" > "$OUT/argv-$role.log" 2>&1
    printf 'retained private verification mount: %s\n' "$temp" >> "$OUT/mounts.txt"
}
run_case positive verify-argv.py
run_case negative verify-argv-negative.py
grep -q 'launcher-normalization PASS: PID1' "$OUT/argv-positive.log"
grep -q 'launcher-normalization NEGATIVE PASS: TP=4 rejected' "$OUT/argv-negative.log"
printf 'PASS real launcher shim, PID1 argv, and TP=4 rejection (vLLM stub only; not inference)\n'
