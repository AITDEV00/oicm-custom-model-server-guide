#!/usr/bin/env bash
# Validate the small launcher/alias delta without network, GPU, or downloads.
# Default parent is the first workspace-fix (supplied by Makefile digest pin).
# Set OICM_NIM_PARENT explicitly when building on another known-good parent.
set -euo pipefail
IMAGE=${1:-localhost/oicm-nim:nemotron-transcribe-1.0.0-amd64}
PARENT=${OICM_NIM_PARENT:?Set OICM_NIM_PARENT to the exact parent used for the build}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

python3 - "$IMAGE" "$PARENT" <<'PY'
import json
import subprocess
import sys

def inspect(image):
    result = subprocess.run(['podman', 'image', 'inspect', image],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)[0]

parent, new = inspect(sys.argv[2]), inspect(sys.argv[1])
old_layers = parent['RootFS']['Layers']
new_layers = new['RootFS']['Layers']
assert len(new_layers) == len(old_layers) + 3, (len(old_layers), len(new_layers))
assert new_layers[:len(old_layers)] == old_layers, 'parent rootfs IDs changed'
assert new['Config']['Entrypoint'] == ['/app/startup.sh']
assert new['Config']['User'] == '10000:10000'
assert '8080/tcp' in new['Config']['ExposedPorts']
print(f"PASS: {len(old_layers)} parent rootfs IDs retained; three well-scoped deltas")
print('New alias/adapter-cleanup rootfs diffIDs:', new_layers[-3:])
PY
for file in startup.sh oicm_health_alias.py; do
  cmp "$SCRIPT_DIR/$file" <(podman run --rm --network none --entrypoint cat "$IMAGE" "/app/$file")
done
podman run --rm --network none --entrypoint test "$IMAGE" ! -e /app/oicm_nim_adapter.py
echo 'PASS: in-image launcher and alias match source; obsolete adapter is deleted'

ws_dir=$(mktemp -d)
trap 'chmod -R u+w "$ws_dir" 2>/dev/null || true; rm -rf "$ws_dir"' EXIT
mkdir -p "$ws_dir/nim-workspace/checkpoint"
printf '{}\n' > "$ws_dir/nim-workspace/checkpoint/manifest.json"
printf '{}\n' > "$ws_dir/nim-workspace/checkpoint/runtime_config.json"
chmod -R a+rX "$ws_dir"

podman run --rm --user 10000:10000 --read-only --cap-drop ALL \
  --security-opt no-new-privileges --network none \
  --tmpfs /tmp:rw,size=2g --tmpfs /run:rw,size=64m \
  --mount type=bind,src="$ws_dir",dst=/pvc-home,ro \
  -e INIT_CONTAINER_USE_PVC=True -e PVC_PATH=/pvc-home \
  -e MODEL_ID=nvidia/nemotron-transcribe -e DRY_RUN=1 "$IMAGE"

bash "$SCRIPT_DIR/validate-rootless-local.sh" "$@"
echo 'PASS: startup delta validated offline; this does not boot the GPU model.'
