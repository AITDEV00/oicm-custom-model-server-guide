#!/usr/bin/env python3
"""Exercise startup, runtime and the final dispatch; replace only the vLLM executable."""
import os
from pathlib import Path
import sys

sys.path.insert(0, '/app/oicm')
from config import T, settings

profile = os.environ.get('DS41H_PROFILE', 'fused')
assert profile == 'fused', profile
Path('/tmp/oicm-argv-check').mkdir(mode=0o700)
os.environ.update(settings(profile))
os.environ.update({
    'MODEL_DOWNLOAD_FOLDER': '/data-volume',
    'PYTHONDONTWRITEBYTECODE': '1',
    'EXTRA_ARGS': '--trust-remote-code',
    'STARTUP_SKIP_CUDA_PROBE': '1',
    'STARTUP_STOP_AFTER': 'assert',
})
launcher = '''set -euo pipefail
/app/startup.sh
. /tmp/ds41h/site.env
export EXTRA_ARGS_NUL=/tmp/ds41h/extra_args.nul
cd /app
python3 -B -m arg_normalizer --argv-nul >"$EXTRA_ARGS_NUL"
test -s "$EXTRA_ARGS_NUL"
exec /app/runtime.sh
'''
# STOP_AFTER prepares the real filesystem and paths but stops before any weight
# conversion. Run the actual argument-normalizing entry point from that phase's
# later startup step, then execute the real runtime through its final dispatch.
# Only the native vLLM executable is replaced by a read-only test fixture.
os.execv('/bin/bash', ['/bin/bash', '-c', launcher])
