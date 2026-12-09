#!/bin/bash
# =============================================================================
# verify-runtime-paths.sh -- run the image under the OICM runtime contract and
# prove that every writable path is writable, that the optimized loaders load,
# and that a restart reuses the prepared tree.
#
# WHAT IT REPRODUCES
#   readOnlyRootFilesystem: true   -> podman --read-only
#   runAsUser: 10000, runAsNonRoot -> --user 10000:0
#   capabilities: drop [All]       -> --cap-drop=ALL
#   allowPrivilegeEscalation false -> --security-opt no-new-privileges
#   /tmp emptyDir                  -> a fresh tmpfs mounted at /tmp
#   model PVC, read-only           -> -v <model>:/model:ro
#
# The two container roles are tested separately, exactly as they are in the pod:
#   role api    the process that runs startup.sh and the API-side loaders
#   role engine the EngineCore child, which runs route2_ext and the native
#               extensions (it inherits the same exported environment)
#
# Usage:
#   ./verify-runtime-paths.sh [image] [model-dir]
#
# Exit status is non-zero if any assertion fails. Every log line is printed and
# also written under ${LOG_DIR}.
# =============================================================================
set -uo pipefail

IMAGE=${1:-localhost/oicm/ds41h:r12-rofix-cu130-amd64}
MODEL=${2:-}
LOG_DIR=${LOG_DIR:-/tmp/ds41h-verify}
TREE=/tmp/ds41h/tree
IMAGE_HOME=/srv/ds41h

mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/run.log"
: > "$RUN_LOG"

say() { printf '%s\n' "$*" | tee -a "$RUN_LOG"; }
fail() { printf 'FAIL: %s\n' "$*" | tee -a "$RUN_LOG" >&2; exit 1; }

GRADE=""
grade() { GRADE="${GRADE}$1"$'\n'; }

say "=== image: $IMAGE"
say "=== logs:  $LOG_DIR"

# The harness the image runs. Kept in one place so the API role and the engine
# role cannot drift.
read -r -d '' HARNESS <<'EOS'
set -uo pipefail
export HOME=/tmp TMPDIR=/tmp PYTHONPATH=/app
export DS41H_RUNTIME_TREE=/tmp/ds41h/tree
eval "$(python3 /app/runtime_paths.py mirror --image-root /srv/ds41h \
    --dest-root "$DS41H_RUNTIME_TREE" --stamp-file /srv/ds41h/DS41H_COMMIT \
    --emit DS41H_REPO=/srv/ds41h/ds41h \
    --emit DS41H_BUILD=/srv/ds41h/build/native \
    --emit TORCH_EXTENSIONS_DIR=/srv/ds41h/ds41h/fpr/build/torch_extensions \
    --emit IDX2F_BUILD=/srv/ds41h/ds41h/fpr/engine/build/idx2f \
    --emit MOE_V4_BUILD=/srv/ds41h/ds41h/fpr/engine/build/moe_v4)"
export DS41H_REPO DS41H_BUILD TORCH_EXTENSIONS_DIR IDX2F_BUILD MOE_V4_BUILD
mkdir -p /tmp/ds41h/run /tmp/ds41h/logs /tmp/ds41h/wcache
EOS

run_role() {
    local role=$1 script=$2 log="$LOG_DIR/$1.log"
    say "--- role $role -> $log"
    podman run --rm --read-only --user 10000:0 --cap-drop=ALL \
        --security-opt no-new-privileges --tmpfs /tmp:rw,size=32G \
        --entrypoint /bin/bash "$IMAGE" -c "$HARNESS
$script" >"$log" 2>&1
}

# --------------------------------------------------------------------------
# Assertion: every write target is writable and outside the read-only roots.
# --------------------------------------------------------------------------
ASSERT=$(cat <<'EOS'
echo "ASSERT"
python3 /app/runtime_paths.py assert --manifest "$DS41H_REPO/fpr/build/prebuilt.env" \
    --writable /tmp/ds41h/run --writable /tmp/ds41h/logs --writable /tmp/ds41h/wcache \
    --writable "$TORCH_EXTENSIONS_DIR" \
    --forbid /srv/ds41h --forbid /app --forbid /home --forbid /root
EOS
)
run_role assert "$ASSERT"; rc=$?
sed -n '1,40p' "$LOG_DIR/assert.log" | sed 's/^/    /'
[ $rc -eq 0 ] || fail "the writable-location assertion failed (see $LOG_DIR/assert.log)"
grep -q "failures=0" "$LOG_DIR/assert.log" || fail "assertion reported failures"
grade "PASS assertion: every build and cache directory writable (failures=0)"

# --------------------------------------------------------------------------
# API role: the loaders the API process runs, matching the crash log.
# --------------------------------------------------------------------------
API=$(cat <<'EOS'
export CUDA_VISIBLE_DEVICES="" PHYS_ROOT="$DS41H_REPO/fpr" DS41H=1 DS41H_MOE_DEC=1
cd "$DS41H_REPO"
python3 - <<'PY'
import os, sys, time
sys.path.insert(0, os.environ["DS41H_REPO"]); sys.path.insert(0, os.environ["PHYS_ROOT"])
from ds41h import candidates
t = time.time(); m = candidates.ext()
print(f"LOAD ds41h_candidates {m.__file__} {time.time()-t:.1f}s")
import ds41h.cuext as cuext
t = time.time(); s = cuext.load("ds41h_sparse_decode", "sparse_decode.cu")
print(f"LOAD ds41h_sparse_decode {s.__file__} {time.time()-t:.1f}s")
PY
EOS
)
run_role api "$API"; rc=$?
if [ $rc -ne 0 ]; then
    tail -30 "$LOG_DIR/api.log" | sed 's/^/    /'
    fail "an API-side optimized loader failed (see $LOG_DIR/api.log)"
fi
grep -E "^LOAD " "$LOG_DIR/api.log" | sed 's/^/    /'
grep -q "^LOAD ds41h_candidates .*$TREE" "$LOG_DIR/api.log" \
    || fail "ds41h_candidates did not load from the writable tree"
grep -q "^LOAD ds41h_sparse_decode .*$TREE" "$LOG_DIR/api.log" \
    || fail "ds41h_sparse_decode did not load from the writable tree"
if grep -qi "keeping stock" "$LOG_DIR/api.log"; then
    fail "a stock fallback was reported; the optimized path is not proven"
fi
grade "PASS api role: ds41h_candidates and ds41h_sparse_decode loaded, no stock fallback"

# --------------------------------------------------------------------------
# Engine role: route2_ext and two later native extensions, as EngineCore loads
# them (the process that crashed).
# --------------------------------------------------------------------------
ENGINE=$(cat <<'EOS'
# The engine's own exported environment, exactly as runtime.sh sets it from the
# shipped native.env: NATIVE_SW is the R12 switch set, and Engine's module-level
# MOE_X2_* globals read it at import.
set -a; . "$DS41H_REPO/deploy/h200/native.env"; set +a
for kv in ${NATIVE_SW:-}; do export "$kv"; done
export CUDA_VISIBLE_DEVICES="" PHYS_ROOT="$DS41H_REPO/fpr" DS41H=1 DS41H_MOE_DEC=1
cd "$DS41H_REPO"
python3 - <<'PY'
import os, sys, time, types
phys = os.environ["PHYS_ROOT"]
for extra in (phys, os.path.join(phys, "kernels"), os.path.join(phys, "kernels/moe_stream")):
    sys.path.insert(0, extra)
from torch.utils.cpp_extension import load
t = time.time()
r2 = load(name="route2_ext",
          sources=[os.path.join(phys, "kernels/moe_stream/route2.cu")],
          verbose=False,
          extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a",
                             "--expt-relaxed-constexpr"])
print(f"LOAD route2_ext {r2.__file__} {time.time()-t:.1f}s")
import bench
t = time.time(); mr = bench.build_extr()
print(f"LOAD moe_raw_ext {mr.__file__} {time.time()-t:.1f}s")
from moe_v4 import v4 as V
t = time.time(); api, route = V.load()
print(f"LOAD moe_v4_api {api.__file__} {time.time()-t:.1f}s")
print(f"LOAD moe_v4_route {route.__file__}")
# The engine's OWN method, driven by the shipped NATIVE_SW: the argument set and
# the build_root are production values, not a copy of them.
from engine.engine import Engine
t = time.time()
x2 = Engine.moe_x2(types.SimpleNamespace(log=print))
print(f"LOAD moe_x2 {x2.__file__} {time.time()-t:.1f}s")
PY
EOS
)
run_role engine "$ENGINE"; rc=$?
if [ $rc -ne 0 ]; then
    tail -40 "$LOG_DIR/engine.log" | sed 's/^/    /'
    fail "an EngineCore-side native loader failed (see $LOG_DIR/engine.log)"
fi
grep -E "^LOAD " "$LOG_DIR/engine.log" | sed 's/^/    /'
grep -q "^LOAD route2_ext .*$TREE" "$LOG_DIR/engine.log" || fail "route2_ext did not load from the tree"
grade "PASS engine role: route2_ext and later native extensions loaded"

# --------------------------------------------------------------------------
# Restart: the same stamp must reuse the tree and skip the copy. Both calls run
# in ONE container, which is what a container restart looks like from the tree's
# point of view (the state is on the /tmp mount, not in the process).
# --------------------------------------------------------------------------
RESTART=$(cat <<'EOS'
python3 /app/runtime_paths.py mirror --image-root /srv/ds41h \
    --dest-root /tmp/ds41h/tree --stamp-file /srv/ds41h/DS41H_COMMIT
echo "--- second start ---"
python3 /app/runtime_paths.py mirror --image-root /srv/ds41h \
    --dest-root /tmp/ds41h/tree --stamp-file /srv/ds41h/DS41H_COMMIT
du -sh /tmp/ds41h/tree
EOS
)
run_role restart "$RESTART" || fail "the restart pass failed"
grep -E "runtime_paths: (copied|reused)|/tmp/ds41h/tree" "$LOG_DIR/restart.log" | sed 's/^/    /'
grep -q "reused writable tree" "$LOG_DIR/restart.log" || fail "a restart did not reuse the tree"
grade "PASS restart: the prepared tree is reused, not recopied"

# --------------------------------------------------------------------------
# Stale-or-missing artifact: a deleted prebuilt .so must rebuild in /tmp, not
# fail. This is the case the read-only tree could never satisfy.
# --------------------------------------------------------------------------
MISSING=$(cat <<'EOS'
rm -f "$TORCH_EXTENSIONS_DIR/ds41h_candidates/ds41h_candidates.so"
echo "deleted: $(ls "$TORCH_EXTENSIONS_DIR/ds41h_candidates/" | tr '\n' ' ')"
export CUDA_VISIBLE_DEVICES="" PHYS_ROOT="$DS41H_REPO/fpr" DS41H=1
cd "$DS41H_REPO"
python3 - <<'PY'
import os, sys, time
sys.path.insert(0, os.environ["DS41H_REPO"]); sys.path.insert(0, os.environ["PHYS_ROOT"])
from ds41h import candidates
t = time.time(); m = candidates.ext()
print(f"LOAD ds41h_candidates(rebuilt) {m.__file__} {time.time()-t:.1f}s")
PY
EOS
)
run_role missing "$MISSING"; rc=$?
if [ $rc -ne 0 ]; then
    tail -30 "$LOG_DIR/missing.log" | sed 's/^/    /'
    fail "a deleted prebuilt artifact did not rebuild in the writable tree"
fi
grep -E "^deleted:|^LOAD " "$LOG_DIR/missing.log" | sed 's/^/    /'
grep -q "^LOAD ds41h_candidates(rebuilt) .*$TREE" "$LOG_DIR/missing.log" \
    || fail "the rebuilt extension did not land in the writable tree"
grade "PASS missing artifact: a deleted .so rebuilds inside the writable tree"

# --------------------------------------------------------------------------
# Errno audit: no read-only or permission failure in any role.
# --------------------------------------------------------------------------
if grep -rqiE "Errno 30|Read-only file system|Permission denied" \
        "$LOG_DIR"/api.log "$LOG_DIR"/engine.log "$LOG_DIR"/missing.log; then
    grep -riE "Errno 30|Read-only file system|Permission denied" \
        "$LOG_DIR"/api.log "$LOG_DIR"/engine.log "$LOG_DIR"/missing.log | sed 's/^/    /'
    fail "an Errno 30 / permission failure appeared"
fi
grade "PASS no Errno 30 and no permission failure in either process"

# --------------------------------------------------------------------------
# /tmp usage measurement.
# --------------------------------------------------------------------------
say "--- /tmp usage after mirror + 4 torch rebuilds"
podman run --rm --read-only --user 10000:0 --cap-drop=ALL \
    --security-opt no-new-privileges --tmpfs /tmp:rw,size=32G \
    --entrypoint /bin/bash "$IMAGE" -c "$HARNESS
export CUDA_VISIBLE_DEVICES=\"\" PHYS_ROOT=\"\$DS41H_REPO/fpr\" DS41H=1
cd \"\$DS41H_REPO\"
python3 - <<'PY'
import os, sys
sys.path.insert(0, os.environ['PHYS_ROOT']); sys.path.insert(0, os.environ['PHYS_ROOT'] + '/kernels/moe_stream')
from torch.utils.cpp_extension import load
load(name='route2_ext', sources=[os.path.join(os.environ['PHYS_ROOT'], 'kernels/moe_stream/route2.cu')],
     verbose=False, extra_cuda_cflags=['-O3','-std=c++17','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr'])
PY
echo \"TMP_TOTAL=\$(du -sm /tmp/ds41h | cut -f1) MiB\"
echo \"TMP_TREE=\$(du -sm /tmp/ds41h/tree | cut -f1) MiB\"
echo \"TMP_EXT=\$(du -sm \$TORCH_EXTENSIONS_DIR | cut -f1) MiB\"" \
    >"$LOG_DIR/usage.log" 2>&1 || true
grep -E "^TMP_" "$LOG_DIR/usage.log" | sed 's/^/    /' | tee -a "$RUN_LOG"
grade "INFO /tmp usage measured (see $LOG_DIR/usage.log)"

say ""
say "================ SUMMARY ================"
printf '%s' "$GRADE" | tee -a "$RUN_LOG"
say "logs: $LOG_DIR"
exit 0
