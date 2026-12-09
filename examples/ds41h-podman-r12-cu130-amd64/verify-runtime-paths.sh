#!/bin/bash
# ======================================================================
# verify-runtime-paths.sh -- run the image under the OICM runtime contract and
# prove that every writable path is writable, that the REAL loader paths load,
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
# WHY IT RUNS startup.sh AND NOT A HAND-BUILT ENVIRONMENT
#   startup.sh decides DS41H_HOME and therefore every cache directory the release
#   derives from it. An earlier version of this harness exported its own variables
#   and never ran the script; it passed while the real start still wrote into the
#   read-only image. Every role below starts from `/app/startup.sh`, so the
#   environment under test is the one that ships.
#
#   STARTUP_STOP_AFTER=assert stops the script after the writable assertion, and
#   STARTUP_SKIP_CUDA_PROBE=1 skips the GPU check on a host without an
#   accelerator. Both are verification-only switches; a deployment never sets
#   them, and the engine still has to initialise CUDA itself.
#
# Usage:
#   ./verify-runtime-paths.sh [image] <model-dir>
#
# Exit status is non-zero if any assertion fails. Every log line is printed and
# also written under ${LOG_DIR}.
# ======================================================================
set -uo pipefail

IMAGE=${1:-localhost/oicm/ds41h:r12-rofix-cu130-amd64}
MODEL=${2:-}
LOG_DIR=${LOG_DIR:-/tmp/ds41h-verify}
SIZE=${TMPFS_SIZE:-32G}

mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/run.log"
: > "$RUN_LOG"

say() { printf '%s\n' "$*" | tee -a "$RUN_LOG"; }
fail() { printf 'FAIL: %s\n' "$*" | tee -a "$RUN_LOG" >&2; exit 1; }
grade() { printf 'PASS %s\n' "$1" | tee -a "$RUN_LOG"; }
info() { printf 'INFO %s\n' "$1" | tee -a "$RUN_LOG"; }

say "=== image: $IMAGE"
say "=== logs:  $LOG_DIR"

if [ -z "$MODEL" ]; then
    fail "usage: $0 [image] <model-dir>  (startup.sh refuses to run without a checkpoint)"
fi
[ -f "$MODEL/config.json" ] || fail "$MODEL has no config.json; it is not a checkpoint"

# Every role starts from the shipped entry point. The model is mounted read-only,
# exactly like the PVC, and /tmp stays a fresh tmpfs.
run_role() {
    local role=$1 script=$2 log="$LOG_DIR/$1.log"
    say "--- role $role -> $log"
    podman run --rm --read-only --user 10000:0 --cap-drop=ALL \
        --security-opt no-new-privileges --tmpfs "/tmp:rw,size=$SIZE" \
        -v "$MODEL:/model:ro" \
        --entrypoint /bin/bash "$IMAGE" -c "$script" >"$log" 2>&1
}

# Shared preamble: run the REAL startup up to and including its assertion, then
# adopt the environment serve_fpr.sh would give the loader process.
PREAMBLE='
set -uo pipefail
export MODEL_DOWNLOAD_FOLDER=/model STARTUP_SKIP_CUDA_PROBE=1 STARTUP_STOP_AFTER=assert
/app/startup.sh || exit 1
# site.env is what runtime.sh sources; env.sh and prebuilt.env are what
# serve_fpr.sh sources on top of it (in that order, so prebuilt.env wins).
set -a
. /tmp/ds41h/site.env
. "$DS41H_REPO/scripts/env.sh"
. "$DS41H_REPO/fpr/build/prebuilt.env"
set +a
export DS41H=1 CUDA_VISIBLE_DEVICES=""
export PHYS_ROOT="$DS41H_REPO/fpr"
export PYTHONPATH="$PHYS_ROOT:$DS41H_REPO:$DS41H_REPO/runtime"
cd "$PHYS_ROOT"
'

# ----------------------------------------------------------------------
# Role 1: the shipped startup itself. It must create every cache directory and
# pass its own writable assertion, with no FATAL.
# ----------------------------------------------------------------------
run_role startup "$PREAMBLE"'
echo "STARTUP_ENV"
for v in DS41H_HOME TMPDIR TORCH_EXTENSIONS_DIR XDG_CACHE_HOME TRITON_CACHE_DIR \
         TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT CUDA_CACHE_PATH HF_HOME \
         FLASHINFER_WORKSPACE_BASE IDX2F_BUILD MOE_V4_BUILD PHYS_WCACHE DS41H_RUN DS41H_LOGS; do
    printf "%s=%s\n" "$v" "${!v}"
done
echo "STARTUP_TREE"
du -sm /tmp/ds41h/tree | cut -f1
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -40 "$LOG_DIR/startup.log" | sed 's/^/    /'
    fail "startup.sh failed (see $LOG_DIR/startup.log)"
fi
grep -q "writable assertion passed" "$LOG_DIR/startup.log" \
    || fail "startup.sh did not report a passing writable assertion"
if grep -q "^\[startup\] FATAL" "$LOG_DIR/startup.log"; then
    grep "^\[startup\] FATAL" "$LOG_DIR/startup.log" | sed 's/^/    /'
    fail "startup.sh reported FATAL"
fi
grep -q "runtime_paths: .*failures=0" "$LOG_DIR/startup.log" \
    || fail "the writable assertion did not report failures=0"
sed -n '/STARTUP_ENV/,/STARTUP_TREE/p' "$LOG_DIR/startup.log" | sed 's/^/    /'
grade "startup.sh creates every cache outside the image and passes its own assertion"

# Every value it printed must be under /tmp or be a read-only input.
PATH_PROBE=$(sed -n '/STARTUP_ENV/,/STARTUP_TREE/p' "$LOG_DIR/startup.log" \
             | grep -E '^[A-Z0-9_]+=')
[ -n "$PATH_PROBE" ] || fail "startup.sh printed no environment"
while IFS='=' read -r name value; do
    case "$value" in
        /tmp/*) : ;;
        /srv/ds41h|/srv/ds41h/*) : ;;
        "") fail "$name is empty" ;;
        *) fail "$name=$value is neither under /tmp nor a read-only input" ;;
    esac
done <<< "$PATH_PROBE"
grade "every startup cache variable resolves under /tmp (or is a read-only input)"

# ----------------------------------------------------------------------
# Role 2: the REAL loader paths, twice, in one process.
#
#   API side     the import-time hook must patch the stock vLLM modules when
#                DS41H=1 is set, which reaches a process through
#                runtime/sitecustomize.py. Calling the kernel entry points
#                directly would pass even if the hook never installed.
#   Engine side  Engine.moe_x2() is the engine's own method, driven by the shipped
#                NATIVE_SW set rather than a hand-copied flag list.
#
# The pass also fingerprints every prebuilt .so before and after, so the report
# states which artifacts were reused and which rebuilt.
# ----------------------------------------------------------------------
run_role loaders "$PREAMBLE"'
set -a
. "$DS41H_REPO/deploy/h200/native.env"
set +a
for kv in ${NATIVE_SW:-}; do export "$kv"; done
echo "NATIVE_SW=$NATIVE_SW"
"$VIRTUAL_ENV/bin/python" /app/verify-loaders.py --passes 2 \
    --fingerprint /tmp/ds41h/fingerprint.json
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -60 "$LOG_DIR/loaders.log" | sed 's/^/    /'
    fail "a real loader path failed (see $LOG_DIR/loaders.log)"
fi
grep -E "^(ok |LOAD |NATIVE_SW=|     reused=|     components enabled=)" "$LOG_DIR/loaders.log" | sed 's/^/    /'
grep -q "all loader checks passed" "$LOG_DIR/loaders.log" \
    || fail "verify-loaders.py did not report success"
if grep -qiE "keeping stock|extension unavailable|stock FlashMLA" "$LOG_DIR/loaders.log"; then
    grep -iE "keeping stock|extension unavailable|stock FlashMLA" "$LOG_DIR/loaders.log" | sed 's/^/    /'
    fail "a stock fallback was reported; the optimized path is not proven"
fi
grade "real API/plugin and engine loader paths load, with no stock fallback"

# ----------------------------------------------------------------------
# Role 2b: artifact reuse across passes.
#
# Relocation gives a torch-managed extension no build_directory, so the first
# pass may rebuild it once. A rebuild in the SECOND pass means the tree is not
# stable and every container start would pay the compile cost again.
# ----------------------------------------------------------------------
python3 - "$LOG_DIR/loaders.log" > "$LOG_DIR/fingerprint.txt" <<'PY'
import re, sys
text = open(sys.argv[1], errors="replace").read()
for match in re.finditer(r"reused=(\d+) rebuilt=(\d+) missing=(\d+)", text):
    print(" ".join(match.groups()))
PY
rc=$?
[ $rc -eq 0 ] || fail "cannot read the artifact fingerprint"
sed 's/^/    reused rebuilt missing: /' "$LOG_DIR/fingerprint.txt"
FIRST=$(sed -n '1p' "$LOG_DIR/fingerprint.txt")
SECOND=$(sed -n '2p' "$LOG_DIR/fingerprint.txt")
[ -n "$FIRST" ] || fail "pass 1 produced no artifact fingerprint"
[ -n "$SECOND" ] || fail "pass 2 produced no artifact fingerprint"
read -r _R2 _B2 _M2 <<< "$SECOND"
[ "$_B2" -eq 0 ] || fail "pass 2 rebuilt $_B2 artifact(s); the prepared tree is not stable across passes"
[ "$_M2" -eq 0 ] || fail "pass 2 lost $_M2 artifact(s)"
grade "the second loader pass reuses every artifact ($_R2 files, 0 rebuilt)"

# ----------------------------------------------------------------------
# Role 3: restart. The same stamp must reuse the tree instead of recopying it.
# Two full starts in ONE container is what a container restart looks like from
# the tree's point of view: the state lives on the /tmp mount, not in the process.
# ----------------------------------------------------------------------
run_role restart '
set -uo pipefail
export MODEL_DOWNLOAD_FOLDER=/model STARTUP_SKIP_CUDA_PROBE=1 STARTUP_STOP_AFTER=assert
/app/startup.sh || exit 1
echo "--- second start ---"
/app/startup.sh || exit 1
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -40 "$LOG_DIR/restart.log" | sed 's/^/    /'
    fail "the restart pass failed"
fi
grep -E "runtime_paths: (copied|reused) writable tree" "$LOG_DIR/restart.log" | sed 's/^/    /'
grep -q "reused writable tree" "$LOG_DIR/restart.log" \
    || fail "the second start recopied the tree instead of reusing it"
COPIES=$(grep -c "copied writable tree" "$LOG_DIR/restart.log")
[ "$COPIES" -eq 1 ] || fail "the tree was copied $COPIES times across two starts; exactly one is expected"
grade "a restart reuses the prepared tree (copied once, reused once)"

# ----------------------------------------------------------------------
# Role 4: a deleted prebuilt artifact must rebuild INSIDE the tree.
# This is the case the read-only image could never satisfy.
# ----------------------------------------------------------------------
run_role missing "$PREAMBLE"'
ART="$TORCH_EXTENSIONS_DIR/ds41h_candidates/ds41h_candidates.so"
echo "DELETED inode=$(stat -c %i "$ART")"
rm -f "$ART"
"$VIRTUAL_ENV/bin/python" - <<PY
import ds41h.attn, ds41h.candidates
print("REBUILT", ds41h.candidates.ext().__file__)
PY
echo "AFTER inode=$(stat -c %i "$ART")"
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -40 "$LOG_DIR/missing.log" | sed 's/^/    /'
    fail "a deleted prebuilt artifact did not rebuild in the writable tree"
fi
grep -E "^DELETED|^REBUILT|^AFTER" "$LOG_DIR/missing.log" | sed 's/^/    /'
grep -q "^REBUILT /tmp/ds41h/tree/" "$LOG_DIR/missing.log" \
    || fail "the rebuilt extension did not land in the writable tree"
DELETED_INODE=$(sed -n 's/^DELETED inode=//p' "$LOG_DIR/missing.log")
AFTER_INODE=$(sed -n 's/^AFTER inode=//p' "$LOG_DIR/missing.log")
[ -n "$DELETED_INODE" ] && [ -n "$AFTER_INODE" ] || fail "could not read the artifact inode"
[ "$DELETED_INODE" != "$AFTER_INODE" ] \
    || fail "the artifact was not rebuilt (same inode $AFTER_INODE)"
grade "a deleted .so rebuilds inside the writable tree (inode $DELETED_INODE -> $AFTER_INODE)"

# ----------------------------------------------------------------------
# Errno audit: no read-only or permission failure in any role.
# ----------------------------------------------------------------------
ERRNO_PATTERN='Errno 30|Read-only file system|Permission denied|Read-only file'
if grep -rqE "$ERRNO_PATTERN" "$LOG_DIR"/startup.log "$LOG_DIR"/loaders.log \
        "$LOG_DIR"/restart.log "$LOG_DIR"/missing.log; then
    grep -rE "$ERRNO_PATTERN" "$LOG_DIR"/startup.log "$LOG_DIR"/loaders.log \
        "$LOG_DIR"/restart.log "$LOG_DIR"/missing.log | sed 's/^/    /'
    fail "an Errno 30 / permission failure appeared"
fi
grade "no Errno 30 and no permission failure in any role"

# ----------------------------------------------------------------------
# /tmp usage measurement. A failed `du` fails the run instead of passing
# silently.
# ----------------------------------------------------------------------
say "--- /tmp usage after a full start plus two loader passes"
run_role usage "$PREAMBLE"'
for d in /tmp/ds41h /tmp/ds41h/tree "$TORCH_EXTENSIONS_DIR" "$DS41H_HOME"; do
    printf "TMP %s %s MiB\n" "$d" "$(du -sm "$d" | cut -f1)"
done
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -20 "$LOG_DIR/usage.log" | sed 's/^/    /'
    fail "the /tmp usage measurement failed"
fi
grep -q "^TMP /tmp/ds41h/tree " "$LOG_DIR/usage.log" \
    || fail "the usage measurement produced no tree figure"
grep -E "^TMP " "$LOG_DIR/usage.log" | sed 's/^/    /'
info "/tmp usage measured (see $LOG_DIR/usage.log)"

say ""
say "================ SUMMARY ================"
say "all checks passed"
say "logs: $LOG_DIR"
say "verification-only switches: STARTUP_STOP_AFTER=assert STARTUP_SKIP_CUDA_PROBE=1"
say "  a deployment never sets them, and the engine still initialises CUDA itself"
exit 0
