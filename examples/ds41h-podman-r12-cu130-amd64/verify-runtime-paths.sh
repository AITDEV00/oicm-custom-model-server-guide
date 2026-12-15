#!/bin/bash
# ======================================================================
# verify-runtime-paths.sh -- run the image under the OICM runtime contract and
# prove that every writable path is writable, that the REAL loader paths load,
# and that a restart reuses the prepared tree.
#
# WHAT IT REPRODUCES
#   readOnlyRootFilesystem: true   -> podman --read-only --read-only-tmpfs=false
#   runAsUser/Group 10000, nonroot -> --user 10000:10000 (plus a default-identity role)
#   capabilities: drop [All]       -> --cap-drop=ALL
#   allowPrivilegeEscalation false -> --security-opt no-new-privileges
#   /tmp emptyDir (disk-backed)    -> a dedicated bind directory per role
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

mkdir -p "$LOG_DIR"
TEST_TMP_BASE="${TEST_TMP_BASE:-$LOG_DIR/tmp}"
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
command -v envsubst >/dev/null \
    || fail "envsubst is required for the reproducible OICM-input fixture"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OICM_ENV="${OICM_INPUTS:-$SCRIPT_DIR/verify-oicm-inputs.env}"
[ -f "$OICM_ENV" ] || fail "missing OICM-input fixture: $OICM_ENV"

# Every role starts from the shipped entry point. The model is mounted read-only,
# exactly like the PVC, and /tmp is a dedicated disk-backed bind per role.
clean_role_tmp() {
    # The container writes its runtime tree as uid 10000; the invoking host user cannot
    # remove those files, so a failed plain rm -rf silently leaves the last run's tree and
    # the restart role then "reuses" it (observed: 0 copies across two starts -> FAIL).
    rm -rf "$1" 2>/dev/null || true
    [ -e "$1" ] && podman unshare rm -rf "$1"
    [ -e "$1" ] && fail "cannot clean stale harness tmp $1"
}
run_role() {
    local role=$1 script=$2 log="$LOG_DIR/$1.log"
    say "--- role $role -> $log"
    clean_role_tmp "$TEST_TMP_BASE/$role"; mkdir -p "$TEST_TMP_BASE/$role"
    chmod 1777 "$TEST_TMP_BASE/$role"
    podman run --rm --read-only --read-only-tmpfs=false --user 10000:10000 --cap-drop=ALL \
        --security-opt no-new-privileges \
        --tmpfs "/dev/shm:rw,size=${SHM_SIZE:-1g},mode=1777" \
        -v "$TEST_TMP_BASE/$role:/tmp:rw" \
        -v "$MODEL:/model:ro" \
        --env-file <(MODEL=/model envsubst < "$OICM_ENV") \
        --entrypoint /bin/bash "$IMAGE" -c "$script" >"$log" 2>&1
}

# Role 0: the image's OWN configuration -- no --user, no --entrypoint override.
# This is the exact production invocation shape; a non-executable entrypoint or
# a wrong default identity fails HERE, before any overridden run can hide it.
# (The 0644-startup.sh crash of r12.1-final-...-07878ab shipped because every
# earlier role overrode the entrypoint.)
say "--- role defaults (image OCI defaults: ENTRYPOINT + USER) -> $LOG_DIR/defaults.log"
clean_role_tmp "$TEST_TMP_BASE/defaults"; mkdir -p "$TEST_TMP_BASE/defaults"; chmod 1777 "$TEST_TMP_BASE/defaults"
podman run --rm --read-only --read-only-tmpfs=false --cap-drop=ALL \
    --security-opt no-new-privileges \
    --tmpfs "/dev/shm:rw,size=${SHM_SIZE:-1g},mode=1777" \
    -v "$TEST_TMP_BASE/defaults:/tmp:rw" \
    -v "$MODEL:/model:ro" \
    --env-file <(MODEL=/model envsubst < "$OICM_ENV") \
    -e MODEL_DOWNLOAD_FOLDER=/model -e STARTUP_SKIP_CUDA_PROBE=1 -e STARTUP_STOP_AFTER=assert \
    "$IMAGE" >"$LOG_DIR/defaults.log" 2>&1
if [ $? -ne 0 ]; then
    tail -20 "$LOG_DIR/defaults.log" | sed 's/^/    /'
    fail "the image's own default entrypoint/user failed (see $LOG_DIR/defaults.log)"
fi
grep -q "writable assertion passed" "$LOG_DIR/defaults.log" \
    || fail "default-identity startup did not pass the writable assertion"
test -s /srv/ds41h/DS41H_COMMIT 2>/dev/null || true
grade "the image's default ENTRYPOINT executes as its default USER and passes the writable assertion"

# Identity and write policy, as the image's DEFAULT user and as the explicit
# 10000:10000 the platform would inject. Both must hold the same contract.
for VARIANT in default explicit; do
    log="$LOG_DIR/identity-$VARIANT.log"
    say "--- role identity-$VARIANT -> $log"
    UARG=(); [ "$VARIANT" = explicit ] && UARG=(--user 10000:10000)
    clean_role_tmp "$TEST_TMP_BASE/identity"; mkdir -p "$TEST_TMP_BASE/identity"; chmod 1777 "$TEST_TMP_BASE/identity"
    podman run --rm --read-only --read-only-tmpfs=false --cap-drop=ALL \
        --security-opt no-new-privileges "${UARG[@]}" \
        --tmpfs "/dev/shm:rw,size=${SHM_SIZE:-1g},mode=1777" \
        -v "$TEST_TMP_BASE/identity:/tmp:rw" \
        --entrypoint /bin/sh "$IMAGE" -c '
echo "id: uid=$(id -u) gid=$(id -g) groups=$(id -G)"
echo "passwd10000: $(getent passwd 10000)"
echo "group10000: $(getent group 10000)"
echo "stamp: $(cat /srv/ds41h/DS41H_COMMIT 2>/dev/null)"
echo "inv: $(wc -l < /srv/ds41h/PREBUILT_SOS.txt 2>/dev/null) entries"
for d in /app /srv/ds41h /etc /usr /var /opt /home/runner /model; do
    if (echo x > "$d/.wtest") 2>/dev/null; then echo "WRITE-SUCCEEDED $d"; rm -f "$d/.wtest"
    else echo "denied $d"; fi
done
echo t > /tmp/.wtest && echo "writable /tmp" || echo "TMP-NOT-WRITABLE"
echo s > /dev/shm/.wtest && echo "writable /dev/shm" || echo "SHM-NOT-WRITABLE"
' >"$log" 2>&1 || fail "identity probe failed ($VARIANT)"
    # One line: "id: uid=10000 gid=10000 groups=10000" -- groups must be exactly 10000, so a
    # lingering GID-0 membership cannot hide.
    grep -qE "^id: uid=10000 gid=10000 groups=10000$" "$log" \
        || fail "$VARIANT: identity is not exactly uid=10000 gid=10000 groups=10000: $(grep '^id:' "$log")"
    grep -q "runner:x:10000:10000" "$log" || fail "$VARIANT: passwd entry is not runner:x:10000:10000"
    grep -q "runner:x:10000" "$log" || fail "$VARIANT: no runner group at GID 10000"
    if grep -q "WRITE-SUCCEEDED" "$log"; then fail "$VARIANT: a read-only path accepted a write: $(grep WRITE-SUCCEEDED "$log")"; fi
    for d in /app /srv/ds41h /etc /usr /var /opt /home/runner /model; do
        grep -q "denied $d" "$log" || fail "$VARIANT: $d did not deny a write"
    done
    grep -q "writable /tmp" "$log" || fail "$VARIANT: /tmp is not writable"
    grep -q "writable /dev/shm" "$log" || fail "$VARIANT: /dev/shm is not writable"
    sed 's/^/    /' "$log"
done
grade "identity runner:10000:10000 (default and explicit); writes denied outside /tmp and /dev/shm"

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
export DS41H_RUNTIME_TREE="${DS41H_RUNTIME_TREE:-/tmp/ds41h/tree}"
export PHYS_ROOT="$DS41H_REPO/fpr"
export PYTHONPATH="/app:$PHYS_ROOT:$DS41H_REPO:$DS41H_REPO/runtime"
# Inline Python subprocesses still need /app on sys.path after this chdir.
cd /app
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
    case "$name:$value" in
        *:/tmp/*) : ;;
        *:/srv/ds41h|*:/srv/ds41h/*) : ;;
        HF_HOME:/app/models/base_model) : ;;
        *:) fail "$name is empty" ;;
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
# The pass also fingerprints EVERY .so under the mirrored build roots (the
# full set, not a subset) before and after, so a reuse claim can never be made
# from 17 of 60 files. A second pass in the SAME process and a pass in a
# SECOND PROCESS (a fresh interpreter, same tree) must both reuse everything.
# ----------------------------------------------------------------------
run_role loaders "$PREAMBLE"'
set -a
. "$DS41H_REPO/deploy/h200/native.env"
set +a
for kv in ${NATIVE_SW:-}; do export "$kv"; done
echo "NATIVE_SW=$NATIVE_SW"
echo "MOUNT_PROOF: /tmp must be the emulated disk-backed emptyDir, not the image root"
findmnt -n -o SOURCE,FSTYPE /tmp
[ "$(findmnt -n -o SOURCE /)" != "$(findmnt -n -o SOURCE /tmp)" ] && echo "TMP_IS_DEDICATED"
stat -f -c "shm:%T" /dev/shm
"$VIRTUAL_ENV/bin/python" /app/verify-loaders.py --passes 2 --cross-process \
    --fingerprint /tmp/ds41h/fingerprint.json
'
rc=$?
if [ $rc -ne 0 ]; then
    tail -60 "$LOG_DIR/loaders.log" | sed 's/^/    /'
    fail "a real loader path failed (see $LOG_DIR/loaders.log)"
fi
grep -E "^(ok |LOAD |NATIVE_SW=|MOUNT_PROOF|     \[|Filesystem|     components enabled=|note |required engine loaders)" "$LOG_DIR/loaders.log" | sed 's/^/    /'
grep -q "all required loaders loaded from the writable tree; no failures" "$LOG_DIR/loaders.log" \
    || fail "verify-loaders.py did not report success"
grep -q "TMP_IS_DEDICATED" "$LOG_DIR/loaders.log" \
    || fail "the loaders role ran on the image root /tmp, not a dedicated mount"
grep -q "shm:tmpfs" "$LOG_DIR/loaders.log" \
    || fail "/dev/shm is not a tmpfs mount; the Engram host-table precondition is not proven"
grep -q "required engine loaders for this switch set: " "$LOG_DIR/loaders.log" \
    || fail "verify-loaders.py did not derive the required loader set from NATIVE_SW"
if grep -qiE "keeping stock|extension unavailable|stock FlashMLA" "$LOG_DIR/loaders.log"; then
    grep -iE "keeping stock|extension unavailable|stock FlashMLA" "$LOG_DIR/loaders.log" | sed 's/^/    /'
    fail "a stock fallback was reported; the optimized path is not proven"
fi
grade "real API/plugin and engine loader paths load, with no stock fallback"

# ----------------------------------------------------------------------
# Role 2b: artifact reuse across passes and across processes.
#
# Relocation gives a torch-managed extension no build_directory, so the first
# pass may rebuild it once. A rebuild in the SECOND pass, or in the CHILD
# process (a fresh interpreter against the same tree), means the tree is not
# stable and every start would pay the compile cost again. The counts come from
# the FULL artifact set, so a reuse claim can never be made from a subset.
# ----------------------------------------------------------------------
python3 - "$LOG_DIR/loaders.log" > "$LOG_DIR/fingerprint.txt" <<'PY'
import re, sys
text = open(sys.argv[1], errors="replace").read()
# Normalise the label so the shell can select a row:
#   "pass 1" / "pass 2"  -> "pass <n> <artifacts> <reused> <rebuilt> <missing>"
#   "child-pass 1"       -> "child-pass <artifacts> <reused> <rebuilt> <missing>"
for match in re.finditer(
        r"\[((?:child-)?pass) (\d+)\] artifacts=(\d+) reused=(\d+) rebuilt=(\d+) missing=(\d+)",
        text):
    kind, index = match.group(1), match.group(2)
    counts = " ".join(match.group(3, 4, 5, 6))
    print(f"{kind} {index} {counts}" if kind == "pass" else f"{kind} {counts}")
PY
rc=$?
[ $rc -eq 0 ] || fail "cannot read the artifact fingerprint"
sed 's/^/    /' "$LOG_DIR/fingerprint.txt"
PASS1=$(awk '$1=="pass" && $2=="1"' "$LOG_DIR/fingerprint.txt")
PASS2=$(awk '$1=="pass" && $2=="2"' "$LOG_DIR/fingerprint.txt")
CHILD=$(awk '$1=="child-pass"' "$LOG_DIR/fingerprint.txt")
[ -n "$PASS1" ] || fail "pass 1 produced no artifact fingerprint"
[ -n "$PASS2" ] || fail "pass 2 produced no artifact fingerprint"
[ -n "$CHILD" ] || fail "the child process produced no artifact fingerprint; the cross-process pass did not run"
# fields: key artifacts reused rebuilt missing
# pass rows:  "pass <n> <artifacts> <reused> <rebuilt> <missing>"  (6 fields)
# child rows: "child-pass <artifacts> <reused> <rebuilt> <missing>" (5 fields)
A1=$(echo "$PASS1" | awk '{print $3}'); R1=$(echo "$PASS1" | awk '{print $4}')
A2=$(echo "$PASS2" | awk '{print $3}'); R2=$(echo "$PASS2" | awk '{print $4}')
B2=$(echo "$PASS2" | awk '{print $5}'); M2=$(echo "$PASS2" | awk '{print $6}')
AC=$(echo "$CHILD" | awk '{print $2}'); RC=$(echo "$CHILD" | awk '{print $3}')
BC=$(echo "$CHILD" | awk '{print $4}'); MC=$(echo "$CHILD" | awk '{print $5}')
[ "$B2" -eq 0 ] || fail "pass 2 rebuilt $B2 artifact(s); the prepared tree is not stable across passes"
[ "$M2" -eq 0 ] || fail "pass 2 lost $M2 artifact(s)"
[ "$BC" -eq 0 ] || fail "the child process rebuilt $BC artifact(s); the tree is not stable across processes"
[ "$MC" -eq 0 ] || fail "the child process lost $MC artifact(s)"
[ "$R2" -ge "$R1" ] || fail "pass 2 sees fewer artifacts than pass 1 ($R2 < $R1)"
grade "pass 2 and the child process reuse every artifact (pass 2: $R2 of $A2, 0 rebuilt; child: $RC of $AC, 0 rebuilt)"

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
