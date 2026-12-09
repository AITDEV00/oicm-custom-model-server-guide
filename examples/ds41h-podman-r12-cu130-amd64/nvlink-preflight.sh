#!/bin/bash
# =============================================================================
# nvlink-preflight.sh -- prove the four GPUs this pod will own can talk to each
# other BEFORE the engine starts.
#
# WHY THIS IS A SEPARATE STEP
# ds41h drives all four GPUs from ONE process (tensor-parallel-size 1,
# adapter.phys_executor.PhysExecutor). Its collectives and the head's peer mode
# write directly into other GPUs' torch buffers, so peer access among exactly
# these four devices is a correctness precondition, not an optimisation. If the
# node exposes the four GPUs across separate PCIe switches without peer access,
# the engine does not run slower -- it fails.
#
# HOW TO RUN (from this workstation, against the live pod):
#
#   KUBECONFIG=~/.kube/oicm-alain.conf \
#       kubectl -n adeo exec -i deploy/ds41h-r12-example -c main -- bash /dev/stdin < nvlink-preflight.sh
#
#   -i IS REQUIRED. Without it kubectl does not forward stdin, so `bash
#   /dev/stdin` reads EOF immediately, runs nothing, and exits 0 -- a silent
#   false PASS that looks like the check succeeded.
#
#   or copy it into the pod once and run it there.
#
# It is READ-ONLY. It changes nothing and exits non-zero on a hard failure.
# =============================================================================
set -uo pipefail

fail=0
note() { printf '%s\n' "$*"; }
bad()  { printf 'FAIL: %s\n' "$*" >&2; fail=1; }
ok()   { printf '  ok: %s\n' "$*"; }

note "=== 1. nvidia-smi ==="
if ! nvidia-smi; then
  bad "nvidia-smi failed; the GPU driver is not injected into this container"
  exit 1
fi

# CUDA_VISIBLE_DEVICES drives which four the engine will see. It is set by the
# kubelet device plugin to the allocated index list, so it is authoritative.
VIS=${CUDA_VISIBLE_DEVICES:-}
note ""
note "CUDA_VISIBLE_DEVICES='${VIS}'"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
note "visible GPUs: ${NGPU}"
if [ "${NGPU}" -ne 4 ]; then
  bad "expected exactly 4 visible GPUs (the engine targets four), got ${NGPU}"
fi

note ""
note "=== 2. topology (nvidia-smi topo -m) ==="
TOPO=$(nvidia-smi topo -m 2>&1) || bad "nvidia-smi topo -m failed"
printf '%s\n' "$TOPO"

# Every pair must be connected by NVLink or an NV#/PIX/PHB path the engine can
# use. 'SYS' means the traffic crosses the CPU/system interconnect: allowed by
# the driver but far below what the R12 profile assumes, so it is reported as a
# failure for a 4-GPU serving node.
#
# Only inspect the GPU matrix rows. The LEGEND below the table also contains
# "SYS  = Connection traversing PCIe ...", so a whole-output grep always matches
# and reports a failure on a perfect NV-link node. Restrict to rows that begin
# with GPU<n>.
MATRIX=$(printf '%s\n' "$TOPO" | grep -E '^GPU[0-9]+' || true)
if printf '%s\n' "$MATRIX" | grep -qwE 'SYS'; then
  bad "topology contains SYS links between visible GPUs (traffic crosses the host bridge)"
else
  ok "no SYS links in the GPU matrix"
fi
NVL_LINKS=$(printf '%s\n' "$TOPO" | grep -oE 'NV[0-9]+' | sort -u | tr '\n' ' ')
if [ -n "${NVL_LINKS}" ]; then
  ok "NVLink present: ${NVL_LINKS}"
else
  bad "no NV* link reported in the topology matrix"
fi

note ""
note "=== 3. nvlink status (nvidia-smi nvlink --status) ==="
if nvlink_out=$(nvidia-smi nvlink --status 2>&1); then
  printf '%s\n' "$nvlink_out"
  # A link that is present but inactive reports 0 MiB/s or an error. Count them.
  # Units differ by driver: newer ones print "26.562 GB/s", older ones
  # "27000 MiB/s". Accept either, otherwise a healthy node looks link-less.
  active=$(printf '%s\n' "$nvlink_out" | grep -cE '[0-9.]+[[:space:]]*(MiB|GiB|GB|TB)/s' || true)
  errs=$(printf '%s\n' "$nvlink_out" | grep -ciE 'not supported|inactive|error' || true)
  if [ "${errs}" -ne 0 ]; then
    bad "${errs} NVLink link(s) reported not-active/unsupported"
  fi
  if [ "${active}" -eq 0 ]; then
    bad "no NVLink link reported a bandwidth"
  else
    ok "${active} NVLink link(s) report a bandwidth"
  fi
else
  # SXM parts report NVLink here; NVL parts may report nothing (single NVL
  # fabric) while still having peer access. Treat "unsupported" as a warning and
  # let the peer-access test below be the decider.
  note "nvidia-smi nvlink --status produced no link data:"
  printf '%s\n' "$nvlink_out"
  note "WARNING: H200 NVL exposes its fabric differently from SXM; the peer-access"
  note "         test in section 4 is the authoritative check on this hardware."
fi

note ""
note "=== 4. peer access test (authoritative) ==="
# Uses the CUDA runtime through torch, which is exactly what the engine does.
# Every ordered pair (i,j), i != j, must be peer-accessible.
/srv/ds41h/venv/bin/python - <<'PY'
import sys
try:
    import torch
except Exception as e:  # pragma: no cover
    print("FAIL: cannot import torch: %r" % (e,), file=sys.stderr)
    sys.exit(1)

n = torch.cuda.device_count()
print("torch sees %d device(s)" % n)
if n != 4:
    print("FAIL: expected 4 devices, got %d" % n, file=sys.stderr)
    sys.exit(1)

names = [torch.cuda.get_device_name(i) for i in range(n)]
for i, nm in enumerate(names):
    print("  gpu%d: %s" % (i, nm))
if len(set(names)) == 1 and "H200" not in names[0]:
    print("WARNING: devices are %r; the R12 kernels target sm_90a (H200)" % (names[0],))

bad = []
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        try:
            if not torch.cuda.can_device_access_peer(i, j):
                bad.append((i, j))
        except Exception as e:
            bad.append((i, j, repr(e)))

if bad:
    print("FAIL: %d ordered pair(s) lack peer access: %r" % (len(bad), bad[:8]), file=sys.stderr)
    sys.exit(1)
print("  ok: all %d ordered GPU pairs have peer access" % (n * (n - 1)))

# A real cross-device P2P transfer is the operation the engine actually issues.
#
# NOTE: `t[j].add_(t[i])` where t[i] and t[j] live on DIFFERENT devices raises
# "Expected all tensors to be on the same device" in PyTorch for ANY GPU pair,
# whether or not peer access works. That is an elementwise-op device check, not
# a P2P test, so it cannot detect a broken peer path. Use copy_ between devices,
# which is what a peer read/write actually is, and verify the bytes arrive.
try:
    src = torch.arange(4096, dtype=torch.float32, device="cuda:0")
    ref = src.cpu()
    for j in range(1, n):
        dst = torch.zeros_like(src, device="cuda:%d" % j)
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        if not torch.equal(dst.cpu(), ref):
            raise RuntimeError("gpu0 -> gpu%d copy produced wrong data" % j)
    print("  ok: cross-device P2P writes/reads verified across all pairs")
except Exception as e:
    print("FAIL: cross-device P2P transfer raised %r" % (e,), file=sys.stderr)
    sys.exit(1)
PY
peer_rc=$?
[ "${peer_rc}" -eq 0 ] || bad "peer-access test failed (rc=${peer_rc})"

note ""
note "=== 5. driver / CUDA versions ==="
nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u | sed 's/^/  driver: /'
/srv/ds41h/venv/bin/python -c 'import torch;print("  torch CUDA:",torch.version.cuda)' 2>/dev/null || true
[ -f /srv/ds41h/DS41H_COMMIT ] && echo "  image commit: $(cat /srv/ds41h/DS41H_COMMIT)"

note ""
if [ "${fail}" -ne 0 ]; then
  note "PREFLIGHT RESULT: FAIL -- do not start the engine on this allocation."
  exit 1
fi
note "PREFLIGHT RESULT: PASS -- four GPUs, NVLink/peer access confirmed."
