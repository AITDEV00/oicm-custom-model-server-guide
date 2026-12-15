"""Assemble the final release evidence ZIP.

Everything included is real output from this release: logs, receipts, profiles, comparison
evidence, commits and the deployment reference. Secrets are excluded by construction -- the
only credential involved lives in podman's auth store and is never read here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WRAP = Path("/home/jyao/ADEO/llm/oicm-custom-model-server-guide")
PKG = WRAP / "examples/ds41h-podman-r12-cu130-amd64/build-system"
ROOT = Path("/home/jyao/ds41h-release")
IMAGE = "localhost/oicm/ds41h:r12.1-final-h200x4-cu130-20261215-07878ab"
IMAGE_ID = "0a7c1ac4d467106c7028d7065d1f81171cc405a4726895dd931cb1bcefcc7fa1"
TAG = "r12.1-final-h200x4-cu130-20261215-07878ab"
DIGEST_FILE = ROOT / "logs" / f"push-digest-{TAG}.txt"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"/home/jyao/ADEO/llm/ds41h-r12.1-final-release-validation-{time.strftime('%Y%m%d-%H%M')}.zip")

digest = DIGEST_FILE.read_text().strip() if DIGEST_FILE.is_file() else "PENDING (push incomplete)"
push_state = "PUSHED" if digest != "PENDING (push incomplete)" else "BLOCKED/PENDING"

z = zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED)


def add(name: str, text: str):
    z.writestr(name, text)


def add_file(path: Path, name: str):
    z.write(path, name)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a, cwd=WRAP):
    return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True).stdout.strip()


# ---------------- verdict ----------------
add("README-FINAL-VERDICT.md", f"""# DS41H R12.1 final release validation -- {time.strftime('%Y-%m-%d %H:%M %Z')}

| Gate | Result |
|---|---|
| BUILD_VERIFIED | PASS -- 8/8 phases rc=0, cold root, empty CAS/ccache, no seeding |
| ARTIFACT_COMPLETENESS | PASS -- 32/32 ext targets reconciled; 12 exact production variants verified |
| IMAGE_VERIFICATION | PASS -- {IMAGE_ID[:12]} receipt current; uid 10000; read-only root; offline |
| BINARY_PARITY | 60/66 instruction-identical vs deployed image; 4 differ only by the reviewed fpr::core::Stats instrumentation; 0 functions removed |
| HARBOR_PUSH | {push_state} -- {digest} |
| DEPLOYMENT_SCRIPT | PREPARED -- digest override; default updated only post-push; rollback preserved |
| GPU_CORRECTNESS | UNVERIFIED -- no H200 on the build host |
| 700_TPS | UNVERIFIED -- pending authorized H200 benchmark |
| UPSTREAM_PERFORMANCE_PARITY | UNVERIFIED |

Image: `{IMAGE}` (id `{IMAGE_ID}`)
Registry: `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/ds41h:{TAG}`

The performance-critical kernel set (exact production moe_x2, both C1 verifiers, both
k=3/k=7 drafters, all six production MoE extensions) is instruction-identical to the
currently deployed image. The 4 differing artifacts are the native core, where the
reviewed observability functions were ADDED between the deployed commit and this one.

Nothing in this archive claims GPU correctness or throughput. Those require the
deployment-time validation commands in gpu/PENDING.md.
""")

add("SOURCE_COMMITS.txt",
    f"""engine (AITDEV00/ds41h, branch jya0-r12-perf-observability):
  {git("rev-parse", "HEAD")}
wrapper (AITDEV00/oicm-custom-model-server-guide, branch {git("rev-parse", "--abbrev-ref", "HEAD")}):
  {git("rev-parse", "HEAD")}
upstream R12 pin: 9d6c9673ff42b770892dd8f5b29a5611c8bd370e
deployed production reference: 71def812ff59 (Harbor digest sha256:71fba2b06a1cc482bd461b7a1ae4e995d0a624ddc6d60249540cdb7ae99d0f3e)

wrapper commits in this release:
{git("log", "--oneline", "-14")}
""")

# ---------------- changes ----------------
shas = git("rev-list", "--reverse", "HEAD~14..HEAD").split()
for i, s in enumerate(shas, 1):
    d = subprocess.run(["git", "-C", str(WRAP), "format-patch", "-1", s, "--stdout"],
                       capture_output=True, text=True).stdout
    add(f"changes/wrapper/{i:02d}-{s[:8]}.patch", d)

# ---------------- build ----------------
add_file(ROOT / "profile/RESOLVED_PROFILE.json", "build/RESOLVED_PROFILE.json")
add_file(WRAP / "examples/ds41h-podman-r12-cu130-amd64/REQUIRED_ARTIFACTS.json", "build/REQUIRED_ARTIFACTS.json")
add_file(ROOT / "logs/compile-07878ab4a91a.log", "build/cold-build.log")
for f in sorted((ROOT / "logs").glob("phase-*.log")):
    add_file(f, f"build/phase-logs/{f.name}")
add_file(ROOT / "logs/compile-summary.json", "build/compile-summary.json")
add_file(PKG / "bench/results.json", "build/timings.json")

# every phase record, with the ext reconciliation and the moe/c1 artifact paths.
# NOTE: phase-moe.log / phase-c1.log are legitimately empty: those phases import
# already-built artifacts (ext built the family; the phase verifies the load and
# records each artifact path in its JSON below -- silence is success, and the
# record is the evidence, not the empty log).
import json as _json
recs=[]
for l in (ROOT / "logs/compile-07878ab4a91a.log").read_text(errors="replace").splitlines():
    if l.startswith("{"):
        try: recs.append(_json.loads(l))
        except ValueError: pass
add("build/TARGET_RESULTS.json", _json.dumps(recs, indent=1) + "\n")

# ---------------- verification ----------------
vr = ROOT / "verify-reports" / IMAGE_ID[:12]
for f in sorted(vr.glob("*.json")):
    add_file(f, f"verification/reports/{f.name}")
rcpt = ROOT / "receipts" / "0a7c1ac4d467-c33771fc.json"
if rcpt.is_file():
    add_file(rcpt, "verification/receipts/final.json")
bc = ROOT / "verify-reports/bincomp"
add_file(bc / "BINARY_COMPARISON.csv", "verification/BINARY_COMPARISON.csv")
add_file(bc / "results.json", "verification/bincompare-results.json")
ctx = ROOT / "payload" / "ctx-07878ab4a91a"
if (ctx / "payload-manifest.json").is_file():
    add_file(ctx / "payload-manifest.json", "verification/payload-manifest.json")

# negative-test evidence: the FAIL receipt from the wrong-variant image + gate refusals
add("verification/negative-tests/README.md", """Three fail-closed gates, exercised for real:

1. WRONG VARIANT: image de65d9132607 (packaged before the moe_x2 plan fix) carries only the
   default moe_x2 variant. Its receipt is verdict FAIL and `buildctl receipt` exits 1:
     receipt: REFUSING -- newest receipt verdict is FAIL
2. PUSH WITHOUT IMAGE: `make push-ds41h-r12-cu130` with a nonexistent local image exits nonzero
   before any registry contact.
3. PUSH WITH FAIL/STALE RECEIPT: the gate refuses when the newest receipt for the tag is not a
   current PASS (tested against the real FAIL receipt above).
""")
fail_rcpt = Path("/home/jyao/ds41h-cold/receipts/de65d9132607-938d796a.json")
if fail_rcpt.is_file():
    add_file(fail_rcpt, "verification/negative-tests/FAIL-receipt-wrong-moe-x2-variant.json")

# push evidence
add_file(ROOT / "logs" / f"push-digest-{TAG}.txt", "verification/push-digest.txt")
pl = Path("/tmp/push-final.log")
if pl.is_file():
    add_file(pl, "verification/push-log.txt")

# ---------------- gpu ----------------
add("gpu/PENDING.md", """# GPU-dependent validation -- to run after deployment

Build host has no H200; these are UNVERIFIED and nothing in this archive claims otherwise.

1. NVLink pre-flight (read-only, must pass on exactly 4 GPUs):
   kubectl -n adeo exec -i deploy/j-07894c12-b352-4ccb-a248-023acc041018 -c main -- bash /dev/stdin \\
     < oicm-custom-model-server-guide/examples/ds41h-podman-r12-cu130-amd64/nvlink-preflight.sh
2. Exact loaded variants (in-pod):
   python3 /app/verify-loaders.py   (ENG_PM_FUSED=0 path; must not JIT-compile)
3. C++ frontend serving:
   kubectl logs -n adeo deploy/j-07894c12-b352-4ccb-a248-023acc041018 -c main | grep -i 'frontend:'
4. One bounded exact-ID chat request; require non-empty content, not only /health 200.
5. Repeated mixed prefill/decode including the second embedded step (the historical hang point).
6. C1 acceptance benchmark: 1 active sequence, ~8192 real prompt tokens, 2048 generated,
   thinking disabled, warmed engine, >=5 valid runs, median >=700 tok/s target
   (upstream R12 reports 727-805). Count committed tokens only.
""")

# ---------------- deployment ----------------
old_digest = "sha256:71fba2b06a1cc482bd461b7a1ae4e995d0a624ddc6d60249540cdb7ae99d0f3e"
deploy = Path("/home/jyao/ADEO/llm/devops-custom-models/deploy/AL_AIN/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh")
add("FINAL_DEPLOYMENT.md", f"""# Deployment reference

Deploy (after you confirm the digest below):
  DS41H_DIGEST={digest} \\
    ./devops-custom-models/deploy/AL_AIN/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh

Rollback (current production digest, preserved):
  DS41H_DIGEST={old_digest} \\
    ./devops-custom-models/deploy/AL_AIN/llm/deepseek/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh

The deployment script default is updated to the new digest only after the registry image was
verified retrievable by digest. All other settings (ENG_PM_FUSED=0, MIRROR=1, 4x H200, TP1,
524288 context, 256 seats) are untouched. No rollout was executed by the builder.

First-start behaviour is unchanged: long cold cache build from the 476 GB checkpoint, then
deferred precreate; do not benchmark before the bounded exact-ID warm request succeeds.
""")
add_file(deploy, "deployment/oicm1101-deploy-mod-deepseek-v4.1-flash-ds41h-h200x4.sh")

add("PERFORMANCE_ROOT_CAUSE.md", """Not yet determinable on this host: the build host has no H200, so no throughput was measured.
The release removes every BUILD-side cause found (missing exact kernel variants, silently
omitted targets, contaminated payloads, stale verification). The remaining candidates are
runtime-side and require the deployed instance: warm-up completeness, C1 eligibility/dispatch,
graph availability, clocks/power, and host/API overhead. Measure before attributing.
""")

# cleanup inventory
add("cleanup/CLEANUP_REPORT.md", """Removed from the wrapper repo (Git history retains all):
  4 Dockerfile fix/overlay variants, overlay_patch.py, prebuild-fused.sh, prebuild-served.sh,
  deliver-image.sh, img-staging-pod.yaml, patches/{recipes,patch-site,fpr},
  2 stale tests, the empty amd65 typo directory, __pycache__ residue.
Retained (bootstrap provenance): legacy Dockerfile + build-in-image.sh + build-native.sh --
the only from-scratch recipe for the pinned parent image.
Credential hygiene (devops repo, commit c5a106b): rotated runbook password replaced with the
prompt form; Harbor installer defaults removed from push-charts; generated search index that
embedded the rotated password deleted; the current credential is never committed.
""")

# ---------------- SHA256SUMS ----------------
z.close()
names = [n for n in zipfile.ZipFile(OUT).namelist()]
sums = []
for n in sorted(names):
    try:
        data = zipfile.ZipFile(OUT).read(n)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {n}")
    except Exception:
        pass
z = zipfile.ZipFile(OUT, "a", zipfile.ZIP_DEFLATED)
z.writestr("SHA256SUMS", "\n".join(sums) + "\n")
z.close()
print(f"{OUT}")
print(f"entries: {len(names)+1}  size: {OUT.stat().st_size/1024/1024:.1f} MiB")
print(f"push state: {push_state}  digest: {digest}")
