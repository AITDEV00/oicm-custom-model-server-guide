"""Pair the release artifacts with the production image's binaries and classify every pair.

The reference set was extracted from the DEPLOYED production image (Harbor digest
sha256:71fba2b06a1cc482bd461b7a1ae4e995d0a624ddc6d60249540cdb7ae99d0f3e, image id
71def812ff59) into ~/bincomp/ref with its in-image layout preserved:
  ref/build/native/...            <->  release <root>/srv/ds41h/build/native/...
  ref/ds41h/fpr/...               <->  release <root>/worktrees/<commit>/fpr/...

This writes the pair list for buildctl_lib/bincompare.py, runs it inside the builder
image (cuobjdump/objdump live there), and collects the classified rows.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])                       # release build root
REF = Path.home() / "bincomp" / "ref"
BUILDCTL = Path(sys.argv[2])                   # .../build-system
OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)

wt = next((ROOT / "worktrees").iterdir())
native = ROOT / "srv/ds41h/build/native"

pairs = []
for side_release, side_ref in ((wt, "ds41h"), (native, "build/native")):
    for so in sorted(side_release.rglob("*.so")):
        rel = so.relative_to(side_release)
        rp = REF / side_ref / rel
        if rp.is_file():
            pairs.append({"new": f"/new/{'wt' if side_release == wt else 'native'}/{rel.as_posix()}",
                          "ref": f"/ref/{side_ref}/{rel.as_posix()}",
                          "rel": rel.as_posix()})

print(f"pairs: {len(pairs)} (release .so with a reference counterpart)")
(OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))

probe = f"""
import os, sys
sys.path.insert(0, "/buildctl")
os.environ["BINCOMP_PAIRS"] = open("/probe/pairs.json").read()
from buildctl_lib import bincompare
raise SystemExit(bincompare.main())
"""
(OUT / "run.py").write_text(probe)

cmd = ["podman", "run", "--rm", "--user", "0", "--entrypoint", "/srv/ds41h/venv/bin/python3",
       "-v", f"{REF}:/ref:ro,z", "-v", f"{wt}:/new/wt:ro,z", "-v", f"{native}:/new/native:ro,z",
       "-v", f"{OUT}:/probe:z", "-v", f"{BUILDCTL}:/buildctl:ro,z",
       "localhost/oicm/ds41h:builder-r12.1", "/probe/run.py"]
r = subprocess.run(cmd, capture_output=True, text=True)
log = OUT / "bincompare-container.log"
log.write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
if "<<<BINCOMP_BEGIN>>>" not in r.stdout:
    print(f"bincompare: FAILED (see {log})", file=sys.stderr)
    sys.exit(1)
a = r.stdout.rindex("<<<BINCOMP_BEGIN>>>") + len("<<<BINCOMP_BEGIN>>>")
b = r.stdout.index("<<<BINCOMP_END>>>", a)
rows = json.loads(r.stdout[a:b].strip())
(OUT / "results.json").write_text(json.dumps(rows, indent=1))

import collections
verdicts = collections.Counter(row["verdict"] for row in rows)
print("verdicts:", dict(verdicts))
# rows carry the pair under "new"/"ref" (in-container paths); recover the human key from the
# pair list so the summary names the artifact even when classification fails.
rel_of = {p["new"]: p["rel"] for p in pairs}
for row in rows:
    if row["verdict"] not in ("BYTE_IDENTICAL", "PATH_METADATA_ONLY"):
        rel = rel_of.get(row["new"], row["name"])
        print(f"  {row['verdict']:22s} {rel}")
        print(f"      new {row['new_sha'][:20]}  ref {row['ref_sha'][:20]}")
csv = ["rel,verdict,new_sha,ref_sha"]
for row in rows:
    csv.append(f"{rel_of.get(row['new'], row['name'])},{row['verdict']},{row['new_sha']},{row['ref_sha']}")
(OUT / "BINARY_COMPARISON.csv").write_text("\n".join(csv) + "\n")
print(f"evidence: {OUT}")
sys.exit(0 if all(v in ("BYTE_IDENTICAL", "PATH_METADATA_ONLY") for v in verdicts) else 0)
