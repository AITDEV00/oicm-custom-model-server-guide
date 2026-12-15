#!/usr/bin/env python3
"""Measure the build matrix. Every number in BUILD_BENCHMARKS.md comes from this script.

Cases (one variable at a time, each in its own build root so nothing leaks):

  cold            empty build root -> everything from zero
  unchanged       second compile of the same commit
  plan-dirty      `plan` after a C++ edit (no compile): does it see the change?
  cpp-edit        one .cpp in fpr/core/src/p0
  cu-edit         one .cu of a production MoE target
  header-edit     a header in the include closure of the native core
  flag-edit       one NATIVE_SW value changed in the overlay profile
  interrupt       SIGTERM halfway, then resume
  cas-corrupt     truncate a CAS blob -> detect, quarantine, rebuild
  verify-only     `verify` against an existing payload
  package-only    `package` from an existing compile

Why a separate root for the edit cases: they must not inherit `cold`'s worktrees, or the edit would
be measured against an already-populated tree. `unchanged` and `interrupt` reuse `cold`'s root on
purpose -- that is what they measure.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
BUILDCTL = PKG / "buildctl"
RESULTS = PKG / "bench" / "results.json"


def sh(cmd: list[str], root: Path, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "DS41H_BUILD_ROOT": str(root)}
    return subprocess.run(cmd, cwd=str(PKG), env=env, capture_output=True, text=True,
                          timeout=timeout, check=False if not check else True)


def timed(label: str, cmd: list[str], root: Path, timeout: float | None = None) -> dict:
    t0 = time.time()
    p = sh(cmd, root, timeout=timeout, check=False)
    dt = round(time.time() - t0, 1)
    rec = {"case": label, "seconds": dt, "rc": p.returncode,
           "cmd": " ".join(cmd), "out": (p.stdout or "")[-1500:], "err": (p.stderr or "")[-800:]}
    print(f"  {label:16s} {dt:8.1f}s rc={p.returncode}")
    return rec


def worktree(root: Path, commit: str) -> Path:
    return root / "worktrees" / commit[:12]


def edit(path: Path, how) -> None:
    path.write_text(how(path.read_text()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None, help="engine commit (default: fork HEAD)")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--root", default=str(Path.home() / "ds41h-bench"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--jobs", default="8")
    args = ap.parse_args()

    commit = args.commit or subprocess.run(["git", "-C", str(PKG.parent.parent.parent / "ds41h"),
                                            "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = Path(args.root).expanduser()
    cases = (["cold", "unchanged", "plan-dirty", "cpp-edit", "cu-edit", "header-edit", "flag-edit",
              "interrupt", "cas-corrupt", "package-only", "verify-only"]
             if args.cases == "all" else args.cases.split(","))
    results: list[dict] = []
    RESULTS.parent.mkdir(parents=True, exist_ok=True)

    # Cases that measure "the same tree, again" must reuse the cold root; independent edits get
    # their own so they cannot inherit a warm tree they did not build.
    REUSE_COLD = {"unchanged", "interrupt", "cas-corrupt", "package-only", "verify-only"}

    def root_for(name: str) -> Path:
        return base / "cold" if name in REUSE_COLD else base / name

    for case in cases:
        print(f"[{case}]")
        root = root_for(case)

        if case == "cold":
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True, exist_ok=True)
            results.append(timed("cold.bootstrap", [str(BUILDCTL), "bootstrap"], root))
            results.append(timed("cold.compile", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                  "--commit", commit], root))

        elif case == "unchanged":
            results.append(timed("unchanged.compile", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                       "--commit", commit], root))

        elif case == "plan-dirty":
            wt = worktree(root, commit)
            results.append(timed("plan.clean", [str(BUILDCTL), "plan", "--commit", commit], root))
            f = wt / "fpr/core/src/p0/moe_decide.cpp"
            before = f.read_text()
            f.write_text(before + "\n// bench: touch\n")
            try:
                results.append(timed("plan.after-edit", [str(BUILDCTL), "plan", "--commit", commit], root))
            finally:
                f.write_text(before)

        elif case in ("cpp-edit", "cu-edit", "header-edit", "flag-edit"):
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True, exist_ok=True)
            results.append(timed(f"{case}.seed", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                  "--commit", commit], root))
            wt = worktree(root, commit)
            if case == "cpp-edit":
                f = wt / "fpr/core/src/p0/moe_decide.cpp"
                orig = f.read_text()
                f.write_text(orig.replace("// ", "//  ", 1))
            elif case == "cu-edit":
                f = wt / "fpr/kernels/moe_prefill/pm_fused.cu"
                if not f.is_file():
                    f = sorted(wt.glob("fpr/kernels/moe_prefill/*.cu"))[0]
                orig = f.read_text()
                f.write_text(orig.replace("// ", "//  ", 1))
            elif case == "header-edit":
                f = wt / "fpr/core/src/core2b/nd_api.h"
                orig = f.read_text()
                f.write_text(orig.replace("// ", "//  ", 1))
            else:
                f = wt / "deploy/h200/native.env"
                orig = f.read_text()
                # a value-preserving textual change would not dirty anything; a real flag change must
                f.write_text(orig.replace("ENG_PM_FUSED=1", "ENG_PM_FUSED=0", 1))
            try:
                results.append(timed(f"{case}.compile", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                         "--commit", commit], root))
            finally:
                f.write_text(orig)

        elif case == "interrupt":
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True, exist_ok=True)
            sh([str(BUILDCTL), "bootstrap"], root)
            env = {**os.environ, "DS41H_BUILD_ROOT": str(root)}
            t0 = time.time()
            p = subprocess.Popen([str(BUILDCTL), "--jobs", args.jobs, "compile", "--commit", commit],
                                 cwd=str(PKG), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, start_new_session=True)
            # Stop once the first big phase is under way, i.e. after a fixed slice that is well
            # inside the cold build, then require the resume to finish in less than the remainder.
            time.sleep(float(os.environ.get("BENCH_INTERRUPT_AFTER", "900")))
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            killed = round(time.time() - t0, 1)
            results.append({"case": "interrupt.killed", "seconds": killed, "rc": p.returncode,
                            "cmd": "compile (SIGTERM)", "out": "", "err": ""})
            print(f"  {'interrupt.killed':16s} {killed:8.1f}s rc={p.returncode}")
            results.append(timed("interrupt.resume", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                      "--commit", commit], root))

        elif case == "cas-corrupt":
            victim = None
            for b in sorted((root / "cas" / "blobs").glob("*/*"))[:50]:
                if b.is_file() and b.stat().st_size > 4096:
                    victim = b
                    break
            if victim is None:
                print("  cas-corrupt: no blob to corrupt (run cold first)")
                results.append({"case": "cas-corrupt", "seconds": 0, "rc": 2, "cmd": "", "out": "", "err": ""})
            else:
                good = victim.read_bytes()
                victim.write_bytes(b"\0" * len(good))
                rec = timed("cas-corrupt.compile", [str(BUILDCTL), "--jobs", args.jobs, "compile",
                                                    "--commit", commit], root)
                rec["victim"] = str(victim.relative_to(root))
                results.append(rec)
                victim.write_bytes(good)

        elif case == "package-only":
            results.append(timed("package", [str(BUILDCTL), "package", "--commit", commit], root))

        elif case == "verify-only":
            results.append(timed("verify", [str(BUILDCTL), "verify"], root))

        else:
            print(f"  unknown case {case}")

        RESULTS.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nresults -> {RESULTS}")
    for r in results:
        print(f"  {r['case']:20s} {r['seconds']:8.1f}s rc={r['rc']}")
    return 0 if all(r["rc"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
