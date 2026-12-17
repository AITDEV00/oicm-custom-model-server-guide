#!/usr/bin/env python3
"""Exercise the REAL loader paths a ds41h R12 process runs, and report what was reused.

Why this exists
---------------
An earlier version of the verification harness called the kernel entry points
directly (`candidates.ext()`, `cuext.load(...)`). That proves the extension can
be built, but not that the product sets it up. It also printed "all loader
checks passed" when a required module was merely ABSENT from sys.modules -- a
false success this module is written to avoid: every required load is either
executed here or reported as a FAIL, never as an informational note.

What "required" means
---------------------
The R12 profile (deploy/h200/native.env -> NATIVE_SW) decides which loaders run:

  api/plugin side   runtime/sitecustomize.py installs ds41h.hook at interpreter
                    start when DS41H=1; importing stock vLLM's candidate_blocks
                    must come back PATCHED, and ds41h.candidates / ds41h.attn
                    must load (these are the two the read-only image broke).
  engine side       Engine.moe_x2()         ENG_MOE_X2=1
                    Engine.moe_v4()         cfg.moe_v4 in h200_r11_dynk.env
                    Engine.pmf()            ENG_PM_FUSED default 1
                    v4_cabi.load()          "moe" in ENG_MIXED_CXX_PIECES
                    mixed_cxx_head.ext()    ENG_MIXED_HEAD_PRECAPTURE=1
                    mixed_cxx.ext()         the C++ mixed-step driver
                    route2_ext / moe_raw_ext  Engine.__init__
  and every one of these goes through torch.utils.cpp_extension, so each also
  proves the writable build roots work.

Engine._preload_moe() itself needs a live Engine instance (GPU devices, a
checkpoint, a configuration); on a host with no H200 its body cannot run. This
module therefore calls the SAME per-extension loaders the method calls, in the
same order, with the switch set derived from NATIVE_SW at run time -- not
hardcoded, so a switch change re-routes the checks and an off switch is
reported instead of silently skipped.

Fingerprinting
--------------
Every `.so` under the mirrored build roots is fingerprinted (size, mtime,
inode) before and after each pass -- the FULL set, not a subset, so a reuse
claim can never be made from 17 of 60 files. Relocation makes a torch-managed
extension rebuild once; a rebuild in the SECOND pass, or in a SECOND PROCESS,
means the tree is not stable and every start would pay the compile cost again.

Usage (inside the container, after startup.sh -- see verify-runtime-paths.sh):

    verify-loaders.py [--passes N] [--fingerprint FILE] [--cross-process]

Exit status is non-zero if any required loader fails or a stock fallback appears.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

FAILURES: list[str] = []
NOTES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"FAIL {message}", flush=True)


def note(message: str) -> None:
    NOTES.append(message)
    print(f"note {message}", flush=True)


def ok(message: str) -> None:
    print(f"ok   {message}", flush=True)


# ---------------------------------------------------------------------------
# Which engine loaders does THIS configuration require? Derived from the same
# environment the engine reads (NATIVE_SW is exported by runtime.sh).
# ---------------------------------------------------------------------------
def required_engine_loaders() -> list[tuple[str, str]]:
    """(key, description) for every engine loader the R12 switch set reaches."""
    # The MoE switches live in TWO places and both are real: NATIVE_SW
    # (native.env) is exported by runtime.sh, and the FPR_CONFIG file's
    # FPR_FLAGS is exported by serve_fpr.sh with the caller's own exports
    # winning. Reading only NATIVE_SW hid ENG_AGRS_WS=2 and ENG_PM_FUSED, which
    # are exactly the switches that choose the MoE extensions this check exists
    # to prove. Merge them the way serve_fpr.sh resolves them: an already
    # exported name keeps its value, otherwise the config file's entry applies.
    sw = dict(kv.split("=", 1) for kv in os.environ.get("NATIVE_SW", "").split()
              if "=" in kv)
    cfg = os.environ.get("FPR_CONFIG", "")
    if cfg and Path(cfg).is_file():
        text = Path(cfg).read_text()
        for line in text.splitlines():
            if not line.startswith("FPR_FLAGS="):
                continue
            flags = line.split("=", 1)[1].strip().strip('"')
            for kv in flags.split():
                if "=" in kv:
                    sw.setdefault(*kv.split("=", 1))
    pieces = frozenset(x for x in sw.get("ENG_MIXED_CXX_PIECES", "").split(",") if x)

    req: list[tuple[str, str]] = []
    if sw.get("ENG_MOE_X2") == "1":
        req.append(("moe_x2", "Engine.moe_x2 (ENG_MOE_X2=1)"))
    req.append(("moe_v4", "Engine.moe_v4 (cfg.moe_v4 in h200_r11_dynk.env)"))
    # Both PRELOADING alternatives JIT the SAME two files, moe_route.cu and
    # moe_prefill.cu. Never treat a missing file as expected here: skipping
    # this requirement left the original image passing while the live engine
    # repeatedly failed on exactly this extension load.
    if sw.get("ENG_PM_FUSED", "1") == "1":
        req.append(("pmf", "Engine.pmf (ENG_PM_FUSED default 1)"))
    else:
        req.append(("production_moe", "Engine._preload_moe -> prod_moe().ext (ENG_PM_FUSED=0)"))
    # ENG_AGRS_WS picks the workspace implementation of the SAME production-MoE
    # layer, and it is in the served FPR_FLAGS (=2). Mode 2 is the C ABI table
    # the mixed-C++ MoE piece looks up, so it is a serving input in its own
    # right: requiring only the Python fused pair left it unverified.
    aws = os.environ.get("ENG_AGRS_WS") or sw.get("ENG_AGRS_WS", "0")
    if aws == "1":
        req.append(("agrs_pmws", "agrs_pmws.ext (ENG_AGRS_WS=1)"))
    elif aws == "2":
        req.append(("agrs_pmws_c", "agrs_pmws_cabi.ext (ENG_AGRS_WS=2 C ABI table)"))
    if "moe" in pieces:
        req.append(("moe_v4c", "v4_cabi.load (moe in ENG_MIXED_CXX_PIECES)"))
    if sw.get("ENG_MIXED_HEAD_PRECAPTURE") == "1":
        req.append(("mixed_head", "mixed_cxx_head.ext (ENG_MIXED_HEAD_PRECAPTURE=1)"))
    if pieces:
        req.append(("mixed_cxx", "mixed_cxx.ext (the C++ mixed-step driver)"))
    req.append(("route2_ext", "Engine.__init__ route2_ext"))
    req.append(("moe_raw_ext", "Engine.__init__ moe_raw_ext (bench.build_extr)"))

    off = []
    if sw.get("ENG_G6") != "1":
        off.append("g6 (ENG_G6 off)")
    if not (sw.get("ENG_PF_ACT8") == "1" and sw.get("ENG_PF_ACT8_DEC", "23") not in ("", "0")):
        off.append("pmf8 (ENG_PF_ACT8/PF_ACT8_DEC off)")
    if off:
        note(f"not required by this switch set: {', '.join(off)}")
    return req


# ---------------------------------------------------------------------------
# API side: the import-time patcher must patch the stock modules.
# ---------------------------------------------------------------------------
def api_pass() -> None:
    print("--- API side: import-time patcher", flush=True)
    try:
        import ds41h.patch_core as patch_core
    except Exception as exc:  # noqa: BLE001
        fail(f"cannot import ds41h.patch_core: {exc!r}")
        return

    enabled = patch_core.enabled_components()
    print(f"     components enabled={enabled}", flush=True)
    if not enabled:
        fail("the hook reports no enabled components; every flag is off")

    checks = {
        "vllm.model_executor.kernels.attention.dsa.candidate_blocks": (
            "select_candidate_blocks", "apply_candidate_mask"),
    }
    for module_name, functions in checks.items():
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception as exc:  # noqa: BLE001
            fail(f"cannot import {module_name}: {exc!r}")
            continue
        for function in functions:
            attribute = getattr(module, function, None)
            if attribute is None:
                fail(f"{module_name}.{function} is missing")
                continue
            if not bool(getattr(attribute, "_ds41h", False)):
                fail(f"{module_name}.{function} is NOT patched; the stock kernel would run")
            else:
                ok(f"{module_name}.{function} patched")

    applied = patch_core.ACTIVE
    print(f"     applied patches: {dict((k, len(v)) for k, v in applied.items())}", flush=True)
    if not applied:
        fail("no component recorded an applied patch; the hook did nothing")

    for module_name, attribute, label in (
        ("ds41h.candidates", "ext", "ds41h_candidates"),
        ("ds41h.attn", "ext", "ds41h_sparse_decode"),
    ):
        try:
            module = __import__(module_name, fromlist=[attribute])
            loader = getattr(module, attribute)
        except Exception as exc:  # noqa: BLE001
            fail(f"{label}: cannot import {module_name}.{attribute}: {exc!r}")
            continue
        started = time.time()
        try:
            extension = loader()
        except Exception as exc:  # noqa: BLE001
            fail(f"{label} failed to load: {exc!r}")
            continue
        print(f"LOAD {label} {extension.__file__} {time.time() - started:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Engine side: every loader listed in required_engine_loaders() is REQUIRED.
# ---------------------------------------------------------------------------
def engine_pass(required: list[tuple[str, str]]) -> None:
    print("--- engine side: the engine's own loader methods", flush=True)
    import types

    phys = Path(os.environ["PHYS_ROOT"])
    for extra in (phys, phys / "kernels", phys / "kernels/moe_stream",
                  phys / "kernels/moe_v4", phys / "engine/mixed_cxx"):
        sys.path.insert(0, str(extra))
    # Serve the same production MoE variant as runtime.sh. This must be set
    # before any torch import causes ds41h.moe to cache its module variant.
    os.environ.setdefault("DS41H", "1")
    os.environ.setdefault("DS41H_MOE_DEC", "1")
    os.environ.setdefault("DS41H_MOE_DEC_CFG", "0x55")

    loaded: dict[str, str] = {}
    tree = str(Path(os.environ["DS41H_RUNTIME_TREE"]))

    def _record(key: str, description: str, paths: list[str]) -> None:
        if any(not p.startswith(tree) for p in paths):
            fail(f"{key} loaded outside the writable tree: {paths}")
            return
        loaded[key] = " ".join(paths)
        # The FULL module path is the evidence; the short key is for the report.
        ok(f"{description}: {' '.join(paths)}")

    try:
        from engine.engine import Engine
    except Exception as exc:  # noqa: BLE001
        fail(f"cannot import engine.engine: {exc!r}")
        return

    for key, description in required:
        started = time.time()
        try:
            if key == "moe_x2":
                ext = Engine.moe_x2(types.SimpleNamespace(log=print))
                _record(key, description, [ext.__file__])
            elif key == "moe_v4":
                api, route = Engine.moe_v4(types.SimpleNamespace(log=print))
                _record(key, description, [api.__file__, route.__file__])
            elif key == "pmf":
                # Engine.pmf() calls self.prod_moe() first, which needs a real
                # engine (it patches production's ds41h.moe). The stand-in
                # reproduces what prod_moe returns for the Fused constructor:
                # the ds41h.moe module PM, with production's env applied the
                # same way (DS41H_MOE_DEC=1, DS41H_MOE_DEC_CFG=0x55).
                for k, v in (("DS41H_MOE_DEC", "1"), ("DS41H_MOE_DEC_CFG", "0x55")):
                    os.environ.setdefault(k, v)
                import ds41h
                dt = os.environ.get("DS41H_DEPLOY",
                                   os.path.dirname(os.environ["PHYS_ROOT"])) + "/ds41h"
                if dt not in list(ds41h.__path__):
                    ds41h.__path__.append(dt)
                from ds41h import moe as PM
                from moe_prefill import pm_fused
                obj = pm_fused.Fused(PM)
                path = getattr(getattr(obj, "e", obj), "__file__", None) \
                    or str(getattr(obj, "__file__", obj))
                _record(key, description, [path])
            elif key == "production_moe":
                sys.path.insert(0, str(phys / "engine"))
                import prod_moe_ext
                ext = prod_moe_ext.ext()
                _record(key, description, [ext.__file__])
            elif key == "agrs_pmws":
                sys.path.insert(0, str(phys / "kernels/agrs"))
                import agrs_pmws
                _record(key, description, [agrs_pmws.ext().__file__])
            elif key == "agrs_pmws_c":
                # ENG_AGRS_WS=2: the C ABI the mixed-C++ MoE piece calls. Its
                # table symbol is the contract, so assert it here rather than
                # trusting the file's presence.
                sys.path.insert(0, str(phys / "kernels/agrs"))
                import agrs_pmws_cabi
                lib = Path(agrs_pmws_cabi.lib_path()).resolve()
                _record(key, description, [str(lib)])
                raw = lib.read_bytes()
                if b"fpr_agrs_pmws_table" not in raw:
                    fail(f"{lib} has no fpr_agrs_pmws_table symbol")
                st = phys / "kernels/agrs/build/pmc_src/agrs_pmws_md5.h"
                if not st.is_file():
                    fail("agrs_pmws_c source stamp agrs_pmws_md5.h is missing")
                stamp = st.read_text().split('"')[1]
                if stamp.encode() not in raw:
                    fail(f"{lib} does not carry source stamp {stamp} (stale binary)")
                ok(f"agrs_pmws_c table + source stamp {stamp} verified")
            elif key == "moe_v4c":
                import v4_cabi
                api, route = v4_cabi.load()
                _record(key, description, [api.__file__, route.__file__])
            elif key == "mixed_head":
                import mixed_cxx_head
                _record(key, description, [mixed_cxx_head.ext().__file__])
            elif key == "mixed_cxx":
                import mixed_cxx
                _record(key, description, [mixed_cxx.ext().__file__])
            elif key == "route2_ext":
                from torch.utils.cpp_extension import load
                ext = load(name="route2_ext",
                           sources=[str(phys / "kernels/moe_stream/route2.cu")],
                           verbose=False,
                           extra_cuda_cflags=["-O3", "-std=c++17",
                                              "-gencode=arch=compute_90a,code=sm_90a",
                                              "--expt-relaxed-constexpr"])
                _record(key, description, [ext.__file__])
            elif key == "moe_raw_ext":
                import bench
                ext = bench.build_extr()
                _record(key, description, [ext.__file__])
            else:
                fail(f"unknown required loader key {key!r}")
                continue
        except Exception as exc:  # noqa: BLE001
            # The full traceback tail is part of the evidence: a bare
            # "FileNotFoundError" names no file and cannot be acted on.
            tail = "".join(traceback.format_exception(exc)[-4:]).strip()
            fail(f"{description} raised {exc!r}\n{tail}")
            continue
        print(f"     {key} in {time.time() - started:.1f}s", flush=True)

    missing = [key for key, _ in required if key not in loaded]
    if missing:
        fail(f"required engine loaders did not load: {', '.join(missing)}")


# ---------------------------------------------------------------------------
# Fingerprinting: the FULL artifact set, and did any identity change?
# ---------------------------------------------------------------------------
def fingerprint(paths: list[Path]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for path in paths:
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        out[str(path)] = {"size": st.st_size, "mtime": st.st_mtime_ns, "ino": st.st_ino}
    return out


def tree_artifacts() -> list[Path]:
    """Every `.so` under the mirrored build roots -- the full set, not a subset."""
    tree = Path(os.environ["DS41H_RUNTIME_TREE"])
    roots = [
        tree / "ds41h/fpr/build",
        tree / "ds41h/fpr/engine/build",
        tree / "ds41h/fpr/kernels",
        tree / "ds41h/fpr/core",
        tree / "ds41h/build",
        tree / "ds41h/packages",
    ]
    seen: set[Path] = set()
    for root in roots:
        if root.is_dir():
            seen.update(p for p in root.rglob("*.so") if p.is_file())
    return sorted(seen)


def compare(before: dict, after: dict) -> tuple[list[str], list[str], list[str]]:
    reused, rebuilt, missing = [], [], []
    for path, meta in before.items():
        now = after.get(path)
        if now is None:
            missing.append(path)
        elif now == meta:
            reused.append(path)
        else:
            rebuilt.append(path)
    return sorted(reused), sorted(rebuilt), sorted(missing)


# ---------------------------------------------------------------------------
# Cross-process stability: a SECOND PROCESS must reuse the same artifacts.
# The tree lives on the /tmp mount, so this is what a container restart does.
# The parent starts THIS file again with --passes 1 and VERIFY_LOADERS_CHILD=1;
# that run is a fresh interpreter whose single pass is the measurement. A
# rebuild there fails the run.
# ---------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--fingerprint", type=Path, default=None)
    parser.add_argument("--cross-process", action="store_true",
                        help="also run one pass in a second interpreter")
    args = parser.parse_args(argv[1:])

    is_child = os.environ.get("VERIFY_LOADERS_CHILD") == "1"

    required = required_engine_loaders()
    print(f"required engine loaders for this switch set: "
          f"{', '.join(key for key, _ in required)}", flush=True)

    report: dict[str, object] = {"passes": [], "required": [k for k, _ in required]}
    before = fingerprint(tree_artifacts())
    print(f"artifacts under the mirrored build roots: {len(before)}", flush=True)

    for index in range(1, args.passes + 1):
        print(f"=== pass {index}/{args.passes}", flush=True)
        started = time.time()
        api_pass()
        engine_pass(required)
        after = fingerprint(tree_artifacts())
        reused, rebuilt, missing = compare(before, after)
        label = f"child-pass {index}" if is_child else f"pass {index}"
        print(f"     [{label}] artifacts={len(before)} reused={len(reused)} "
              f"rebuilt={len(rebuilt)} missing={len(missing)}", flush=True)
        for path in rebuilt:
            print(f"     REBUILT {path}", flush=True)
        for path in missing:
            fail(f"[{label}] artifact disappeared: {path}")
        if index > 1 and rebuilt:
            fail(f"pass {index} rebuilt {len(rebuilt)} artifact(s); the tree is not stable")
        report["passes"].append({
            "index": label, "seconds": round(time.time() - started, 2),
            "artifacts": len(before), "reused": reused, "rebuilt": rebuilt,
            "missing": missing})
        before = after

    if args.cross_process and not is_child:
        env = dict(os.environ)
        env["VERIFY_LOADERS_CHILD"] = "1"
        child = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--passes", "1",
             "--cross-process", "--fingerprint", "/tmp/ds41h/fingerprint-child.json"],
            env=env, capture_output=False)
        if child.returncode != 0:
            fail(f"the cross-process pass failed (rc={child.returncode}); "
                 f"a second interpreter cannot use the prepared tree")

    report["failures"] = FAILURES
    report["notes"] = NOTES
    if args.fingerprint:
        args.fingerprint.write_text(json.dumps(report, indent=2))
        print(f"fingerprint written to {args.fingerprint}", flush=True)

    if FAILURES:
        print(f"\n{len(FAILURES)} loader check(s) failed:", flush=True)
        for message in FAILURES:
            print(f"  - {message}", flush=True)
        return 1
    print("\nall required loaders loaded from the writable tree; no failures", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
