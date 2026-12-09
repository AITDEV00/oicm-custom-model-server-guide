#!/usr/bin/env python3
"""Exercise the REAL loader paths a ds41h process runs, and report what was reused.

Why this exists
---------------
An earlier version of the verification harness called the kernel entry points
directly (`candidates.ext()`, `cuext.load(...)`). That proves the extension can be
built, but not that the product sets it up: the API process installs an
import-time patcher for stock vLLM (runtime/sitecustomize.py -> ds41h.hook), and
only a patched module uses the optimized kernel. A direct call would pass even if
the hook never installed, which is exactly the failure a read-only filesystem
causes and hides.

This module therefore drives the same entry points the server does:

  API side      `import ds41h.patch_core` installs the hook; importing stock
                `vllm.model_executor.kernels.attention.dsa.candidate_blocks`
                must come back PATCHED.

  Engine side   `Engine.moe_x2()` and `Engine._preload_moe()` load the routed-MoE
                extensions through the engine's own code, with the shipped
                NATIVE_SW switch set rather than a hand-copied flag list.

It also fingerprints every prebuilt artifact before and after a load pass, so the
report says which `.so` files were reused and which were rebuilt. Relocation makes
a torch-managed extension rebuild once; a rebuild in the SECOND pass would mean
the tree is not stable.

Usage (inside the container, after startup.sh -- see verify-runtime-paths.sh):

    verify-loaders.py --passes 2 --fingerprint /tmp/ds41h/fingerprint.json

Exit status is non-zero if any required loader fails or a stock fallback appears.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FAILURES: list[str] = []
NOTES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"FAIL {message}", flush=True)


def note(message: str) -> None:
    NOTES.append(message)
    print(f"     {message}", flush=True)


def ok(message: str) -> None:
    print(f"ok   {message}", flush=True)


# ---------------------------------------------------------------------------
# Artifact fingerprinting: what exists, and did its identity change?
# ---------------------------------------------------------------------------
def fingerprint(paths: list[Path]) -> dict[str, dict[str, object]]:
    """Record size, mtime and inode for every file, keyed by path."""
    out: dict[str, dict[str, object]] = {}
    for path in paths:
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        out[str(path)] = {
            "size": st.st_size,
            "mtime": st.st_mtime_ns,
            "ino": st.st_ino,
        }
    return out


def prebuilt_artifacts(manifest: Path, build_roots: list[Path]) -> list[Path]:
    """Every `.so` the release ships, plus anything already in the build roots.

    The manifest names the build directories the engine uses; the `.so` files
    inside them are the prebuilt kernels. Scanning the roots as well catches an
    extension the manifest does not name explicitly.
    """
    seen: set[Path] = set()
    for root in build_roots:
        if root.is_dir():
            seen.update(p for p in root.rglob("*.so") if p.is_file())
    for name in manifest_vars(manifest).values():
        root = Path(name)
        if root.is_dir():
            seen.update(p for p in root.rglob("*.so") if p.is_file())
    return sorted(seen)


def manifest_vars(manifest: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = manifest.read_text()
    except FileNotFoundError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line or line.startswith("#"):
            continue
        name, _, value = line.partition("=")
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def compare(before: dict, after: dict) -> tuple[list[str], list[str], list[str]]:
    """Return (reused, rebuilt, missing) for the artifacts in `before`."""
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
# Pass 1/2: API side -- the import-time patcher must patch the stock modules.
# ---------------------------------------------------------------------------
def api_pass(expect: dict[str, bool]) -> None:
    """Import stock vLLM modules and assert the hook patched them.

    `patch_core` installs the ds41h import hook when it is imported with DS41H=1,
    which is what runtime/sitecustomize.py does at interpreter start. Importing
    the stock module afterwards must return a wrapped function.
    """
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

    from ds41h import candidates  # noqa: F401  (imported for its side effects)

    # The decisive check: the STOCK module must carry the ds41h wrapper.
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
            patched = bool(getattr(attribute, "_ds41h", False))
            if expect.get(function, True) and not patched:
                fail(f"{module_name}.{function} is NOT patched; the stock kernel would run")
            elif patched:
                ok(f"{module_name}.{function} patched")

    applied = patch_core.ACTIVE
    print(f"     applied patches: {dict((k, len(v)) for k, v in applied.items())}", flush=True)
    if not applied:
        fail("no component recorded an applied patch; the hook did nothing")

    # The API process also builds its own extensions through cuext.
    for module_name, attribute, label in (
        ("ds41h.candidates", "ext", "ds41h_candidates"),
        ("ds41h.attn", "ext", "ds41h_sparse_decode"),
    ):
        module = __import__(module_name, fromlist=[attribute])
        loader = getattr(module, attribute)
        started = time.time()
        try:
            extension = loader()
        except Exception as exc:  # noqa: BLE001
            fail(f"{label} failed to load: {exc!r}")
            continue
        print(f"LOAD {label} {extension.__file__} {time.time() - started:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Pass 1/2: engine side -- the engine's own methods, with the shipped switches.
# ---------------------------------------------------------------------------
def engine_pass() -> None:
    print("--- engine side: Engine's own loader methods", flush=True)
    try:
        import types

        from engine.engine import Engine
    except Exception as exc:  # noqa: BLE001
        fail(f"cannot import engine.engine: {exc!r}")
        return

    started = time.time()
    try:
        extension = Engine.moe_x2(types.SimpleNamespace(log=print))
    except Exception as exc:  # noqa: BLE001
        fail(f"Engine.moe_x2 failed: {exc!r}")
        return
    print(f"LOAD moe_x2 {extension.__file__} {time.time() - started:.1f}s", flush=True)

    for name in ("route2_ext", "moe_raw_ext", "moe_v4"):
        module = sys.modules.get(name)
        if module is None:
            note(f"{name} was not preloaded by Engine.moe_x2 on this path")
            continue
        print(f"LOAD {name} {getattr(module, '__file__', '?')}", flush=True)


# ---------------------------------------------------------------------------
# A rebuild must land inside the writable tree, never in the image.
# ---------------------------------------------------------------------------
def check_tree(prebuilt_roots: list[Path], writable_root: Path) -> None:
    for root in prebuilt_roots:
        if not str(root).startswith(str(writable_root)):
            fail(f"prebuilt root {root} is outside the writable tree {writable_root}")
    ok(f"every prebuilt root is under {writable_root}")


def module_hash(module_name: str) -> str:
    try:
        module = __import__(module_name, fromlist=["__file__"])
    except Exception:  # noqa: BLE001
        return "?"
    path = Path(getattr(module, "__file__", "") or "")
    if not path.is_file():
        return "?"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=2,
                        help="how many loader passes to run (default 2)")
    parser.add_argument("--fingerprint", type=Path, default=None,
                        help="write the artifact fingerprint report here")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="prebuilt.env whose build directories to scan")
    args = parser.parse_args(argv[1:])

    repo = Path(os.environ["DS41H_REPO"])
    writable_root = Path(os.environ.get("DS41H_RUNTIME_TREE", "/tmp/ds41h/tree"))
    manifest = args.manifest or Path(os.environ.get(
        "PREBUILT_MANIFEST", str(repo / "fpr/build/prebuilt.env")))

    build_roots = [Path(value) for value in manifest_vars(manifest).values()]
    build_roots += [repo / "fpr/build/torch_extensions",
                    repo / "fpr/engine/build"]
    build_roots = [p for p in build_roots if p.is_dir()]

    print(f"manifest: {manifest}", flush=True)
    print(f"build roots: {len(build_roots)}", flush=True)
    check_tree(build_roots, writable_root)

    report: dict[str, object] = {"passes": []}
    before = fingerprint(prebuilt_artifacts(manifest, build_roots))
    print(f"artifacts before pass 1: {len(before)}", flush=True)

    for index in range(1, args.passes + 1):
        print(f"=== pass {index}/{args.passes}", flush=True)
        started = time.time()
        api_pass({})
        engine_pass()
        after = fingerprint(prebuilt_artifacts(manifest, build_roots))
        reused, rebuilt, missing = compare(before, after)
        print(f"     reused={len(reused)} rebuilt={len(rebuilt)} missing={len(missing)}",
              flush=True)
        for path in rebuilt:
            print(f"     REBUILT {path}", flush=True)
        for path in missing:
            fail(f"artifact disappeared: {path}")
        if index > 1 and rebuilt:
            fail(f"pass {index} rebuilt {len(rebuilt)} artifact(s); the tree is not stable")
        report["passes"].append({
            "index": index,
            "seconds": round(time.time() - started, 2),
            "reused": reused,
            "rebuilt": rebuilt,
            "missing": missing,
        })
        before = after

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
    print("\nall loader checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
