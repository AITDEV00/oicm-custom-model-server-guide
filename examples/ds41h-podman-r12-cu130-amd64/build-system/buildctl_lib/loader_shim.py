"""Patch torch's extension loader so every load() goes through the CAS first.

Why patch instead of rewriting the build scripts: `prebuild_ext.py`, `prebuild_native.py`,
`prebuild-fused.sh` and `prebuild-served.sh` each call the layers' own `load()` with the exact
arguments production uses. Rewriting them would change what is built. Wrapping `load()` keeps
the semantics and adds two things:

  * a *descriptor* per call -- sources and their include closure, flags, module identity,
    toolchain key -- which is what `buildctl plan` shows and what the CAS keys on;
  * a *hit path*: when the descriptor matches a verified entry, the artifact is imported from
    the store and the loader is never invoked, so an unchanged target costs a file hash rather
    than a Python+Ninja round trip.

Discovery is free: the registry is the set of descriptors observed at compile time, so it can
never drift from the scripts the way a hand-maintained list would.
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

_STATE = {"installed": False, "cas": None, "toolchain": None, "records": [], "root": None,
          "log": None, "force": set(), "stats": {"hits": 0, "misses": 0, "forced": 0}}

MAX_INCLUDE_FILES = 600


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Angle-bracket includes are followed when they resolve inside a directory we already track, but a
# resolver that walks /usr/local/cuda/include brings in thousands of headers that the toolchain key
# already pins. The cap is a safety valve against pathological trees; hitting it is an error, never
# a silent truncation, because a truncated closure means a cache key that misses a real dependency.
MAX_INCLUDE_FILES = 4000
_INCLUDE_RE = None


def _is_build_output(p: Path) -> bool:
    """True for anything inside a build directory.

    These are produced by the build itself, so they cannot be part of the key used to decide
    whether to build: a descriptor that depends on them can never be reproduced from an empty
    worktree, which defeats the whole point of a content-addressed store (a fresh worktree would
    report a miss for every target and recompile everything). Generated headers that genuinely act
    as inputs are accounted for by the target that generates them.
    """
    parts = p.parts
    for i, part in enumerate(parts[:-1]):
        if part == "build" or part.startswith("build_") or part.startswith("build-"):
            return True
        if part == "torch_extensions":
            return True
    return False


def _include_closure(sources: list[Path], include_dirs: list[Path]) -> dict[str, str]:
    """Hash every file reachable through #include (quoted and angled) from the given sources.

    A key is only as good as its closure: if a header that the translation unit actually reads is
    missing from the descriptor, an edit to that header will not invalidate the target and the
    store will serve a stale module. So an unreadable source or an exceeded cap raises instead of
    returning a partial answer.
    """
    import re

    global _INCLUDE_RE
    if _INCLUDE_RE is None:
        _INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')

    seen: dict[str, str] = {}
    stack = [(s, s.parent) for s in sources]
    search = [d for d in include_dirs if d.is_dir()]
    unreadable: list[str] = []
    while stack:
        path, base = stack.pop()
        try:
            txt = path.read_text(errors="ignore")
        except OSError:
            unreadable.append(str(path))
            continue
        for line in txt.splitlines():
            m = _INCLUDE_RE.match(line)
            if not m:
                continue
            bracketed, rel = m.group(1) == "<", m.group(2)
            # A quoted include resolves next to the file first; an angled one only through -I.
            cands = ([] if bracketed else [base / rel, path.parent / rel]) + [d / rel for d in search]
            for c in cands:
                if _is_build_output(c):
                    continue
                if c.is_file():
                    try:
                        key = str(c.resolve())
                    except OSError:
                        key = str(c)
                    if key not in seen:
                        if len(seen) >= MAX_INCLUDE_FILES:
                            raise RuntimeError(
                                f"include closure exceeded {MAX_INCLUDE_FILES} files at {key}; "
                                "refusing to build a key from an incomplete closure")
                        seen[key] = _sha(c)
                        stack.append((c, c.parent))
                    break
    if unreadable:
        raise RuntimeError(f"cannot hash include closure, unreadable: {unreadable[:5]}")
    return dict(sorted(seen.items()))


def describe(load_kwargs: dict, runtime: dict) -> dict:
    """The canonical descriptor of one load() call: what the artifact's bytes depend on."""
    name = load_kwargs.get("name") or ""
    srcs = [Path(s).resolve() for s in (load_kwargs.get("sources") or [])]
    incs = [Path(p).resolve() for p in (load_kwargs.get("extra_include_paths") or [])]
    bd = load_kwargs.get("build_directory")
    # build_directory is recorded relative to the mount root: the same target built from a
    # different workspace must hit, and an absolute path is not part of the artifact's identity
    bd_rel = ""
    if bd:
        try:
            bd_rel = str(Path(bd).resolve().relative_to(Path(runtime["mount_root"])))
        except ValueError:
            bd_rel = str(Path(bd).resolve())
    return {
        "schema": 2,
        "module": name,
        "sources": {str(p): _sha(p) for p in srcs if p.is_file()},
        "includes": _include_closure(srcs, incs),
        "cflags": list(load_kwargs.get("extra_cflags") or []),
        "cuda_cflags": list(load_kwargs.get("extra_cuda_cflags") or []),
        "ldflags": list(load_kwargs.get("extra_ldflags") or []),
        "include_dirs": [str(p) for p in incs],
        "with_cuda": bool(load_kwargs.get("with_cuda")),
        "is_python_module": bool(load_kwargs.get("is_python_module", True)),
        "build_dir_rel": bd_rel,
        "toolchain": runtime["toolchain"],
    }


def _import_from(path: Path, name: str):
    loader = importlib.machinery.ExtensionFileLoader(name, str(path))
    spec = importlib.util.spec_from_file_location(name, str(path), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def destination(kwargs: dict, name: str) -> Path:
    """Where `torch.utils.cpp_extension.load` would have written the extension.

    A cache hit must leave the artifact exactly where a build would have left it. Importing
    straight out of the store is not enough: the runtime image is assembled from the worktree and
    the native build tree, so a hit that materialises nothing produces an image in which that
    module does not exist -- and the served process then silently JIT-compiles it at startup.
    """
    bd = kwargs.get("build_directory")
    if bd:
        return Path(bd) / f"{name}.so"
    ext_dir = os.environ.get("TORCH_EXTENSIONS_DIR") or str(Path.home() / ".cache/torch_extensions")
    return Path(ext_dir) / name / f"{name}.so"


def materialize(artifact: Path, dest: Path, sha256: str = "") -> Path:
    """Place `artifact` at `dest` atomically; copy, never hardlink (the store is immutable).

    An existing destination is only kept when its content matches the record. Size alone is not
    evidence: a stale module from an earlier build can have the same size and different symbols.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256:
        import hashlib

        h = hashlib.sha256()
        with dest.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() == sha256:
            return dest
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    shutil.copyfile(artifact, tmp)
    shutil.copymode(artifact, tmp)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dest)          # atomic: a reader sees the old file or the new one, never half
    return dest


def install(cas_root: Path, lock_root: Path, runtime: dict, log_path: Path, force: set[str]) -> None:
    """Wrap torch.utils.cpp_extension.load once per process."""
    if _STATE["installed"]:
        return
    from buildctl_lib.cas import Cas

    _STATE.update(cas=Cas(Path(cas_root), Path(lock_root)), toolchain=runtime["toolchain"],
                  root=str(runtime["mount_root"]), log=str(log_path), force=set(force))

    import torch.utils.cpp_extension as CE

    real_load = CE.load

    def load(name, sources=None, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        # torch's signature is load(name, sources, extra_cflags=None, ..., **kwargs); the positional
        # form is what several loaders in this engine use.
        kwargs = {"name": name, "sources": sources, **kwargs}
        for flag, val in zip(("extra_cflags", "extra_cuda_cflags", "extra_ldflags", "extra_include_paths",
                              "build_directory", "verbose", "with_cuda", "is_python_module",
                              "keep_intermediate", "jit_mode", "is_standalone"), args):
            kwargs.setdefault(flag, val)
        t0 = time.time()
        name = kwargs.get("name", "")
        # Modes this shim does not model are delegated, not approximated: a standalone executable
        # or a non-python-module load does not return an extension module, so treating a cached .so
        # as its result would be wrong. An explicit record beats a silent wrong answer.
        if kwargs.get("is_python_module") is False or kwargs.get("is_standalone"):
            _STATE["stats"]["delegated"] = _STATE["stats"].get("delegated", 0) + 1
            _record({"module": name, "state": "delegated",
                     "why": "is_python_module=False/is_standalone: not modelled by the shim"})
            return real_load(**kwargs)
        desc = describe(kwargs, runtime)
        key = _key(desc)
        dest = destination(kwargs, name)
        # Accept a target name as well as a module name: the drivers name targets after the
        # kernel (`head_mhc`) while the loader often appends a suffix (`head_mhc_ext`), so an
        # exact match alone makes --force-target silently do nothing for roughly half the targets.
        forced = any(f and (name == f or name.startswith(f + "_")) for f in _STATE["force"])
        art = None if forced else _STATE["cas"].lookup(key, name, runtime.get("require_arch", ""))
        if art is not None:
            _STATE["stats"]["hits"] += 1
            meta = json.loads((art.parent / "meta.json").read_text())
            materialize(art, dest, meta.get("sha256", ""))
            _record({"module": name, "key": key, "state": "hit",
                     "seconds": round(time.time() - t0, 3), "artifact": str(art),
                     "materialized": str(dest)})
            return _import_from(dest, name)
        if forced:
            _STATE["stats"]["forced"] += 1
        else:
            _STATE["stats"]["misses"] += 1
        mod = real_load(**kwargs)
        built = Path(mod.__file__)
        meta = _STATE["cas"].publish(key, built, {"module": name, "descriptor": desc,
                                                  "destination": str(destination(kwargs, name))})
        _record({"module": name, "key": key, "state": "built", "seconds": round(time.time() - t0, 3),
                 "artifact": meta["source_artifact"], "bytes": meta["bytes"], "sha256": meta["sha256"],
                 "materialized": str(built)})
        return mod

    CE.load = load
    _STATE["installed"] = True


def _key(desc: dict) -> str:
    from buildctl_lib.cas import key_of
    return key_of(desc)


def _record(rec: dict) -> None:
    rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _STATE["records"].append(rec)
    with open(_STATE["log"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def stats() -> dict:
    return dict(_STATE["stats"], records=len(_STATE["records"]))
