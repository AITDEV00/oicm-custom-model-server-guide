"""The resolved build/serve profile, and the exact kernel variant the real loader selects.

The serving profile is not a flat set of variables. `deploy/h200/native.env` carries ~160 switches
inside ONE quoted `NATIVE_SW="..."` value; sourcing that file exports `NATIVE_SW` and nothing else,
so a probe that merely sources it sees none of them. `envparse.pairs()` is what splits it.

The variant of a JIT extension is not a free choice either: `moe_x2.load()` derives its directory
from the define set and passes those same values as `-D`, so the directory name is a fingerprint of
the compiled kernel. Reconstructing that name by hand is how the reference image ended up carrying a
variant our build never produced. This module asks the loader instead: it replaces `moe_x2.load`
with a recorder, calls `Engine.moe_x2()`, and keeps the `defs` the engine actually passed. The tag
is then rendered by the same expression the loader uses, so it cannot drift from it.

Runs inside the builder image (that is where torch and the engine import). Prints one JSON object
between markers so the host side can lift it out of the container log.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

BEGIN = "<<<RESOLVED_PROFILE_BEGIN>>>"
END = "<<<RESOLVED_PROFILE_END>>>"

# A switch is compile-affecting when a build-time consumer reads it: the prebuild drivers or a
# kernel's own loader. Everything else only steers the running engine, so it must not invalidate
# compiled output. Derived by search, never hand-maintained.
_COMPILE_RE = re.compile(r"ENG_[A-Z0-9_]+|FPR_PM_[A-Z0-9_]+|W8A16_[A-Z0-9_]+|C1M_[A-Z0-9_]+")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compile_consumers(repo: Path) -> set[str]:
    """Switch names read by build-time code."""
    names: set[str] = set()
    pats: list[Path] = list((repo / "deploy/h200").glob("prebuild_*.py"))
    pats += list((repo / "fpr/engine").glob("prebuild_*.py"))
    pats += list((repo / "fpr/kernels").glob("*/*.py"))
    for f in pats:
        try:
            names.update(_COMPILE_RE.findall(f.read_text(errors="replace")))
        except OSError:
            continue
    return names


def _patch_load(cap: dict):
    """Record every torch cpp_extension load: (name, build_directory, sources) -> predicted artifact."""
    from torch.utils import cpp_extension as CE

    real = CE.load

    def rec(name, sources, build_directory=None, verbose=False, **kw):
        cap.setdefault("extensions", []).append({
            "name": name,
            "build_directory": build_directory or "",
            "sources": [str(x) for x in (sources or [])],
        })
        return type(name, (), {"__file__": "(not built: captured)"})()

    CE.load = rec
    return real


def capture_variants(repo: Path) -> dict:
    """The exact artifacts the real loaders select, captured without building anything.

    `moe_x2` via Engine.moe_x2(); the C1 verifiers via c1mega_eng.ext() reading C1M_* from the
    environment; the drafters via c1d3.ext3 for every kind the profile selects (ENG_HSDT c1d= and
    HSDT_LANE_C1D). Every load call is recorded, so the predicted artifact path is
    build_directory/name.so -- computed by the loader's own code, never reconstructed by hand.
    """
    import types
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "fpr"))
    sys.path.insert(0, str(repo / "fpr/kernels"))
    sys.path.insert(0, str(repo / "fpr/kernels/hsdtail"))   # c1d3 does `import c1d as _C`

    # Import the engine BEFORE patching cpp_extension.load: the engine installs its own
    # build guard over that function at import time, and a patch installed first would be
    # replaced by it -- silently recording nothing.
    from engine import engine as E                    # noqa: F401  (import side effects)
    from c1mega.srv8m import c1mega_eng as C1M
    from hsdtail import c1d3

    cap: dict[str, object] = {}
    real = _patch_load(cap)
    try:
        E.Engine.moe_x2(types.SimpleNamespace(log=lambda *a, **k: None))

        C1M.ext()                                     # narrow: C1M_SRC / C1M_BUILD from env
        wide_src = os.environ.get("C1M_WIDE_SRC", "")
        wide_build = os.environ.get("C1M_WIDE_BUILD", "")
        if wide_src:
            C1M.ext(src=wide_src, build=wide_build or None)

        kinds = set()
        for seg in os.environ.get("ENG_HSDT", "").split(","):
            if seg.startswith("c1d="):
                kinds.update(k for k in seg[4:].split("+") if k)
        lane = os.environ.get("HSDT_LANE_C1D", "")
        if lane:
            kinds.add(lane)
        for k in sorted(kinds):
            if k in c1d3.KINDS3:
                c1d3.ext3(c1d3.KINDS3[k][0])
    finally:
        from torch.utils import cpp_extension as CE
        CE.load = real

    exts = cap.get("extensions", [])
    out = {"extensions": [], "moe_x2": None}
    for e in exts:
        art = ""
        if e["build_directory"]:
            bd = Path(e["build_directory"])
            art = os.path.relpath(bd / f"{e['name']}.so", repo)
        rec = {"module": e["name"], "path": art, "sources": [os.path.relpath(s, repo) for s in e["sources"]]}
        out["extensions"].append(rec)
    # The moe_x2 define set must come from the moe_x2 loader itself (it owns the -D set).
    x2 = _capture_moe_x2_defs(repo)
    out["moe_x2"] = x2
    return out


def _capture_moe_x2_defs(repo: Path) -> dict:
    """The define set Engine.moe_x2 passes to the loader, and the tag it implies."""
    import types
    from moe_x2 import moe_x2 as X2

    cap: dict[str, str] = {}

    def _record(defs=None, build_root=None, verbose=False):
        cap.update(defs or {})
        cap["__root__"] = build_root or ""
        return type("S", (), {"__file__": "(not built)"})()

    real = X2.load
    X2.load = _record
    try:
        from engine import engine as E
        E.Engine.moe_x2(types.SimpleNamespace(log=lambda *a, **k: None))
    finally:
        X2.load = real

    root = cap.pop("__root__", "")
    defs = dict(cap)
    tag = "".join(f"_{k.lower().replace('mx_', '').replace('x2_', '')}{v}" for k, v in sorted(defs.items()))
    name = "x2" + tag
    rel = os.path.join("fpr/engine/build/moe_x2", name, f"moe_x2{tag}.so")
    if root and "/engine/build/moe_x2" not in root:
        rel = os.path.join(os.path.relpath(root, repo), name, f"moe_x2{tag}.so")
    return {"defs": dict(sorted(defs.items())), "tag": name, "artifact": rel}


def resolve(repo: Path, overrides: dict[str, str] | None = None) -> dict:
    from buildctl_lib import compile_in as C

    env = C._env()
    if overrides:
        env.update(overrides)
    os.environ.update(env)

    ep = C._mod("envparse")
    envf = repo / "deploy/h200/native.env"
    a = ep.assignments(envf)
    cfg = ep.expand(a.get("FPR_CONFIG", "").replace("${DS41H_REPO}", str(repo)))
    cfg_path = Path(cfg) if cfg else None

    compile_names = compile_consumers(repo)
    sw = ep.pairs(a.get("NATIVE_SW", ""))
    compile_affecting = {k: v for k, v in sw.items() if k in compile_names}
    runtime_only = {k: v for k, v in sw.items() if k not in compile_names}

    # `rel` is repo-relative so a HOST-side staleness check can map it onto the engine checkout;
    # `path` stays the in-container absolute path for the record.
    sources = [{"path": str(envf), "rel": "deploy/h200/native.env", "sha256": _sha(envf)}]
    if cfg_path and cfg_path.is_file():
        try:
            cfg_rel = cfg_path.relative_to(repo).as_posix()
        except ValueError:
            cfg_rel = str(cfg_path)
        sources.append({"path": str(cfg_path), "rel": cfg_rel, "sha256": _sha(cfg_path)})

    x2 = capture_variants(repo)
    # The worktree is mounted into the container, where git refuses it (dubious ownership), so the
    # host passes the already-resolved commit in.
    commit = os.environ.get("BUILDCTL_ENGINE_COMMIT", "")
    if not commit:
        try:
            commit = os.popen(f"git -C {repo} rev-parse HEAD").read().strip()
        except OSError:
            commit = ""

    body = {
        "schema": 1,
        "engine_commit": commit,
        "sources": sources,
        "compile_affecting": dict(sorted(compile_affecting.items())),
        "runtime_only": dict(sorted(runtime_only.items())),
        "variants": x2,
        "parallelism": os.environ.get("MAX_JOBS", ""),
        "arch": os.environ.get("TORCH_CUDA_ARCH_LIST", "9.0a"),
    }
    body["profile_hash"] = hashlib.sha256(
        json.dumps({k: body[k] for k in ("engine_commit", "compile_affecting", "variants", "arch")},
                   sort_keys=True).encode()).hexdigest()
    return body


def main() -> int:
    repo = Path(os.environ.get("DS41H_REPO", "/srv/ds41h/ds41h"))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    prof = resolve(repo)
    blob = json.dumps(prof, indent=2, sort_keys=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(blob + "\n")
    print(BEGIN)
    print(blob)
    print(END)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
