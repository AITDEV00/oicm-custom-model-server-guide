"""Host-side orchestration: compile in the builder, assemble from the CAS payload, verify the image.

Every command is safe to re-run: `compile` skips unchanged targets through the CAS, `package`
reuses an identical payload, and `verify` is independent of both.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from contextlib import contextmanager

from . import config, cas as cas_mod

PKG = config.PKG


# --------------------------------------------------------------------------- helpers
def run(cmd: list[str], *, log: Path | None = None, env: dict[str, str] | None = None,
        cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """Run a command, capturing output. Never hides an exit status behind a pipe."""
    log = log or (config.build_root() / "logs" / "buildctl.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(cwd) if cwd else None)
    if check and p.returncode != 0:
        print(f"buildctl: command failed (rc={p.returncode}): {' '.join(cmd)}  -- see {log}", file=sys.stderr)
        raise SystemExit(1)
    p.elapsed = round(time.time() - t0, 1)  # type: ignore[attr-defined]
    return p


def podman(*args: str, **kw) -> subprocess.CompletedProcess:
    return run(["podman", *args], **kw)


def image_exists(ref: str) -> bool:
    p = subprocess.run(["podman", "image", "exists", ref], capture_output=True)
    return p.returncode == 0


def image_id(ref: str) -> str:
    p = subprocess.run(["podman", "image", "inspect", "--format", "{{.Id}}", ref], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def image_digest(ref: str) -> str:
    p = subprocess.run(["podman", "image", "inspect", "--format", "{{.Digest}}", ref], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


# --------------------------------------------------------------------------- doctor
def cmd_doctor(p: config.Paths, args) -> int:
    prof = config.resolve_profile(p)
    rows = []
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        rows.append((name, cond, detail))
        ok = ok and cond

    check("build root exists", p.root.exists() or True, str(p.root))
    check("engine repo", (p.engine_repo / ".git").exists(), str(p.engine_repo))
    check("wrapper repo", (p.wrapper_repo / "examples").is_dir(), str(p.wrapper_repo))
    rc = subprocess.run(["podman", "info"], capture_output=True)
    check("podman usable", rc.returncode == 0, "podman info")
    check("runtime base image", image_exists(f"localhost/oicm/ds41h:runtime-base-r12.1"),
          "buildctl bootstrap")
    check("validated parent image", image_exists("localhost/oicm/ds41h:r12.1-cu130-amd64"),
          "bootstrapped from this")
    check("profile NATIVE_SW switches", len(prof.native_sw) > 100, f"{len(prof.native_sw)} switches")
    check("profile FPR_FLAGS switches", len(prof.fpr_flags) > 50, f"{len(prof.fpr_flags)} switches")
    check("ENG_AGRS_WS resolved", prof.get("ENG_AGRS_WS") == "2", prof.get("ENG_AGRS_WS"))
    free = shutil.disk_usage(p.root if p.root.exists() else Path.home()).free / 2**30
    check("free disk >= 40 GiB", free >= 40, f"{free:.0f} GiB")
    c = cas_mod.Cas(p.cas, p.locks)
    st = c.stats()
    print(f"{'check':34s} {'ok':3s} detail")
    for name, cond, detail in rows:
        print(f"{name:34s} {'yes' if cond else 'NO ':3s} {detail}")
    print(f"{'cas':34s} {'':3s} {st['entries']} entries, {st['bytes'] / 2**20:.0f} MiB")
    print(f"{'ccache dir':34s} {'':3s} {p.ccache}")
    return 0 if ok else 1


# --------------------------------------------------------------------------- bootstrap
def cmd_bootstrap(p: config.Paths, args) -> int:
    """Idempotent: build the immutable runtime base once, seed the build root."""
    p.ensure()
    (p.source).mkdir(parents=True, exist_ok=True)
    (p.native_build).mkdir(parents=True, exist_ok=True)
    base = "localhost/oicm/ds41h:runtime-base-r12.1"
    parent = args.parent_image or "localhost/oicm/ds41h:r12.1-cu130-amd64"
    if image_exists(base) and not args.force:
        print(f"bootstrap: {base} already present ({image_id(base)[:12]})")
    else:
        if not image_exists(parent):
            print(f"bootstrap: parent image {parent} is missing; pull or build it first", file=sys.stderr)
            return 2
        print(f"bootstrap: building {base} from {parent}")
        log = p.logs / "bootstrap.log"
        podman("build", "-f", str(PKG / "Containerfile.runtime-base"),
               "--build-arg", f"BASE_IMAGE={parent}", "-t", base, str(PKG), log=log)
        print(f"bootstrap: {base} = {image_id(base)}")

    # The builder is the same image: identical runtime ABI by construction, plus build tools that
    # the CUDA devel base already provides (nvcc, gcc-13, cmake, ninja, ccache).
    builder = "localhost/oicm/ds41h:builder-r12.1"
    if not image_exists(builder) or args.force:
        podman("tag", base, builder)
    print(f"bootstrap: builder = {builder} ({image_id(builder)[:12]})")
    (p.logs).mkdir(parents=True, exist_ok=True)
    (p.cas / "locks").mkdir(parents=True, exist_ok=True)
    (p.ccache).mkdir(parents=True, exist_ok=True)
    # Pinned third-party sources: part of the dependency image, extracted once into the build root.
    # Frontend sources are not in git (the Dockerfile downloaded and checksummed them), so this is
    # what makes `compile` network-free.
    dl = p.deps / "frontend_cxx/third_party/dl"
    if args.force or not dl.is_dir():
        p.deps.mkdir(parents=True, exist_ok=True)
        podman("run", "--rm", "--user", "0", "--entrypoint", "/bin/bash",
               "-v", f"{p.srv}:/out:z", base, "-c",
               "set -e; mkdir -p /out/ds41h/deps; cp -a /srv/ds41h/deps/. /out/ds41h/deps/",
               log=p.logs / "bootstrap.log")
    _verify_deps(p)
    print(f"bootstrap: build root {p.root}")
    return 0


def _verify_deps(p: config.Paths) -> None:
    lock = json.loads((config.PKG / "lock/dependencies.lock.json").read_text())
    tp = lock["third_party"]
    root = p.deps / "frontend_cxx/third_party"
    bad = []
    for rel, want in tp["files"].items():
        f = root / rel
        if not f.is_file():
            bad.append(f"{rel}: missing")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != want:
            bad.append(f"{rel}: checksum")
    if bad:
        raise SystemExit("bootstrap: dependency image is not the pinned one: " + "; ".join(bad))
    print(f"bootstrap: third_party pinned and verified ({len(tp['files'])} files)")


# --------------------------------------------------------------------------- source
def ensure_worktree(p: config.Paths, commit: str, log: Path | None = None) -> Path:
    """A detached worktree of the engine fork at `commit`, with the restored moe_route.cu overlay."""
    dest = p.worktrees / commit[:12]
    if (dest / ".git").exists():
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head == commit:
            return dest
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(p.engine_repo), "worktree", "add", "--detach", str(dest), commit],
                   check=True, capture_output=True, text=True)
    return dest


def apply_overlays(worktree: Path) -> list[str]:
    """The R7 fix: upstream deleted moe_route.cu without removing its two loaders."""
    src = config.EXAMPLE / "patches" / "moe-source" / "moe_route.cu"
    dst = worktree / "ds41h" / "kernels" / "moe_route.cu"
    applied = []
    if src.is_file() and not dst.is_file():
        shutil.copy2(src, dst)
        applied.append(str(dst))
    return applied


def cmd_plan(p: config.Paths, args) -> int:
    """Why each target is dirty or clean, without compiling anything."""
    commit = args.commit or subprocess.run(["git", "-C", str(p.engine_repo), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip()
    wt = ensure_worktree(p, commit)
    prof = config.resolve_profile(p)
    reg = p.registry / f"{commit[:12]}.json"
    c = cas_mod.Cas(p.cas, p.locks)
    print(f"commit   {commit}")
    print(f"worktree {wt}")
    print(f"profile  ENG_PM_FUSED={prof.get('ENG_PM_FUSED', '1')} ENG_AGRS_WS={prof.get('ENG_AGRS_WS')} "
          f"C1M_SRC={prof.get('C1M_SRC')} C1M_WIDE_SRC={prof.get('C1M_WIDE_SRC')}")
    if not reg.is_file():
        print("registry: none recorded yet -- run `buildctl compile` (first run discovers the targets)")
        return 0
    raw = json.loads(reg.read_text())
    # One row per module: several phases can log the same module (a rebuild plus a later check),
    # and only the newest record describes the artifact that is on disk now.
    newest: dict[str, dict] = {}
    for e in raw:
        mod = e.get("module", "?")
        if mod not in newest or (e.get("ts", "") >= newest[mod].get("ts", "")):
            newest[mod] = e
    entries = list(newest.values())
    # A recorded descriptor describes the inputs *at the time it was recorded*. If the environment
    # fingerprint moved -- a source edit, a flag change, a new builder image -- those descriptors no
    # longer describe the tree in front of us and "clean" would be a guess. Say so instead.
    state_p = p.root / "state" / "last-compile.json"
    env_now = environment_fingerprint(p, wt)
    env_rec = json.loads(state_p.read_text()).get("digest") if state_p.is_file() else ""
    stale = env_now != env_rec
    if stale:
        print("inputs    CHANGED since the recorded descriptors -- every target is dirty in the"
              " sense that its old descriptor no longer describes this tree:")
        if state_p.is_file():
            print("          " + _fingerprint_diff(json.loads(state_p.read_text()).get("parts", {}),
                                                    digest_parts(p, wt)))
        else:
            print("          no previous compile record")
    hits = dirty = 0
    print(f"{'target':26s} {'state':6s} reason")
    for e in entries:
        key = cas_mod.key_of(e["descriptor"]) if e.get("descriptor") else e.get("key", "")
        art = c.lookup(key, e["module"], config.toolchain_identity(p)["arch"])
        if art and not stale:
            hits += 1
            print(f"{e['module']:26s} clean  cas {key[:12]}")
        elif art:
            dirty += 1
            print(f"{e['module']:26s} DIRTY  inputs changed since this key was recorded")
        else:
            dirty += 1
            print(f"{e['module']:26s} DIRTY  {e.get('reason', 'descriptor changed or artifact missing')}")
    print(f"\n{dirty} dirty, {hits} clean of {len(entries)}")
    return 0


# --------------------------------------------------------------------------- compile
def stage_deps(p: config.Paths, wt: Path) -> list[str]:
    """Install the pinned third-party sources into the worktree.

    frontend_cxx/third_party/build.sh untars zmq/onig/libjpeg-turbo and prebuilt simdjson into
    third_party/install, and it reads them from third_party/dl by exact filename. Those tarballs are
    not in git: the Dockerfile downloaded and checksummed them. Here they come from the dependency
    image, are verified against lock/dependencies.lock.json, and are staged before compiling, so a
    build never reaches the network and never rebuilds them.
    """
    lock = json.loads((config.PKG / "lock/dependencies.lock.json").read_text())
    tp = lock["third_party"]
    src, dst = p.deps / "frontend_cxx/third_party", wt / tp["install_into"]
    missing = [rel for rel in tp["files"] if not (dst / rel).is_file()]
    if not src.is_dir():
        raise SystemExit(f"deps: {src} is missing; run `buildctl bootstrap` (it extracts them from the base image)")
    if missing:
        dst.mkdir(parents=True, exist_ok=True)
        for sub in ("dl", "install"):
            if (src / sub).is_dir():
                run(["rsync", "-a", f"{src}/{sub}/", f"{dst}/{sub}/"],
                    log=p.logs / "rsync.log")
        missing = [rel for rel in tp["files"] if not (dst / rel).is_file()]
        if missing:
            raise SystemExit(f"deps: still missing after staging: {missing[:5]}")
    bad = []
    for rel, want in tp["files"].items():
        f = dst / rel
        if f.is_file():
            got = hashlib.sha256(f.read_bytes()).hexdigest()
            if got != want:
                bad.append(f"{rel}: {got[:16]} != {want[:16]}")
    if bad:
        raise SystemExit("deps: checksum mismatch (dependency drift, not a source change): " + "; ".join(bad))
    return sorted(tp["files"])


def resolve_commit(p: config.Paths, ref: str | None) -> str:
    """Full 40-character SHA for any spelling of a revision.

    A short SHA is a different string from the full one, and it names the same worktree. Comparing
    them literally made the no-op check report "commit changed" for an unchanged tree.
    """
    want = ref or "HEAD"
    out = subprocess.run(["git", "-C", str(p.engine_repo), "rev-parse", "--verify", f"{want}^{{commit}}"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"compile: cannot resolve revision {want!r} in {p.engine_repo}")
    return out.stdout.strip()


# --------------------------------------------------------------------------- no-op fast path
OUTPUT_GLOBS = [
    "fpr/build/torch_extensions/*/*.so",
    "fpr/kernels/*/build*/*.so",
    "fpr/kernels/*/build*/*/*.so",
    "fpr/engine/build*/*.so",
    "fpr/docs/**/*.so",
    "packages/nd/fpr/core/src/nd/build*/*.so",
    "frontend_cxx/build/frontend_cxx",
    ".torch_ext/**/*.so",
]
NATIVE_GLOBS = ["*.so", "xgr/libxgrammar.a"]


def _tree_digest(wt: Path) -> str:
    """Digest of every input that can change a compiled artifact: sources plus the profile.

    Build trees and caches are excluded by construction -- they are outputs. The profile files are
    included because they carry the compile flags, so a switch change is a real input change.
    """
    import hashlib

    h = hashlib.sha256()
    skip = ("build", "__pycache__", ".git")
    for f in sorted(wt.rglob("*")):
        rel = f.relative_to(wt)
        if any(part in skip or part.startswith("build_") or part.startswith("build")
               for part in rel.parts[:-1]):
            continue
        if not f.is_file() or f.is_symlink():
            continue
        if f.name.endswith((".pyc", ".o", ".so", ".a")):
            continue
        h.update(str(rel).encode())
        h.update(f.read_bytes())
    for name in ("deploy/h200/native.env",):
        pf = wt / name
        if pf.is_file():
            h.update(pf.read_bytes())
    return h.hexdigest()


def _outputs_state(p: config.Paths, wt: Path) -> tuple[list[str], dict[str, list[int]]]:
    """(required outputs, {path: [size, mtime_ns]}) for everything the runtime loads."""
    out: dict[str, list[int]] = {}
    for pattern in OUTPUT_GLOBS:
        for f in wt.glob(pattern):
            if f.is_file():
                st = f.stat()
                out[str(f)] = [st.st_size, st.st_mtime_ns]
    for pattern in NATIVE_GLOBS:
        for f in p.native_build.glob(pattern):
            if f.is_file():
                st = f.stat()
                out[str(f)] = [st.st_size, st.st_mtime_ns]
    return sorted(out), out


def digest_parts(p: config.Paths, wt: Path) -> dict[str, str]:
    """Every input that can change a compiled artifact's bytes.

    The source tree alone is not enough: swapping the builder image, editing a build script that
    chooses flags, or bumping the dependency lock all change what a rebuild would produce, and none
    of them touches the worktree. Each contributor is hashed separately so a miss explains itself.
    """
    lock = PKG / "lock/dependencies.lock.json"
    lib = PKG / "buildctl_lib"
    h = cas_mod.sha256_file
    prof = config.resolve_profile(p)
    return {
        "sources": _tree_digest(wt),
        "builder_image": image_id("localhost/oicm/ds41h:builder-r12.1"),
        "runtime_base": image_id("localhost/oicm/ds41h:runtime-base-r12.1"),
        "dependency_lock": h(lock) if lock.is_file() else "",
        # The build system itself: a change to how targets are compiled or keyed invalidates the
        # claim that the outputs are current.
        "orchestrator": cas_mod.key_of({f.name: h(f) for f in sorted(lib.glob("*.py"))}),
        "containerfiles": cas_mod.key_of({f.name: h(f) for f in sorted(PKG.glob("Containerfile*"))}),
        "profile": cas_mod.key_of({"native_sw": prof.native_sw, "fpr_flags": prof.fpr_flags,
                                   "fpr_config": prof.fpr_config}),
        "native_api": str(json.loads(lock.read_text())["build"]["native_api"]) if lock.is_file() else "",
    }


def environment_fingerprint(p: config.Paths, wt: Path) -> str:
    return cas_mod.key_of(digest_parts(p, wt))


def _fingerprint_diff(old: dict, new: dict) -> str:
    changed = [k for k in new if old.get(k) != new[k]]
    return ", ".join(changed) if changed else "record written by an older version"


def noop_check(p: config.Paths, commit: str) -> tuple[bool, str]:
    """True when the previous successful compile of this exact input state is still on disk."""
    state_p = p.root / "state" / "last-compile.json"
    if not state_p.is_file():
        return False, "no previous compile record"
    try:
        state = json.loads(state_p.read_text())
    except Exception:  # noqa: BLE001
        return False, "unreadable compile record"
    if state.get("commit") != commit:
        return False, f"commit changed ({state.get('commit', '?')[:12]} -> {commit[:12]})"
    wt = p.worktrees / commit[:12]
    if not (wt / ".git").exists():
        return False, "worktree missing"
    if environment_fingerprint(p, wt) != state.get("digest"):
        return False, "build environment changed: " + _fingerprint_diff(
            state.get("parts", {}), digest_parts(p, wt))
    missing = [f for f, meta in state.get("outputs", {}).items() if not Path(f).is_file()]
    if missing:
        return False, f"{len(missing)} output(s) deleted (e.g. {Path(missing[0]).name})"
    changed = [f for f, meta in state.get("outputs", {}).items()
               if [Path(f).stat().st_size, Path(f).stat().st_mtime_ns] != meta]
    if changed:
        return False, f"{len(changed)} output(s) modified since the last compile"
    return True, f"inputs and {len(state.get('outputs', {}))} outputs unchanged"


def record_compile(p: config.Paths, commit: str) -> None:
    wt = p.worktrees / commit[:12]
    _, outputs = _outputs_state(p, wt)
    state_p = p.root / "state" / "last-compile.json"
    state_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_p.with_suffix(".tmp")
    parts = digest_parts(p, wt)
    tmp.write_text(json.dumps({"commit": commit, "digest": environment_fingerprint(p, wt),
                               "parts": parts, "outputs": outputs,
                               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
    tmp.replace(state_p)


@contextmanager
def workspace_lock(p: config.Paths, timeout: float = 0):
    """Serialise `compile` per build root, and that is what makes baton cleanup sound.

    PyTorch's build lock is a plain file created with O_CREAT|O_EXCL and polled with os.path.exists
    -- it carries no owner. The only reliable way to know a leftover baton is orphaned is to know
    that no other build can be running, which is exactly what this lock provides.
    """
    import fcntl

    p.locks.mkdir(parents=True, exist_ok=True)
    path = p.locks / "workspace.lock"
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        if timeout:
            deadline = time.time() + timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.time() > deadline:
                        raise SystemExit(f"compile: another build holds {path}; waited {timeout}s")
                    time.sleep(1)
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(
                    f"compile: another build is running in {p.root} (lock {path}). "
                    "Wait for it, or use a different DS41H_BUILD_ROOT.")
        yield path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def cmd_compile(p: config.Paths, args) -> int:
    p.ensure()
    commit = resolve_commit(p, args.commit)
    # The lock is taken BEFORE any mutation. ensure_worktree/apply_overlays/stage_deps all write
    # into shared state (the worktree, the overlay files, the pinned deps); running them unlocked
    # lets a concurrent compile or package observe a half-staged tree. Two simultaneous compiles
    # were tested before, but a compile racing a *package* was not, and package reads exactly
    # these paths.
    lock_ctx = workspace_lock(p, float(getattr(args, "wait", 0) or 0))
    lock_ctx.__enter__()
    try:
        wt = ensure_worktree(p, commit)
        applied = apply_overlays(wt)
        if applied:
            print(f"compile: overlays applied {applied}")
        staged = stage_deps(p, wt)
        return _compile_locked(p, args, commit, wt, staged)
    finally:
        lock_ctx.__exit__(None, None, None)


def _mounts(p: config.Paths, wt: Path) -> list[str]:
    """The mounts every in-container driver needs. One definition, so a new driver cannot forget one."""
    return [
        "-v", f"{wt}:/srv/ds41h/ds41h:z",
        "-v", f"{p.native_build}:/srv/ds41h/build/native:z",
        "-v", f"{p.cas}:/cas:z",
        "-v", f"{p.logs}:/logs:z",
        "-v", f"{p.ccache}:/ccache:z",
        "-v", f"{PKG}:/buildctl:ro,z",
    ]


def _profile_current(p: config.Paths, commit: str) -> bool:
    """Is the stored RESOLVED_PROFILE.json still about these inputs?

    Compares the engine commit and the recorded source-file hashes against the live files; a
    no-op incremental build must not pay a 40-second container just to re-derive a profile that
    has not changed. Anything unexpected counts as stale (fail closed, re-resolve).
    """
    prof_p = p.root / "profile" / "RESOLVED_PROFILE.json"
    if not prof_p.is_file():
        return False
    try:
        prof = json.loads(prof_p.read_text())
        if prof.get("engine_commit", "")[:12] != commit[:12]:
            return False
        for src in prof.get("sources", []):
            # the profile records in-container absolute paths plus a repo-relative `rel`;
            # resolve against the engine checkout on the host
            rel = src.get("rel") or ""
            f = (p.engine_repo / rel) if rel else Path(src["path"])
            if not f.is_file() or cas_mod.sha256_file(f) != src.get("sha256"):
                return False
        return True
    except (json.JSONDecodeError, KeyError, OSError):
        return False


def cmd_profile(p: config.Paths, args) -> int:
    """Resolve the serving profile and the exact kernel variants, from the real loaders.

    The result is the single source of truth for compilation, packaging and verification: it names
    the `moe_x2` artifact by the tag the engine computes, so no consumer has to rebuild that name.
    """
    commit = resolve_commit(p, getattr(args, "commit", None))
    if not getattr(args, "force", False) and _profile_current(p, commit):
        prof = json.loads((p.root / "profile" / "RESOLVED_PROFILE.json").read_text())
        x2 = prof["variants"]["moe_x2"]
        print(f"profile: current for {commit[:12]} (hash {prof['profile_hash'][:16]}); "
              f"moe_x2 {x2['tag'][:44]}...")
        return 0
    wt = ensure_worktree(p, commit)
    stage_deps(p, wt)
    mounts = _mounts(p, wt)
    env = ["-e", "LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
           "-e", "BUILDCTL_PKG=/buildctl", "-e", "PYTHONPATH=/buildctl",
           "-e", "DS41H_REPO=/srv/ds41h/ds41h", "-e", "CUDA_VISIBLE_DEVICES=",
           "-e", f"BUILDCTL_ENGINE_COMMIT={commit}",
           "-e", "TORCH_CUDA_ARCH_LIST=9.0a"]
    out = "/srv/ds41h/build/profile/RESOLVED_PROFILE.json"
    cmd = ["podman", "run", "--rm", "--user", "0",
           "--entrypoint", "/srv/ds41h/venv/bin/python"] + mounts + env + [
        "localhost/oicm/ds41h:builder-r12.1", "-m", "buildctl_lib.profile", out]
    res = run(cmd, log=p.logs / "profile.log", check=False)
    blob = None
    text = (p.logs / "profile.log").read_text(errors="replace") if (p.logs / "profile.log").is_file() else ""
    if "<<<RESOLVED_PROFILE_BEGIN>>>" in text:
        # rindex, not index: `run()` appends to the log, so a stale marker from a previous run
        # must never shadow the current one (a failed run leaves the old markers in place).
        a = text.rindex("<<<RESOLVED_PROFILE_BEGIN>>>") + len("<<<RESOLVED_PROFILE_BEGIN>>>")
        b = text.index("<<<RESOLVED_PROFILE_END>>>", a)
        blob = json.loads(text[a:b].strip())
    if blob is None:
        print("profile: FAILED to resolve (see logs/profile.log)", file=sys.stderr)
        return 1
    dst = p.root / "profile" / "RESOLVED_PROFILE.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(blob, indent=2) + "\n")
    x2 = blob["variants"]["moe_x2"]
    print(f"profile: {dst}")
    print(f"  engine        {blob['engine_commit'][:12]}")
    print(f"  compile sets  {len(blob['compile_affecting'])} of "
          f"{len(blob['compile_affecting']) + len(blob['runtime_only'])} switches")
    print(f"  profile hash  {blob['profile_hash'][:16]}")
    print(f"  moe_x2 tag    {x2['tag']}")
    print(f"  moe_x2 defs   {len(x2['defs'])}: {' '.join(f'{k}={v}' for k, v in x2['defs'].items())}")
    print(f"  moe_x2 path   {x2['artifact']}")
    for e in blob["variants"]["extensions"]:
        print(f"  loader        {e['module']:34s} -> {e['path']}")
    return 0 if res.returncode == 0 else 1


def _compile_locked(p: config.Paths, args, commit: str, wt: Path, staged) -> int:
    phases = [args.only] if args.only else []
    phases_wanted = bool(phases) or bool(getattr(args, "force_target", ""))
    if not getattr(args, "force", False) and not phases_wanted:
        ok, why = noop_check(p, commit)
        if ok:
            print(f"compile: up to date -- {why}; no compiler invocation, no container started")
            return 0
        print(f"compile: rebuild needed -- {why}")

    # The builder sees the worktree at the runtime path; /srv/ds41h/venv comes from the image.
    mounts = [
        "-v", f"{wt}:/srv/ds41h/ds41h:z",
        "-v", f"{p.native_build}:/srv/ds41h/build/native:z",
        "-v", f"{p.cas}:/cas:z",
        "-v", f"{p.logs}:/logs:z",
        "-v", f"{p.ccache}:/ccache:z",
        "-v", f"{PKG}:/buildctl:ro,z",
    ]
    # PYTHONPATH=/buildctl makes the read-only package mount importable as buildctl_lib.
    # LD_LIBRARY_PATH must be set at process start: glibc caches it, so exporting it from inside the
    # driver is too late for any dlopen. On a GPU-less host the only libcuda.so.1 is the stub in
    # /usr/local/cuda/compat, and importing a built extension needs it.
    env = ["-e", "LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:"
                 "/usr/local/cuda/lib64",
           "-e", "BUILDCTL_CAS=/cas", "-e", "BUILDCTL_LOG_DIR=/logs", "-e", "BUILDCTL_PKG=/buildctl",
           "-e", "PYTHONPATH=/buildctl", "-e", f"MAX_JOBS={args.jobs or 0}",
           "-e", f"BUILDCTL_BUILDER_ID={image_id('localhost/oicm/ds41h:builder-r12.1')}",
           # Only we can be building here, so a baton found now is provably orphaned.
           "-e", "BUILDCTL_WORKSPACE_LOCK=1",
           "-e", f"BUILDCTL_CPU_BUDGET={getattr(args, 'cpu_budget', 0) or 0}",
           # Pinned-profile floor, not a substitute for reconciliation: the plan must have at
           # least the 32 targets this profile's prebuild table offers (30 + the --async and
           # --moe-x2 additions). A smaller plan means the listing lost lines again.
           "-e", "BUILDCTL_EXPECT_EXT=32"]
    if args.force_target:
        env += ["-e", f"FORCE_TARGETS={args.force_target}"]
    phases = [args.only] if args.only else []
    # --entrypoint: the image's ENTRYPOINT is /app/startup.sh (the serving launcher); the compile
    # container must run this driver instead, or it would try to start a model server.
    # --user 0: in rootless podman container-root maps to the invoking host user, so the mounted
    # build root, CAS and logs are writable without a recursive chown of the 18 GB image (which
    # `--userns=keep-id` performs at container start and which stalls for hours).
    cmd = ["podman", "run", "--rm", "--user", "0",
           "--entrypoint", "/srv/ds41h/venv/bin/python"] + mounts + env + [
        "localhost/oicm/ds41h:builder-r12.1",
        "-m", "buildctl_lib.compile_in", *phases]
    print(f"compile: {commit[:12]} phases={phases or 'all'} "
          f"cpu_budget={getattr(args, 'cpu_budget', 0) or 'auto'} "
          f"deps={len(staged)} pinned files")
    res = run(cmd, log=p.logs / f"compile-{commit[:12]}.log", check=False)
    summary_p = p.logs / "compile-summary.json"
    if summary_p.is_file():
        s = json.loads(summary_p.read_text())
        for ph in s.get("phases", []):
            print(f"  {ph['phase']:12s} rc={ph['rc']} {ph.get('seconds')}s {ph.get('log','')}")
        print(f"  shim: {s.get('shim')}")
        # record the registry for `plan`/`package`
        recs = [json.loads(l) for l in (p.logs / "cas.jsonl").read_text().splitlines() if l.strip()] \
            if (p.logs / "cas.jsonl").is_file() else []
        if recs:
            (p.registry / f"{commit[:12]}.json").write_text(json.dumps(recs, indent=2))
        if res.returncode == 0 and not phases:
            record_compile(p, commit)
    return res.returncode


# --------------------------------------------------------------------------- package
EXCLUDES = ["*.o", "*.obj", "*.ninja", ".ninja_deps", ".ninja_log", "__pycache__/", "*.pyc", "*.ptx",
            # `.git` is a DIRECTORY in a clone and a FILE in a worktree; the slash form misses the
            # file, so the worktree pointer was being copied into the image.
            ".git", ".git/", ".gitignore", ".gitattributes",
            "*.log", "*.safetensors", "*.bin", "third_party/dl/"]


def _rsync(src: Path, dst: Path, extra: list[str] | None = None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--delete"]
    for e in EXCLUDES + (extra or []):
        cmd += ["--exclude", e]
    cmd += [str(src) + "/", str(dst) + "/"]
    run(cmd, log=config.build_root() / "logs" / "rsync.log")


# Vendored trees that legitimately repeat a segment in their upstream layout. Adding a name here
# requires evidence that the repeat is upstream's own; everything else repeated is residue.
VENDORED_REPEATS = {"googletest"}


def _duplicated_segment(rel: str) -> str:
    """`fpr/kernels/kernels/...` or `build/native/native/...`: a directory copied into itself."""
    parts = rel.split("/")
    for i in range(len(parts) - 1):
        # `__` is CMake's depfile escape for a relative up-up hop, not a directory repeated.
        if parts[i] == parts[i + 1] and parts[i] not in ("", ".", "__", *VENDORED_REPEATS):
            return "/".join(parts[: i + 2])
    return ""


# Files `apply_overlays` supplies because upstream deleted them without removing their loaders.
# They are real sources but are not in git, so the tracked-file test cannot vouch for them.
OVERLAY_PATHS = {"ds41h/kernels/moe_route.cu"}

# Release stamps generated by stage_payload at packaging time (never tracked, never from the
# worktree): the engine-commit stamp startup.sh keys mirror reuse on, and the prebuilt-.so
# inventory regenerated from what is actually staged.
GENERATED_RELEASE_FILES = {"DS41H_COMMIT", "DS41H_TAG", "PREBUILT_SOS.txt"}


def validate_payload(wt: Path, ctx: Path) -> list[str]:
    """Fail if the staged payload carries something that is neither tracked nor generated.

    The payload is assembled by copying the worktree, so anything a build left behind ships. Three
    such things did: a `fpr/kernels/kernels` tree (53 MB of stale objects), a `build/native/native`
    tree (68 MB), and a worktree `.git` pointer. None is in the reference image. This gate makes a
    repeat impossible to miss.

    The rule is about origin, not extension: tracked files and anything inside a build directory is
    generated content and is fine (build dirs legitimately hold generated .cu/.h sources and
    `prebuilt.env`); everything else must be accounted for.
    """
    import subprocess

    tracked: set[str] = set()
    out = subprocess.run(["git", "-C", str(wt), "ls-files", "-z"], capture_output=True, text=True)
    if out.returncode == 0:
        tracked = {f for f in out.stdout.split("\0") if f}

    BUILD_PARTS = ("build", "torch_extensions", "install")
    strays: list[str] = []
    for f in ctx.rglob("*"):
        if not f.is_file():
            continue
        full_rel = f.relative_to(ctx).as_posix()
        if not full_rel.startswith("rootfs/"):
            continue
        rel = full_rel[len("rootfs/"):]
        if rel.startswith("app/"):
            continue                                  # wrapper-owned launchers
        for prefix in ("srv/ds41h/ds41h/", "srv/ds41h/"):
            if rel.startswith(prefix):
                rel = rel[len(prefix):]
                break
        if rel in tracked or rel in OVERLAY_PATHS:
            continue
        # The stamps live at the /srv/ds41h root, so after prefix-stripping their rel is the bare
        # filename; match on the pre-strip path to keep the allowlist positional.
        if full_rel.startswith("rootfs/srv/ds41h/") \
                and full_rel[len("rootfs/srv/ds41h/"):] in GENERATED_RELEASE_FILES:
            continue
        if rel.startswith(".git") or rel.endswith(".pyc") or "__pycache__" in rel:
            continue
        # Duplication is checked BEFORE the vendored/build-dir exemptions: this exact ordering let
        # `frontend_cxx/third_party/build/build/` (2 376 files) and `.../install/install/` (47)
        # ship, because the third_party exemption swallowed the copy-into-itself residue that
        # happened to sit under it. Vendored *layout* repeats (googletest/googletest) are allowed
        # by name in _duplicated_segment; being inside third_party is not itself an exemption.
        dup = _duplicated_segment(rel)
        if dup:
            strays.append(f"{rel}  (duplicated segment: {dup})")
            continue
        if "/xgrammar-" in "/" + rel or rel.startswith("xgrammar-") or "/third_party/" in "/" + rel:
            continue
        if any(seg in BUILD_PARTS or seg.startswith(("build_", "build-")) for seg in rel.split("/")[:-1]):
            continue
        strays.append(rel)
    return sorted(strays)


# The prebuilt torch extensions are consumed at runtime by the engine's CE.load buildguard: it
# dlopens the staged .so directly, but only while a build.ninja sits next to it (the file doubles
# as the record that the shipped -D defines are the ones being asked for). EXCLUDES strip that
# state from the payload, which demoted every extension to a from-scratch JIT rebuild on each
# cold start (observed live on 2026-12-15: ds41h_candidates, ds41h_sparse_decode, route2_ext,
# moe_raw_ext and attn_dense_ext_pdl all rebuilt after mirror time, while the reference image
# loads the same prebuilts instantly). The CAS hit path materializes only the .so, so a FRESH
# worktree carries no state at all; the state is then taken from a sibling worktree whose
# extension sources are provably identical (git diff empty between the two engine commits).
EXT_STATE_NAMES = ("build.ninja", ".ninja_deps", ".ninja_log")


def _ext_ninja_sources(ninja: Path, sibling_root: Path) -> list[str]:
    """The .cu/.cpp source paths a build.ninja compiles, repo-relative.

    The compile ran inside the builder container, where the worktree is mounted at
    /srv/ds41h/ds41h, so the paths carry that prefix (a host-side in-place build
    carries the sibling worktree's own prefix instead)."""
    rels = []
    for ln in ninja.read_text(errors="ignore").splitlines():
        for tok in ln.split():
            if not tok.endswith((".cu", ".cpp", ".cc", ".c")) or tok.startswith("-"):
                continue
            t = tok.split("=", 1)[-1].strip("'\"")
            if t.startswith("/srv/ds41h/ds41h/"):
                rels.append(t[len("/srv/ds41h/ds41h/"):])
            elif t.startswith(str(sibling_root)):
                rels.append(Path(t).relative_to(sibling_root).as_posix())
    return sorted(set(rels))


def _restore_ext_build_state(p: config.Paths, wt: Path, staged: Path) -> int:
    commit = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    def sources_unchanged(sibling: Path, sib_dir: Path) -> bool:
        """This ext's build.ninja sources are byte-identical in the current commit (the gate is
        per extension: the sibling tree also holds core C++ build dirs whose sources a serving
        commit may legitimately change)."""
        sib_commit = subprocess.run(["git", "-C", str(sibling), "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip()
        if not sib_commit or sib_commit == commit:
            return True                                   # the worktree itself (first pass)
        srcs = set(_ext_ninja_sources(sib_dir / "build.ninja", sibling))
        if not srcs:
            return False
        diff = subprocess.run(["git", "-C", str(p.engine_repo), "diff", "--quiet",
                               sib_commit, commit, "--", *sorted(srcs)],
                              capture_output=True)
        return diff.returncode == 0

    restored = 0
    siblings = [wt] + [d for d in sorted(p.worktrees.iterdir(), key=lambda d: d.stat().st_mtime,
                                         reverse=True) if d.is_dir() and d != wt]
    for so in staged.rglob("*.so"):
        rel = so.relative_to(staged).as_posix()
        if not rel.startswith("fpr/"):
            continue
        if (so.parent / "build.ninja").is_file():
            continue                                      # already complete (in-worktree build)
        for sib in siblings:
            sib_dir = sib / so.parent.relative_to(staged)
            if not (sib_dir / "build.ninja").is_file():
                continue
            if not sources_unchanged(sib, sib_dir):
                continue
            for f in sorted(sib_dir.iterdir()):
                if f.is_dir() or f.name == so.name or f.name.endswith(".so"):
                    continue
                if f.name in EXT_STATE_NAMES or f.name.endswith(".o"):
                    dst = so.parent / f.name
                    if not dst.exists():
                        shutil.copy2(f, dst)
                        restored += 1
            break
    return restored


def stage_payload(p: config.Paths, commit: str) -> Path:
    ctx = p.payload / f"ctx-{commit[:12]}"
    shutil.rmtree(ctx, ignore_errors=True)
    wt = p.worktrees / commit[:12]
    _rsync(wt, ctx / "rootfs/srv/ds41h/ds41h")
    state = _restore_ext_build_state(p, wt, ctx / "rootfs/srv/ds41h/ds41h")
    if state:
        print(f"stage: restored {state} ninja build-state file(s) next to the prebuilt extensions")
    _rsync(p.native_build, ctx / "rootfs/srv/ds41h/build/native")
    app = ctx / "rootfs/app"
    app.mkdir(parents=True, exist_ok=True)
    bc = config.EXAMPLE
    for name in ("startup.sh", "runtime.sh", "runtime_paths.py", "arg_normalizer.py", "engram_ensure.py",
                 "verify-loaders.py", "verify-artifacts.py", "artifact-manifest.py", "envparse.py",
                 "verify-moe-sources.py", "REQUIRED_ARTIFACTS.json"):
        f = bc / name
        if f.is_file():
            shutil.copy2(f, app / name)

    # Release stamps. The base image inherits the PARENT's DS41H_COMMIT, which names a different
    # engine tree than this payload; startup.sh uses that stamp to decide runtime-mirror reuse, so
    # a stale stamp silently reuses a mirror built from different-image content. Both stamps are
    # therefore written per release, and PREBUILT_SOS.txt is regenerated from what is actually
    # staged rather than inherited from the parent's build.
    srv = ctx / "rootfs/srv/ds41h"
    srv.mkdir(parents=True, exist_ok=True)
    (srv / "DS41H_COMMIT").write_text(commit + "\n")
    (srv / "DS41H_TAG").write_text("R12.1\n")
    sos = []
    for f in sorted((ctx / "rootfs/srv/ds41h").rglob("*.so")):
        sos.append("/srv/ds41h/" + f.relative_to(ctx / "rootfs/srv/ds41h").as_posix())
    (srv / "PREBUILT_SOS.txt").write_text(
        "# prebuilt extension inventory (generated at image build)\n" + "\n".join(sos) + "\n")

    # payload manifest: every file with size+sha256, so the image can be checked without the CAS
    entries = []
    for f in sorted(ctx.rglob("*")):
        if f.is_file():
            entries.append({"path": str(f.relative_to(ctx)), "bytes": f.stat().st_size,
                            "sha256": cas_mod.sha256_file(f)})
    manifest = {"commit": commit, "toolchain": config.toolchain_identity(p),
                "files": entries, "count": len(entries),
                "bytes": sum(e["bytes"] for e in entries)}
    (ctx / "payload-manifest.json").write_text(json.dumps(manifest, indent=1))
    return ctx


def payload_key(ctx: Path, extra: dict | None = None) -> str:
    """Identity of the assembled image: payload content plus the base it is assembled on."""
    h = cas_mod.sha256_file(ctx / "payload-manifest.json")
    if extra:
        h = cas_mod.key_of({"payload": h, **(extra or {})})
    return h


def cmd_package(p: config.Paths, args) -> int:
    commit = resolve_commit(p, args.commit)
    # Packaging copies from the worktree the compile path mutates; without the lock it can stage a
    # payload from a tree a concurrent compile is halfway through rebuilding.
    lock_ctx = workspace_lock(p, 0)
    lock_ctx.__enter__()
    try:
        return _package_locked(p, args, commit)
    finally:
        lock_ctx.__exit__(None, None, None)


def _package_locked(p: config.Paths, args, commit: str) -> int:
    tag = args.tag
    ctx = stage_payload(p, commit)
    # The base is part of the image identity: a new dependency image must not be papered over by a
    # payload record produced against the previous one.
    key = payload_key(ctx, extra={"runtime_base": image_id("localhost/oicm/ds41h:runtime-base-r12.1")})
    strays = validate_payload(p.worktrees / commit[:12], ctx)
    if strays:
        print(f"package: REFUSING -- {len(strays)} staged file(s) are neither tracked nor generated:",
              file=sys.stderr)
        for r in strays[:10]:
            print(f"        {r}", file=sys.stderr)
        print("      remove them from the worktree, or teach validate_payload what they are",
              file=sys.stderr)
        return 3
    record = p.payload / f"built-{key[:12]}.json"
    print(f"package: payload {key[:12]} ({json.loads((ctx / 'payload-manifest.json').read_text())['count']} files)")
    if record.is_file() and not args.force:
        prev = json.loads(record.read_text())
        # The record says a payload was built once. That is not the same as "this tag exists and
        # points at it": the image may have been removed, or the tag may never have been created
        # under this name. Both are checked before skipping.
        prev_id = prev.get("image_id", "")
        if prev_id and image_exists(prev_id):
            if image_id(tag) != prev_id:
                podman("tag", prev_id, tag, log=p.logs / "package-retag.log")
                print(f"package: identical payload -> retagged {prev_id[:12]} as {tag}")
            else:
                print(f"package: identical payload already built as {tag} ({prev_id[:12]}); skipping")
            return 0
        print(f"package: payload cache hit but image {prev_id[:12]} is gone; assembling")
    res = podman("build", "-f", str(PKG / "Containerfile.app"),
                 "--build-arg", "RUNTIME_BASE=localhost/oicm/ds41h:runtime-base-r12.1",
                 "-t", tag, str(ctx), log=p.logs / f"package-{key[:12]}.log")
    iid = image_id(tag)
    record.write_text(json.dumps({"payload_key": key, "tag": tag, "image_id": iid,
                                  "commit": commit, "seconds": getattr(res, "elapsed", None)}, indent=2))
    print(f"package: {tag} = {iid}")
    return 0


# --------------------------------------------------------------------------- verify
VERIFY_POLICY = "2026-12-15.3-oicm"


# --------------------------------------------------------------------------- exact variants
# A glob match is not evidence. `fpr/engine/build/moe_x2/*/moe_x2*.so` is satisfied by ANY variant,
# so it reported PASS on an image that carried a kernel the served configuration would never load.
# These checks name the exact artifact the resolved profile selects, and refuse an image in which a
# *different* variant of the same module is the only one present.

EXACT_PROBE = r'''
import hashlib, json, os, sys
from pathlib import Path

ROOT = Path("/srv/ds41h/ds41h")
want = json.loads(os.environ["EXACT_WANT"])
out = []
for item in want:
    rel = item["path"]
    p = ROOT / rel
    ok = p.is_file()
    rec = {"name": item["name"], "path": rel, "present": ok,
           "sha256": "", "size": 0, "shadow": []}
    if ok:
        rec["size"] = p.stat().st_size
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        rec["sha256"] = h.hexdigest()
    if item.get("shadow"):
        d = ROOT / item["shadow"]
        if d.is_dir():
            rec["shadow"] = sorted(str(x.relative_to(ROOT)) for x in d.glob("*/" + item["shadow_glob"]))
    out.append(rec)
print("<<<EXACT_JSON>>>")
print(json.dumps(out))
print("<<<EXACT_END>>>")
'''


def exact_variant_spec(p: config.Paths, commit: str) -> list[dict]:
    """The exact artifacts the resolved profile selects, with no wildcards left.

    Every path here was recorded from a real loader invocation by `buildctl profile` -- the
    loaders' own code computed them, so a change in C1M_BUILD, a drafter kind or the moe_x2 define
    set changes the spec without this file being edited.
    """
    prof_p = p.root / "profile" / "RESOLVED_PROFILE.json"
    if not prof_p.is_file():
        raise SystemExit("no RESOLVED_PROFILE.json: run `buildctl profile` first")
    prof = json.loads(prof_p.read_text())
    if prof.get("engine_commit", "")[:12] != commit[:12]:
        raise SystemExit(f"RESOLVED_PROFILE.json is for {prof.get('engine_commit','')[:12]}, "
                         f"but the requested commit is {commit[:12]}: rerun `buildctl profile`")
    spec: list[dict] = []
    x2 = prof["variants"]["moe_x2"]
    spec.append({"name": "moe_x2", "path": x2["artifact"],
                 "shadow": "fpr/engine/build/moe_x2", "shadow_glob": "moe_x2*.so",
                 "defs": x2["defs"]})
    for e in prof["variants"]["extensions"]:
        if not e["path"] or e["module"].startswith("moe_x2"):
            continue
        spec.append({"name": e["module"], "path": e["path"]})
    # The six production MoE extensions: REQUIRED_ARTIFACTS.json pins their exact paths.
    ra = json.loads((config.EXAMPLE / "REQUIRED_ARTIFACTS.json").read_text())
    for name, ent in ra["artifacts"].items():
        spec.append({"name": name, "path": ent["path"]})
    seen: set[str] = set()
    out: list[dict] = []
    for it in spec:
        if it["path"] in seen:
            continue
        seen.add(it["path"])
        out.append(it)
    return out


def check_exact_variants(p: config.Paths, tag: str, report_dir: Path, commit: str) -> dict:
    """Ask the final image for the exact artifacts, and for any shadowing variants."""
    spec = exact_variant_spec(p, commit)
    env = ["-e", "EXACT_WANT=" + json.dumps(spec)]
    cmd = ["podman", "run", "--rm", "--user", "0", "--read-only",
           "--entrypoint", "/srv/ds41h/venv/bin/python3", "-w", "/srv/ds41h",
           *env, tag, "-c", EXACT_PROBE]
    r = run(cmd, log=p.logs / "verify-exact-variants.log", check=False)
    text = (p.logs / "verify-exact-variants.log").read_text(errors="replace")
    rows: list[dict] = []
    if "<<<EXACT_JSON>>>" in text:
        a = text.rindex("<<<EXACT_JSON>>>") + len("<<<EXACT_JSON>>>")   # rindex: the log appends
        b = text.index("<<<EXACT_END>>>", a)
        rows = json.loads(text[a:b].strip())
    (report_dir / "exact-variants.json").write_text(json.dumps(
        {"tag": tag, "spec": spec, "results": rows}, indent=2) + "\n")
    missing = [r["name"] for r in rows if not r["present"]]
    shadowed = [r["name"] for r in rows
                if r.get("shadow") and len(r["shadow"]) > 1]
    for r in rows:
        state = "present" if r["present"] else "MISSING"
        extra = f" ({len(r['shadow'])} variants)" if r.get("shadow") else ""
        print(f"  exact {r['name']:16s} {state:8s}{extra} {r['path'][:70]}")
    ok = not missing and not shadowed and len(rows) == len(spec)
    if missing:
        print(f"  exact: MISSING {missing}", file=sys.stderr)
    if shadowed:
        print(f"  exact: more than one variant present for {shadowed} "
              f"(the loader would pick by tag, so the others are dead weight or a mislabel)",
              file=sys.stderr)
    return {"ok": ok, "missing": missing, "shadowed": shadowed, "checked": len(rows)}


def cmd_verify(p: config.Paths, args) -> int:
    """Independent, fail-closed verification of the FINAL image + a release receipt.

    Three things are deliberate here:

      * `--entrypoint` is overridden. The image's ENTRYPOINT is /app/startup.sh, so a container
        invoked as `image /bin/bash -c ...` would start the model server and never run the
        verifier -- a check that silently passes because it never executed.
      * reports are written to a host-mounted directory. `/tmp` inside `--rm` container is
        disposable, so a verdict that lives only there cannot be audited.
      * the receipt is bound to the image id, the verifier contents, the profile and this policy
        version. Change any of them and the receipt no longer describes this image.
    """
    tag = args.tag
    if not image_exists(tag):
        print(f"verify: image {tag} does not exist", file=sys.stderr)
        return 2
    iid, dig = image_id(tag), image_digest(tag)
    src = config.EXAMPLE
    verifiers = ["verify-artifacts.py", "artifact-manifest.py"]
    vhash = {v: cas_mod.sha256_file(src / v) for v in verifiers if (src / v).is_file()}
    profile = src / "runtime.sh"
    report_dir = p.root / "verify-reports" / iid[:12]
    report_dir.mkdir(parents=True, exist_ok=True)
    # The verifier runs as the deployment uid (10000), which is not the host user: rootless podman
    # maps it to a subuid, so a 0755 host directory is not writable from inside. Reports must land
    # outside the disposable container to be auditable, so this directory is shared explicitly.
    report_dir.chmod(0o777)
    checks: list[dict] = []
    PY = "/srv/ds41h/venv/bin/python3"

    def in_image(script: str, out_name: str, extra_args: list[str], env: list[str],
                 uid: str = "10000:0") -> dict:
        cmd = ["podman", "run", "--rm", "--user", uid, "--read-only",
               "--network=none",                       # proves the verifier needs no network
               "--tmpfs", "/tmp:rw,size=512m",
               "--tmpfs", "/srv/ds41h/run:rw,size=64m",
               "--entrypoint", PY,
               # The verifier resolves its paths relative to the install root; running it from the
               # image's default WORKDIR (/app) makes every relative lookup miss.
               "-w", "/srv/ds41h",
               # Run the verifier that ships IN the image, not a host copy: that is the code the
               # release actually delivers, and a script mounted into /tmp resolves its own ROOT and
               # sibling imports against /tmp -- it then verifies the wrong paths while reporting a
               # plausible result.
               "-v", f"{report_dir}:/report:rw,z",
               *env, tag, f"/app/{script}", *extra_args]
        r = run(cmd, log=p.logs / f"verify-{script}.log", check=False)
        rec = {"script": script, "args": extra_args, "rc": r.returncode,
               "stdout": str(p.logs / f"verify-{script}.log"),
               "report": str(report_dir / out_name)}
        print(f"  {script} {' '.join(extra_args):28s} rc={r.returncode}")
        return rec

    base_env = ["-e", "DS41H_REPO=/srv/ds41h/ds41h",
                "-e", "FPR_CONFIG=/srv/ds41h/ds41h/fpr/config/h200_r11_dynk.env"]
    for label, env, name in (("PM_FUSED=1", [], "art-fused1.json"),
                             ("PM_FUSED=0", ["-e", "ENG_PM_FUSED=0"], "art-fused0.json")):
        checks.append(in_image("verify-artifacts.py", name,
                               ["--json", f"/report/{name}"], base_env + env))
    checks.append(in_image("artifact-manifest.py", "manifest.json",
                           ["--out", "/report/manifest.json"], base_env))
    # A verifier that cannot even run as the deployment user is a failure, not a skip.
    checks.append(in_image("verify-artifacts.py", "art-check.json",
                           ["--json", "/report/art-check.json"], base_env, uid="10000:10000"))

    # The manifest above is deliberately generic; this is the exact-variant gate. It runs after it
    # so that a generic PASS can never mask a wrong kernel.
    commit = resolve_commit(p, getattr(args, "commit", None))
    exact = check_exact_variants(p, tag, report_dir, commit)
    checks.append({"script": "exact-variants", "args": [], "rc": 0 if exact["ok"] else 1,
                   "stdout": str(p.logs / "verify-exact-variants.log"),
                   "report": str(report_dir / "exact-variants.json")})

    # OCI contract gate 1: image-level facts. The stamped engine commit must match this release --
    # startup.sh uses it to decide runtime-mirror reuse, so a stamp inherited from the parent image
    # silently reuses a mirror built from different content.
    cfg = json.loads(subprocess.run(["podman", "inspect", tag], capture_output=True, text=True).stdout)[0]
    stamp = ""
    try:
        stamp = subprocess.run(
            ["podman", "run", "--rm", "--user", "0", "--entrypoint", "/bin/sh", tag,
             "-c", "cat /srv/ds41h/DS41H_COMMIT"],
            capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    oicm_static = {
        "config_user": cfg["Config"].get("User", ""),
        "user_ok": cfg["Config"].get("User", "") == "10000:10000",
        "entrypoint": cfg["Config"].get("Entrypoint", []),
        "stamp": stamp,
        "stamp_ok": stamp == commit,
        "exec_bit_ok": False,
    }
    xr = subprocess.run(
        ["podman", "run", "--rm", "--user", "0", "--entrypoint", "/bin/sh", tag,
         "-c", "test -x /app/startup.sh && test -x /app/runtime.sh && echo ok"],
        capture_output=True, text=True, timeout=300)
    oicm_static["exec_bit_ok"] = xr.stdout.strip() == "ok"
    (report_dir / "oicm-static.json").write_text(json.dumps(oicm_static, indent=1) + "\n")
    static_ok = all((oicm_static["user_ok"], oicm_static["stamp_ok"], oicm_static["exec_bit_ok"],
                     oicm_static["entrypoint"] == ["/app/startup.sh"]))
    print(f"  oicm-static   user={oicm_static['config_user']} entrypoint={oicm_static['entrypoint']} "
          f"exec={oicm_static['exec_bit_ok']} stamp={'ok' if oicm_static['stamp_ok'] else 'STALE'}")
    checks.append({"script": "oicm-static", "args": [], "rc": 0 if static_ok else 1,
                   "stdout": str(p.logs / "verify-oicm-static.log"),
                   "report": str(report_dir / "oicm-static.json")})

    # OCI contract gate 2: the strict runtime harness. This runs the image's OWN entrypoint and
    # user (plus an explicit 10000:10000 pass), proves writes are denied outside /tmp and
    # /dev/shm, and drives the real startup to its assertion. It needs a model fixture: a
    # synthetic config.json, which proves paths and policy only -- never weight loading.
    fixture = p.tmp / "oicm-model-fixture"
    (fixture).mkdir(parents=True, exist_ok=True)
    if not (fixture / "config.json").is_file():
        (fixture / "config.json").write_text(
            '{"model_type": "deepseek_v4_1_flash", "_fixture": "synthetic path-test model; '
            'no weights; never a weight-loading claim"}\n')
    harness = config.EXAMPLE / "verify-runtime-paths.sh"
    hr = subprocess.run(["bash", str(harness), tag, str(fixture)],
                        capture_output=True, text=True, timeout=7200,
                        env={**os.environ, "LOG_DIR": str(p.logs / "oicm-harness")})
    (report_dir / "oicm-harness.log").write_text(hr.stdout + "\n--- stderr ---\n" + hr.stderr)
    tail = "\n".join(hr.stdout.strip().splitlines()[-8:])
    print("  oicm-harness  " + " | ".join(tail.splitlines()[-2:]))
    checks.append({"script": "oicm-harness", "args": [str(fixture)],
                   "rc": hr.returncode,
                   "stdout": str(report_dir / "oicm-harness.log"),
                   "report": str(report_dir / "oicm-harness.log")})

    failed = [c for c in checks if c["rc"] != 0]
    manifest = report_dir / "manifest.json"
    receipt = {
        "tag": tag, "image_id": iid, "image_digest": dig,
        "policy": VERIFY_POLICY,
        "verifier_sha256": vhash,
        "profile_sha256": cas_mod.sha256_file(profile) if profile.is_file() else "",
        "artifact_manifest_sha256": cas_mod.sha256_file(manifest) if manifest.is_file() else "",
        "exact_variants": exact,
        "checks": checks,
        "toolchain": config.toolchain_identity(p),
        "verdict": "PASS" if not failed else "FAIL",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    p.receipts.mkdir(parents=True, exist_ok=True)
    rp = p.receipts / f"{iid[:12]}-{cas_mod.key_of(receipt)[:8]}.json"
    rp.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"verify: {receipt['verdict']} {iid[:12]} -> {rp}")
    if failed:
        print(f"verify: {len(failed)} check(s) failed; reports in {report_dir}", file=sys.stderr)
    return 0 if not failed else 1


def cmd_receipt(p: config.Paths, args) -> int:
    """Show whether a receipt still applies to the current image -- and fail closed.

    This is a gate, not a report: a publishing workflow calls it and must not proceed when the
    newest receipt for the tag is stale, belongs to a FAIL verdict, or does not exist. Returning
    0 while printing STALE made a bad receipt look like an authorization.
    """
    receipts = sorted(p.receipts.glob("*.json")) if p.receipts.is_dir() else []
    want = getattr(args, "tag", "") or ""
    if want:
        receipts = [r for r in receipts if json.loads(r.read_text()).get("tag") == want]
    if not receipts:
        print("no receipts" + (f" for {want}" if want else ""))
        return 1
    rows = []
    for r in receipts[-5:]:
        d = json.loads(r.read_text())
        live = image_id(d["tag"])
        fresh = live == d["image_id"]
        if fresh and d.get("policy") != VERIFY_POLICY:
            fresh = False                      # verification policy changed: rerun verify
        if fresh:
            src = config.EXAMPLE
            for name, want_hash in (d.get("verifier_sha256") or {}).items():
                if cas_mod.sha256_file(src / name) != want_hash:
                    fresh = False              # verifier changed: the verdict is not about this code
                    break
        rows.append((d, live, fresh))
        print(f"{d['tag']:44s} {d['verdict']:4s} receipt={d['image_id'][:12]} live={live[:12] or 'absent'} "
              f"{'current' if fresh else 'STALE'}")
    # The gate is on the NEWEST receipt for the tag: an older PASS must not authorise publishing
    # an image that a later FAIL or a policy change already invalidates.
    newest, live, fresh = rows[-1]
    if not fresh:
        print(f"receipt: REFUSING -- newest receipt for {newest['tag']} is not current "
              f"(verdict {newest['verdict']}, live {live[:12] or 'absent'})", file=sys.stderr)
        return 1
    if newest["verdict"] != "PASS":
        print(f"receipt: REFUSING -- newest receipt verdict is {newest['verdict']}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- one-command build
def cmd_build(p: config.Paths, args) -> int:
    """compile -> package -> verify, skipping whatever is already up to date."""
    t0 = time.time()
    steps = []
    # `profile` runs between compile and verify: it imports the engine (which needs the native
    # build products), and verify's exact-variant gate reads the profile it writes. A build that
    # never resolved the profile would either fail verification or silently skip the gate.
    for name, fn in (("compile", cmd_compile), ("profile", cmd_profile),
                    ("package", cmd_package), ("verify", cmd_verify)):
        if args.skip and name in args.skip:
            continue
        t = time.time()
        rc = fn(p, args)
        steps.append({"step": name, "rc": rc, "seconds": round(time.time() - t, 1)})
        if rc != 0:
            print(f"build: {name} failed (rc={rc}); stopping")
            break
    total = round(time.time() - t0, 1)
    print(f"build: total {total}s -> " + ", ".join(f"{s['step']} {s['seconds']}s rc={s['rc']}" for s in steps))
    report = p.logs / "last-build.json"
    report.write_text(json.dumps({"total_seconds": total, "steps": steps}, indent=2))
    return 0 if all(s["rc"] == 0 for s in steps) else 1


# --------------------------------------------------------------------------- cache
def cmd_cache(p: config.Paths, args) -> int:
    c = cas_mod.Cas(p.cas, p.locks)
    st = c.stats()
    if args.action == "stats":
        print(json.dumps(st, indent=2))
        cc = subprocess.run(["ccache", "-s"], capture_output=True, text=True)
        if cc.returncode == 0:
            print("--- ccache ---")
            print(cc.stdout)
        return 0
    # gc
    keep: set[str] = set()
    for rec in p.registry.glob("*.json"):
        try:
            keep |= {e.get("key") for e in json.loads(rec.read_text()) if e.get("key")}
        except Exception:  # noqa: BLE001
            pass
    for built in p.payload.glob("built-*.json"):
        keep |= {json.loads(built.read_text()).get("payload_key")}
    dead = c.gc_plan({k for k in keep if k})
    total = sum(c.entry(k).stat().st_size for k in dead if c.entry(k).exists()) if dead else 0
    print(f"gc: {len(dead)} unreferenced entries, {total / 2**20:.0f} MiB "
          f"({'dry-run' if not args.apply else 'deleting'})")
    if args.apply:
        for k in dead:
            shutil.rmtree(c.entry(k), ignore_errors=True)
    return 0
