"""In-container compile driver. Runs inside the pinned builder image with the build root
bind-mounted, so every output path is the same absolute path the runtime image uses.

Phases are the real loaders, unchanged: `prebuild_ext`, `prebuild_native`, the production-MoE
extensions and the C1 fast path. The only difference from running the shell scripts is that
`torch.utils.cpp_extension.load` is wrapped (loader_shim) so each target is content-addressed
and an unchanged target never reaches Ninja.

Nothing here deletes a build directory. A stale directory is caught by the descriptor mismatch
and rebuilt in place; `--force-target` and `--clean-builddirs` exist for the deliberate cases.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

LOG = Path(os.environ.get("BUILDCTL_LOG_DIR", "/logs"))
CAS = Path(os.environ.get("BUILDCTL_CAS", "/cas"))
REPO = Path(os.environ.get("DS41H_REPO", "/srv/ds41h/ds41h"))
PHYS = REPO / "fpr"

PHASES = ["frontend", "xgr", "core", "nd", "ext", "native_ext", "moe", "c1"]


def install_shim(who: str, force: set[str] | None = None):
    """Install the CAS loader shim in this process (idempotent). Shards call this themselves."""
    shim = _mod("buildctl_lib.loader_shim")
    toolchain = json.loads((Path(os.environ.get("BUILDCTL_PKG", "/buildctl"))
                            / "lock/dependencies.lock.json").read_text())
    shim.install(CAS, CAS / "locks",
                 {"mount_root": "/srv", "toolchain": _toolchain_key(toolchain),
                  "require_arch": toolchain["build"]["cuda_arch"]},
                 LOG / f"cas-{who}.jsonl", set(force or ()))
    return shim


def clear_stale_batons(root: Path, only_if_locked: bool = True) -> list[str]:
    """Remove PyTorch JIT batons that cannot belong to a live build.

    `torch/utils/file_baton.py` is NOT an advisory lock. It creates the lock file with
    `os.open(path, O_CREAT | O_EXCL)` and `wait()` polls `os.path.exists`. Nothing holds an flock,
    so acquiring one proves nothing -- an earlier version of this function did exactly that and
    would happily delete the baton of a running build, letting two compilers into one directory.

    Correct liveness test: hold the workspace lock. Only one `compile` can hold it, so any baton
    present while we hold it is orphaned by construction. Without that lock this function refuses
    to touch anything, because it has no way to tell a stale baton from a live one.
    """
    held = os.environ.get("BUILDCTL_WORKSPACE_LOCK", "")
    if only_if_locked and not held:
        return []

    cleared: list[str] = []
    for lock in root.rglob("lock"):
        if not lock.is_file() or "/build" not in str(lock):
            continue
        # A PID file next to the baton, when a build wrote one, is authoritative.
        pid_file = lock.with_name("lock.pid")
        if pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)                    # raises if the process is gone
                continue                            # owner is alive: leave it alone
            except (OSError, ValueError):
                pass
        lock.unlink(missing_ok=True)
        cleared.append(str(lock))
    return cleared


def _env() -> dict[str, str]:
    """The serving environment, resolved exactly as runtime.sh does, plus build-only settings."""
    ep = _mod("envparse")
    a = ep.assignments(REPO / "deploy/h200/native.env")
    native_sw = ep.pairs(a.get("NATIVE_SW", ""))
    cfg = ep.expand(a.get("FPR_CONFIG", "").replace("${DS41H_REPO}", str(REPO)))
    flags = ep.pairs(ep.assignments(Path(cfg)).get("FPR_FLAGS", "")) if cfg and Path(cfg).is_file() else {}
    seed = {"DS41H_HOME": str(REPO.parent), "DS41H_REPO": str(REPO),
            "DS41H_BUILD": str(REPO.parent / "build/native"), "DS41H_IMAGE_HOME": "/srv/ds41h",
            "IMAGE_HOME": "/srv/ds41h", "VIRTUAL_ENV": "/srv/ds41h/venv"}
    effective = ep.expand_refs({**flags, **native_sw}, seed)   # NATIVE_SW wins on a collision
    env = dict(os.environ)
    env.update(effective)
    env.update({
        "PHYS_ROOT": str(PHYS),
        "PHYS_ENGINE": env.get("FPR_ENGINE", "fpr"),
        "DS41H_DEPLOY": str(REPO),
        "PHYS_CXX_CORE_DIR": env.get("PHYS_CXX_CORE_DIR", str(REPO.parent / "build/native/b2a_r9")),
        "PHYS_CXX_CORE2B_DIR": env.get("PHYS_CXX_CORE2B_DIR", str(REPO.parent / "build/native/b2a_r9")),
        "PHYS_CXX_BUILD": env.get("PHYS_CXX_BUILD", str(REPO.parent / "build/native/b2a_r9")),
        "PHYS_CXX_SCHED_DIR": env.get("PHYS_CXX_SCHED_DIR", str(REPO.parent / "build/native/b2a_r9")),
        "CUDA_VISIBLE_DEVICES": "",
        "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST", "9.0a"),
        # /buildctl keeps the shard entry point importable in child processes; the engine paths are
        # what every loader expects.
        "PYTHONPATH": os.pathsep.join(
            [str(PHYS), str(REPO), str(REPO / "runtime"),
             os.environ.get("BUILDCTL_PKG", "/buildctl")]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MAX_JOBS": _jobs(),
        # A loader that passes no build_directory writes here; the runtime exports the same value.
        "TORCH_EXTENSIONS_DIR": env.get("TORCH_EXTENSIONS_DIR", str(PHYS / "build/torch_extensions")),
        # Compile as container root, which maps to the invoking host user. Without this, tar restores
        # the archive's uid/gid, so extracted third-party sources land owned by a subuid that the
        # host user cannot delete -- the next build then cannot replace the tree.
        "TAR_OPTIONS": "--no-same-owner --no-same-permissions",
        "DS41H_LOGS": str(LOG),
        "DS41H_RUN": os.environ.get("DS41H_RUN", "/tmp/ds41h-run"),
    })
    if Path("/usr/local/cuda/compat").is_dir():
        env["LD_LIBRARY_PATH"] = "/usr/local/cuda/compat" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if Path("/ccache").is_dir():
        env["CCACHE_DIR"] = "/ccache"
        env["CCACHE_COMPILERCHECK"] = "content"
    return env


def _mod(name: str):
    """Import a module from the wrapper's buildctl package (mounted read-only at /buildctl)."""
    p = os.environ.get("BUILDCTL_PKG", "/buildctl")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module(name)


def ensure_core_alias() -> None:
    """$DS41H_BUILD/b2a_r9 is the *served* name of the native core; the build writes b2a.

    native.env points PHYS_CXX_CORE_DIR/PHYS_CXX_BUILD at b2a_r9, and the Dockerfile creates
    b2a_r9 -> b2a once the core step has run. Without the alias the extension loaders cannot import
    fpr_kvtables and every later phase fails.
    """
    nb = Path(os.environ.get("DS41H_BUILD", "/srv/ds41h/build/native"))
    alias, real = nb / "b2a_r9", nb / "b2a"
    if alias.is_symlink() or alias.exists():
        return
    if real.is_dir():
        alias.symlink_to("b2a")


def _site_env(env: dict[str, str]) -> Path:
    p = Path(env["DS41H_RUN"]) / "site.env"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        f"export DS41H_HOME={REPO.parent}\n"
        f"export DS41H_REPO={REPO}\n"
        f"export DS41H_BUILD={REPO.parent / 'build/native'}\n"
        f"export VIRTUAL_ENV={os.environ.get('VIRTUAL_ENV', '/srv/ds41h/venv')}\n"
        f"export DS41H_LOGS={LOG}\n"
    )
    return p


# --------------------------------------------------------------------------- sharded drivers
# Peak resident memory of one CUDA compiler process on this code base (measured: ~2.6 GiB for the
# large mixed/MoE translation units). Rounded up, since an OOM kill is far more expensive than a
# slightly under-filled machine.
RSS_PER_JOB_GIB = 3.0


def _jobs() -> str:
    """MAX_JOBS for the serial drivers (build_native.sh, a single loader): the whole budget."""
    raw = os.environ.get("MAX_JOBS", "").strip()
    if raw and raw.isdigit() and int(raw) > 0:
        return raw
    return str(cpu_budget())


def cpu_budget(jobs: int | None = None) -> int:
    """How many compiler processes we are allowed to run at once.

    Bounded by the cores this container can see, and by memory: one NVCC process on a large
    translation unit peaks around 2.5-3 GiB, so the budget is the smaller of the two. The limit is
    taken from the cgroup when present, since nproc inside a container reports the host CPUs.
    """
    import math

    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for cg in ("/sys/fs/cgroup/cpu.max",):
        try:
            quota, period = Path(cg).read_text().split()
            if quota != "max":
                n = min(n, max(1, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    if jobs:
        return max(1, min(jobs, n))
    # MemAvailable, not MemFree: on a build host most of RAM is page cache and is instantly
    # reclaimable, so MemFree reports a few GiB while the machine can actually run a dozen NVCC
    # processes. Using MemFree here silently pins the whole build to one job.
    avail = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 2**20
                break
    except OSError:
        pass
    if avail is None:
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        except (ValueError, OSError):
            avail = 8.0
    by_mem = max(1, int(avail // RSS_PER_JOB_GIB))
    return max(1, min(n, by_mem))


def shard_targets(targets: list[str], budget: int, min_per_build: int = 2) -> list[list[str]]:
    """Split targets into concurrent groups whose in-target parallelism still fits the budget.

    A group runs one driver process, so MAX_JOBS inside it is budget/groups. Fewer, larger groups
    keep Ninja's own parallelism useful; more, smaller groups win when each target is a single TU.
    """
    n_groups = max(1, min(len(targets), max(1, budget // max(1, min_per_build))))
    groups: list[list[str]] = [[] for _ in range(n_groups)]
    for i, t in enumerate(targets):
        groups[i % n_groups].append(t)
    return [g for g in groups if g]


def run_shards(kind: str, groups: list[list[str]], budget: int, env: dict[str, str],
               log_stem: str) -> tuple[int, list[dict]]:
    import subprocess

    per = max(1, budget // max(1, len(groups)))
    procs = []
    for i, g in enumerate(groups):
        e = {**env, "BUILDCTL_SHARD_JOBS": str(per)}
        logf = (LOG / f"{log_stem}-{i}.log").open("w")
        cmd = [sys.executable, "-m", "buildctl_lib.ext_shard", kind, *g]
        procs.append((subprocess.Popen(cmd, env=e, cwd=str(PHYS), stdout=logf, stderr=subprocess.STDOUT),
                      logf, g))
    results = []
    for proc, logf, g in procs:
        rc = proc.wait()
        logf.close()
        results.append({"targets": g, "rc": rc})
    # One aggregated log, so a failing shard is findable without opening eight files.
    with (LOG / f"{log_stem}.log").open("w") as out:
        for i in range(len(groups)):
            out.write(f"\n===== shard {i} =====\n")
            out.write((LOG / f"{log_stem}-{i}.log").read_text(errors="replace"))
    bad = [r for r in results if r["rc"]]
    return (1 if bad else 0), results


def ext_target_names() -> list[str]:
    """The target names prebuild_ext would build, in load order (asked of the driver itself)."""
    import subprocess

    # The flags are not optional: `--async` and `--moe-x2` *add* targets, so listing without them
    # silently omits two of them from the shard plan and they are never built.
    out = subprocess.run([sys.executable, str(PHYS / "engine/prebuild_ext.py"),
                          "--list", "--async", "--moe-x2"],
                         capture_output=True, text=True, cwd=str(PHYS), timeout=600)
    # The listing is "<name> <destination>". The destination is usually an absolute path, but a
    # target whose artifact is only knowable after it is loaded prints a six-word placeholder
    # (`moe_x2  (derived from the loaded module)`). An exact `len(parts) == 2` test therefore dropped
    # exactly that target: it never entered the plan, was never built, and every shard still
    # reported success. So the test is `>= 2` on the NAME shape; the driver also logs informational
    # lines ("kv_manager: ...") to the same stream, and those carry a trailing colon.
    names = []
    for ln in out.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0].replace("_", "").isalnum() and not parts[0].endswith(":"):
            names.append(parts[0])
    return names


# Targets that cannot build by construction, with the evidence. The task allows an exclusion only
# for an individually proven obsolete target; each entry states what proves it.
OBSOLETE_TARGETS = {
    "c1d": "c1d.ext() defaults to kernels/c1mega/c1mega.cu, the pre-R10 path; upstream R7 moved it to "
           "kernels/c1mega/srv8m/c1mega.cu and nothing recreates the old one. The served C1 drafter "
           "is selected by ENG_HSDT=c1d=<kind> and resolved through c1d3.KINDS3, not through this "
           "target. The validated R12.1 image contains no c1d_ext*.so: it never built here either.",
    "c1d_base": "same stale default source as c1d; builds into the c1d_c1d_base directory that the "
                "validated image also leaves empty.",
}


def native_target_names() -> list[str]:
    """The target names prebuild_native builds, read from its table with the parser, not a regex.

    The table mixes two shapes -- `("name", lambda: ...)` and `("name", some_builder)` -- and a
    regex that matches only the first silently omits targets: with a pattern tuned for the lambda
    form, 5 of 42 targets (the head_* family) never entered the shard plan and were never built,
    while every shard reported success. Parsing the tuple list structurally cannot drift like that.
    """
    import ast

    tree = ast.parse((REPO / "deploy/h200/prebuild_native.py").read_text())
    names: list[str] | None = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "T" for t in node.targets):
            continue
        names = [elt.elts[0].value for elt in node.value.elts
                 if isinstance(elt, ast.Tuple) and len(elt.elts) == 2
                 and isinstance(elt.elts[0], ast.Constant) and isinstance(elt.elts[0].value, str)]
    if not names:
        raise SystemExit("native_ext: could not read the target table from prebuild_native.py")
    return [n for n in names if n not in OBSOLETE_TARGETS]


# The image has two CMake installs: the apt one (/usr/bin/cmake 3.28.3) that the Dockerfile used
# for the frontend's third-party libs, and a pip one inside the venv (4.4.4) installed later by a
# Python dependency. /srv/ds41h/venv/bin is first on PATH, so `cmake` resolves to 4.4.4 and the
# frontend configure fails: libzmq's CMakeLists requires <3.5, which CMake 4 refuses.
OS_PATH = "/usr/local/bin:/usr/bin:/bin"
VENV_PATH = "/srv/ds41h/venv/bin:" + OS_PATH


def _ext_env(env: dict[str, str]) -> dict[str, str]:
    """The extension-build environment, exactly as build_native.sh's `ext` step composes it.

    Two details are load-bearing and not obvious from the flags:
      * cwd is $R/fpr (the loaders resolve source paths relative to it);
      * W8A16_DEFS is exported as PREBUILD_W8A16_DEFS and *unset* in the child. prebuild_ext treats
        a still-exported W8A16_DEFS as a stale environment and refuses to build, because the variant
        set must come from its own table, not from the serving env.
    """
    out = {**env, "PREBUILD_W8A16_DEFS": env.get("W8A16_DEFS", "")}
    out.pop("W8A16_DEFS", None)
    return out


# --------------------------------------------------------------------------- phases
def phase_native(name: str, env: dict[str, str]) -> dict:
    """frontend / xgr / core / nd: the engine's own ninja-driven build (already incremental)."""
    import subprocess

    site = _site_env(env)
    cmd = ["bash", str(REPO / "deploy/h200/build_native.sh")]
    log = LOG / f"phase-{name}.log"
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.run(cmd, env={**env, "STEPS": name, "SITE_ENV": str(site),
                                      "MAX_JOBS": env["MAX_JOBS"]},
                            stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
    return {"phase": name, "rc": rc, "seconds": round(time.time() - t0, 1), "log": str(log)}


def phase_frontend(env: dict[str, str]) -> dict:
    """frontend_cxx: third-party libs, then the binary -- with the image's OS CMake pinned.

    build_native.sh sources scripts/env.sh, which prepends $VIRTUAL_ENV/bin to PATH. The image has
    two CMake installs: /usr/bin/cmake 3.28.3 (apt, used by the Dockerfile when the frontend was
    built, before the venv existed) and /srv/ds41h/venv/bin/cmake 4.4.4 (pulled in later by a Python
    dependency). CMake 4 removed compatibility with cmake_minimum_required(<3.5), which libzmq 4.3.5
    uses, so with the venv first the configure aborts. Resetting PATH after env.sh reproduces the
    toolchain that produced the validated image.
    """
    import subprocess

    # The third-party step untars and rebuilds from scratch (~3 min). Skip it when the installed
    # tree came from the dependency image and the pinned sources are unchanged: the installed tree
    # is the output, so its stamp is the pinned-input digest.
    tp = REPO / "frontend_cxx/third_party"
    stamp = tp / ".buildctl-deps"
    lock = json.loads((Path(os.environ.get("BUILDCTL_PKG", "/buildctl"))
                       / "lock/dependencies.lock.json").read_text())
    want = hashlib.sha256(json.dumps(lock["third_party"]["files"], sort_keys=True).encode()).hexdigest()
    have = stamp.read_text().strip() if stamp.is_file() else ""
    if (tp / "install/lib/libzmq.a").is_file() and have == want:
        build_third = f'echo "# third-party: reused installed tree (stamp {want[:12]})"'
    else:
        build_third = (
            '( cd frontend_cxx && bash third_party/build.sh ) > "$DS41H_LOGS/build_fe_third_party.log" 2>&1 || '
            '{ echo "FAILED: frontend third-party (log $DS41H_LOGS/build_fe_third_party.log)"; exit 1; }; '
            f'echo {want} > {stamp}')
    steps = (
        'source scripts/env.sh >/dev/null 2>&1 || true; '
        f'export PATH={OS_PATH}; '
        'echo "# cmake=$(command -v cmake) $(cmake --version | head -1)"; '
        + build_third + '; '
        '( cd frontend_cxx && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFE_WITH_TLS=ON && '
        'cmake --build build -j "$MAX_JOBS" ) > "$DS41H_LOGS/build_fe.log" 2>&1 || '
        '{ echo "FAILED: frontend (log $DS41H_LOGS/build_fe.log)"; exit 1; }; '
        'ls -la frontend_cxx/build/frontend_cxx'
    )
    log = LOG / "phase-frontend.log"
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.run(["bash", "-c", steps], env=env, stdout=f, stderr=subprocess.STDOUT,
                            cwd=str(REPO)).returncode
    return {"phase": "frontend", "rc": rc, "seconds": round(time.time() - t0, 1), "log": str(log)}


def phase_xgr(env: dict[str, str]) -> dict:
    """xgrammar as a static library -- skipped when nothing it depends on moved.

    `build_native.sh` recompiles all 28 .cc files on every invocation and re-runs `ar`: it keeps no
    dependency state, so ~60 s is spent per build regardless of what changed. The inputs are the
    cloned v0.2.8 tree plus the compiler identity, so a digest of both is a complete staleness test
    -- the output is a single archive.
    """
    nb = Path(env.get("DS41H_BUILD", "/srv/ds41h/build/native"))
    xgr = Path(env.get("XGR_SRC", str(nb / "xgrammar-0.2.8")))
    lib, stamp = nb / "xgr/libxgrammar.a", nb / "xgr/.src-stamp"
    t0 = time.time()
    log = LOG / "phase-xgr.log"

    digest = ""
    if xgr.is_dir():
        h = hashlib.sha256()
        for f in sorted(xgr.rglob("*.cc")) + sorted(xgr.rglob("*.h")):
            if "tvm_ffi" in str(f):
                continue
            h.update(str(f.relative_to(xgr)).encode())
            h.update(f.read_bytes())
        h.update(env.get("CXX", "g++").encode())
        digest = h.hexdigest()

    if lib.is_file() and digest and stamp.is_file() and stamp.read_text().strip() == digest:
        with log.open("w") as f:
            f.write(f"# xgrammar: reused {lib.name} (sources unchanged, stamp {digest[:12]})\n")
        return {"phase": "xgr", "rc": 0, "seconds": round(time.time() - t0, 1), "log": str(log),
                "reused": True}

    r = phase_native("xgr", env)
    if r["rc"] == 0 and digest:
        stamp.write_text(digest + "\n")
    r["reused"] = False
    return r


def _aggregate_cas(who: str) -> None:
    """Fold every CAS record of this run into the one stream `package`/`plan` read.

    Merged rather than replaced per phase: the registry is what `plan` reasons about, and a phase
    that overwrote the previous phase's records would make targets look dirty that are not. One
    record per module is kept -- the last one, which describes the live artifact.
    """
    dst = LOG / "cas.jsonl"
    latest: dict[str, dict] = {}
    order: list[str] = []
    for f in sorted(LOG.glob("cas-*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            mod = rec.get("module") or ""
            if mod not in latest:
                order.append(mod)
            latest[mod] = rec
    if not order:
        return
    with dst.open("w") as out:
        for mod in order:
            out.write(json.dumps(latest[mod]) + "\n")


def phase_ext(env: dict[str, str]) -> dict:
    """engine/prebuild_ext.py, sharded across processes so the cores are not idle."""
    env = _ext_env(env)
    os.environ.update(env)
    os.environ.pop("W8A16_DEFS", None)
    t0 = time.time()
    budget = cpu_budget(int(os.environ.get("BUILDCTL_CPU_BUDGET", "0")) or None)
    # A failed enumeration is a failure, not a cue to run something unenumerated. The serial
    # fallback used to absorb this; it builds the same table in the end, but with no per-target
    # record to reconcile against, so a silent omission would stay invisible.
    names = ext_target_names()
    if not names:
        print("ext: REFUSING -- target enumeration returned nothing", flush=True)
        return {"phase": "ext", "rc": 3, "seconds": round(time.time() - t0, 1),
                "log": str(LOG / "phase-ext.log"), "targets": []}
    groups = shard_targets(names, budget)
    print(f"ext: {len(names)} targets in {len(groups)} shards, cpu budget {budget}", flush=True)
    # Guard against the listing and the build disagreeing: the reference profile builds 32 targets
    # (30 unconditional + `mpf_pm_fused`/`mpf_pm_swiglu` from --async/--moe-x2). A plan smaller than
    # the table would leave artifacts missing while every shard reports success.
    expected = int(os.environ.get("BUILDCTL_EXPECT_EXT", "0") or 0)
    if expected and len(names) != expected:
        print(f"ext: REFUSING -- plan has {len(names)} targets, profile requires {expected}",
              flush=True)
        return {"phase": "ext", "rc": 3, "seconds": round(time.time() - t0, 1),
                "log": str(LOG / "phase-ext.log"), "targets": names}
    rc, results = run_shards("ext", groups, budget, env, "phase-ext")
    _aggregate_cas("ext")
    # Reconcile the plan against the build record: every scheduled target must have printed a
    # result line ("ok" or an error). A shard exits 0 when its own targets succeed, but a target
    # that never ran at all leaves no line and no failure -- that is exactly how moe_x2 went
    # missing while every phase reported success.
    done = _parse_target_results(LOG / "phase-ext.log")
    missing = sorted(set(names) - set(done))
    failed = sorted(n for n, ok in done.items() if not ok)
    if missing or failed:
        print(f"ext: REFUSING -- {len(missing)} never ran: {missing}; "
              f"{len(failed)} failed: {failed}", flush=True)
        rc = rc or 3
    return {"phase": "ext", "rc": rc, "seconds": round(time.time() - t0, 1),
            "log": str(LOG / "phase-ext.log"), "shards": results, "budget": budget,
            "planned": names, "completed": sorted(done), "failed": failed, "never_ran": missing}


_RESULT_LINE = None


def _parse_target_results(log_path) -> dict[str, bool]:
    """`prebuild_ext: <name>  <seconds> s  ok|error...` -> {name: ok}.

    Built from the driver's own result line rather than the shard bookkeeping: the shard records
    that the process exited, the result line records that the target actually produced (or
    reported) its artifact.
    """
    import re as _re

    global _RESULT_LINE
    if _RESULT_LINE is None:
        _RESULT_LINE = _re.compile(r"^prebuild_ext:\s+(\S+)\s+\S+\s+s\s+(.*)$", _re.M)
    out: dict[str, bool] = {}
    try:
        text = Path(log_path).read_text(errors="replace")
    except OSError:
        return out
    for m in _RESULT_LINE.finditer(text):
        out[m.group(1)] = m.group(2).strip() == "ok"
    return out


def _phase_ext_serial(env: dict[str, str], t0: float) -> dict:
    import contextlib

    log = LOG / "phase-ext.log"
    cwd = os.getcwd()
    os.chdir(PHYS)
    try:
        with log.open("w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            mod = importlib.import_module("engine.prebuild_ext")
            argv = sys.argv
            sys.argv = ["prebuild_ext.py", "--async", "--moe-x2"]
            try:
                rc = mod.main()
            finally:
                sys.argv = argv
    finally:
        os.chdir(cwd)
    return {"phase": "ext", "rc": rc, "seconds": round(time.time() - t0, 1), "log": str(log)}


def phase_native_ext(env: dict[str, str]) -> dict:
    """deploy/h200/prebuild_native.py, sharded. Its target table is the authority on names."""
    env = _ext_env(env)
    os.environ.update(env)
    os.environ.pop("W8A16_DEFS", None)
    t0 = time.time()
    budget = cpu_budget(int(os.environ.get("BUILDCTL_CPU_BUDGET", "0")) or None)
    names = native_target_names()
    groups = shard_targets(names, budget, min_per_build=1)
    print(f"native_ext: {len(names)} targets in {len(groups)} shards, cpu budget {budget} "
          f"(excluded as proven obsolete: {', '.join(sorted(OBSOLETE_TARGETS))})", flush=True)
    rc, results = run_shards("native", groups, budget, env, "phase-native_ext")
    _aggregate_cas("native")
    return {"phase": "native_ext", "rc": rc, "seconds": round(time.time() - t0, 1),
            "log": str(LOG / "phase-native_ext.log"), "shards": results, "budget": budget}


def phase_moe(env: dict[str, str]) -> dict:
    """The production-MoE family, as prebuild-fused.sh builds it -- without deleting anything.

    Each module is asked for its own artifact path. The `build()` wrappers of this family return
    None (they exist for `python -m` use), so the path has to come from `ext()`; assuming
    `build().__file__` fails on the first one.
    """
    env = _ext_env(env)
    os.environ.update(env)
    os.environ.pop("W8A16_DEFS", None)
    for p in (str(PHYS), str(PHYS / "kernels"), str(PHYS / "kernels/moe_prefill"),
              str(PHYS / "kernels/agrs"), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)
    t0 = time.time()
    log = LOG / "phase-moe.log"
    import contextlib

    out: dict[str, str] = {}
    cwd = os.getcwd()
    os.chdir(PHYS)
    try:
        with log.open("w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            from moe_prefill import pm_fused
            out["mpf_pm_fused"] = pm_fused.ext().__file__
            out["mpf_pm_swiglu"] = pm_fused.swiglu_ext().__file__
            import agrs_pm
            out["agrs_pm_rs"] = agrs_pm.ext().__file__
            import agrs_pmws
            out["agrs_pm_rs_ws"] = agrs_pmws.ext().__file__
            import agrs_pmws_cabi
            out["agrs_pmws_c"] = agrs_pmws_cabi.ext().__file__
            from fpr.engine import prod_moe_ext
            out["eng_ds41h_moe"] = prod_moe_ext.ext().__file__
    finally:
        os.chdir(cwd)
    missing = [k for k, v in out.items() if not v or not Path(v).is_file()]
    if missing:
        raise SystemExit(f"moe: these modules reported no artifact on disk: {missing}")
    return {"phase": "moe", "rc": 0, "seconds": round(time.time() - t0, 1), "log": str(log),
            "artifacts": out}


def phase_c1(env: dict[str, str]) -> dict:
    """Both C1 verifiers and both served drafters, derived from the switches (never hardcoded)."""
    os.environ.update(env)
    for p in (str(PHYS), str(PHYS / "kernels"), str(PHYS / "kernels/c1mega/srv8m"),
              str(PHYS / "kernels/hsdtail")):
        if p not in sys.path:
            sys.path.insert(0, p)
    t0 = time.time()
    log = LOG / "phase-c1.log"
    import contextlib

    arts: list[dict] = []
    with log.open("w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        import c1mega_eng as CM
        narrow = CM.ext(os.environ.get("C1M_SRC"), os.environ.get("C1M_BUILD"))
        arts.append({"name": "c1mega_narrow", "source": os.environ.get("C1M_SRC", "c1mega.cu"),
                     "artifact": narrow.__file__})
        if os.environ.get("C1M_WIDE_SRC"):
            wide = CM.ext(os.environ["C1M_WIDE_SRC"], os.environ.get("C1M_WIDE_BUILD"))
            arts.append({"name": "c1mega_wide", "source": os.environ["C1M_WIDE_SRC"], "artifact": wide.__file__})
        import c1d3 as D3

        def c1d_kind_of(spec: str):
            for item in spec.replace("+", ",").split(","):
                item = item.strip()
                if item.startswith("c1d="):
                    return item.split("=", 1)[1]
            return None

        kinds = [("c1d_main", c1d_kind_of(os.environ.get("ENG_HSDT", "")))]
        lane = os.environ.get("HSDT_LANE_C1D", "").strip()
        if lane and lane != kinds[0][1]:
            kinds.append(("c1d_lane", lane))
        for name, kind in kinds:
            if not kind:
                continue
            if kind not in D3.KINDS3:
                raise SystemExit(f"c1 phase: {name} kind {kind!r} not in c1d3.KINDS3")
            arts.append({"name": name, "source": os.path.basename(D3.KINDS3[kind][0]),
                         "artifact": D3.ext3(D3.KINDS3[kind][0]).__file__})
        (PHYS / "build").mkdir(parents=True, exist_ok=True)
        (PHYS / "build/c1_artifacts.json").write_text(json.dumps(arts, indent=2))
    return {"phase": "c1", "rc": 0, "seconds": round(time.time() - t0, 1), "log": str(log), "artifacts": arts}


# --------------------------------------------------------------------------- driver
def main(argv: list[str]) -> int:
    only = [a for a in argv if not a.startswith("-")]
    # The CLI forwards this as an environment variable (it cannot add argv to `python -m`), so both
    # spellings are accepted; only the environment form is used in practice.
    force = [t for t in os.environ.get("FORCE_TARGETS", "").split(",") if t.strip()]
    for a in argv:
        if a.startswith("--force-target="):
            force += a.split("=", 1)[1].split(",")
    force = [t.strip() for t in force if t.strip()]
    phases = only or PHASES
    LOG.mkdir(parents=True, exist_ok=True)

    env = _env()
    os.environ.update(env)
    if env.get("CCACHE_DIR"):
        os.environ["CCACHE_DIR"] = env["CCACHE_DIR"]
        os.environ["CCACHE_COMPILERCHECK"] = "content"

    shim = install_shim("compile", force)

    ensure_core_alias()
    stale = clear_stale_batons(REPO)
    if stale:
        print(f"compile: released {len(stale)} stale JIT baton(s): "
              + ", ".join(Path(x).parent.name for x in stale), flush=True)
    tools = _probe_tools(env)
    results = []
    for name in phases:
        print(f"=== phase {name} ===", flush=True)
        try:
            if name == "frontend":
                r = phase_frontend(env)
            elif name == "xgr":
                r = phase_xgr(env)
            elif name in ("core", "nd"):
                r = phase_native(name, env)
            elif name == "ext":
                r = phase_ext(env)
            elif name == "native_ext":
                r = phase_native_ext(env)
            elif name == "moe":
                r = phase_moe(env)
            elif name == "c1":
                r = phase_c1(env)
            else:
                r = {"phase": name, "rc": 2, "error": "unknown phase"}
        except Exception:  # noqa: BLE001
            r = {"phase": name, "rc": 1, "error": traceback.format_exc()}
        results.append(r)
        if name == "core":
            ensure_core_alias()
        print(json.dumps(r), flush=True)
        if r.get("rc"):
            break

    summary = {"phases": results, "tools": tools, "excluded": OBSOLETE_TARGETS, "shim": shim.stats(), "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (LOG / "compile-summary.json").write_text(json.dumps(summary, indent=2))
    return 0 if all(r.get("rc") == 0 for r in results) else 1


def _probe_tools(env: dict[str, str]) -> dict[str, str]:
    """Versions of the tools actually used, so a receipt can prove which toolchain compiled it."""
    import subprocess

    def first(cmd: list[str], path: str | None = None) -> str:
        try:
            e = {**env, "PATH": path} if path else env
            out = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=60).stdout
            return out.strip().splitlines()[0] if out.strip() else ""
        except Exception:  # noqa: BLE001
            return ""
    return {
        "cmake_frontend": first(["/usr/bin/cmake", "--version"]),
        "cmake_venv": first(["/srv/ds41h/venv/bin/cmake", "--version"]),
        "ninja": first(["/usr/bin/ninja", "--version"]),
        "gcc": first(["/usr/bin/gcc", "-dumpfullversion"]),
        "nvcc": _nvcc_release(),
        "ccache": first(["/usr/bin/ccache", "--version"]),
        "torch": first(["/srv/ds41h/venv/bin/python", "-c", "import torch;print(torch.__version__)"]),
    }


def _nvcc_release() -> str:
    import subprocess

    try:
        out = subprocess.run(["/usr/local/cuda/bin/nvcc", "--version"], capture_output=True,
                             text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ""
    for line in out.splitlines():
        if "release" in line:
            return line.split("release")[-1].strip().strip(",")
    return ""


def _toolchain_key(lock: dict) -> str:
    """Identity of everything that can change the bytes of an object file.

    The lock records what the environment is *supposed* to be; this hashes what it actually is.
    A builder image that drifted from the lock -- a patched nvcc, a newer ptxas, a different torch
    build -- would otherwise produce objects filed under the old key and served to the new one.
    """
    import hashlib
    import subprocess

    def probe(cmd: list[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return (r.stdout or r.stderr or "").strip().splitlines()[0][:200] if r.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    # The image id is authoritative: it pins the OS, CUDA toolkit, compilers and Python in one value.
    image_id = os.environ.get("BUILDCTL_BUILDER_ID", "")
    ident = {
        "builder_image": image_id,
        "lock_base_digest": lock["base_image"]["digest"],
        "cuda": lock["versions"]["cuda"],
        "nvcc": probe(["/usr/local/cuda/bin/nvcc", "--version"]),
        "ptxas": probe(["/usr/local/cuda/bin/ptxas", "--version"]),
        "torch": probe(["/srv/ds41h/venv/bin/python", "-c",
                        "import torch;print(torch.__version__, torch.version.cuda)"]),
        "python": probe(["/srv/ds41h/venv/bin/python", "-c",
                         "import sys;print(sys.version.split()[0])"]),
        "gcc": probe(["/usr/bin/gcc", "-dumpfullversion"]),
        "gxx": probe(["/usr/bin/g++", "-dumpfullversion"]),
        "ninja": probe(["/usr/bin/ninja", "--version"]),
        "arch": lock["build"]["cuda_arch"],
        "native_api": str(lock["build"]["native_api"]),
    }
    missing = [k for k, v in ident.items() if not v]
    if missing:
        raise SystemExit(f"toolchain key: cannot probe {missing} in the builder; refusing to "
                         "key artifacts on an unverified toolchain")
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
