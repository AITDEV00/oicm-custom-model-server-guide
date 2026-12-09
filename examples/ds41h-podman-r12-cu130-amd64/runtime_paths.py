#!/usr/bin/env python3
"""Single owner of the OICM runtime path mapping for the ds41h serving image.

WHY THIS FILE EXISTS
--------------------
The container root filesystem is read-only (readOnlyRootFilesystem: true), so
/srv/ds41h can never be written at runtime. The release still compiles into
directories that live INSIDE that tree and records them in
fpr/build/prebuilt.env, which scripts/serve_fpr.sh sources AFTER
scripts/env.sh. PyTorch creates a `lock` file in the build directory before its
up-to-date check, so a read-only build directory fails with
OSError [Errno 30] even when a valid prebuilt .so is present.

Enumerating the writable directories individually does not work. The release
derives further build directories from PHYS_ROOT (which is the repository's
fpr/ directory) and from relative names such as C1M_BUILD, C1D3_BUILD and
MOE_X2_BUILD, so any list of names is incomplete by construction and drifts from
the code that actually writes. Instead this module maps the read-only roots that
can contain build output onto ONE writable copy under /tmp and rewrites every
absolute reference to them. A single prefix rule then covers every build
directory the release derives from those roots, including ones added later.

The interpreter, the venv and the pinned release sources are never written, so
they stay read-only and are NOT copied.

SUBCOMMANDS
-----------
  mirror   copy the writable-capable roots and remap the manifest inside the
           copy; prints shell assignments (and nothing else) on stdout, so the
           caller can `eval` them. Human-readable progress goes to stderr.
  assert   verify, before the long initialization, that every write target is
           writable and outside the read-only roots. Non-zero exit on failure.

Both subcommands are deterministic and side-effect free apart from the copy, the
manifest rewrite and the probe file they document.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

# Roots under the image home that the release may write build output into. Each
# is copied into the writable tree. Everything else under the image home
# (venv/, python/, the pinned commit metadata) is read-only by design.
MIRRORED_ROOTS = ("ds41h", "build")

# A remapped prefix must not run into a longer sibling name: /a/b/c must not
# rewrite the "/a/b/c2" of a different directory.
_NAME_END = r"(?![A-Za-z0-9_.-])"

# The file the release's engine/prebuild_ext.py generates. It is the manifest of
# the configurable build directories, which is why the writable check derives
# its targets from it instead of from a list of extension names.
MANIFEST_NAME = "prebuilt.env"

_EXPORT_RE = re.compile(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*?)\s*$")


def remap_pairs(image_root: Path, dest_root: Path) -> list[tuple[Path, Path]]:
    """(read-only prefix, writable prefix) pairs, longest read-only prefix first."""
    pairs = [(image_root / name, dest_root / name) for name in MIRRORED_ROOTS]
    return sorted(pairs, key=lambda pair: len(str(pair[0])), reverse=True)


def remap(text: str, pairs: list[tuple[Path, Path]]) -> str:
    """Replace every absolute reference to a read-only root with its copy."""
    for old, new in pairs:
        text = re.sub(re.escape(str(old)) + _NAME_END, str(new), text)
    return text


def mirror(image_root: Path, dest_root: Path, stamp: str) -> tuple[str, list[Path]]:
    """Materialise the writable tree, remapped. Returns (action, rewritten).

    The copy and the manifest rewrite are one operation on purpose: a tree that
    was copied but not remapped would read the read-only originals, which is the
    exact defect this module removes.

    `stamp` identifies the immutable release the copy was made from (the image's
    DS41H_COMMIT). A copy made from a different image is rebuilt, so a restart
    after an image change never runs against stale sources.
    """
    sentinel = dest_root / ".complete"
    if sentinel.is_file() and sentinel.read_text().strip() == stamp:
        return "reused", []
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True)
    for name in MIRRORED_ROOTS:
        source = image_root / name
        if not source.is_dir():
            raise SystemExit(f"mirror: {source} is not a directory")
        # symlinks=True keeps symbolic links as links; copy2 keeps mtime, mode
        # and the executable bit, which is what make/ninja/cmake compare.
        shutil.copytree(source, dest_root / name, symlinks=True)
    rewritten = rewrite_manifests(dest_root, remap_pairs(image_root, dest_root))
    sentinel.write_text(stamp + "\n")
    return "copied", rewritten


def rewrite_manifests(dest_root: Path, pairs: list[tuple[Path, Path]]) -> list[Path]:
    """Apply the prefix rule to every generated build-directory manifest."""
    rewritten = []
    for manifest in sorted(dest_root.rglob(MANIFEST_NAME), key=str):
        original = manifest.read_text()
        mapped = remap(original, pairs)
        if mapped != original:
            manifest.write_text(mapped)
            rewritten.append(manifest)
    return rewritten


def manifest_targets(manifest: Path) -> list[tuple[str, Path]]:
    """(variable, path) for every absolute path the manifest exports."""
    targets = []
    for line in manifest.read_text().splitlines():
        match = _EXPORT_RE.match(line)
        if match and match.group(2):
            targets.append((match.group(1), Path(match.group(2))))
    return targets


def probe(path: Path) -> None:
    """Prove a generated-write location accepts new files and subsequent reads.

    Never use the common name "lock": torch's FileBaton owns that name. A stale
    lock must not break the next startup, and deleting an active builder's lock
    can corrupt a compiled extension. Generate a separate temporary file instead.
    """
    if path.is_file():
        with open(path, "r+b"):
            pass
        return
    path.mkdir(parents=True, exist_ok=True)
    import tempfile
    probe_path, created = None, False
    try:
        fd, candidate = tempfile.mkstemp(prefix=".write-probe-", dir=path)
        probe_path, created = Path(candidate), True
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"oicm-write-probe\n")
        with probe_path.open("rb") as handle:
            if handle.read() != b"oicm-write-probe\n":
                raise OSError(f"read-back failed for {probe_path}")
    finally:
        if created and probe_path is not None:
            probe_path.unlink(missing_ok=True)


def inside(path: Path, root: Path) -> bool:
    """True when `path` is `root` or is below it."""
    return path == root or root in path.parents


# Environment variables that legitimately hold a path the runtime only READS.
# Everything else that holds an absolute path is treated as a write target and
# must pass the allow-list. This list is the only exemption, so a cache
# variable the release adds later fails the assertion instead of being
# silently accepted.
#
# Scope note: several of these (DS41H_REPO, PHYS_ROOT, NATIVE_ROOT) point into
# the WRITABLE mirror after startup.sh remaps them. They are read-only in the
# sense that no generated write targets them as an output directory; the
# extension BUILD roots under them are named by the manifest and checked
# separately. A variable is listed here only for its read use, never to dodge
# a write check: if a variable ever becomes a write target, remove it here and
# it will be checked like every other path.
READ_ONLY_ENV = frozenset({
    "VIRTUAL_ENV", "DS41H_REPO", "DS41H_IMAGE_HOME", "DS41H_REF", "PHYS_ROOT",
    "MODEL", "DS41H_MODEL_DIR", "MODEL_DOWNLOAD_FOLDER", "PVC_PATH", "BASE_PATH",
    # OICM owns the read-only checkpoint and its download delivery paths.
    "ENGRAM_MODEL", "HF_HOME", "MODEL_DOWNLOAD_PATH", "LORA_DOWNLOAD_PATH",
    "CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDACXX",
    "FRONTEND_BIN", "FE_WEBP_LIB_DIR", "FPR_CONFIG", "NATIVE_ROOT",
    "DS41H_DEPLOY", "DS41H_COMMIT", "NVIDIA_VISIBLE_DEVICES",
    # The platform mounts these files read-only for the container.
    "NODE_EXTRA_CA_CERTS", "PIP_CERT", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE",
    "PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH",
    # Shell and loader bookkeeping: never a cache the runtime writes into.
    "PWD", "OLDPWD", "_", "SHELL", "SHLVL", "HOME_IMAGE", "LD_PRELOAD",
})
# SITE_ENV is deliberately NOT here: startup.sh GENERATES /tmp/ds41h/site.env
# on every start, so it is a write target and must be checked like one.

# Variables that hold a LIST of paths; a single-element check would be wrong.
LIST_ENV = frozenset({"PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "PYTHONPATH",
                      "HF_HUB_CACHE", "NCCL_", "TORCH_CUDA_ARCH_LIST"})

# Suffixes that mark a variable as a location the runtime WRITES to. A new cache
# variable that does not match is still caught, because env_targets() treats
# every unlisted absolute path as a write target: the lists above are an
# allow-list of read-only inputs, not a deny-list of writable outputs.
WRITE_HINTS = ("DIR", "DIRS", "PATH", "ROOT", "HOME", "CACHE", "TMP")


def env_targets(env: dict[str, str]) -> list[tuple[str, Path]]:
    """(variable, path) for every environment value that names a write target.

    Classification is by exclusion: a variable is a write target unless it is a
    known read-only input or a path list. New cache variables are therefore
    checked automatically, which is what makes the assertion fail closed.

    Write-related RELATIVE names are included: the engine's builders resolve
    them against the current directory, so cmd_assert resolves and checks them
    the same way instead of skipping them.
    """
    targets = []
    for name, value in sorted(env.items()):
        if not value or name in READ_ONLY_ENV or name in LIST_ENV:
            continue
        if name.startswith("NVIDIA_"):
            continue
        if not value.startswith("/") and not _write_related(name):
            continue
        targets.append((name, Path(value)))
    return targets


def _write_related(name: str) -> bool:
    """True when a variable NAME marks a location the runtime writes to.

    C1M_BUILD=build_s8mc (a relative build name from the release's switch set)
    is the case that matters: it is a write target even though it is relative,
    because the builder resolves it against the release directory and writes
    the result there.
    """
    return name.endswith(("_BUILD", "_DIR", "_ROOT", "_CACHE", "_TMP", "_HOME"))


def read_env_file(path: Path) -> dict[str, str]:
    """Parse `NAME=VALUE` lines, as produced by `env` in the launch shell."""
    env = {}
    for line in path.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name and "/" not in name:
            env[name] = value
    return env


def classify(name: str, path: Path, allow: list[Path],
             allow_exact: list[tuple[str, Path]]) -> tuple[str, str]:
    """("OK"|"ENGRAM"|"FAIL", detail) for one write target."""
    if any(inside(path, root) for root in allow):
        return "OK", ""
    for exact_name, exact_path in allow_exact:
        if name == exact_name and inside(path, exact_path):
            return "ENGRAM", f"approved exception for {exact_name}"
    roots = ", ".join(str(root) for root in allow) or "none"
    return "FAIL", f"is outside the approved writable roots ({roots})"


def cmd_mirror(args: argparse.Namespace) -> int:
    image_root, dest_root = Path(args.image_root), Path(args.dest_root)
    stamp = Path(args.stamp_file).read_text().strip() if args.stamp_file else ""
    action, rewritten = mirror(image_root, dest_root, stamp)
    print(f"runtime_paths: {action} writable tree {dest_root} (stamp {stamp or 'none'}); "
          f"rewrote {len(rewritten)} manifest(s)", file=sys.stderr)
    for manifest in rewritten:
        print(f"runtime_paths:   {manifest}", file=sys.stderr)
    pairs = remap_pairs(image_root, dest_root)
    for assignment in args.emit:
        name, _, value = assignment.partition("=")
        # A caller-supplied value may already be remapped on a reuse path, and
        # remap() is idempotent, so this is safe to run unconditionally.
        print(f"{name}={shlex.quote(remap(value, pairs))}")
    return 0


def cmd_assert(args: argparse.Namespace) -> int:
    """Verify every write target. Fails closed: no target may be skipped.

    Targets come from
      * `--env-file`: the environment AFTER env.sh and prebuilt.env were sourced
        in the launch shell, which is the only set that describes what the
        engine and its children will actually use;
      * `--manifest`: every path the release's own build-directory list exports;
      * `--writable`: the directories this harness creates.
    A target passes only when it is inside an `--allow-root` (or is the exact
    Engram variable inside its `--allow-exact` root) AND accepts a real write.
    """
    allow = [Path(p) for p in args.allow_root if p]
    allow_exact = []
    for item in args.allow_exact:
        name, _, value = item.partition("=")
        allow_exact.append((name, Path(value)))

    if not allow:
        print("FATAL: --allow-root is empty; every target would be rejected",
              file=sys.stderr)
        return 1
    if not args.env_file:
        print("FATAL: --env-file is required; the effective environment is the only "
              "source that describes what the engine will use", file=sys.stderr)
        return 1
    env_file = Path(args.env_file)
    if not env_file.is_file():
        print(f"FATAL: the captured environment {env_file} is missing",
              file=sys.stderr)
        return 1

    manifest = Path(args.manifest)
    if not manifest.is_file():
        print(f"FATAL: {manifest} is missing; the image carries no prebuilt build "
              f"directories, so the engine would compile all extensions at the first "
              f"GPU start", file=sys.stderr)
        return 1

    # The manifest is required to have been remapped: a value still inside the
    # read-only image root is the defect itself, not a warning.
    targets = manifest_targets(manifest)
    targets += env_targets(read_env_file(env_file))
    targets += [("runtime-dir", Path(p)) for p in args.writable if p]

    errors, checked, exceptions, relative = [], [], [], []
    seen = set()
    for source, path in targets:
        if (source, str(path)) in seen:
            continue
        seen.add((source, str(path)))
        if not path.is_absolute():
            # A relative build name (C1M_BUILD=build_srv) resolves against the
            # release's own directory once the engine uses it, so resolve it
            # the same way here and check the RESULT. Logging it as a special
            # case would let a bad one through: the release directory is under
            # the allow-list, but a relative value with a .. escape is not.
            resolved = Path(os.path.abspath(str(path)))
            verdict, detail = classify(source, resolved, allow, allow_exact)
            if verdict == "FAIL":
                errors.append(f"{source}={path} -> {resolved} {detail}")
                continue
            try:
                probe(resolved)
            except OSError as exc:
                errors.append(f"{source}={path} -> {resolved} is not writable: {exc}")
                continue
            relative.append(f"{source}={path} -> {resolved} (resolved and checked)")
            continue
        verdict, detail = classify(source, path, allow, allow_exact)
        if verdict == "FAIL":
            errors.append(f"{source}={path} {detail}")
            continue
        try:
            probe(path)
        except OSError as exc:
            errors.append(f"{source}={path} is not writable: {exc}")
            continue
        if verdict == "ENGRAM":
            exceptions.append(f"{source}={path} ({detail})")
        else:
            checked.append(f"{source}={path}")

    print(f"runtime_paths: uid={os.getuid()} "
          f"targets={len(checked) + len(exceptions) + len(errors) + len(relative)} "
          f"writable={len(checked)} exceptions={len(exceptions)} "
          f"relative={len(relative)} failures={len(errors)}")
    for line in checked:
        print(f"  OK   {line}")
    for line in exceptions:
        print(f"  ENGRAM {line}")
    for line in relative:
        print(f"  REL  {line} (relative to the release directory)")
    for error in errors:
        print(f"  FAIL {error}")

    if errors:
        print("FATAL: a generated-write location is outside the approved writable "
              "roots or is not writable. The engine would fail with "
              "OSError [Errno 30] after the weight conversion, write into the "
              "read-only image, or fall back to a stock kernel.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_mirror = sub.add_parser("mirror", help="copy the roots and remap the manifest")
    p_mirror.add_argument("--image-root", required=True, help="read-only image home")
    p_mirror.add_argument("--dest-root", required=True, help="writable copy")
    p_mirror.add_argument("--stamp-file", default="", help="file naming the release")
    p_mirror.add_argument("--emit", action="append", default=[], metavar="NAME=VALUE",
                          help="environment value to remap and print (repeatable)")
    p_mirror.set_defaults(func=cmd_mirror)

    p_assert = sub.add_parser("assert", help="verify every write target")
    p_assert.add_argument("--manifest", required=True, help="prebuilt.env to read")
    p_assert.add_argument("--env-file", required=True,
                          help="captured effective environment (NAME=VALUE lines)")
    p_assert.add_argument("--allow-root", action="append", default=[], metavar="PATH",
                          help="approved writable root; a target outside every one "
                               "fails (repeatable)")
    p_assert.add_argument("--allow-exact", action="append", default=[],
                          metavar="NAME=PATH",
                          help="approved exception: this variable inside this root "
                               "(repeatable; used for the Engram /dev/shm tables)")
    p_assert.add_argument("--writable", action="append", default=[], metavar="PATH",
                          help="runtime directory that must be writable (repeatable)")
    p_assert.set_defaults(func=cmd_assert)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
