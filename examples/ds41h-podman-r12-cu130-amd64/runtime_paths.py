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
    """Create, lock and remove exactly what a JIT loader needs in `path`.

    Raises OSError with the real errno when the directory cannot accept a write.
    """
    path.mkdir(parents=True, exist_ok=True)
    lock = path / "lock"          # PyTorch's FileBaton uses this exact name
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(handle)
    lock.unlink()


def inside(path: Path, root: Path) -> bool:
    """True when `path` is `root` or is below it."""
    return path == root or root in path.parents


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
    forbid = [Path(p) for p in args.forbid if p]
    manifest = Path(args.manifest)

    if not manifest.is_file():
        print(f"FATAL: {manifest} is missing; the image carries no prebuilt build "
              f"directories, so the engine would compile all extensions at the first "
              f"GPU start", file=sys.stderr)
        return 1

    # Targets are the manifest's own values plus the runtime directories this
    # harness writes. Nothing is named after an extension.
    targets = manifest_targets(manifest)
    targets += [("runtime-dir", Path(p)) for p in args.writable if p]

    errors, checked, relative = [], [], []
    seen = set()
    for source, path in targets:
        if (source, str(path)) in seen:
            continue
        seen.add((source, str(path)))
        if not path.is_absolute():
            # The release resolves a relative name (e.g. C1M_BUILD=build_srv)
            # against its own directory, which is inside the writable tree, so
            # there is nothing to create or check here.
            relative.append(f"{source}={path}")
            continue
        blocked = next((root for root in forbid if inside(path, root)), None)
        if blocked is not None:
            errors.append(f"{source}={path} is inside the read-only root {blocked}")
            continue
        try:
            probe(path)
        except OSError as exc:
            errors.append(f"{source}={path} is not writable: {exc}")
            continue
        checked.append(f"{source}={path}")

    print(f"runtime_paths: uid={os.getuid()} targets={len(checked) + len(errors) + len(relative)} "
          f"writable={len(checked)} relative={len(relative)} failures={len(errors)}")
    for line in checked:
        print(f"  OK   {line}")
    for line in relative:
        print(f"  REL  {line} (inside the writable tree)")
    for error in errors:
        print(f"  FAIL {error}")

    if errors:
        print("FATAL: a build or cache directory is not writable. The engine would "
              "fail with OSError [Errno 30] after the weight conversion, or fall "
              "back to a stock kernel.", file=sys.stderr)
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
    p_assert.add_argument("--writable", action="append", default=[], metavar="PATH",
                          help="runtime directory that must be writable (repeatable)")
    p_assert.add_argument("--forbid", action="append", default=[], metavar="PATH",
                          help="read-only root no target may live in (repeatable)")
    p_assert.set_defaults(func=cmd_assert)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
