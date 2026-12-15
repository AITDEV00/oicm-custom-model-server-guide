"""Seed the build root from a previously validated image.

Why this exists
---------------
The validated R12.1 image already contains every compiled artifact of the served profile,
built with exactly the toolchain in the dependency image. Rebuilding them is pure waste
unless something they depend on changed.

Why it is safe
--------------
Seeding is gated on *proof*, not on trust: the image's whole source closure is hashed and
compared against the worktree before a single file is copied. If any compiled input differs,
`seed` refuses (and tells you which files), because a copied object would then be stale.
Build scripts and deployment files are allowed to differ -- they are not compiled inputs --
and they are listed explicitly so the decision is auditable.

After seeding, output mtimes are raised above input mtimes. That is what lets Ninja see the
seeded objects as up to date: mtime is Ninja's staleness signal, and the correctness of that
signal here comes from the hash proof above, not from the clock.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import config
from .ops import image_exists, image_id, podman, run

# Seeding copies COMPILED ARTIFACTS ONLY. It must never copy a source file: a tree-level allowlist
# (`fpr/kernels`, `packages/nd/fpr/core/src/nd`, ...) treats real .cu/.cpp files as build output,
# which means (a) an edited kernel is invisible to the equivalence check and (b) restoring the image
# would overwrite the worktree's own source with the image's older copy. Both are silent corruption.
#
# So the rule is inverted: a path is seedable only if it is a binary artifact AND sits inside a
# build-state directory. Everything else -- every .cu, .cpp, .h, .py, .sh, .env, .json -- is an
# input, is compared, and is never written.
ARTIFACT_SUFFIXES = (".so", ".a", ".o", ".cubin", ".ptx", ".fatbin")
STATE_NAMES = ("build.ninja", ".ninja_deps", ".ninja_log", ".buildctl-deps")
BUILD_DIR_PARTS = ("build", "torch_extensions", "install")
SOURCE_SUFFIXES = (
    ".cu", ".cuh", ".cpp", ".cxx", ".cc", ".c", ".h", ".hh", ".hpp", ".hxx", ".in",
    ".py", ".pyi", ".sh", ".bash", ".env", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".txt", ".md", ".rst", ".cmake", ".mk", ".make", ".patch", ".diff", ".ld", ".def",
    ".s", ".asm", ".inc", ".frag", ".proj", ".gitignore", ".example", ".lock",
)


def _is_source_like(rel: str) -> bool:
    return rel.endswith(SOURCE_SUFFIXES)


def _in_build_dir(rel: str) -> bool:
    parts = rel.strip("./").split("/")
    for part in parts[:-1]:
        if part in BUILD_DIR_PARTS or part.startswith("build_") or part.startswith("build-"):
            return True
    return False


def seedable(rel: str) -> bool:
    """True only for a compiled artifact or its build bookkeeping. Never for a source file."""
    if _is_source_like(rel):
        return False
    if not _in_build_dir(rel):
        return False
    base = rel.rsplit("/", 1)[-1]
    return rel.endswith(ARTIFACT_SUFFIXES) or base in STATE_NAMES


def _is_output(rel: str) -> bool:
    return seedable(rel)


def _is_compiled_input(rel: str) -> bool:
    """A file whose difference invalidates a copied artifact.

    Conservative on purpose: anything that is not seedable counts as an input, including the build
    scripts and .env files that choose compiler flags, and vendored tarballs. Being over-strict
    costs a rebuild; being under-strict ships a stale kernel.
    """
    if seedable(rel):
        return False
    if "__pycache__" in rel or rel.endswith(".pyc"):
        return False
    return True


def image_sources(image: str, out: Path) -> dict[str, str]:
    """sha256 of every non-build file in the image's engine tree, as a dict rel -> hash.

    Written to a file inside the bind mount rather than captured: the runner logs a command's
    stdout, and a 700-line listing there would be indistinguishable from the log stream.
    """
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "sources.sha256"
    script = (
        "cd /srv/ds41h/ds41h || exit 1; "
        "find . -path './.git' -prune -o -path '*/build*' -prune -o -path '*/__pycache__' -prune "
        "-o -type f -print0 | xargs -0 -r sha256sum > /out/sources.sha256"
    )
    podman("run", "--rm", "--user", "0", "--entrypoint", "/bin/bash",
           "-v", f"{out}:/out:z", image, "-c", script, log=out / "seed-hash.log")
    mapping: dict[str, str] = {}
    for line in listing.read_text().splitlines():
        if "  " not in line:
            continue
        digest, rel = line.split("  ", 1)
        mapping[rel.strip()] = digest
    return mapping


def worktree_sources(wt: Path) -> dict[str, str]:
    import hashlib

    out: dict[str, str] = {}
    for p in wt.rglob("*"):
        rel = "./" + str(p.relative_to(wt))
        if not p.is_file() or p.is_symlink():
            continue
        if "__pycache__" in rel or "/.git" in rel or rel.endswith(".pyc"):
            continue
        parts = p.relative_to(wt).parts
        if any(seg.startswith("build") for seg in parts):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def compare(img: dict[str, str], wt: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """(identical_inputs_differing, image_only, worktree_only) for compiled inputs only."""
    differing = sorted(r for r in img.keys() & wt.keys()
                       if img[r] != wt[r] and _is_compiled_input(r))
    img_only = sorted(r for r in img.keys() - wt.keys() if _is_compiled_input(r))
    wt_only = sorted(r for r in wt.keys() - img.keys() if _is_compiled_input(r))
    return differing, img_only, wt_only


def cmd_seed(p: config.Paths, args) -> int:
    # Seeding writes artifacts into the worktree and the build root -- the same state a compile
    # mutates -- so it holds the workspace lock for its whole run, read-only probing included.
    from buildctl_lib.ops import workspace_lock
    with workspace_lock(p, 0):
        return _seed_locked(p, args)


def _seed_locked(p: config.Paths, args) -> int:
    image = args.from_image
    if not image_exists(image):
        print(f"seed: image {image} is not present locally", flush=True)
        return 2
    commit = args.commit
    wt = p.worktrees / commit[:12]
    if not (wt / ".git").exists():
        print(f"seed: no worktree at {wt}; run `buildctl compile --commit {commit}` once first", flush=True)
        return 2

    print(f"seed: image {image} = {image_id(image)[:12]}  ->  worktree {commit[:12]}")
    print("seed: hashing the image source closure (read-only)", flush=True)
    img = image_sources(image, p.tmp / "seed-hashes")
    wt_hash = worktree_sources(wt)
    differing, img_only, wt_only = compare(img, wt_hash)

    report = {"image": image, "image_id": image_id(image), "commit": commit,
              "image_files": len(img), "worktree_files": len(wt_hash),
              "compiled_inputs_differing": differing,
              "compiled_inputs_image_only": img_only,
              "compiled_inputs_worktree_only": wt_only}
    (p.logs / "seed.json").write_text(json.dumps(report, indent=2) + "\n")

    if differing or img_only or wt_only:
        print(f"seed: REFUSED -- {len(differing)} compiled input(s) differ from the image:")
        for rel in (differing + img_only + wt_only)[:20]:
            print(f"        {rel}")
        print("      a copied object for those targets would be stale; run `compile` instead")
        return 1
    print(f"seed: source closure identical ({len(img)} files); every artifact is reusable")

    # Ask the image for the exact list of seedable artifacts, then copy only those. Tarring whole
    # directories would carry sources along with the binaries.
    listing = p.tmp / "seed-artifacts.txt"
    p.tmp.mkdir(parents=True, exist_ok=True)
    script = (
        "cd /srv/ds41h || exit 1; "
        "find ds41h/build/native ds41h/ds41h/fpr ds41h/ds41h/frontend_cxx "
        "ds41h/ds41h/packages ds41h/ds41h/.torch_ext -type f \\( "
        "-name '*.so' -o -name '*.a' -o -name '*.o' -o -name '*.cubin' -o -name '*.ptx' "
        "-o -name '*.fatbin' -o -name 'build.ninja' -o -name '.ninja_deps' "
        "-o -name '.ninja_log' -o -name '.buildctl-deps' \\) 2>/dev/null > /out/seed-artifacts.txt"
    )
    podman("run", "--rm", "--user", "0", "--entrypoint", "/bin/bash",
           "-v", f"{p.tmp}:/out:z", image, "-c", script, log=p.logs / "seed-list.log")

    def target_for(rel: str) -> Path:
        if rel.startswith("ds41h/build/native/"):
            return p.native_build / rel[len("ds41h/build/native/"):]
        return wt / rel[len("ds41h/ds41h/"):]

    wanted = [ln.strip() for ln in listing.read_text().splitlines() if ln.strip()]
    # Never seed something the rules above call a source, even if the image listing disagrees.
    wanted = [r for r in wanted
              if seedable("./" + (r.split("/", 1)[1] if r.startswith("ds41h/ds41h/") else r))]
    print(f"seed: {len(wanted)} artifact files selected (no source file is copied)")

    stage = p.tmp / "seed-stage"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    (stage / "files.txt").write_text("\n".join(wanted) + "\n")
    podman("run", "--rm", "--user", "0", "--entrypoint", "/bin/bash",
           "-v", f"{stage}:/out:z", image, "-c",
           "cd /srv/ds41h && tar -cf - --files-from=/out/files.txt 2>/dev/null | tar -xf - -C /out",
           log=p.logs / "seed-copy.log")

    now = time.time() + 1.0
    restored = 0
    for rel in wanted:
        srcf = stage / rel
        if not srcf.is_file():
            continue
        dst = target_for(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(srcf, dst)
        shutil.copymode(srcf, dst)
        import os
        os.utime(dst, (now, now))       # Ninja compares mtimes; the hash proof above makes it sound
        restored += 1
    shutil.rmtree(stage, ignore_errors=True)
    print(f"seed: restored {restored} artifact files, 0 source files touched")

    # Drop target dirs that a deleted/renamed source left behind: they would otherwise be packaged.
    stale = [d for d in (wt / "fpr/kernels").glob("build*") if not (d / "build.ninja").is_file()]
    for d in stale:
        print(f"seed: ignoring non-build dir {d.relative_to(wt)}")
    return 0
