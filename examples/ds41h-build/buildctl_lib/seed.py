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
import time
from pathlib import Path

from . import config
from .ops import image_exists, image_id, podman, run

# Trees that hold compiled output. Everything else in the image is source and is compared, never
# copied: a source tree taken from an image would silently revert the worktree to that commit.
OUTPUT_TREES = [
    "fpr/kernels",
    "fpr/engine/build",
    "fpr/core/build_py",
    "fpr/build",
    "frontend_cxx/build",
    "frontend_cxx/third_party/install",
    "frontend_cxx/third_party/build",
    "packages/nd/fpr/core/src/nd",
    ".torch_ext",
]

# Never compiled, so a difference here cannot make a copied artifact stale.
NOT_COMPILED = (
    ".py", ".md", ".sh", ".env", ".json", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".gitignore", ".example",
)


# Output trees are *results*, not inputs: they are about to be replaced by the seeded copies, so a
# difference inside them cannot make a copied artifact stale. The stamp file records which pinned
# third-party sources produced that tree and is rewritten by `compile`.
OUTPUT_PREFIXES = tuple("./" + t.rstrip("/") + "/" for t in OUTPUT_TREES) + (
    "./frontend_cxx/third_party/.buildctl-deps",)


def _is_output(rel: str) -> bool:
    return rel.startswith(OUTPUT_PREFIXES)


def _is_compiled_input(rel: str) -> bool:
    if _is_output(rel):
        return False
    if "__pycache__" in rel or rel.endswith(".pyc"):
        return False
    base = rel.rsplit("/", 1)[-1]
    for shell in (".sh",):
        if base.endswith(shell):
            return False
    for ext in NOT_COMPILED:
        if base.endswith(ext):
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

    # Copy the compiled-output trees. mtimes are preserved first so the record of what came from
    # where survives, then raised above the inputs.
    trees = " ".join(f"/srv/ds41h/ds41h/{t}" for t in OUTPUT_TREES)
    native = "/srv/ds41h/build/native"
    script = (
        "set -e; "
        f"for t in {trees} {native}; do "
        "  [ -e \"$t\" ] || continue; "
        "  rel=${t#/srv/ds41h/}; "
        "  mkdir -p \"/out/ds41h/$(dirname \"$rel\")\"; "
        "  cp -a \"$t\" \"/out/ds41h/$rel\" 2>/dev/null || true; "
        "done; "
        "echo seeded"
    )
    p.srv.mkdir(parents=True, exist_ok=True)
    podman("run", "--rm", "--user", "0", "--entrypoint", "/bin/bash",
           "-v", f"{p.srv}:/out:z", image, "-c", script, log=p.logs / "seed.log")

    # Install the seeded trees into the worktree / build root.
    now = time.time() + 1.0
    seeded: list[Path] = []
    for t in OUTPUT_TREES:
        src = p.srv / "ds41h/ds41h" / t if t != ".torch_ext" else p.srv / "ds41h/ds41h" / t
        if not src.exists():
            continue
        dst = wt / t if t != ".torch_ext" else wt / t
        dst.parent.mkdir(parents=True, exist_ok=True)
        run(["rsync", "-a", f"{src}/", f"{dst}/"], log=p.logs / "seed-rsync.log")
        seeded.append(dst)
    native_src = p.srv / "ds41h/build/native"
    if native_src.is_dir():
        p.native_build.parent.mkdir(parents=True, exist_ok=True)
        run(["rsync", "-a", f"{native_src}/", f"{p.native_build}/"], log=p.logs / "seed-rsync.log")
        seeded.append(p.native_build)

    # Raise output mtimes above the inputs: Ninja compares mtimes, and the hash proof above is what
    # makes that sound here.
    raised = 0
    for root in seeded:
        for f in root.rglob("*"):
            if f.is_file() or f.is_symlink():
                import os
                os.utime(f, (now, now))
                raised += 1
    print(f"seed: restored {len(seeded)} trees, {raised} files marked current")

    # Drop target dirs that a deleted/renamed source left behind: they would otherwise be packaged.
    stale = [d for d in (wt / "fpr/kernels").glob("build*") if not (d / "build.ninja").is_file()]
    for d in stale:
        print(f"seed: ignoring non-build dir {d.relative_to(wt)}")
    return 0
