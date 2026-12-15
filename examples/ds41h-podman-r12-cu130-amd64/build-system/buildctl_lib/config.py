"""buildctl configuration: paths, profile resolution, toolchain identity.

One rule drives every path in this package: the compiler container sees the build root
bind-mounted at /srv, so the absolute paths inside it are the ones the runtime image uses
(/srv/ds41h/ds41h, /srv/ds41h/venv, /srv/ds41h/build/native). Nothing has to be relocated
between compiling and packaging, which is what makes an artifact built here byte-identical to
one built inside a Dockerfile RUN.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent                     # <example>/build-system (the buildctl backend)
EXAMPLE = PKG.parent                  # the versioned ds41h example this backend serves

# The runtime contract. DO NOT change: the image, the launchers and the loaders all agree on
# these, and a compiled object placed anywhere else is invisible to the served process.
IMAGE_HOME = "/srv/ds41h"
IMAGE_REPO = "/srv/ds41h/ds41h"
IMAGE_VENV = "/srv/ds41h/venv"
IMAGE_BUILD = "/srv/ds41h/build/native"

DEFAULT_BUILD_ROOT = "~/ds41h-build"


def build_root() -> Path:
    return Path(os.environ.get("DS41H_BUILD_ROOT", DEFAULT_BUILD_ROOT)).expanduser().resolve()


def _vcs(repo: Path) -> dict[str, str]:
    """Commit and dirty state of a checkout, for provenance only (never a cache key alone)."""
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                                  timeout=60, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain") or ""}


@dataclass
class Paths:
    root: Path
    engine_repo: Path            # the fork clone (source of worktrees)
    wrapper_repo: Path

    @property
    def srv(self) -> Path: return self.root / "srv"
    @property
    def worktrees(self) -> Path: return self.root / "worktrees"
    @property
    def source(self) -> Path: return self.srv / "ds41h" / "ds41h"
    @property
    def venv(self) -> Path: return self.srv / "ds41h" / "venv"
    @property
    def native_build(self) -> Path: return self.srv / "ds41h" / "build" / "native"
    @property
    def deps(self) -> Path: return self.srv / "ds41h" / "deps"
    @property
    def tmp(self) -> Path: return self.root / "tmp"
    @property
    def logs(self) -> Path: return self.root / "logs"
    @property
    def cas(self) -> Path: return self.root / "cas"
    @property
    def payload(self) -> Path: return self.root / "payload"
    @property
    def receipts(self) -> Path: return self.root / "receipts"
    @property
    def ccache(self) -> Path: return self.root / "ccache"
    @property
    def registry(self) -> Path: return self.root / "registry"
    @property
    def locks(self) -> Path: return self.root / "locks"

    def ensure(self) -> None:
        for p in (self.srv, self.worktrees, self.logs, self.cas, self.payload, self.receipts,
                  self.ccache, self.registry, self.locks, self.tmp):
            p.mkdir(parents=True, exist_ok=True)


def default_paths() -> Paths:
    return Paths(root=build_root(),
                 engine_repo=Path(os.environ.get("DS41H_ENGINE_REPO", "~/ADEO/llm/ds41h")).expanduser(),
                 wrapper_repo=Path(os.environ.get("DS41H_WRAPPER_REPO", "~/ADEO/llm/oicm-custom-model-server-guide")).expanduser())


# --------------------------------------------------------------------------- profile
def load_envparse():
    sys.path.insert(0, str(PKG))
    import envparse  # noqa: F401  (sibling module, the multi-line NATIVE_SW reader)
    return envparse


def engine_deploy(p: Paths) -> Path:
    """Where the engine's deploy/ tree is: the build-root worktree when present, else the clone.

    `plan`/`compile` need the checked-out commit; `doctor` must work before anything is checked out,
    so it falls back to the source clone rather than reporting an empty profile.
    """
    for base in (p.source, p.engine_repo):
        d = base / "deploy" / "h200"
        if (d / "native.env").is_file():
            return d
    return p.source / "deploy" / "h200"


@dataclass
class Profile:
    """The resolved serving switch set: NATIVE_SW then FPR_FLAGS, an exported name winning.

    The archive recorded conflicting descriptions of this precedence; this class implements the
    one the launcher actually uses (runtime.sh exports NATIVE_SW, then serve_fpr.sh exports
    FPR_FLAGS without overriding an already-exported name) and test_buildctl.py pins it.
    """
    name: str
    native_sw: dict[str, str]
    fpr_flags: dict[str, str]
    fpr_config: str
    env_override: dict[str, str] = field(default_factory=dict)

    def get(self, key: str, default: str = "") -> str:
        if key in self.env_override:
            return self.env_override[key]
        if key in self.native_sw:
            return self.native_sw[key]
        return self.fpr_flags.get(key, default)

    def exported(self) -> dict[str, str]:
        out = dict(self.fpr_flags)
        out.update(self.native_sw)
        out.update(self.env_override)
        return out

    def key_switches(self) -> dict[str, str]:
        keys = ("ENG_PM_FUSED", "ENG_AGRS_WS", "ENG_AGRS_RSF", "ENG_MOE_X2", "ENG_MIXED_HEAD_KIND",
                "ENG_MIXED_HEAD_PRECAPTURE", "C1M_SRC", "C1M_BUILD", "C1M_WIDE_SRC", "C1M_WIDE_BUILD",
                "ENG_HSDT", "HSDT_LANE_C1D", "ENG_DG_FAST", "PHYS_CXX_NATIVE")
        return {k: self.get(k) for k in keys}


def resolve_profile(p: Paths, overrides: dict[str, str] | None = None) -> Profile:
    ep = load_envparse()
    envf = engine_deploy(p) / "native.env"
    a = ep.assignments(envf) if envf.is_file() else {}
    native_sw = ep.pairs(a.get("NATIVE_SW", ""))
    deploy = engine_deploy(p)
    repo_root = deploy.parent.parent           # the checkout this native.env belongs to
    cfg = ep.expand(a.get("FPR_CONFIG", "").replace("${DS41H_REPO}", str(repo_root)))
    flags: dict[str, str] = {}
    if cfg and Path(cfg).is_file():
        flags = ep.pairs(ep.assignments(Path(cfg)).get("FPR_FLAGS", ""))
    return Profile(name="h200-r12", native_sw=native_sw, fpr_flags=flags, fpr_config=cfg,
                   env_override=dict(overrides or {}))


# --------------------------------------------------------------------------- toolchain
def toolchain_identity(p: Paths) -> dict[str, str]:
    """What makes a compiled object reusable: base image digest, versions, compiler, arch.

    Read from the lock file when present (fast, and the authority); otherwise probed from the
    builder image. Never inferred from the engine commit.
    """
    lock = json.loads((PKG / "lock" / "dependencies.lock.json").read_text())
    return {
        "base_image": lock["base_image"]["digest"],
        "cuda": lock["versions"]["cuda"],
        "torch": lock["versions"]["torch"],
        "vllm": lock["versions"]["vllm"],
        "python": lock["versions"]["python"],
        "gcc": lock["versions"]["gcc"],
        "arch": lock["build"]["cuda_arch"],
        "native_api": str(lock["build"]["native_api"]),
    }


def toolchain_key(p: Paths) -> str:
    return hashlib.sha256(json.dumps(toolchain_identity(p), sort_keys=True).encode()).hexdigest()[:16]
