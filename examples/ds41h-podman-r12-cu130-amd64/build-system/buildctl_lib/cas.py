"""Content-addressed store for compiled extension artifacts.

Key: a canonical descriptor of everything that can change the bytes of the .so --
source contents (including the headers they include), flags, module identity, toolchain
identity, architecture, ABI. Never the engine commit on its own: a logging-only commit must
not invalidate CUDA kernels, and a CUDA edit must invalidate exactly its dependents.

Guarantees:
  * publish is atomic (build aside, then rename); an interrupted compile cannot leave a valid
    looking entry behind;
  * retrieval re-verifies size and sha256 and quarantines a corrupt entry instead of using it;
  * concurrent builds take a per-key file lock, so two processes never write one key at once.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

CHUNK = 1 << 20


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def key_of(descriptor: dict) -> str:
    return hashlib.sha256(canonical(descriptor)).hexdigest()


class Cas:
    def __init__(self, root: Path, locks: Path):
        self.root = root
        self.locks = locks
        self.root.mkdir(parents=True, exist_ok=True)
        self.locks.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def entry(self, key: str) -> Path:
        return self.root / key[:2] / key

    @contextmanager
    def lock(self, key: str):
        p = self.locks / f"{key}.lock"
        fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    # ------------------------------------------------------------------ read
    def lookup(self, key: str, name: str, require_arch: str = "") -> Path | None:
        """The artifact path for `key`, or None. Corrupt or mismatched entries are quarantined."""
        meta_p = self.entry(key) / "meta.json"
        if not meta_p.is_file():
            return None
        try:
            meta = json.loads(meta_p.read_text())
        except Exception:  # noqa: BLE001
            self._quarantine(key, "unreadable meta.json")
            return None
        art = self.entry(key) / meta.get("artifact", "lib.so")
        if not art.is_file():
            self._quarantine(key, "artifact missing")
            return None
        if art.stat().st_size != meta.get("bytes"):
            self._quarantine(key, f"size {art.stat().st_size} != {meta.get('bytes')}")
            return None
        if sha256_file(art) != meta.get("sha256"):
            self._quarantine(key, "sha256 mismatch")
            return None
        if meta.get("module") != name:
            self._quarantine(key, f"module {meta.get('module')} != {name}")
            return None
        want = normalize_arch(require_arch)
        if want and meta.get("kind", "cuda") == "cuda":
            have = {normalize_arch(a) for a in meta.get("arches", [])}
            if have and want not in have:
                self._quarantine(key, f"device code {sorted(have)} lacks {want}")
                return None
            if not have:
                self._quarantine(key, "kind=cuda but no architecture marker found")
                return None
        return art

    # ------------------------------------------------------------------ write
    def publish(self, key: str, artifact: Path, meta_extra: dict) -> dict:
        """Copy `artifact` into the store under `key` atomically and return its metadata."""
        with self.lock(key):
            dest_dir = self.entry(key)
            if (dest_dir / "meta.json").is_file():
                return json.loads((dest_dir / "meta.json").read_text())
            tmp = dest_dir.with_name(f".{key}.tmp{os.getpid()}")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            lib = tmp / "lib.so"
            shutil.copy2(artifact, lib)
            arches = arch_markers(lib)
            meta = {
                "key": key,
                "artifact": "lib.so",
                "source_artifact": str(artifact),
                "bytes": lib.stat().st_size,
                "sha256": sha256_file(lib),
                "arches": arches,
                # A CPU-only extension (a pybind module with no device code) legitimately carries
                # no sm_ marker; requiring one would make it permanently uncacheable.
                "kind": "cuda" if arches else "cpu",
                "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **meta_extra,
            }
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dest_dir)
            return meta

    def _quarantine(self, key: str, why: str) -> None:
        src = self.entry(key)
        if not src.exists():
            return
        q = self.root / "quarantine" / key
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(q, ignore_errors=True)
        try:
            os.replace(src, q)
        except OSError:
            shutil.rmtree(src, ignore_errors=True)
        (self.root / "quarantine" / f"{key}.reason").write_text(why + "\n")

    # ------------------------------------------------------------------ stats / gc
    def stats(self) -> dict:
        entries, total = 0, 0
        for meta_p in self.root.glob("*/*/meta.json"):
            entries += 1
            try:
                total += json.loads(meta_p.read_text()).get("bytes", 0)
            except Exception:  # noqa: BLE001
                pass
        return {"entries": entries, "bytes": total,
                "by_module": self._by_module()}

    def _by_module(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for meta_p in self.root.glob("*/*/meta.json"):
            try:
                m = json.loads(meta_p.read_text()).get("module", "?")
            except Exception:  # noqa: BLE001
                m = "?"
            out[m] = out.get(m, 0) + 1
        return dict(sorted(out.items()))

    def gc_plan(self, keep_keys: set[str]) -> list[str]:
        """Keys that are not referenced by any retained manifest (dry-run friendly)."""
        dead = []
        for meta_p in self.root.glob("*/*/meta.json"):
            k = meta_p.parent.name
            if k not in keep_keys:
                dead.append(k)
        return sorted(dead)


def normalize_arch(value: str) -> str:
    """One spelling for a CUDA architecture, in both directions.

    The arch list says `9.0a` (what TORCH_CUDA_ARCH_LIST and nvcc accept) while the fatbin says
    `sm_90a`. Comparing the two literally makes every CUDA artifact fail its architecture check and
    the store can then never serve a hit -- a cache that silently rebuilds everything.
    """
    v = (value or "").strip().lower().replace(" ", "")
    if not v:
        return ""
    if not v.startswith("sm_"):
        if "." in v:
            major, minor = v.split(".", 1)
            v = f"sm_{major}{minor}"
        else:
            v = "sm_" + v
    return v


def arch_markers(p: Path) -> list[str]:
    """CUDA architectures the fatbin advertises. readelf -A first, raw scan as a fallback."""
    import subprocess

    marks = ("sm_100", "sm_90a", "sm_90", "sm_80", "sm_75")
    try:
        out = subprocess.run(["readelf", "-A", str(p)], capture_output=True, text=True, timeout=120).stdout
        found = sorted({m for m in marks if m in out})
        if found:
            return found
    except Exception:  # noqa: BLE001
        pass
    raw = p.read_bytes()
    return sorted({m for m in marks if m.encode() in raw})
