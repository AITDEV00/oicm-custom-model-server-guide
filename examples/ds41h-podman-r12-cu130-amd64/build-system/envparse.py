"""Read the shell assignments in deploy/h200/*.env the way bash would see them.

native.env's NATIVE_SW is ONE quoted value spanning ~40 continuation lines:

    NATIVE_SW="STATE_SLOTS=320 \
    FPR_SPEC_K=3 ...
    ENG_DG_FAST=1"

A line-oriented parser that only looks at the `NATIVE_SW=` line therefore sees
`STATE_SLOTS=320` and nothing else, which silently changes which artifacts a
verifier thinks are required. This module joins backslash continuations first, so
the quoted value is one logical line, then splits it into NAME=VALUE pairs.
"""
from __future__ import annotations

import re
from pathlib import Path

_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.M)


def _logical_lines(text: str) -> str:
    return text.replace("\\\n", "")


def assignments(path: Path) -> dict[str, str]:
    """NAME -> raw value (quotes stripped) for every top-level assignment in `path`."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for m in _ASSIGN.finditer(_logical_lines(path.read_text())):
        name, val = m.group(1), m.group(2).strip()
        if val.startswith('"'):
            end = val.find('"', 1)
            val = val[1:end] if end > 0 else val[1:]
        elif val.startswith("'"):
            end = val.find("'", 1)
            val = val[1:end] if end > 0 else val[1:]
        out[name] = val
    return out


def pairs(value: str) -> dict[str, str]:
    """`A=1 B=2` -> {'A': '1', 'B': '2'} (the shape of NATIVE_SW and FPR_FLAGS)."""
    out: dict[str, str] = {}
    for kv in value.split():
        if "=" in kv:
            k, v = kv.split("=", 1)
            out.setdefault(k, v)
    return out


_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_refs(mapping: dict[str, str], seed: dict[str, str] | None = None,
                passes: int = 6) -> dict[str, str]:
    """Resolve ${NAME} inside values against the mapping itself plus `seed`.

    The .env files are shell fragments: `PHYS_CXX_BUILD=${DS41H_BUILD}/b2a_r9` only becomes a real
    path after `source` expands it. A build that puts the literal string into sys.path cannot import
    the module it just built, so every effective-environment view must expand references the way bash
    does -- including forward references, which is why this iterates to a fixed point.
    """
    out = {**(seed or {}), **mapping}
    for _ in range(passes):
        changed = False
        for name, value in out.items():
            if isinstance(value, str) and "${" in value:
                new = _REF.sub(lambda m: out.get(m.group(1), m.group(0)), value)
                if new != value:
                    out[name] = new
                    changed = True
        if not changed:
            break
    return out


def expand(path: str) -> str:
    import os

    for var in ("DS41H_REPO", "DS41H_HOME", "DS41H_IMAGE_HOME"):
        val = os.environ.get(var)
        if val:
            path = path.replace("${%s}" % var, val)
    return os.path.expandvars(path)
