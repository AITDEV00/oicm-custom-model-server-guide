#!/usr/bin/env python3
"""Apply small exact-text R12 patch recipes during an image build.

The upstream source stays pinned. New code belongs in the recipes, not the
read-only installed checkout at runtime. A missing or repeated match fails.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_checked(path: Path, before: str, after: str, expected: int = 1,
                    marker: str = "r12-patch-v1") -> str:
    """Apply an exact patch only when the upstream pin has the expected text."""
    text = path.read_text()
    if marker in text:
        return marker
    count = text.count(before)
    if count != expected:
        raise ValueError(f"{path}: expected {expected} upstream matches, found {count}")
    after = f"# BEGIN {marker}\n" + after + f"\n# END {marker}"
    path.write_text(text.replace(before, after))
    compile(text.replace(before, after), str(path), "exec")
    print(f"overlay patch: {path}: {marker}")
    return marker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--before-file", type=Path, required=True)
    ap.add_argument("--after-file", type=Path, required=True)
    ap.add_argument("--expected", type=int, default=1)
    ap.add_argument("--marker", default="r12-patch-v1")
    a = ap.parse_args()
    replace_checked(a.path, a.before_file.read_text(), a.after_file.read_text(),
                    a.expected, a.marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
