#!/usr/bin/env python3
"""Regression tests for the seed gate.

The property under test is narrow and important: seeding may reuse a binary, and must never (a)
accept a binary whose sources changed, or (b) write a source file into the worktree. A tree-level
allowlist satisfies neither, because `fpr/kernels` and the ND tree contain real .cu/.cpp/.py files
next to their build directories.

Run: python3 tests/test_seed_gate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))

def _load_seed():
    """Import the real module. `buildctl_lib.ops` has no import-time side effects (it only shells
    out when a command runs), so no stubbing is needed -- and stubbing would test a fake."""
    sys.path.insert(0, str(PKG))
    from buildctl_lib import seed
    return seed


CLASSES = [
    # (path, seedable?, is_compiled_input?)
    ("./fpr/kernels/moe_prefill/pm_fused.cu", False, True),
    ("./fpr/kernels/moe_prefill/pm_fused.cpp", False, True),
    ("./fpr/kernels/agrs/agrs_pmws_cabi.py", False, True),
    ("./fpr/kernels/attn_dense/w8a16.cuh", False, True),
    ("./fpr/kernels/attn_dense/build_w8a16/w8a16.cuda.o", True, False),
    ("./fpr/kernels/attn_dense/build_w8a16/w8a16_ext.so", True, False),
    ("./fpr/kernels/attn_dense/build_w8a16/build.ninja", True, False),
    ("./fpr/kernels/attn_dense/build_w8a16/.ninja_deps", True, False),
    ("./fpr/build/torch_extensions/route2_ext/route2_ext.so", True, False),
    ("./packages/nd/fpr/core/src/nd/build/nd/fpr_nd.so", True, False),
    ("./packages/nd/fpr/core/src/nd/nd_cxx.py", False, True),
    ("./deploy/h200/native.env", False, True),
    ("./deploy/h200/prebuild_native.py", False, True),
    ("./frontend_cxx/third_party/install/lib/libzmq.a", True, False),
    ("./frontend_cxx/third_party/dl/zeromq-4.3.5.tar.gz", False, True),
    ("./fpr/core/src/p0/moe_decide.cpp", False, True),
]


def main() -> int:
    seed = _load_seed()
    fails = 0
    for rel, want_seedable, want_input in CLASSES:
        got_s = bool(seed.seedable(rel))
        got_i = bool(seed._is_compiled_input(rel))
        ok = (got_s == want_seedable) and (got_i == want_input)
        if not ok:
            fails += 1
            print(f"FAIL {rel}\n     seedable={got_s} want {want_seedable}; "
                  f"input={got_i} want {want_input}")
        else:
            print(f"ok   {rel:62s} seedable={got_s} input={got_i}")

    # The load-bearing assertion: every source extension inside a tree that used to be allowlisted
    # must be classified as an input and must never be seedable.
    trees = ("fpr/kernels/", "packages/nd/fpr/core/src/nd/", "fpr/engine/mixed_cxx/")
    srcs = [".cu", ".cpp", ".h", ".cuh", ".py", ".sh", ".env", ".json"]
    for t in trees:
        for ext in srcs:
            rel = f"./{t}example{ext}"
            if seed.seedable(rel) or not seed._is_compiled_input(rel):
                fails += 1
                print(f"FAIL source under {t} classified as artifact: {rel}")

    print(f"\n{'FAILURES: ' + str(fails) if fails else 'all checks passed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
