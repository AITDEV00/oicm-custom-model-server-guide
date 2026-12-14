#!/usr/bin/env python3
"""Compile-and-import test for both live routed-MoE kernel consumers.

Run inside the serving image after /srv/ds41h/.../kernels/moe_route.cu has
been restored. Runtime args select a writable /tmp runtime tree. This is an
extension loader gate, not an inference or numerical-correctness certificate.
A GPU is not needed for the JIT compilation on the H200/CUDA-13 toolchain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Set this to the exact bytes upstream restores in e251a4f (their source has
# only an FPR_PURE_CABI guard around the original R6 host bindings).
SOURCE_SHA256 = "edb7fe2ead84e5c04f456fed2b7f7bf5b085d2dedaec850a91045e7e10b24384"


def check_source(root: Path, require_upstream_bytes: bool) -> None:
    text = (root / "ds41h/kernels/moe_route.cu").read_text()
    for include in ('#include "common.cuh"', '#include "host.cuh"'):
        assert include in text, f"missing include: {include}"
    for symbol in (
        "ds41h_moe_topk", "ds41h_moe_permute", "ds41h_act_quant",
        "ds41h_act_quant_perm", "ds41h_act_perm16", "ds41h_h_quant",
        "ds41h_moe_combine",
    ):
        assert f"void {symbol}(" in text, f"production binding missing: {symbol}"
    if require_upstream_bytes:
        digest = hashlib.sha256(
            (root / "ds41h/kernels/moe_route.cu").read_bytes()).hexdigest()
        assert digest == SOURCE_SHA256, (digest, SOURCE_SHA256)


def load_one(tree: Path, key: str) -> None:
    """Use the two actual upstream loaders, in separate fresh interpreters."""
    if key == "mpf_pm_fused":
        # No moe_prefill/__init__.py is required: py>=3.3 namespace import
        # uses fpr as its parent, and is exactly what the deployed Engine
        # reaches through fpr/plugin.py.
        from fpr.kernels.moe_prefill import pm_fused
        # Match Engine.prod_moe()'s production variant environment and package
        # namespace explicitly; inherited PYTHONPATH must not be the gate.
        os.environ.setdefault("DS41H_MOE_DEC", "1")
        os.environ.setdefault("DS41H_MOE_DEC_CFG", "0x55")
        import ds41h
        deploy = str(tree / "ds41h")
        if deploy not in ds41h.__path__:
            ds41h.__path__.append(deploy)
        from ds41h import moe
        module = pm_fused.Fused(moe).e
    elif key == "eng_ds41h_moe":
        # production_moe_ext.py's imports are also reached via packages when
        # Engine runs; keep that exact parent path and module qualification.
        from fpr.engine import prod_moe_ext
        module = prod_moe_ext.ext()
    else:
        raise ValueError(f"moe-loader spell: unknown target: {key}")
    artifact = Path(module.__file__).resolve()
    assert artifact.suffix == ".so", artifact
    assert artifact.is_file(), artifact
    assert artifact.stat().st_size > 50_000, artifact.stat().st_size
    assert f"{tree}/" in str(artifact), artifact
    print("PROVEN_MoE_LOAD " + json.dumps({
        "target": key, "artifact": str(artifact),
        "bytes": artifact.stat().st_size,
    }), flush=True)


def build(tree: Path) -> list[dict[str, object]]:
    results = []
    for key, relative in (
        ("mpf_pm_fused", "fpr/kernels/moe_prefill/build/mpf_pm_fused"),
        ("eng_ds41h_moe", "fpr/engine/build/eng_ds41h_moe"),
    ):
        output = tree / relative
        # Must actually compile: PyTorch reusing an existing binary is not
        # evidence for source-chain completeness.
        shutil.rmtree(output, ignore_errors=True)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--tree", str(tree), "--only", key],
            check=True,
        )
        artifacts = sorted(output.glob(f"*{key}*.so"))
        assert artifacts, f"no freshly built .so for {key}: {list(output.glob('*'))}"
        results.append({"target": key, "artifact": str(artifacts[0].resolve())})
    report = tree.parent / "test-moe-loaders.json"
    report.write_text(json.dumps(results, indent=2))
    print("ALL_MoE_LOADERS_PASS " + json.dumps(results), flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", type=Path, default=Path("/tmp/ds41h/tree/ds41h"))
    parser.add_argument("--source-tree", type=Path, default=Path("/srv/ds41h/ds41h"))
    parser.add_argument("--no-compile", action="store_true",
                        help="only validate provenance + host bind source; no object build")
    parser.add_argument("--only", choices=("mpf_pm_fused", "eng_ds41h_moe"))
    args = parser.parse_args()
    if args.no_compile:
        check_source(args.source_tree.resolve(), require_upstream_bytes=True)
        print("source restoration: exact upstream SHA-256 and production bindings PASS")
        return 0
    root = args.tree.resolve()
    os.environ["PHYS_ROOT"] = str(root / "fpr")
    os.environ["DS41H_DEPLOY"] = str(root)
    os.environ["DS41H_RUNTIME_TREE"] = str(root.parent)
    os.environ["DS41H_BUILD_VERBOSE"] = "1"
    sys.path.insert(0, str(root))
    check_source(root, require_upstream_bytes=True)
    if args.only:
        load_one(root, args.only)
        return 0
    build(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
