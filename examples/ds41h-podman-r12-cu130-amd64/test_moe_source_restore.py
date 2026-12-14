#!/usr/bin/env python3
"""Regression tests: R12's missing required MoE source cannot be hidden again.

Host-run tests; no GPU or H200 runtime is required. The real JIT compile/import
still runs in the image through verify-moe-sources.py.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = Path("/tmp/ds41h-upstream")


def read(command: list[str]) -> bytes:
    return subprocess.check_output(command)


def test_source_bytes_and_binding_compatibility() -> None:
    mine = (HERE / "patches/moe-source/moe_route.cu").read_bytes()
    if not (UPSTREAM / ".git").is_dir():
        raise SystemExit(f"source checkout not found: {UPSTREAM} (for reproducibility checks)")
    restored = read(["git", "-C", str(UPSTREAM), "show", "origin/pure-cxx:ds41h/kernels/moe_route.cu"])
    assert mine == restored, "recipe is not identical to upstream pure-cxx's restored CUDA file"
    # The prefill source and R6 route-boundary form are byte-identical; the
    # active source includes upstream's SMEM_DEVICE0 allocation like R12.
    before_tree = {f: read(["git", "-C", str(UPSTREAM), "show", f"R12:{f}"])
                   for f in (
                       "ds41h/kernels/moe_prefill.cu", "ds41h/kernels/common.cuh",
                       "ds41h/kernels/host.cuh", "ds41h/kernels/sm90.cuh",
                       "ds41h/cuext.py", "fpr/engine/prod_moe_ext.py",
                       "fpr/kernels/moe_prefill/pm_fused.py",
                       "fpr/kernels/moe_prefill/pm_fused.cu")}
    after_tree = {f: read(["git", "-C", str(UPSTREAM), "show", f"origin/pure-cxx:{f}"])
                  for f in before_tree}
    # Latest pure-cxx adds a pure-C++ opt-in guard to moe_prefill, just as it
    # does to moe_route. Prove that it changes nothing else in either file;
    # without FPR_PURE_CABI, both follow the original R12 host-binding branch.
    prefill_guard = b"#ifndef DS41H_DEVICE_ONLY\n// Route-side kernels"
    guarded = b"#if !defined(DS41H_DEVICE_ONLY) && !defined(FPR_PURE_CABI)\n// Route-side kernels"
    assert after_tree.pop("ds41h/kernels/moe_prefill.cu") == before_tree.pop(
        "ds41h/kernels/moe_prefill.cu").replace(prefill_guard, guarded, 1)
    assert before_tree == after_tree, "donor's R12 dependencies are not byte-compatible"
    # Not a placeholder: the real production host call family must survive.
    for token in (b"ds41h_moe_permute", b"ds41h_act_perm16", b"ds41h_h_quant",
                  b"ds41h_moe_combine", b"void ds41h_moe_topk"):
        assert token in mine, token
    with tempfile.TemporaryDirectory() as td:
        donor = Path(td) / "ds41h/kernels"
        donor.mkdir(parents=True)
        (donor / "moe_route.cu").write_bytes(mine)
        subprocess.run([sys.executable, str(HERE / "verify-moe-sources.py"), "--no-compile",
                        "--source-tree", td], check=True)
    print("PASS: exact upstream bytes, production host bindings and all R12 dependencies")


def test_missing_source_is_a_failure() -> None:
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "ds41h/kernels").mkdir(parents=True)
        proc = subprocess.run(
            [sys.executable, str(HERE / "verify-moe-sources.py"), "--no-compile", "--source-tree", td],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        assert proc.returncode != 0, "empty tree must NOT pass source verification"
        assert "moe_route.cu" in proc.stdout
        (Path(td) / "ds41h/kernels/moe_route.cu").write_text("/* placeholder */")
        proc = subprocess.run(
            [sys.executable, str(HERE / "verify-moe-sources.py"), "--no-compile", "--source-tree", td],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        assert proc.returncode != 0, "a placeholder file must NOT pass the source chain test"
        assert "include" in proc.stdout or "binding" in proc.stdout
    print("PASS: missing file and placeholder are hard failures")


def test_runtime_gpu_rendering_not_blanked() -> None:
    recipe_lines = (HERE / "Dockerfile.moe-source-fix").read_text().splitlines()
    for index, line in enumerate(recipe_lines):
        if not line.lstrip().startswith("ENV "):
            continue
        block = [line]
        # Inspect complete logical ENV instructions, not comments or a scoped
        # RUN export. No ENV may blank the process-level CUDA selector: the
        # NVIDIA renderer then deliberately consumes zero devices.
        while block[-1].rstrip().endswith("\\"):
            index += 1
            block.append(recipe_lines[index])
        rendered = "\n".join(block).replace("\\\n", " ")
        assert "CUDA_VISIBLE_DEVICES=" not in rendered
    assert any("export CUDA_VISIBLE_DEVICES=" in line for line in recipe_lines), \
        "CUDA isolation must remain scoped to the verification RUN"
    print("PASS: the serving image inherits GPU selection; empty CUDA filter is build-scoped only")


def test_switch_off_is_also_required() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("loader_gate", HERE / "verify-loaders.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    for mode, expected in (("1", "pmf"), ("0", "production_moe")):
        os.environ["NATIVE_SW"] = f"ENG_PM_FUSED={mode} ENG_MIXED_CXX_PIECES=bd,router,moe"
        required = dict(module.required_engine_loaders())
        assert expected in required, f"flag={mode}: no required production route"
        assert {"pmf", "production_moe"}.isdisjoint(required.keys() - {expected})
    text = (HERE / "build-native.sh").read_text()
    assert 'KNOWN_UNBUILDABLE="moe_x2 w8a16_ext engram_w8a16_ext"' in text
    assert 'KNOWN_UNBUILDABLE_NATIVE="agrs_pmws agrs_pmws_c c1d c1d_base' in text
    print("PASS: both PM_FUSED startup modes are mandatory, and missing targets cannot be ignored")


if __name__ == "__main__":
    test_source_bytes_and_binding_compatibility()
    test_missing_source_is_a_failure()
    test_runtime_gpu_rendering_not_blanked()
    test_switch_off_is_also_required()
    print("all MoE restoration host tests passed")
