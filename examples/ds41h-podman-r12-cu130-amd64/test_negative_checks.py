#!/usr/bin/env python3
"""Negative tests for the artifact gates: they must FAIL on bad input, not just pass on good.

A verifier that has only ever been run against a correct image proves nothing about its
own strictness. Each case below builds a throwaway tree, breaks exactly one thing, and
asserts the gate reports it. Run with no arguments; exit status is the number of failures.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import importlib.util  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VA = _load("verify_artifacts", HERE / "verify-artifacts.py")
AM = _load("artifact_manifest", HERE / "artifact-manifest.py")

FPR = "fpr"
MOE = {
    "mpf_pm_fused": "kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so",
    "mpf_pm_swiglu": "kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so",
    "agrs_pm_rs": "kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so",
    "agrs_pm_rs_ws": "kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so",
    "agrs_pmws_c": "kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so",
    "eng_ds41h_moe": "engine/build/eng_ds41h_moe/eng_ds41h_moe.so",
}
STAMP = "0123456789abcdef0123456789abcdef"


def make_tree(tmp: Path, *, good: bool = True) -> Path:
    """A minimal root with the six MoE artifacts and the agrs_pmws_c contract."""
    root = tmp / "repo"
    for rel in MOE.values():
        p = root / FPR / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        body = b"ELF..." + (b"sm_90a" if good else b"sm_75")
        if rel.endswith("agrs_pmws_c.so"):
            body += b"fpr_agrs_pmws_table" + STAMP.encode()
        p.write_bytes(body)
    stamp_h = root / FPR / "kernels/agrs/build/pmc_src/agrs_pmws_md5.h"
    stamp_h.parent.mkdir(parents=True, exist_ok=True)
    stamp_h.write_text(f'#pragma once\n#define AGRS_PMWS_SRC_MD5 "{STAMP}"\n')
    # The tools derive their required set from these two files, so the fixture needs
    # them: NATIVE_SW is the multi-line quoted shape the real one has.
    cfg = root / "fpr/config/h200_test.env"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('FPR_ENGINE=fpr\nFPR_FLAGS="ENG_AGRS_WS=2 ENG_AGRS_RSF=1 ENG_HSDT=xg,c1d=s8m_r11_k3 HSDT_LANE_C1D=s8m_r11_k7"\n')
    env = root / "deploy/h200/native.env"
    env.parent.mkdir(parents=True, exist_ok=True)
    env.write_text("NATIVE_READY=1\nNATIVE_SW=\"PHYS_CXX_SCHED=1 \\\n"
                   "ENG_MIXED_CXX_PIECES=embed,engram,moe ENG_MIXED_HEAD_PRECAPTURE=1 \\\n"
                   "C1M_SRC=c1mega_s8mc_fp8sh.cu C1M_WIDE_SRC=c1mega_s8mc_k7.cu\"\n"
                   f"FPR_CONFIG={cfg}\n")
    return root


def sw(**kw) -> dict[str, str]:
    base = {"ENG_PM_FUSED": "1", "ENG_AGRS_WS": "2", "ENG_AGRS_RSF": "1"}
    base.update(kw)
    return base


def run() -> int:
    failures = 0

    def expect(label: str, cond: bool, detail: str = "") -> None:
        nonlocal failures
        if cond:
            print(f"ok   {label}")
        else:
            failures += 1
            print(f"FAIL {label} {detail}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. a good tree passes
        root = make_tree(tmp / "good")
        rows, bad = VA.check(root, sw())
        expect("good tree passes", not bad, str(bad))
        expect("all six reported present", all(r["state"] == "PRESENT" for r in rows), str(rows))

        # 2. ENG_PM_FUSED=0 requires eng_ds41h_moe and drops the fused three
        rows0, bad0 = VA.check(root, sw(ENG_PM_FUSED="0"))
        names0 = {r["artifact"] for r in rows0}
        expect("PM_FUSED=0 flips the required set", "eng_ds41h_moe" in names0 and "mpf_pm_fused" not in names0, str(names0))
        expect("PM_FUSED=0 clean tree passes", not bad0, str(bad0))

        # 3. a missing mandatory artifact is fatal
        root = make_tree(tmp / "missing")
        (root / FPR / MOE["agrs_pmws_c"]).unlink()
        _, bad = VA.check(root, sw())
        expect("missing agrs_pmws_c rejected", any("agrs_pmws_c" in b for b in bad), str(bad))

        # 4. a stale C ABI binary (right name, other sources) is rejected
        root = make_tree(tmp / "stale")
        p = root / FPR / MOE["agrs_pmws_c"]
        p.write_bytes(b"ELF sm_90a fpr_agrs_pmws_table deadbeefdeadbeefdeadbeefdeadbeef")
        _, bad = VA.check(root, sw())
        expect("stale source stamp rejected", any("stamp" in b for b in bad), str(bad))

        # 5. a binary without the table symbol is rejected
        root = make_tree(tmp / "nosym")
        p = root / FPR / MOE["agrs_pmws_c"]
        p.write_bytes(b"ELF sm_90a nothing-here " + STAMP.encode())
        _, bad = VA.check(root, sw())
        expect("missing fpr_agrs_pmws_table rejected", any("table" in b for b in bad), str(bad))

        # 6. an empty file is not "present"
        root = make_tree(tmp / "empty")
        (root / FPR / MOE["agrs_pm_rs"]).write_bytes(b"")
        rows, bad = VA.check(root, sw())
        state = next(r["state"] for r in rows if r["artifact"] == "agrs_pm_rs")
        expect("empty file rejected", state == "MISSING" and bad, state)

        # 7. wrong CUDA architecture is rejected
        root = make_tree(tmp / "arch", good=False)
        rows, bad = VA.check(root, sw())
        expect("non-sm_90 code rejected", any("sm_90" in b for b in bad), str(bad))

        # 8. the manifest tool agrees: same tree, required set matches the gate
        root = make_tree(tmp / "manifest")
        out = tmp / "manifest.json"
        rc = AM.main(["--root", str(root), "--out", str(out)])
        doc = json.loads(out.read_text())
        agrs = next(r for r in doc["artifacts"] if r["name"] == "agrs_pmws_c")
        expect("manifest reads the fixture's switches", agrs["required"] is True, str(agrs["required_by"]))
        expect("manifest records a hash", bool(agrs["sha256"]), str(agrs.get("sha256")))
        # The fixture's .so is not a real ELF, so nm finds no dynamic symbols: the ABI
        # contract check must report that, not wave it through.
        expect("manifest flags a missing ABI symbol", agrs.get("abi_symbol", {}).get("ok") is False,
               str(agrs.get("abi_symbol")))
        expect("manifest reports the ABI symbol as a failure", any("fpr_agrs_pmws_table" in b for b in doc["failures"]),
               str(doc["failures"][:3]))
        expect("manifest resolves the C1 kinds from the fixture", 
               any(r["name"] == "c1d_lane" and r["required"] for r in doc["artifacts"]),
               str([r["required_by"] for r in doc["artifacts"] if r["name"].startswith("c1")]))
        # the fake tree lacks everything else, so the tool must fail -- that is the point
        expect("manifest fails on an incomplete tree", rc == 1, f"rc={rc}")

        # 9. a disabled switch turns a missing artifact into a non-failure
        root = make_tree(tmp / "disabled")
        (root / FPR / MOE["eng_ds41h_moe"]).unlink()
        _, bad = VA.check(root, sw(ENG_PM_FUSED="1"))
        expect("absent unfused MoE is fine while PM_FUSED=1", not bad, str(bad))

    print(f"\n{failures} failure(s)")
    return failures


if __name__ == "__main__":
    raise SystemExit(run())
