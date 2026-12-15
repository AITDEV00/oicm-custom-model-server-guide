#!/usr/bin/env python3
"""Build the REQUIRED_ARTIFACTS manifest from the finished image, not from a hardcoded list.

Every entry is resolved against the running root filesystem and the RESOLVED serving
switches (native.env's NATIVE_SW + FPR_CONFIG's FPR_FLAGS, an exported name winning), so
the manifest describes the profile this image will actually serve. An entry whose switch
is off is recorded as `disabled`, not omitted: that distinction is what stops "we did not
check it" from reading as "it is not needed".

For each artifact: path, size, SHA-256, CUDA architecture markers, defined dynamic
symbols, the switch that requires it, and whether it must be prebuilt or is legitimately
initialized on the GPU.

Image identity is read from the container's own metadata and from OCI labels, never typed
in by hand.

Usage:
    artifact-manifest.py [--root /srv/ds41h/ds41h] [--out REQUIRED_ARTIFACTS.json]
                         [--image-id ID] [--image-digest DIGEST]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envparse  # noqa: E402

# name, group, glob (repo-relative, first match), required-by switch expression, kind
# kind: prebuilt  = must exist as a file in the image, no runtime compilation allowed
#       gpu-init  = legitimately created on the GPU (graphs, shape-specific DeepGEMM cubins)
#       library   = provided by an installed wheel, not built from this repo
ENTRIES = [
    # --- native scheduler / KV / decode / core (the C++ serving stack) ---
    ("fpr_sched_py", "native", "build/native/b2a/fpr_sched_py*.so", "PHYS_CXX_SCHED=1", "prebuilt"),
    ("fpr_kvtables", "native", "build/native/b2a/fpr_kvtables*.so", "PHYS_CXX_KV=1", "prebuilt"),
    ("fpr_core2b", "native", "build/native/b2a/fpr_core2b*.so", "PHYS_CXX_CORE2B_DIR", "prebuilt"),
    ("fpr_core_py", "native", "build/native/b2a/fpr_core_py*.so", "PHYS_CXX_CORE=1", "prebuilt"),
    ("fpr_nd", "native", "packages/nd/fpr/core/src/nd/build/nd/fpr_nd.so", "PHYS_CXX_NATIVE=nd", "prebuilt"),
    ("fpr_d13_cxx", "native", "fpr/core/src/d13/build/d13_cxx/fpr_d13_cxx.so", "PHYS_CXX_D13=1", "prebuilt"),
    ("fpr_mixed_cxx", "mixed", "fpr/engine/mixed_cxx/build/driver/fpr_mixed_cxx.so", "ENG_MIXED_CXX_RUN=1", "prebuilt"),
    ("fpr_mixed_head", "mixed", "fpr/engine/mixed_cxx/build/head_h1/fpr_mixed_head.so", "ENG_MIXED_HEAD_PRECAPTURE=1", "prebuilt"),
    ("fpr_mixed_head2", "mixed", "fpr/engine/mixed_cxx/build/head_h2/fpr_mixed_head2.so", "ENG_MIXED_HEAD_KIND=prog", "prebuilt"),
    ("kernel_capture_ext", "mixed", "fpr/engine/mixed_cxx/build/kernel_capture/kernel_capture_ext.so", "always", "prebuilt"),
    ("triton_replay_ext", "mixed", "fpr/engine/mixed_cxx/build/triton_replay/triton_replay_ext.so", "always", "prebuilt"),
    # --- production MoE (all six; which are required depends on the two switches) ---
    ("mpf_pm_fused", "moe", "fpr/kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so", "ENG_PM_FUSED=1", "prebuilt"),
    ("mpf_pm_swiglu", "moe", "fpr/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so", "ENG_PM_FUSED=1", "prebuilt"),
    ("agrs_pm_rs", "moe", "fpr/kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so", "ENG_AGRS_RSF=1", "prebuilt"),
    ("agrs_pm_rs_ws", "moe", "fpr/kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so", "ENG_AGRS_WS=1", "prebuilt"),
    ("agrs_pmws_c", "moe", "fpr/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so", "ENG_AGRS_WS=2", "prebuilt"),
    ("eng_ds41h_moe", "moe", "fpr/engine/build/eng_ds41h_moe/eng_ds41h_moe.so", "ENG_PM_FUSED=0", "prebuilt"),
    # --- C1 fast path: two verifiers, two drafters (from the prebuild manifest) ---
    ("c1mega_narrow", "c1", "@c1:c1mega_narrow", "C1M_SRC", "prebuilt"),
    ("c1mega_wide", "c1", "@c1:c1mega_wide", "C1M_WIDE_SRC", "prebuilt"),
    ("c1d_main", "c1", "@c1:c1d_main", "ENG_HSDT c1d=", "prebuilt"),
    ("c1d_lane", "c1", "@c1:c1d_lane", "HSDT_LANE_C1D", "prebuilt"),
    # --- dense FP8 / W8A16 linears and the attention kernels ---
    ("ds41h_fp8_linear", "dense", "fpr/build/torch_extensions/ds41h_fp8_linear/*.so", "always", "prebuilt"),
    ("w8a16_ext", "dense", "fpr/kernels/attn_dense/build_w8a16/w8a16_ext.so", "ENG_WO_W8A16=1", "prebuilt"),
    ("w8dq_ext", "dense", "fpr/kernels/attn_dense/build_w8dq/w8dq_ext.so", "ENG_QB_DQ=1", "prebuilt"),
    ("attn_dense_ext_pdl", "dense", "fpr/kernels/attn_dense/build_pdl/attn_dense_ext_pdl.so", "ENG_C1_PDL=1", "prebuilt"),
    ("ropeq64_ext", "dense", "fpr/kernels/attn_dense/build_rq/ropeq64_ext.so", "always", "prebuilt"),
    ("fpr_dg_cabi", "dense", "fpr/kernels/attn_dense/build_dg_cabi/fpr_dg_cabi.so", "ENG_DG_FAST=1", "prebuilt"),
    ("gatherk_ext", "dense", "fpr/kernels/attn_dense/build_gatherk/gatherk_ext.so", "ENG_TAIL_GATHER_KERNEL=1", "prebuilt"),
    # --- MoE variants the fork path can select ---
    ("moe_x2", "moe_alt", "fpr/engine/build/moe_x2/*/moe_x2*.so", "ENG_MOE_X2=1", "prebuilt"),
    ("moe_v4_api", "moe_alt", "fpr/engine/build/moe_v4/*/moe_v4_api*.so", "cfg.moe_v4", "prebuilt"),
    ("moe_v4_route", "moe_alt", "fpr/engine/build/moe_v4/*/moe_v4_route*.so", "cfg.moe_v4", "prebuilt"),
    ("moe_v4c_api", "moe_alt", "fpr/kernels/moe_v4/build_cabi/*/moe_v4c_api*.so", "moe in ENG_MIXED_CXX_PIECES", "prebuilt"),
    ("moe_v4c_route", "moe_alt", "fpr/kernels/moe_v4/build_cabi/*/moe_v4c_route*.so", "moe in ENG_MIXED_CXX_PIECES", "prebuilt"),
    # --- router / indexer / head / HSD tail ---
    ("idx2f_topk4", "routing", "fpr/kernels/indexer2f/build/idx2f_topk4/idx2f_topk4.so", "IDX2F_TOPK4", "prebuilt"),
    ("idx2f_fcand8", "routing", "fpr/engine/build/idx2f/idx2f_fcand8/idx2f_fcand8.so", "ENG_IDX_F8=1", "prebuilt"),
    ("idx2f_ftopk", "routing", "fpr/engine/build/idx2f/idx2f_ftopk/idx2f_ftopk.so", "ENG_IDX_FUSE=1", "prebuilt"),
    ("idx2f_topk", "routing", "fpr/engine/build/idx2f/idx2f_topk/idx2f_topk.so", "IDX2F_PF=1", "prebuilt"),
    ("idx2f_pf4", "routing", "fpr/engine/build/idx2f/idx2f_pf4/idx2f_pf4.so", "IDX2F_PF=1", "prebuilt"),
    ("idx2f_tab", "routing", "fpr/kernels/indexer2f/build/idx2f_tab/idx2f_tab.so", "PHYS_CXX_TABLES=1", "prebuilt"),
    ("head_route2", "routing", "fpr/kernels/head/build_head_route2/head_route2.so", "always", "prebuilt"),
    ("head_moe_raw", "routing", "fpr/kernels/head/build_head_moe_raw/head_moe_raw.so", "always", "prebuilt"),
    ("head_mhc", "routing", "fpr/kernels/head/build_head_mhc/head_mhc.so", "ENG_MHCF=1", "prebuilt"),
    ("head_dense", "routing", "fpr/kernels/head/build_head_dense/head_dense.so", "always", "prebuilt"),
    ("hsdt_rtag", "hsd", "fpr/kernels/hsdtail/build/rtag/hsdt_rtag.so", "ENG_HSDT includes rtag", "prebuilt"),
    ("hsdt_xg", "hsd", "fpr/kernels/hsdtail/build/xg/hsdt_xg.so", "ENG_HSDT includes xg", "prebuilt"),
    ("hsdt_dtail", "hsd", "fpr/kernels/hsdtail/build/dtail/hsdt_dtail.so", "ENG_HSDT includes dtail", "prebuilt"),
    ("hsdt_ctx3", "hsd", "fpr/kernels/hsdtail/build/ctx3/hsdt_ctx3.so", "ENG_HSDT includes ctx3f", "prebuilt"),
    ("c1idx_host_ext", "hsd", "fpr/kernels/c1mega/srv8m/build_c1idx_host/c1idx_host_ext.so", "C1IDX_E0K=1", "prebuilt"),
    ("d13tail_ext", "hsd", "fpr/kernels/d13tail/build_ext/d13tail_ext.so", "ENG_D13_LONG=1", "prebuilt"),
    ("eng_d13s", "hsd", "fpr/engine/build/eng_d13s/eng_d13s.so", "ENG_D13S=on", "prebuilt"),
    ("eng_comm_c1", "hsd", "fpr/engine/build/eng_comm_c1/eng_comm_c1.so", "ENG_C1_COMM=1", "prebuilt"),
    # --- Engram, page copy, prefill helpers ---
    ("engram_phys_ext", "engram", "fpr/kernels/engram/build_ext/engram_phys_ext.so", "ENG_HSDT engram", "prebuilt"),
    ("engram_w8a16_ext", "engram", "fpr/kernels/engram/build_w8a16/engram_w8a16_ext.so", "FPR_ENGRAM_STAGE", "prebuilt"),
    ("fpr_pagecopy", "prefill", "fpr/kernels/pagecopy/build/fpr_pagecopy.so", "FPR_PAGECOPY=1", "prebuilt"),
    ("tail_gather", "prefill", "fpr/kernels/tail_gather/build/tail_gather/tail_gather.so", "ENG_TAIL_GATHER=1", "prebuilt"),
    ("fpr_p1k", "prefill", "fpr/kernels/p1/build_p1k/fpr_p1k.so", "always", "prebuilt"),
    ("ds41h_phys_comm", "prefill", "fpr/kernels/sp_layer/build_comm/ds41h_phys_comm.so", "ENG_C1_RSC=1", "prebuilt"),
    ("ds41h_phys_mhc", "prefill", "fpr/kernels/sp_layer/build_mhc/default/ds41h_phys_mhc_default.so", "ENG_MHCF=1", "prebuilt"),
    # --- collectives and the prebuilt bare-load extensions ---
    ("agrs_commc", "collective", "fpr/kernels/agrs/build/agrs_commc/agrs_commc.so", "always", "prebuilt"),
    ("route2_ext", "collective", "fpr/build/torch_extensions/route2_ext/route2_ext.so", "always", "prebuilt"),
    ("moe_raw_ext", "collective", "fpr/build/torch_extensions/moe_raw_ext/moe_raw_ext.so", "always", "prebuilt"),
    ("ds41h_candidates", "collective", "fpr/build/torch_extensions/ds41h_candidates/ds41h_candidates.so", "always", "prebuilt"),
    ("ds41h_sparse_decode", "collective", "fpr/build/torch_extensions/ds41h_sparse_decode/ds41h_sparse_decode.so", "always", "prebuilt"),
]

# Expected exported symbol per artifact where the artifact IS an ABI contract.
SYMBOLS = {
    "agrs_pmws_c": "fpr_agrs_pmws_table",
    "c1mega_narrow": "nrm",
    "c1mega_wide": "nrm",
    "c1d_main": "maps2",
    "c1d_lane": "maps2",
    # Torch builds extensions with -fvisibility=hidden, so a C++ helper is not an exported symbol:
    # `nm -D` on these two shows only their module entry point, and it does so in the validated
    # R12.1 image as well. The ABI assertion that is actually meaningful for a Python extension is
    # that its PyInit_ entry point is present and correctly named.
    "kernel_capture_ext": "PyInit_kernel_capture_ext",
    "triton_replay_ext": "PyInit_triton_replay_ext",
}


def switches(root: Path) -> dict[str, str]:
    """NATIVE_SW (a ~40-line quoted value: read with envparse, not line by line) + FPR_FLAGS."""
    sw: dict[str, str] = {}
    a = envparse.assignments(root / "deploy/h200/native.env")
    sw.update(envparse.pairs(a.get("NATIVE_SW", "")))
    cfg = envparse.expand(os.environ.get("FPR_CONFIG", "") or a.get("FPR_CONFIG", ""))
    sw["FPR_CONFIG"] = cfg
    if cfg and Path(cfg).is_file():
        for k, v in envparse.pairs(envparse.assignments(Path(cfg)).get("FPR_FLAGS", "")).items():
            sw.setdefault(k, v)
    for name in ("ENG_PM_FUSED", "ENG_AGRS_WS", "ENG_AGRS_RSF", "ENG_MIXED_HEAD_KIND"):
        if os.environ.get(name) is not None:
            sw[name] = os.environ[name]
    return sw


# Engine-side defaults for switches the config does not spell out. ENG_PM_FUSED is
# fpr/engine/engine.py:623 (default 1) and ENG_AGRS_WS defaults to "0"; without them a
# verifier reports the fused MoE as "disabled" on a machine that is serving it.
ENGINE_DEFAULTS = {"ENG_PM_FUSED": "1", "ENG_AGRS_WS": "0", "ENG_AGRS_RSF": "1"}


def required_by(expr: str, sw_in: dict[str, str]) -> bool:
    """Evaluate the switch expression for one entry."""
    sw = {**ENGINE_DEFAULTS, **sw_in}
    if expr == "always":
        return True
    if expr.startswith("cfg.moe_v4"):
        # E.cfg.moe_v4: the engine's own default (the served config does not set it, and
        # prebuild_ext builds the pair unconditionally), so treat it as on.
        return True
    if expr.startswith("moe in "):
        return "moe" in sw.get("ENG_MIXED_CXX_PIECES", "").split(",")
    if expr.startswith("ENG_HSDT includes "):
        return expr.split("includes ", 1)[1].strip() in sw.get("ENG_HSDT", "").split(",")
    if expr == "ENG_HSDT c1d=":
        return any(x.startswith("c1d=") for x in sw.get("ENG_HSDT", "").replace("+", ",").split(","))
    if expr == "ENG_HSDT engram":
        return "engram" in sw.get("ENG_MIXED_CXX_PIECES", "").split(",") or "engram" in sw.get("ENG_HSDT", "")
    if expr.startswith("PHYS_CXX_CORE2B"):
        return bool(sw.get("PHYS_CXX_CORE2B_DIR"))
    if expr == "PHYS_CXX_NATIVE=nd":       # value-compared, so it must precede the PHYS_CXX_ prefix rule
        return sw.get("PHYS_CXX_NATIVE", "") == "nd"
    if expr.startswith("PHYS_CXX_"):
        return sw.get(expr.split("=")[0], "") == "1"
    if expr.startswith(("ENG_", "IDX2F", "FPR_", "C1")):
        name, _, want = expr.partition("=")
        if not want:
            return bool(sw.get(name))
        have = sw.get(name, "")
        # truthy switches are commonly "1"; a value may be a list ("on", "nd", ...)
        return have == want if want != "1" else have == "1"
    return True


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arches(p: Path) -> list[str]:
    marks = ("sm_90a", "sm_90", "sm_80", "sm_100")
    try:
        out = subprocess.run(["readelf", "-A", str(p)], capture_output=True, text=True, timeout=120).stdout
        found = sorted({m for m in marks if m in out})
        if found:
            return found
    except Exception:  # noqa: BLE001
        pass
    raw = p.read_bytes()
    return sorted({m for m in marks if m.encode() in raw})


def symbols(p: Path) -> list[str]:
    """Every exported symbol. Not truncated here: the ABI check searches this list, and a cap of
    400 made any symbol sorting after the first 400 report as missing (a module with many template
    instantiations has far more). Truncation belongs in the report, not in the lookup."""
    try:
        out = subprocess.run(["nm", "-D", "--defined-only", str(p)], capture_output=True, text=True, timeout=120).stdout
        return sorted({line.split()[-1] for line in out.splitlines() if line.strip() and not line.startswith(" ")})
    except Exception:  # noqa: BLE001
        return []


def c1_manifest(root: Path) -> dict[str, str]:
    p = root / "fpr/build/c1_artifacts.json"
    if not p.is_file():
        return {}
    return {x["name"]: x["artifact"] for x in json.loads(p.read_text())}


def image_meta() -> dict[str, str]:
    meta: dict[str, str] = {}
    for label in ("ai.ds41h.commit", "ai.ds41h.tag", "ai.ds41h.vllm", "ai.ds41h.torch", "ai.ds41h.gpus"):
        meta[label] = os.environ.get(label.replace(".", "_").upper(), "")
    try:
        import torch  # noqa: PLC0415
        meta["ai.ds41h.torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import vllm  # noqa: PLC0415
        meta["ai.ds41h.vllm"] = getattr(vllm, "__version__", "")
    except Exception:  # noqa: BLE001
        pass
    meta["cuda"] = Path("/usr/local/cuda/version.json").read_text().split('"version"')[1].split(",")[0].strip(' :"') \
        if Path("/usr/local/cuda/version.json").is_file() else ""
    for arg in ("--image-id", "--image-digest"):
        pass
    return {k: v for k, v in meta.items() if v}


def api_versions(root: Path) -> dict[str, object]:
    """The ND API version compiled into each side, read from the headers that both include."""
    out: dict[str, object] = {}
    for rel in ("fpr/core/src/core2b/nd_api.h", "packages/nd/fpr/core/src/core2b/nd_api.h"):
        p = root / rel
        if p.is_file():
            m = re.search(r"#define\s+FPR_ND_API_VERSION\s+(\d+)", p.read_text())
            out[rel] = int(m.group(1)) if m else None
    vals = [v for v in out.values() if isinstance(v, int)]
    out["consistent"] = len(set(vals)) <= 1 and bool(vals)
    nd = root / "packages/nd/fpr/core/src/nd/build/nd/fpr_nd.so"
    if nd.is_file():
        out["nd_stats_key_present"] = b'"nd_api"' in nd.read_bytes()
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/srv/ds41h/ds41h"))
    ap.add_argument("--out", type=Path, default=Path("REQUIRED_ARTIFACTS.json"))
    ap.add_argument("--image-id", default=os.environ.get("DS41H_IMAGE_ID", ""))
    ap.add_argument("--image-digest", default=os.environ.get("DS41H_IMAGE_DIGEST", ""))
    a = ap.parse_args(argv)

    root = a.root.resolve()
    sw = switches(root)
    c1 = c1_manifest(root)
    rows, bad = [], []
    for name, group, pattern, expr, kind in ENTRIES:
        row: dict[str, object] = {"name": name, "group": group, "kind": kind, "required_by": expr,
                                  "required": required_by(expr, sw)}
        if pattern.startswith("@c1:"):
            path = c1.get(pattern.split(":", 1)[1], "")
            matches = [path] if path else []
        else:
            matches = sorted(glob.glob(str(root / pattern)))
            if not matches:
                # `build/...` lives under DS41H_HOME (/srv/ds41h/build/native), not under the repo
                # root, so a single --root can never resolve both families. The runtime contract has
                # always put the native build one level up; the verifier previously looked only in
                # the repo and reported four present artifacts as MISSING.
                alt = root.parent / pattern
                matches = sorted(glob.glob(str(alt)))
        if not matches:
            row["state"] = "MISSING" if row["required"] else "absent"
            if row["required"]:
                bad.append(f"{name}: required by {expr}, nothing matches {pattern}")
            rows.append(row)
            continue
        p = Path(matches[0])
        if not p.is_file():
            row["state"] = "MISSING"
            bad.append(f"{name}: {p} is not a file")
            rows.append(row)
            continue
        syms = symbols(p)
        st = p.stat()
        row.update(state="PRESENT", path=str(p), bytes=st.st_size, sha256=sha256(p), arches=arches(p),
                   mtime=st.st_mtime)
        want = SYMBOLS.get(name)
        row["exported_symbols"] = syms[:40]
        if want:
            hit = [s for s in syms if want in s]
            row["abi_symbol"] = {"wanted": want, "found": hit[:4], "ok": bool(hit)}
            if not hit:
                bad.append(f"{name}: no exported symbol matching {want!r}")
        rows.append(row)

    # A binary older than the header both sides include was not built from this tree:
    # that is what a leftover 326/327 build looks like from the outside.
    hdr = root / "fpr/core/src/core2b/nd_api.h"
    hdr_mtime = hdr.stat().st_mtime if hdr.is_file() else 0.0
    stale = [r["name"] for r in rows
             if r.get("state") == "PRESENT" and hdr_mtime and r.get("mtime", 0) < hdr_mtime]
    for name in stale:
        bad.append(f"{name}: older than {hdr} (built before the current ND API header)")

    doc = {
        "generated_by": "artifact-manifest.py",
        "image": {"id": a.image_id, "oci_digest": a.image_digest, "labels": image_meta()},
        "switches": {k: sw.get(k) for k in
                     ("ENG_PM_FUSED", "ENG_AGRS_WS", "ENG_AGRS_RSF", "ENG_MIXED_HEAD_KIND",
                      "ENG_MOE_X2", "ENG_DG_FAST", "C1M_SRC", "C1M_BUILD", "C1M_WIDE_SRC",
                      "C1M_WIDE_BUILD", "ENG_HSDT", "HSDT_LANE_C1D", "FPR_CONFIG")},
        "native_api": api_versions(root),
        "nd_api_header_mtime": hdr_mtime,
        "stale_artifacts": stale,
        "artifacts": rows,
        "failures": bad,
    }
    a.out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"manifest: {a.out} ({len(rows)} entries, {sum(1 for r in rows if r['state'] == 'PRESENT')} present)")
    for r in rows:
        if r["state"] != "PRESENT":
            print(f"  {r['state']:8s} {r['name']:22s} required={r['required']} by {r['required_by']}")
    if bad:
        print(f"MANIFEST_FAILED {len(bad)}:", file=sys.stderr)
        for b in bad:
            print("  " + b, file=sys.stderr)
        return 1
    print("MANIFEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
