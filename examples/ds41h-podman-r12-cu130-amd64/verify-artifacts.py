#!/usr/bin/env python3
"""Assert that THIS image carries every native artifact its serving switches select.

Why this exists
---------------
`prebuild-fused.sh` builds the MoE extensions and fails if one is missing, but it
runs in the middle of the build. This module is the independent, after-the-fact
check: it runs against the finished root filesystem (the image, or a disposable
container started from it) and derives the required set from the switches that
will actually serve -- native.env's NATIVE_SW plus FPR_CONFIG's FPR_FLAGS,
resolved the way serve_fpr.sh resolves them (an exported name wins).

That distinction matters. The artifact set is not "the fused four":

    ENG_PM_FUSED=1   mpf_pm_fused, mpf_pm_swiglu, agrs_pm_rs
    ENG_PM_FUSED=0   eng_ds41h_moe                (production ds41h.moe kernels)
    ENG_AGRS_WS=1    agrs_pm_rs_ws
    ENG_AGRS_WS=2    agrs_pmws_c                  (C ABI table fpr_agrs_pmws_table)

fpr/config/h200_r11_dynk.env sets ENG_AGRS_WS=2, so mode 2 is part of the shipped
profile: its absence used to be invisible because the build allowlist exempted it.

Every artifact is checked for: presence, size, SHA-256, a sm_90a code marker (the
H200 target), and -- for the C ABI -- the table symbol plus the source digest the
binary was built from. A stale .so is still a valid ELF, so the stamp is the only
thing that catches "built from different sources".

Usage (inside the image, no GPU needed):

    verify-artifacts.py [--root /srv/ds41h/ds41h] [--json FILE]

Exit status is non-zero if a required artifact is missing, stale or wrong.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

FPR = "fpr"

# (key, relative path under <repo>/fpr, required when)
ARTIFACTS = {
    "mpf_pm_fused": ("kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so", "pm_fused"),
    "mpf_pm_swiglu": ("kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so", "pm_swiglu"),
    "agrs_pm_rs": ("kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so", "agrs_rsf"),
    "agrs_pm_rs_ws": ("kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so", "agrs_ws_1"),
    "agrs_pmws_c": ("kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so", "agrs_ws_2"),
    "eng_ds41h_moe": ("engine/build/eng_ds41h_moe/eng_ds41h_moe.so", "prod_moe"),
}


def _expand(path: str) -> str:
    """native.env writes FPR_CONFIG as ${DS41H_REPO}/...; expand it the way the shell would."""
    if os.environ.get("DS41H_REPO"):
        path = path.replace("${DS41H_REPO}", os.environ["DS41H_REPO"]).replace("$DS41H_REPO", os.environ["DS41H_REPO"])
    return os.path.expandvars(path)


def switches(root: Path) -> dict[str, str]:
    """native.env (NATIVE_SW + FPR_CONFIG), then FPR_CONFIG's FPR_FLAGS; a set variable wins."""
    sw: dict[str, str] = {}
    envf = root / "deploy/h200/native.env"
    cfg = os.environ.get("FPR_CONFIG", "")
    if envf.is_file():
        for line in envf.read_text().splitlines():
            if line.startswith("NATIVE_SW="):
                for kv in line.split("=", 1)[1].strip().strip('"').split():
                    if "=" in kv:
                        sw.setdefault(*kv.split("=", 1))
            elif line.startswith("FPR_CONFIG=") and not cfg:
                cfg = line.split("=", 1)[1].strip().strip('"')
    cfg = _expand(cfg)
    sw["FPR_CONFIG"] = cfg
    if cfg and Path(cfg).is_file():
        for line in Path(cfg).read_text().splitlines():
            if line.startswith("FPR_FLAGS="):
                for kv in line.split("=", 1)[1].strip().strip('"').split():
                    if "=" in kv:
                        sw.setdefault(*kv.split("=", 1))
    for name in ("ENG_PM_FUSED", "ENG_AGRS_WS", "ENG_AGRS_RSF"):
        if os.environ.get(name) is not None:
            sw[name] = os.environ[name]
    return sw


def required(sw: dict[str, str]) -> dict[str, str]:
    """key -> the switch that requires it (for the report)."""
    out: dict[str, str] = {}
    if sw.get("ENG_PM_FUSED", "1") == "1":
        for k in ("mpf_pm_fused", "mpf_pm_swiglu"):
            out[k] = f"ENG_PM_FUSED={sw.get('ENG_PM_FUSED', '1')}"
        if sw.get("ENG_AGRS_RSF", "1") == "1":
            out["agrs_pm_rs"] = "ENG_AGRS_RSF=1"
    else:
        out["eng_ds41h_moe"] = f"ENG_PM_FUSED={sw.get('ENG_PM_FUSED')}"
    aws = sw.get("ENG_AGRS_WS", "0")
    if aws == "1":
        out["agrs_pm_rs_ws"] = "ENG_AGRS_WS=1"
    elif aws == "2":
        out["agrs_pmws_c"] = "ENG_AGRS_WS=2"
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def elf_arches(p: Path) -> list[str]:
    """Architecture markers the fatbin advertises (readelf -A, then a raw scan)."""
    marks = ("sm_90a", "sm_90", "sm_80", "sm_100")
    try:
        out = subprocess.run(["readelf", "-A", str(p)], capture_output=True, text=True, timeout=120).stdout
        found = sorted({tok for tok in marks if tok in out})
        if found:
            return found
    except Exception:  # noqa: BLE001
        pass
    raw = p.read_bytes()
    return sorted({tok for tok in marks if tok.encode() in raw})


def check(root: Path, sw: dict[str, str]) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    bad: list[str] = []
    for key, why in sorted(required(sw).items()):
        rel = ARTIFACTS[key][0]
        p = root / FPR / rel
        row: dict[str, object] = {"artifact": key, "path": str(p), "required_by": why}
        if not p.is_file() or p.stat().st_size == 0:
            row["state"] = "MISSING"
            bad.append(f"{key}: absent at {p}")
            rows.append(row)
            continue
        size = p.stat().st_size
        digest = sha256(p)
        arches = elf_arches(p)
        row.update(state="PRESENT", bytes=size, sha256=digest, arches=arches)
        if not any(a.startswith("sm_90") for a in arches):
            row["state"] = "WRONG_ARCH"
            bad.append(f"{key}: no sm_90* code in {arches}")
        if key == "agrs_pmws_c":
            raw = p.read_bytes()
            if b"fpr_agrs_pmws_table" not in raw:
                row["state"] = "NO_TABLE"
                bad.append(f"{key}: no fpr_agrs_pmws_table symbol")
            stamp_h = root / FPR / "kernels/agrs/build/pmc_src/agrs_pmws_md5.h"
            if not stamp_h.is_file():
                row["state"] = "NO_STAMP"
                bad.append(f"{key}: source stamp {stamp_h} missing")
            else:
                stamp = stamp_h.read_text().split('"')[1]
                row["source_stamp"] = stamp
                if stamp.encode() not in raw:
                    row["state"] = "STALE"
                    bad.append(f"{key}: does not carry source stamp {stamp} (built from other sources)")
        rows.append(row)
    return rows, bad


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/srv/ds41h/ds41h"))
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    sw = switches(root)
    rows, bad = check(root, sw)
    for r in rows:
        extra = ""
        if "sha256" in r:
            extra = f" {r['bytes']} B sha256 {r['sha256'][:16]}… arch {','.join(r['arches']) or '?'}"
        print(f"{r['state']:11s} {r['artifact']:15s} <- {r['required_by']}{extra}", flush=True)
    report = {"root": str(root), "switches": {k: sw.get(k) for k in
                                              ("ENG_PM_FUSED", "ENG_AGRS_WS", "ENG_AGRS_RSF")},
              "artifacts": rows, "failures": bad}
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
    if bad:
        print(f"ARTIFACTS_FAILED {len(bad)} of {len(rows)}", file=sys.stderr)
        return 1
    print(f"ARTIFACTS_OK {len(rows)} required by "
          f"ENG_PM_FUSED={sw.get('ENG_PM_FUSED', '1')} ENG_AGRS_WS={sw.get('ENG_AGRS_WS', '0')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
