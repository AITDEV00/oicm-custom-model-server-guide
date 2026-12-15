"""Classify every differing artifact pair by ACTUAL device code, not file bytes.

The cold build differed from the reference image in 65 of 72 artifacts while every measured
dimension (size, symbol count) matched; the only visible difference was embedded source-path
strings. That is evidence, not proof. This script extracts the real device code with cuobjdump
(SASS disassembly and ELF listing) and the real host code with objdump, normalises addresses,
hashes the result, and classifies each pair:

  DEVICE_CODE_IDENTICAL   SASS and ELF section content match after address normalisation
  HOST_CODE_IDENTICAL     objdump -d text matches after normalising path spellings
  PATH_METADATA_ONLY      only embedded strings/paths differ (device+host code identical)
  DEVICE_CODE_DIFFERS     real instruction-stream difference -- investigate
  HOST_CODE_DIFFERS       real host text difference -- investigate
  MISSING_SIDE            one of the two artifacts is absent

It runs inside the builder image (cuobjdump lives there); the host driver writes one JSON row per
pair between markers, as profile.py does.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BEGIN = "<<<BINCOMP_BEGIN>>>"
END = "<<<BINCOMP_END>>>"

# Addresses and small call/jump offsets are positional, not semantic: a build in a different
# directory shifts them without changing a single instruction. Stripping ALL hex literals (the
# >=4-digit rule left `0x12`-sized offsets alive, which made every pair "differ") and the
# <symbol+0xNN> offsets objdump annotates call targets with.
_ADDR = re.compile(r"\b0x[0-9a-fA-F]+\b")
_SYMOFF = re.compile(r"(<[A-Za-z_$.][^+>]*\+0x[0-9a-fA-F]+>)")
# Source-path spellings are the documented difference; they appear in SASS comments and in
# .debug_str. Normalise both spellings to a canonical form so a path difference alone cannot
# make code look different -- and record whether it was the ONLY difference.
_PATH = re.compile(r"/[A-Za-z0-9_./-]+\.(cu|cpp|c|cuh|h|cc|hpp)\b")


# objdump's own columns: the instruction address ("  4c8f2:") and a call target's literal
# address ("call 12a9 <sym>") are both bare hex WITHOUT 0x. cuobjdump SASS prefixes each
# instruction with /*0034*/.
_INSN_ADDR = re.compile(r"^\s*[0-9a-f]+:\s*", re.M)
_CALL_ADDR = re.compile(r"(?<![\w$.])(?:[0-9a-f]{2,16})(?=\s*<)")
_SASS_ADDR = re.compile(r"/\*[0-9a-f]+\*/")
# A RIP-relative operand (`0x2452f(%rip)`) points at a data-layout position; the symbolic
# target objdump appends as a comment carries the identity that actually matters.
_RIP = re.compile(r"0x[0-9a-fA-F]+\(%rip\)")
_HDR = re.compile(r"^[^\n]*file format elf[^\n]*$", re.M)
# Symbol-definition headers ("000000000001d000 <_init>:") carry the symbol's address.
_SYMDEF = re.compile(r"^\s*[0-9a-f]+ (<.+>):\s*$", re.M)


def _norm_text(text: str) -> str:
    """Strip POSITION (addresses, offsets, source paths); keep semantics (mnemonics, registers,
    immediates). A shifted build normalises equal; a changed constant or instruction does not."""
    text = _SYMOFF.sub(lambda m: m.group(1).split("+")[0] + ">", text)
    text = _PATH.sub("<SRC>", text)
    text = _CALL_ADDR.sub("<ADDR>", text)
    text = _INSN_ADDR.sub("", text)
    text = _SASS_ADDR.sub("", text)
    text = _RIP.sub("<RIP>(%rip)", text)
    text = _HDR.sub("", text)
    text = _SYMDEF.sub(r"\1:", text)
    return text


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.stdout if r.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def classify(new_p: Path, ref_p: Path) -> dict:
    row: dict = {"new": str(new_p), "ref": str(ref_p), "name": new_p.name,
                 "new_sha": "", "ref_sha": "", "new_size": 0, "ref_size": 0,
                 "device": "", "host": "", "verdict": "UNKNOWN", "notes": []}

    if not new_p.is_file() or not ref_p.is_file():
        row["verdict"] = "MISSING_SIDE"
        return row
    for k, p in (("new", new_p), ("ref", ref_p)):
        row[f"{k}_size"] = p.stat().st_size
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        row[f"{k}_sha"] = h.hexdigest()
    if row["new_sha"] == row["ref_sha"]:
        row["verdict"] = "BYTE_IDENTICAL"
        return row

    has_cuda = False
    sass_new = _run(["cuobjdump", "--dump-sass", str(new_p)])
    sass_ref = _run(["cuobjdump", "--dump-sass", str(ref_p)])
    if sass_new or sass_ref:
        has_cuda = True
        if not sass_new or not sass_ref:
            row["device"] = "ONE_SIDE_HAS_NO_SASS"
        else:
            row["device"] = "SASS_EQ" if _norm_text(sass_new) == _norm_text(sass_ref) else "SASS_DIFF"
    else:
        row["device"] = "NO_DEVICE_CODE"

    elf_new = _run(["cuobjdump", "--list-elf", str(new_p)])
    elf_ref = _run(["cuobjdump", "--list-elf", str(ref_p)])
    elf_eq = _norm_text(elf_new) == _norm_text(elf_ref)

    # --no-show-raw-insn: the raw byte column encodes the same positional noise the operands do.
    d_new = _run(["objdump", "-d", "--no-show-raw-insn", str(new_p)])
    d_ref = _run(["objdump", "-d", "--no-show-raw-insn", str(ref_p)])
    host_eq = _norm_text(d_new) == _norm_text(d_ref)
    row["host"] = "TEXT_EQ" if host_eq else "TEXT_DIFF"

    if has_cuda and row["device"] == "SASS_DIFF":
        row["verdict"] = "DEVICE_CODE_DIFFERS"
    elif not host_eq:
        row["verdict"] = "HOST_CODE_DIFFERS"
    elif row["device"] in ("SASS_EQ", "NO_DEVICE_CODE") and elf_eq:
        row["verdict"] = "PATH_METADATA_ONLY"
    else:
        row["verdict"] = "DEVICE_CODE_DIFFERS"
    return row


def main() -> int:
    pairs = json.loads(os.environ["BINCOMP_PAIRS"])
    rows = []
    for pr in pairs:
        rows.append(classify(Path(pr["new"]), Path(pr["ref"])))
    print(BEGIN)
    print(json.dumps(rows, indent=1))
    print(END)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
