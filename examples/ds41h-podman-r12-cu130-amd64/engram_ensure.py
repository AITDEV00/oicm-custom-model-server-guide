#!/usr/bin/env python3
"""Create R12 phys Engram host tables from a read-only checkpoint.

R12 contains the table reader, but its documented native workflow has no table
writer. The old stock-loader path cannot be used here: --load-format dummy marks
uninitialized shards complete. Read actual checkpoint bytes instead.

Data values and scales are never converted: this only packs them into 272-byte
records. Both tensors are read sequentially in bounded chunks. The staging file
is renamed to the reader's glob only after it has been populated completely.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys

import numpy as np

# Import the exact R12 reader for validation; never reproduce the reader check.
repo = Path(os.environ.get("DS41H_REPO", "/srv/ds41h/ds41h"))
sys.path.insert(0, str(repo / "fpr" / "kernels" / "engram"))
import engram as reader  # noqa: E402

DATA_OFF = 2 << 20
PACKED_STRIDE = 272
DIM = 256
SDIM = 8
READY = 0xA5A5A5A5
DONE = 2
GEOM = struct.Struct("<IIQIIQQQQQ")
ROWS_PER_CHUNK = 64 * 1024  # 16 MiB of weights + 512 KiB of scales per chunk.


def table_size(rows: int) -> int:
    size = DATA_OFF + rows * PACKED_STRIDE
    return (size + DATA_OFF - 1) // DATA_OFF * DATA_OFF


def tensor_source(model: Path, layer: int) -> tuple[Path, int, int, int]:
    """Return checkpoint file, row count, weight offset and scale offset."""
    index = json.loads((model / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    wname = f"layers.{layer}.engram.embed.weight"
    sname = f"layers.{layer}.engram.embed.scale"
    if wmap[wname] != wmap[sname]:
        raise ValueError(f"L{layer}: weight and scale are in different shards")
    path = model / wmap[wname]
    with path.open("rb") as f:
        raw_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(raw_len))
    base = 8 + raw_len
    w, s = header[wname], header[sname]
    if (w["dtype"], s["dtype"]) != ("F8_E4M3", "F8_E8M0"):
        raise ValueError(f"L{layer}: unexpected dtypes: {w['dtype']}/{s['dtype']}")
    if w["shape"][1:] != [DIM] or s["shape"][1:] != [SDIM]:
        raise ValueError(f"L{layer}: shapes are {w['shape']}/{s['shape']}")
    if w["shape"][0] != s["shape"][0]:
        raise ValueError(f"L{layer}: weight and scale row counts differ")
    rows = int(w["shape"][0])
    if w["data_offsets"][1] - w["data_offsets"][0] != rows * DIM:
        raise ValueError(f"L{layer}: weight byte count mismatch")
    if s["data_offsets"][1] - s["data_offsets"][0] != rows * SDIM:
        raise ValueError(f"L{layer}: scale byte count mismatch")
    return path, rows, base + w["data_offsets"][0], base + s["data_offsets"][0]


def read_into(fd: int, data: bytearray) -> None:
    """Read an entire declared tensor range; never accept a short read."""
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        n = os.readv(fd, [view[pos:]])
        if n <= 0:
            raise EOFError(f"checkpoint truncated at {pos} of {len(view)} bytes")
        pos += n


def source_digest(src: Path, layer: int, rows: int) -> str:
    """Reference digest for tests. copy_rows must match this in one pass."""
    path, n, w_off, s_off = tensor_source(src.parent, layer)
    if n != rows or path.resolve() != src.resolve():
        raise RuntimeError(f"L{layer}: checksum called for the wrong source")
    h = hashlib.sha256()
    with open(src, "rb", buffering=0) as f:
        for lo in range(0, rows, ROWS_PER_CHUNK):
            count = min(ROWS_PER_CHUNK, rows - lo)
            for off, width in ((w_off + lo * DIM, DIM), (s_off + lo * SDIM, SDIM)):
                f.seek(off)
                h.update(f.read(count * width))
    return h.hexdigest()


def copy_rows(src: Path, w_off: int, s_off: int, rows: int, out_fd: int) -> str:
    """Copy real source bytes and compute their digest in that one read."""
    h = hashlib.sha256()
    src_fd = os.open(src, os.O_RDONLY)
    try:
        for lo in range(0, rows, ROWS_PER_CHUNK):
            count = min(ROWS_PER_CHUNK, rows - lo)
            # A sequential positional write avoids mmap writeback pinning ranges
            # while it waits for source reads. Never overrun a truncated source.
            weight = bytearray(count * DIM)
            scale = bytearray(count * SDIM)
            os.lseek(src_fd, w_off + lo * DIM, os.SEEK_SET)
            read_into(src_fd, weight)
            h.update(weight)
            os.lseek(src_fd, s_off + lo * SDIM, os.SEEK_SET)
            read_into(src_fd, scale)
            h.update(scale)
            dest = np.zeros((count, PACKED_STRIDE), dtype=np.uint8)
            dest[:, :DIM] = np.frombuffer(weight, dtype=np.uint8).reshape(count, DIM)
            dest[:, DIM:DIM + SDIM] = np.frombuffer(scale, dtype=np.uint8).reshape(count, SDIM)
            start = DATA_OFF + lo * PACKED_STRIDE
            pending = memoryview(dest).cast("B")
            while pending:
                n = os.pwrite(out_fd, pending, start)
                if n <= 0:
                    raise OSError("short write while filling an Engram table")
                start += n
                pending = pending[n:]
            print(f"L{src.stem[:5]} engram rows: {lo + count}/{rows}", flush=True)
    finally:
        os.close(src_fd)
    print(f"L{src.stem[:5]} source copy and digest complete", flush=True)
    return h.hexdigest()


def validate(directory: Path, layer: int, rows: int) -> None:
    """Let R12 itself accept the file. No header or payload shortcut."""
    table = reader.HostTable(layer, directory=str(directory), rows=rows)
    table.close()


def ensure_one(model: Path, destination: Path, layer: int) -> None:
    src, rows, w_off, s_off = tensor_source(model, layer)
    # The current checkpoint's tensors have unit byte width for both dtypes.
    key_bytes = structural_fingerprint(model, layer)
    key = f"ds41h-engram v1 L{layer} rows={rows} {key_bytes} fmt="
    name = f"ds41h_engram_L{layer}_packed_{hashlib.sha1((key + '|packed').encode()).hexdigest()[:12]}.bin"
    target = destination / name
    # Validate one existing candidate before use. Multiple candidates are unsafe
    # because the phys reader always chooses lexicographic first.
    candidates = sorted(destination.glob(f"ds41h_engram_L{layer}_packed_*.bin"))
    if len(candidates) > 1:
        raise RuntimeError(f"L{layer}: multiple candidates under {destination}")
    if candidates:
        target = candidates[0]
        validate(destination, layer, rows)
        print(f"L{layer}: existing table validated: {target}", flush=True)
        return
    tmp = destination / f".{name}.partial"  # deliberately not a reader glob
    if tmp.exists():
        tmp.unlink()
    # On tmpfs this reserves address range until pages are touched. One layer
    # should finish before the other, protecting the memory budget.
    st = os.statvfs(destination)
    need = table_size(rows)
    if st.f_bavail * st.f_frsize < need:
        raise RuntimeError(f"L{layer}: not enough free space ({need} bytes required)")
    key = f"ds41h-engram v1 L{layer} rows={rows} {key_bytes}"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(fd, need)
        header = bytearray(4096)
        header[:8] = b"DS41HENG"
        GEOM.pack_into(header, 8, 1, 1, rows, DIM, SDIM, DATA_OFF,
                        DATA_OFF + DIM, PACKED_STRIDE, PACKED_STRIDE, need)
        k = key.encode()[:880]
        struct.pack_into("<I", header, 128, len(k))
        header[132:132 + len(k)] = k
        struct.pack_into("<I", header, 1024, 4)
        # Four shards complete, just like the original stock loader. Do not set
        # them until actual bytes are copied. The table is not visible before.
        header[1028:1036] = bytes((DONE, DONE)) * 4
        struct.pack_into("<I", header, 120, READY)
        if os.write(fd, header) != len(header):
            raise OSError("cannot write table header")
        digest = copy_rows(src, w_off, s_off, rows, fd)
        h = f"{key} payload={digest}".encode()[:880]
        struct.pack_into("<I", header, 128, len(h))
        header[132:132+len(h)] = h
        os.pwrite(fd, header, 0)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    else:
        os.close(fd)
    os.replace(tmp, target)
    print(f"L{layer}: published {target}; checking with R12's reader", flush=True)
    validate(destination, layer, rows)
    print(f"L{layer}: table ready: {target}", flush=True)


def structural_fingerprint(model: Path, layer: int) -> str:
    """Checkpoint metadata, derived from the model index, not mtime-only."""
    d = json.loads((model / "model.safetensors.index.json").read_text())
    # This is stable for the same structured model index, matching vol version.
    digest = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return f"layer={layer} model_index={digest}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--destination", type=Path, default=Path("/dev/shm"))
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 14])
    args = ap.parse_args()
    for layer in args.layers:
        if layer not in reader.LAYERS:
            raise ValueError(f"R12 phys supports only layers {reader.LAYERS}")
        ensure_one(args.model, args.destination, layer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
