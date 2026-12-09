"""Byte-level test using R12's own HostTable reader, with no GPU required."""
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
import engram_ensure as e


def input_bytes(layer, model):
    e.reader.LAYERS = (1, 14)
    rows = 131073
    weight = np.arange(rows * 256, dtype=np.uint64).astype(np.uint8).reshape(rows, 256)
    scales = np.arange(rows * 8, dtype=np.uint64).astype(np.uint8).reshape(rows, 8)
    wname = f"layers.{layer}.engram.embed.weight"
    sname = f"layers.{layer}.engram.embed.scale"
    header = {wname: {"dtype": "F8_E4M3", "shape": [rows, 256], "data_offsets": [0, rows * 256]},
              sname: {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [rows * 256, rows * 264]}}
    blob = json.dumps(header).encode()
    shard = model / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(blob)) + blob + weight.tobytes() + scales.tobytes())
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {wname: shard.name, sname: shard.name}})
    )
    return weight, scales


with tempfile.TemporaryDirectory() as root:
    model, out = Path(root) / "model", Path(root) / "shm"
    model.mkdir(); out.mkdir()
    weight, scales = input_bytes(1, model)
    e.ensure_one(model, out, 1)
    candidates = list(out.glob("*.bin"))
    assert len(candidates) == 1
    table = e.reader.HostTable(1, directory=str(out), rows=weight.shape[0])
    for row in [0, 1, 31, 32, 65535, 65536, weight.shape[0] - 1]:
        # HostTable.host_record returns only weight+scale (264 B), not padding.
        expect = weight[row].tobytes() + scales[row].tobytes()
        assert table.host_record(row) == expect, f"row {row} mismatch"
    expected = b"".join(
        weight[i].tobytes() + scales[i].tobytes() + b"\0" * 8
        for i in range(weight.shape[0])
    )
    with candidates[0].open("rb") as f:
        f.seek(e.DATA_OFF)
        packed = f.read(len(expected))
    assert packed == expected, "packed bytes differ (including padding): one-pass copy failed"
    print("PASS: every packed row and padding byte matches the source")
    # HostTable.close does not release mmap: keep the C anchor alive per R12.
    del table
    e.copy_rows = lambda *_args: (_ for _ in ()).throw(RuntimeError("rewrote a valid table"))
    e.ensure_one(model, out, 1)
    print("PASS: on-demand creation and idempotent reopen")
