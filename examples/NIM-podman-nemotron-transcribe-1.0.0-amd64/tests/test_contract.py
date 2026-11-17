#!/usr/bin/env python3
"""Unit contract checks for the OICM NIM image recipe.

CPU/no-network only. These assert what the OTHER files say and what the adapter
rewrites. They do not prove NIM startup, H200 checkpoint loading, or that the
NIM tolerates a read-only PVC in production (even though the runtime comment
says it does). GPU validation lives in validate-rootless-local.sh.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def load_module(filename: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestAdapter(unittest.TestCase):
    def test_json_model_rewrite(self):
        m = load_module("oicm_nim_adapter.py", "oicm_adapter")
        m.MODEL_ID = "custom/model"
        # Prepopulate cached backend id to avoid HTTP fetch.
        m._BACKEND_MODEL_NAME = "nvidia/nemotron-transcribe"
        m._NAMES_FETCHED = True
        src = b'{"model":"custom/model","messages":[{"role":"user"}]}'
        out = m.rewrite_json_model(src)
        self.assertIn(b'"model": "nvidia/nemotron-transcribe"', out)

    def test_multipart_rewrite_keeps_file_bytes(self):
        m = load_module("oicm_nim_adapter.py", "oicm_adapter")
        m.MODEL_ID = "custom/model"
        m._BACKEND_MODEL_NAME = "nvidia/nemotron-transcribe"
        m._NAMES_FETCHED = True
        body = (
            b"--A\r\n"
            b'Content-Disposition: form-data; name="model"\r\n\r\n'
            b"custom/model\r\n"
            b"--A\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            b"RIFF\x00\x01binary\r\n"
            b"--A--\r\n"
        )
        out = m.rewrite_multipart_model(body)
        self.assertNotIn(b"custom/model", out)
        self.assertIn(b"nvidia/nemotron-transcribe", out)
        self.assertIn(b"RIFF\x00\x01binary", out)

    def test_multipart_no_model_field_unchanged(self):
        m = load_module("oicm_nim_adapter.py", "oicm_adapter")
        body = b"--A\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nRIFF\r\n--A--\r\n"
        self.assertEqual(m.rewrite_multipart_model(body), body)


class TestOIDCArgumentSource(unittest.TestCase):
    def test_normalizer_nul_roundtrip(self):
        # Exercise the canonical normalizer via `-m arg_normalizer --argv-nul`.
        out = subprocess.run(
            [sys.executable, "-m", "arg_normalizer", "--argv-nul"],
            cwd=ROOT,
            input=b"",
            env={**os.environ, "EXTRA_ARGS": "--max-num-seqs 16 --api-server-count 2"},
            capture_output=True,
            check=True,
        )
        self.assertTrue(out.stdout.endswith(b"\0"))
        toks = [t for t in out.stdout.split(b"\0") if t]
        self.assertEqual(toks, [b"--max-num-seqs=16", b"--api-server-count=2"])

    def test_startup_blocks_nim_owned_flags(self):
        src = (ROOT / "startup.sh").read_text()
        for flag in ("--model-dir", "--served-model-name", "--host", "--port", "--internal-port"):
            self.assertIn(flag, src)

    def test_startup_hard_fails_when_root_writable(self):
        src = (ROOT / "startup.sh").read_text()
        self.assertIn("/opt/nim/.nim-opt-write", src)
        self.assertIn("/.nim-root-write", src)
        self.assertIn("exit 74", src)

    def test_workspace_does_not_require_bind_or_symlink(self):
        src = (ROOT / "startup.sh").read_text()
        # The vendor runtime proves a read-only workspace works; we must NOT
        # copy /opt/nim/workspace or use `mount --bind` / privileged overlay.
        self.assertNotIn("mount --bind", src)
        self.assertIn('NIM_DISABLE_MODEL_DOWNLOAD=true', src)


class TestDockerfile(unittest.TestCase):
    def test_uses_nim_base_and_user(self):
        src = (ROOT / "Dockerfile").read_text()
        self.assertIn("nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0", src)
        self.assertIn("USER 10000:10000", src)
        # Prebuilt, no fetching NeMo or building GPU wheels in this layer.
        self.assertNotIn("pip install", src)
        self.assertNotIn("git clone", src)


if __name__ == "__main__":
    unittest.main()
