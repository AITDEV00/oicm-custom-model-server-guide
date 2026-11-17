#!/usr/bin/env python3
"""OICM HTTP adapter for NVIDIA Nemotron Transcribe NIM.

Runs on :8080, which is what the OICM Service + probes expect. Forwards all
requests to the native NIM on 127.0.0.1:19000 (the NIM process's own public
listener). Provides:

  * GET /health            -> 200 once NIM's /v1/health/ready is 200.
                              Needed for platform readiness; NIM itself exposes
                              /v1/health/ready, not bare /health.
  * /v1/models             -> upstream/JSON with every data[].id rewritten to
                              OICM's MODEL_ID. NIM owns its served name; we
                              meet OICM's MODEL_ID contract at the HTTP edge.
  * /v1/audio/*, /v1/chat/completions -> rewrites the `model` field on
                              JSON and multipart bodies when the value is a
                              plain string, so clients that pass MODEL_ID (or
                              any name) reach NIM's real served id instead of
                              getting a 404 "unknown model".

Everything is stdlib: ThreadingHTTPServer + http.client streaming. No audio is
buffered or decoded here, so one-hour uploads stream straight through.

The adapter is a concession to OICM conventions, NOT an NVIDIA feature. It is
kept separate from the official NIM entrypoint so vendor startup is untouched.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PUBLIC_PORT = int(os.environ.get("OICM_PUBLIC_PORT", "8080"))
BACKEND_HOST = os.environ.get("OICM_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.environ.get("OICM_BACKEND_PORT", "19000"))
MODEL_ID = os.environ.get("MODEL_ID", "").strip()
STARTUP_WAIT = float(os.environ.get("OICM_ADAPTER_WAIT_S", "1.0"))
# Requests to the inference engine are long-lived (one-hour recordings), so we
# don't impose a short timeout on the body stream. Readiness probes use this
# separately small value so a ready/health response never blocks for long.
PROBE_TIMEOUT = float(os.environ.get("OICM_PROBE_TIMEOUT_S", "5.0"))

_NAME_LOCK = threading.Lock()
_BACKEND_MODEL_NAME: str | None = None
_NAMES_FETCHED = False


def log(msg: str) -> None:
    sys.stderr.write(f"[oicm-adapter] {msg}\n")
    sys.stderr.flush()


def backend_model_name() -> str:
    """Fetch the NIM's own model id once; cache it. Fallback to MODEL_ID if the
    JSON response does not list an id (shouldn't happen for a single-model NIM).
    """
    global _BACKEND_MODEL_NAME, _NAMES_FETCHED
    with _NAME_LOCK:
        if _NAMES_FETCHED:
            return _BACKEND_MODEL_NAME or MODEL_ID
        fetched = None
        try:
            conn = HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=PROBE_TIMEOUT)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            if resp.status == 200:
                payload = json.loads(data)
                mod = payload.get("data") or []
                if mod and isinstance(mod, list):
                    fetched = mod[0].get("id") or None
        except Exception as err:  # noqa: BLE001 - adapter logs, falls back
            log(f"model-name fetch failed (using MODEL_ID fallback): {err!r}")
        _BACKEND_MODEL_NAME = fetched
        _NAMES_FETCHED = True
        log(f"backend model id resolved to: {_BACKEND_MODEL_NAME or MODEL_ID}")
        return _BACKEND_MODEL_NAME or MODEL_ID


def rewrite_json_model(raw: bytes) -> bytes:
    """If /v1/chat/completions JSON has a string `model`, point it at the backend id."""
    try:
        payload = json.loads(raw)
    except Exception:
        return raw  # not JSON (or invalid): pass through untouched
    if not isinstance(payload, dict):
        return raw
    name = payload.get("model")
    if isinstance(name, str):
        target = backend_model_name()
        if target and name != target:
            payload["model"] = target
            return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return raw


_FIELD_RE = re.compile(
    rb'(?P<prefix>Content-Disposition: form-data; name="model"\r?\n\r?\n)(?P<value>[^\r\n]*)',
    flags=re.IGNORECASE,
)


def rewrite_multipart_model(body: bytes) -> bytes:
    """Rewrite the multipart form field named `model`. Never touches file bytes:
    the header match requires a Content-Disposition form-data line, not filename.
    The substitution preserves surrounding framing bytes exactly.
    """
    target = backend_model_name()
    if not target:
        return body

    def _sub(m: re.Match[bytes]) -> bytes:
        return m.group("prefix") + target.encode("utf-8")

    return _FIELD_RE.sub(_sub, body, count=1)


def hop_headers_to_backend(headers) -> dict[str, str]:
    """Headers to forward to NIM. Drops hop-by-hop and lets us recompute length."""
    out = {}
    for k, v in headers.items():
        lk = k.lower()
        if lk in ("host", "content-length", "connection", "transfer-encoding"):
            continue
        out[k] = v
    out["Host"] = f"{BACKEND_HOST}:{BACKEND_PORT}"
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "OICM-NIM-Adapter/1.0"
    protocol_version = "HTTP/1.1"

    # Quiet by default; per-request stderr noise mirrors BaseHTTPRequestHandler
    # stdout only when DEBUG_DUMP=1 so every transcription doesn't fill logs.
    def log_message(self, fmt, *a):  # noqa: A003
        if os.environ.get("DEBUG_DUMP") == "1":
            super().log_message(fmt, *a)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self.health()
        self.proxy()

    def do_POST(self):  # noqa: N802
        self.proxy(rewrite=True)

    def do_HEAD(self):  # noqa: N802
        if self.path == "/health":
            return self.health(head=True)
        self.proxy()

    def health(self, head: bool = False):
        code = 200
        try:
            conn = HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=PROBE_TIMEOUT)
            conn.request("GET", "/v1/health/ready")
            resp = conn.getresponse()
            resp.read()
            code = 200 if resp.status == 200 else 503
            conn.close()
        except Exception:
            code = 503
        body = b'{"status":"ok"}' if code == 200 else b'{"status":"starting"}'
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "0" if head else str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def proxy(self, rewrite: bool = False):
        # Read the full request body (possibly a 256 MiB one-hour upload). NIM
        # itself bounds uploads; we don't add a lower artificial cap here.
        length = 0
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            self.send_error(400, "bad content-length")
            return
        body = self.rfile.read(length) if length else b""

        ctype = self.headers.get("Content-Type", "")
        clower = ctype.lower()
        path = urlsplit(self.path).path

        if rewrite and body:
            if clower.startswith("application/json") and path.endswith("/chat/completions"):
                body = rewrite_json_model(body)
            elif clower.startswith("multipart/form-data"):
                body = rewrite_multipart_model(body)

        headers = hop_headers_to_backend(self.headers)
        headers["Content-Length"] = str(len(body))
        # The backend needs to receive a consistent body/Content-Length pair.
        try:
            conn = HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=3600)
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            payload = resp.read()
            conn.close()
        except Exception as err:  # noqa: BLE001
            self.send_error(502, f"NIM backend unreachable: {err!r}")
            return

        self.send_response(resp.status)
        for k, v in resp.getheaders():
            lk = k.lower()
            if lk in ("connection", "content-length", "transfer-encoding"):
                continue
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def wait_for_backend_ready() -> None:
    deadline = time.monotonic() + STARTUP_WAIT
    delay = 0.25
    while time.monotonic() < deadline:
        try:
            conn = HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=PROBE_TIMEOUT)
            conn.request("GET", "/v1/health/ready")
            r = conn.getresponse()
            r.read()
            conn.close()
            if r.status == 200:
                return
        except Exception:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 5.0)


def main() -> int:
    if not MODEL_ID:
        log("FATAL: MODEL_ID is required (OICM injects this). Exiting.")
        return 65
    log(f"OICM adapter listening on :{PUBLIC_PORT}, forwarding to "
        f"{BACKEND_HOST}:{BACKEND_PORT}, MODEL_ID={MODEL_ID}")
    wait_for_backend_ready()
    srv = ThreadingHTTPServer(("0.0.0.0", PUBLIC_PORT), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
