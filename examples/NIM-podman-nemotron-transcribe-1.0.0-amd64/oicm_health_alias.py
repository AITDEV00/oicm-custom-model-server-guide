#!/usr/bin/env python3
"""KISS OICM edge for the Nemotron Transcribe NIM: /health alias + name map.

Jobs (the ONLY deviations from pure pass-through):
  * GET/HEAD /health  -> NIM's readiness route (default /v1/health/ready),
                         200 {"status":"ok"} or 503 {"status":"starting"}.
  * Request bodies (application/json, multipart/form-data): a bounded
                         streaming byte-replace MODEL_ID -> SERVED_MODEL_NAME.
    Why here: the NIM frontend registers its model id against the vendor
    regex [a-z][a-z0-9_-]{0,63} and EXITS when the name violates it, so
    OICM's MODEL_ID (uppercase + '/' + '.') can never be the backend name.
    The map therefore lives at the HTTP edge as bytes.replace over the
    streamed body (no parsing, no buffering, no field-order assumptions).
  * GET/HEAD /v1/models responses: SERVED_MODEL_NAME -> MODEL_ID (the tiny
    model listing is the one response OICM matches against MODEL_ID).
  * Everything else    -> forwarded byte-verbatim.

Robustness rules (from the 2026-11-17 adapter traceback flood):
  1. STREAM, never buffer. The request body is handed to http.client as a
     generator, which relays it to the NIM in bounded chunks; the response is
     relayed the same way. A disconnect aborts only its own connection.
     The only buffered response is /v1/models (~hundreds of bytes).
  2. A disconnect is a one-line log, never a traceback.
  3. No Content-Length bookkeeping on the response: the upstream answer is
     forwarded with connection-close framing, which is always correct for
     HTTP/1.1 one-shot requests and cannot desync.
  4. Nothing shared between connections except the backend address; a thread
     per connection; failures in one cannot touch another.
"""
from __future__ import annotations

import http.client
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PUBLIC_PORT = int(os.environ.get("OICM_PUBLIC_PORT", "8080"))
BACKEND_HOST = os.environ.get("OICM_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.environ.get("OICM_BACKEND_PORT", "19000"))
HEALTH_UPSTREAM_PATH = os.environ.get("OICM_HEALTH_UPSTREAM", "/v1/health/ready")
# Same env the vendor wrapper reads (serve-nemotron-transcribe:109) so the
# alias and the NIM can never disagree about the backend name.
BACKEND_NAME = os.environ.get("SERVED_MODEL_NAME", "").strip()
# OICM's contract name, injected by the platform.
MODEL_ID = os.environ.get("MODEL_ID", "").strip()
CHUNK = 64 * 1024
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "upgrade", "host"}


def log(msg: str) -> None:
    sys.stderr.write(f"[health-alias] {msg}\n")
    sys.stderr.flush()


def stream_replace(chunks, needle: bytes, repl: bytes):
    """Yield body bytes with every complete occurrence of needle replaced.

    Consumes the `chunks` generator (each item a bounded block of body
    bytes). Holds back the last len(needle)-1 bytes of each block so a
    needle that straddles a boundary is still caught. Memory is bounded by
    CHUNK + len(needle). needle and repl cannot overlap (uppercase/slash vs
    lowercase vendor name), so a replacement cannot synthesize a new needle.
    """
    keep = len(needle) - 1
    hold = b""
    while True:
        data = next(chunks, b"")
        if not data:
            if hold:
                yield hold
            return
        buf = hold + data
        head, tail = (buf[:-keep], buf[-keep:]) if keep else (buf, b"")
        yield head.replace(needle, repl)
        hold = tail


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OICM-NIM-HealthAlias/2.0"

    def log_message(self, fmt, *args):  # noqa: A003 — quiet unless DEBUG_DUMP=1
        if os.environ.get("DEBUG_DUMP") == "1":
            super().log_message(fmt, *args)

    # ------------------------------------------------------------- helpers
    def _is_health(self) -> bool:
        return self.path.split("?", 1)[0] == "/health"

    def _client_gone(self, where: str) -> None:
        log(f"client {self.client_address} disconnected during {where}")

    def _health(self, head_only: bool) -> None:
        """Proxy NIM's readiness verdict; any upstream failure maps to 503."""
        code = 503
        try:
            conn = http.client.HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=5)
            try:
                conn.request("GET", HEALTH_UPSTREAM_PATH)
                resp = conn.getresponse()
                resp.read()
                code = resp.status
            finally:
                conn.close()
        except Exception as err:  # noqa: BLE001 — any upstream failure = not ready
            log(f"health upstream {type(err).__name__}")
        body = b'{"status":"ok"}' if code == 200 else b'{"status":"starting"}'
        try:
            self.send_response(200 if code == 200 else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "0" if head_only else str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self._client_gone("health response")

    def _body_stream(self, has_length: bool, length: int, chunked: bool):
        """Generator yielding bounded chunks of the client request body."""
        if chunked:
            # Minimal RFC 7230 chunked decoder: size line, data, CRLF, repeat.
            # Needed because a keep-alive chunked request has no EOF to read to.
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    return
                try:
                    size = int(line.strip().split(b";", 1)[0], 16)
                except ValueError:
                    return
                if size == 0:
                    while True:  # trailers until blank line
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            return
                remaining = size
                while remaining > 0:
                    data = self.rfile.read(min(CHUNK, remaining))
                    if not data:
                        return
                    remaining -= len(data)
                    yield data
                self.rfile.read(2)  # trailing CRLF after each chunk
        elif has_length:
            remaining = length
            while remaining > 0:
                data = self.rfile.read(min(CHUNK, remaining))
                if not data:
                    return
                remaining -= len(data)
                yield data
        else:
            while True:
                data = self.rfile.read(CHUNK)
                if not data:
                    return
                yield data

    def _forward(self) -> None:
        """Streaming pass-through; request bodies get the name map applied."""
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
        headers["Host"] = f"{BACKEND_HOST}:{BACKEND_PORT}"
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        has_length = "Content-Length" in self.headers
        chunked = "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
        has_body = self.command not in ("GET", "HEAD")
        body = self._body_stream(has_length, length, chunked) if has_body else None
        if has_body and MODEL_ID and BACKEND_NAME and MODEL_ID != BACKEND_NAME:
            # Map OICM's name to the backend name while streaming. Applies to
            # every body type; bytes not containing the needle pass through
            # unchanged, so audio payloads are untouched in practice.
            body = stream_replace(body, MODEL_ID.encode(), BACKEND_NAME.encode())
        try:
            upstream = http.client.HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=3600)
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
        except (BrokenPipeError, ConnectionResetError) as err:
            # The CLIENT vanished mid-request: nothing to answer, one line.
            self._client_gone(f"{self.command} body ({type(err).__name__})")
            return
        except (ConnectionRefusedError, OSError) as err:
            # The UPSTREAM is unavailable (NIM still starting or down): answer
            # 503 like /health does, do not mislabel it as a client problem.
            log(f"upstream unavailable for {self.command} {self.path.split('?',1)[0]} "
                f"({type(err).__name__}); responding 503")
            try:
                self.send_response(503, "Service Unavailable")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "21")
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(b'{"status":"starting"}')
            except (BrokenPipeError, ConnectionResetError):
                self._client_gone("503 response")
            return
        models_reply = (
            self.command in ("GET", "HEAD")
            and self.path.split("?", 1)[0] == "/v1/models"
            and response.status == 200
            and "application/json" in (response.getheader("Content-Type") or "").lower()
            and MODEL_ID and BACKEND_NAME and MODEL_ID != BACKEND_NAME
        )
        try:
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() in HOP_HEADERS:
                    continue
                if models_reply and key.lower() == "content-length":
                    continue  # recomputed below after the name swap
                self.send_header(key, value)
            # Connection-close framing: correct for any response, no length
            # bookkeeping, no desync possible.
            self.send_header("Connection", "close")
            if models_reply:
                payload = response.read().replace(BACKEND_NAME.encode(), MODEL_ID.encode())
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)
                return
            self.end_headers()
            if self.command != "HEAD":
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            self._client_gone("response relay")
        finally:
            try:
                upstream.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- methods
    def do_GET(self):  # noqa: N802
        if self._is_health():
            self._health(head_only=False)
        else:
            self._forward()

    def do_HEAD(self):  # noqa: N802
        if self._is_health():
            self._health(head_only=True)
        else:
            self._forward()

    def do_POST(self):  # noqa: N802
        self._forward()

    def do_PUT(self):  # noqa: N802
        self._forward()

    def do_DELETE(self):  # noqa: N802
        self._forward()

    def do_PATCH(self):  # noqa: N802
        self._forward()

    def do_OPTIONS(self):  # noqa: N802
        self._forward()

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self._client_gone("request read")
            self.close_connection = True


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # socketserver's default backlog (request_queue_size) is 5-128 depending
    # on kernel default; with TCP accept-queue overflow the kernel RSTs the
    # excess SYNs AFTER client connect() returns, surfacing as "Connection
    # reset by peer" exactly at 128 concurrent. Match the NIM frontend which
    # sets SOMAXCONN=4096; 256-1000 concurrent clients fit without drops.
    request_queue_size = 8192

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            log(f"client {client_address} disconnected")
            return
        log(f"error from {client_address}: {type(exc).__name__}")


def main() -> int:
    if not MODEL_ID:
        log("FATAL: MODEL_ID is required (OICM injects this). Exiting.")
        return 65
    mapping = (f"; name map {MODEL_ID} <-> {BACKEND_NAME}"
               if (MODEL_ID and BACKEND_NAME and MODEL_ID != BACKEND_NAME)
               else "; name map disabled (names equal or unset)")
    log(f"/health alias on :{PUBLIC_PORT} -> {BACKEND_HOST}:{BACKEND_PORT} "
        f"(upstream {HEALTH_UPSTREAM_PATH}){mapping}")
    server = QuietServer(("0.0.0.0", PUBLIC_PORT), Handler)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
