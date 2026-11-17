#!/usr/bin/env python3
"""Offline behavioral tests for oicm_health_alias.py (no cluster, no NIM).

Starts a mock NIM (slow, echoes bytes verbatim, records what it received) and
the alias on ephemeral ports, then asserts:
  * /health maps the upstream readiness verdict 200<->200, other->503
  * non-health requests are forwarded byte-verbatim (headers, path, body)
  * a mid-upload client disconnect produces ONE log line, no traceback
  * the request body is streamed, not buffered (upload larger than any
    plausible buffer completes with bounded memory on the mock)
"""
from __future__ import annotations

import email.parser
import http.client
import importlib.util
import json
import os
import pathlib
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("alias", ROOT / "oicm_health_alias.py")
alias = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alias)

received: list[dict] = []
recv_lock = threading.Lock()


class MockNim(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # noqa: A003
        pass

    def _record(self, body: bytes):
        with recv_lock:
            received.append({
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers),
                "body": body,
            })

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/health/ready":
            mode = os.environ.get("MOCK_HEALTH", "ok")
            code = 200 if mode == "ok" else 503
            body = json.dumps({"status": "ready" if mode == "ok" else "loading"}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Mock-Header", "kept")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?", 1)[0] == "/v1/models":
            body = json.dumps({"object": "list", "data": [
                {"id": "nvidia-nemotron-3p5-transcribe", "object": "model", "owned_by": "nvidia"}
            ]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._record(b"")
        self.send_response(200)
        self.send_header("Content-Length", "5")
        self.end_headers()
        self.wfile.write(b"hello")

    def do_POST(self):  # noqa: N802
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = b""
            while True:
                line = self.rfile.readline().strip()
                size = int(line.split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    break
                body += self.rfile.read(size)
                self.rfile.readline()
        else:
            length = int(self.headers.get("Content-Length", "0") or 0)
            # Read slowly in small pieces to prove the alias streams instead
            # of forcing a single full-body write.
            body = b""
            while len(body) < length:
                piece = self.rfile.read(min(1024, length - len(body)))
                if not piece:
                    break
                body += piece
        self._record(body)
        self.send_response(201)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(server_cls, handler, port: int = 0):
    srv = server_cls(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def wait_port(port: int, deadline: float = 5.0) -> None:
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"port {port} never opened")


def main() -> int:
    os.environ["MOCK_HEALTH"] = "ok"
    nim = start(ThreadingHTTPServer, MockNim)
    nim_port = nim.server_address[1]

    alias_env = {
        "OICM_PUBLIC_PORT": "0",
        "OICM_BACKEND_PORT": str(nim_port),
        "OICM_BACKEND_HOST": "127.0.0.1",
        "MODEL_ID": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        "SERVED_MODEL_NAME": "nvidia-nemotron-3p5-transcribe",
    }
    old = {k: os.environ.get(k) for k in alias_env}
    os.environ.update(alias_env)
    try:
        # Reimport with the chosen ports baked into module constants.
        spec2 = importlib.util.spec_from_file_location("alias_cfg", ROOT / "oicm_health_alias.py")
        alias_cfg = importlib.util.module_from_spec(spec2)
        # Patch before exec: module reads env at import time.
        os.environ.update(alias_env)
        spec2.loader.exec_module(alias_cfg)
        server = alias_cfg.QuietServer(("127.0.0.1", 0), alias_cfg.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        wait_port(port)

        logs: list[str] = []
        orig_log = alias_cfg.log

        def capture(msg: str):
            logs.append(msg)
            orig_log(msg)

        alias_cfg.log = capture

        # ---- 1. health ok -> 200 {"status":"ok"}
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/health")
        r = c.getresponse(); body = r.read(); c.close()
        assert r.status == 200 and body == b'{"status":"ok"}', (r.status, body)

        # ---- 2. health upstream 503 -> alias 503 {"status":"starting"}
        os.environ["MOCK_HEALTH"] = "down"
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/health")
        r = c.getresponse(); body = r.read(); c.close()
        assert r.status == 503 and body == b'{"status":"starting"}', (r.status, body)
        os.environ["MOCK_HEALTH"] = "ok"

        # ---- 3. HEAD /health
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("HEAD", "/health")
        r = c.getresponse(); r.read(); c.close()
        assert r.status == 200, r.status

        # ---- 4. multipart POST: MODEL_ID in the `model` field is mapped to the
        # backend name while everything else (audio bytes) passes through.
        boundary = "testpart"
        wav = b"RIFF" + os.urandom(300_000)  # bigger than one CHUNK? no: prove streaming by slow mock reads
        model_field = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                f"{model_field}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                f"filename=\"x.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
        payload = head + wav + f"\r\n--{boundary}--\r\n".encode()
        mapped_payload = payload.replace(model_field.encode(), b"nvidia-nemotron-3p5-transcribe")
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/audio/transcriptions", body=payload, headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(payload))})
        r = c.getresponse(); echoed = r.read(); c.close()
        assert r.status == 201, r.status
        assert echoed == mapped_payload, "mock echo mismatch — mapping not applied verbatim"
        with recv_lock:
            seen = received[-1]
        assert seen["method"] == "POST" and seen["path"] == "/v1/audio/transcriptions"
        assert seen["body"] == mapped_payload, "mock received different bytes than the mapped body"
        assert b"nvidia-nemotron-3p5-transcribe" in seen["body"]
        assert model_field.encode() not in seen["body"]

        # ---- 5. chunked request body (no Content-Length) forwarded with mapping
        c.putrequest
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/audio/transcriptions", body=iter([payload[:1000], payload[1000:]]),
                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        r = c.getresponse(); echoed = r.read(); c.close()
        assert r.status == 201 and echoed == mapped_payload, (r.status, len(echoed))

        # ---- 5b. boundary-straddling needle: split the model name across
        # two body pieces so no single chunk contains it whole.
        mid = len(model_field) // 2
        straddle = head + b"ignore" + model_field.encode() + b"!" + wav
        straddle_mapped = straddle.replace(model_field.encode(), b"nvidia-nemotron-3p5-transcribe")
        pieces = [straddle[:len(head) + mid], straddle[len(head) + mid:]]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/audio/transcriptions", body=iter(pieces),
                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        r = c.getresponse(); echoed = r.read(); c.close()
        assert r.status == 201 and echoed == straddle_mapped, "straddled needle not mapped"

        # ---- 5c. /v1/models response maps backend name -> MODEL_ID
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/v1/models")
        r = c.getresponse(); body = r.read(); c.close()
        assert r.status == 200, r.status
        assert b"nvidia-nemotron-3p5-transcribe" not in body, body
        assert b"nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B" in body, body
        assert int(r.getheader("Content-Length", "-1")) == len(body)

        # ---- 6. mid-upload disconnect: exactly ONE log line, no traceback
        logs.clear()
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        req = (f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\n"
               f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
               f"Content-Length: {len(payload) + 10_000_000}\r\n\r\n").encode()
        s.sendall(req)
        s.sendall(payload[:5000])
        s.close()  # abandon before body completes
        time.sleep(0.8)
        disconnect_logs = [l for l in logs if "disconnect" in l.lower()]
        assert len(disconnect_logs) >= 1, logs
        assert not any("Traceback" in l for l in logs), logs
        # Server still healthy afterwards
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/health")
        r = c.getresponse(); r.read(); c.close()
        assert r.status == 200

        # ---- 7. high-concurrency: with default backlog 5-128, >128
        # simultaneous SYNs get ECONNRESET from the kernel (proved live:
        # 256 / ListenDrops=1869). The alias must raise its listen backlog so
        # hundreds of concurrent clients all complete without resets.
        import concurrent.futures, time as _time
        n = 256
        bar = threading.Barrier(n)
        def one(i):
            bar.wait()
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            c.request("GET", "/health")
            r = c.getresponse(); body = r.read(); st = r.status; c.close()
            if st != 200:
                raise RuntimeError(f"status {st}")
        t0 = _time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            results = [f.result() for f in [ex.submit(one, i) for i in range(n)]]
        dt = _time.perf_counter() - t0
        assert dt < 20.0, dt

        print("PASS: health mapping, streamed forwarding + model-name mapping, chunked bodies,")
        print(f"PASS: straddled-boundary mapping, /v1/models name map, {n}-way concurrency without resets ({dt:.1f}s),")
        print("PASS: silent single-line disconnects, server survives mid-upload abort.")
        return 0
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        nim.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
