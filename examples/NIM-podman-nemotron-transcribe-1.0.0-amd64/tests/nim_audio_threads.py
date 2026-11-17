#!/usr/bin/env python3
"""Bounded unique-WAV burst against one *existing* NIM HTTP listener."""
import argparse
import concurrent.futures
import hashlib
import http.client
import io
import json
import os
import struct
import threading
import time
import subprocess
import wave
from statistics import mean, median

MODEL = os.environ.get("STRESS_MODEL", "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")


def clips(count):
    source = "/usr/local/lib/python3.12/dist-packages/nemotron_transcribe/data/warmup_speech.wav"
    with wave.open(source, "rb") as src:
        assert src.getparams().framerate == 16000
        assert src.getparams().sampwidth == 2
        assert src.getparams().nchannels == 1
        duration = src.getnframes() / src.getframerate()
        raw = src.readframes(src.getnframes())
    originals = list(struct.unpack(f"<{len(raw)//2}h", raw))
    result = []
    assert 1 <= count <= 7680, 'bound harness generation to ten waves (memory cap)'
    for index in range(count):
        offset = (index * 13007) % len(originals)
        rotated = originals[offset:] + originals[:offset]
        gain = 0.70 + (index // 64) * 0.003 + (index % 64) / 2000.0
        samples = [max(-32768, min(32767, round(x * gain))) for x in rotated]
        content = io.BytesIO()
        with wave.open(content, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        result.append(content.getvalue())
    assert len({hashlib.sha256(body).digest() for body in result}) == count
    return duration, result


def resources():
    cpu = {}
    with open("/sys/fs/cgroup/cpu.stat") as f:
        for line in f:
            key, value = line.split()
            cpu[key] = int(value)
    return {"usage_s": cpu["usage_usec"] / 1e6,
            "throttled_s": cpu["throttled_usec"] / 1e6,
            "nr_throttled": cpu["nr_throttled"],
            "client_cpu_s": sum(os.times()[:2]),
            "memory_bytes": int(open("/sys/fs/cgroup/memory.current").read())}


def main(args):
    duration, audio = clips(args.concurrency)
    boundary = "nim-stress-part"
    payloads = []
    for index, wav in enumerate(audio):
        header = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{MODEL}\r\n"
                  f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                  f"filename=\"unique-speech-{index:03d}.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
        payloads.append(header + wav + f"\r\n--{boundary}--\r\n".encode())
    barrier = threading.Barrier(len(payloads))
    state = {"t0": None, "before": None, "gpu": None}
    resources_lock = threading.Lock()

    def one(index):
        barrier.wait()
        with resources_lock:
            if state["t0"] is None:
                state["t0"] = time.perf_counter()
                state["before"] = resources()
                state["gpu"] = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "--loop-ms=200"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = state["t0"]
        body = payloads[index]
        start = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=900)
        record = {"index": index, "status": 0, "elapsed_s": None,
                  "response_elapsed_s": None, "text": None, "error": None}
        try:
            conn.request("POST", "/v1/audio/transcriptions", body=body, headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)), "Connection": "close"})
            response = conn.getresponse()
            record["response_elapsed_s"] = time.perf_counter() - t0
            raw = response.read()
            record["status"] = response.status
            reply = json.loads(raw)
            if response.status == 200:
                record["text"] = reply.get("text")
            else:
                record["error"] = reply
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:800]
        finally:
            conn.close()
        record["elapsed_s"] = time.perf_counter() - start
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(one, i) for i in range(args.concurrency)]
        results = []
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"status": 0, "elapsed_s": time.perf_counter()-(state["t0"] or time.perf_counter()),
                                "text": None, "error": f"Harness: {type(exc).__name__}: {exc}"})
            if len(results) % 32 == 0:
                print(f"progress {len(results)}/{args.concurrency}", flush=True)
    # Read the shared state only AFTER the workers have populated it.
    t0 = state["t0"]
    before = state["before"]
    gpu = state["gpu"]
    wall = time.perf_counter() - t0
    gpu.terminate()
    gpu_text, _ = gpu.communicate(timeout=10)
    gpu_values = []
    for line in gpu_text.splitlines():
        try:
            utilization, memory = map(int, line.split(", "))
            gpu_values.append({"gpu_util_percent": utilization, "gpu_memory_mib": memory})
        except ValueError:
            pass
    after = resources()
    latencies = sorted(r["elapsed_s"] for r in results)
    errors = [r for r in results if r["status"] != 200 or not r["text"]]
    good = [r for r in results if r["status"] == 200 and r["text"]]
    ipq = lambda q: latencies[max(0, min(len(latencies)-1, int(len(latencies)*q + 0.999999)-1))]
    summary = {
        "port": args.port,
        "requests": len(results),
        "unique_clips": len({hashlib.sha256(x).digest() for x in audio}),
        "audio_source": "NIM bundled warmup_speech.wav; hash-distinct full-duration rotations and PCM gain variants",
        "clip_seconds": duration,
        "total_audio_seconds": len(results)*duration,
        "wall_seconds": wall,
        "successes": len(good),
        "errors": errors[:20],
        "latency_seconds": {"min": latencies[0], "mean": mean(latencies),
                            "p50": median(latencies), "p95": ipq(.95), "p99": ipq(.99), "max": latencies[-1]},
        "per_request_RTF": {"mean": mean(latencies)/duration,
                            "p50": median(latencies)/duration,
                            "p95": ipq(.95)/duration, "max": latencies[-1]/duration},
        "aggregate_audio_seconds_per_wall_second": duration*len(good)/wall,
        "completed_requests_per_second": len(good)/wall,
        "cpu": {"used_cores_mean": (after["usage_s"]-before["usage_s"])/wall,
                "throttle_delta_seconds": after["throttled_s"]-before["throttled_s"],
                "throttled_period_delta": after["nr_throttled"]-before["nr_throttled"],
                "client_cores_mean": (after["client_cpu_s"]-before["client_cpu_s"])/wall,
                "memory_delta_bytes": after["memory_bytes"]-before["memory_bytes"]},
        "gpu": {"max_utilization_percent": max((x["gpu_util_percent"] for x in gpu_values), default=None),
                "max_memory_mib": max((x["gpu_memory_mib"] for x in gpu_values), default=None)},
    }
    with open(args.output, "w") as out:
        json.dump({"summary": summary, "results": results}, out)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=256)
    main(parser.parse_args())
