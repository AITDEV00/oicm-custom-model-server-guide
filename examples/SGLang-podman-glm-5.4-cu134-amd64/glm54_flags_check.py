#!/usr/bin/env python3
"""Build-time gate: the GLM-5.4 launch surface must exist in this image.

The upstream `lmsysorg/sglang:glm-5.4` image is a nightly-dev tag pinned by
digest. Its `--help` formatter is broken in this build (argparse raises
`TypeError: must be real number, not dict` on a dict-defaulted option), so
this gate inspects the real parser object instead of scraping help text.

It asserts:
  1. every flag the GLM-5.4 serving recipes use is registered in the LLM
     ServerArgs parser that `sglang serve --model-type llm` actually parses;
  2. the recipe's value choices exist (flashinfer_trtllm / megamoe MoE
     runners, fp8_e4m3 KV cache, modelopt_fp4 / modelopt_mixed quantization);
  3. the GLM Loop target + NextN/MTP model classes are importable.

No GPU is needed. Left in the image at /app/glm54_flags_check.py so it can be
re-run against a future base image:
    python3 /app/glm54_flags_check.py
"""

import argparse
import sys

# (flag, why it is required)
REQUIRED_FLAGS = [
    ("--model-path", "checkpoint directory on the PVC"),
    ("--served-model-name", "OICM MODEL_ID -> endpoint model name"),
    ("--host", "OICM contract: bind 0.0.0.0"),
    ("--port", "OICM contract: port 8080"),
    ("--tp-size", "TP4 on 4x B300"),
    ("--ep-size", "EP4 expert placement"),
    ("--attn-dp-size", "DEP4 high-throughput recipe"),
    ("--dcp-size", "DSA-DCP latent KV striping (GLM-5.3 recipe)"),
    ("--moe-runner-backend", "flashinfer_trtllm NVFP4 expert kernels"),
    ("--moe-a2a-backend", "megamoe / none (B300 a2a selection)"),
    ("--kv-cache-dtype", "fp8_e4m3 KV cache"),
    ("--quantization", "modelopt_fp4 / modelopt_mixed auto-resolution"),
    ("--trust-remote-code", "RadixArk checkpoint code"),
    ("--enable-metrics", "Prometheus metrics on :8080"),
    ("--max-running-requests", "concurrency cap"),
    ("--chunked-prefill-size", "prefill chunking"),
    ("--mem-fraction-static", "static HBM fraction"),
    ("--detokenizer-worker-num", "detokenizer worker pool"),
    ("--reasoning-parser", "reasoning parser auto"),
    ("--tool-call-parser", "tool-call parser auto"),
    ("--schedule-policy", "fcfs base policy"),
    ("--radix-eviction-policy", "lru eviction"),
    ("--cuda-graph-backend-decode", "decode CUDA graph backend"),
    ("--cuda-graph-backend-prefill", "prefill CUDA graph backend"),
    ("--cuda-graph-max-bs-decode", "decode graph batch-size cap"),
    ("--speculative-algorithm", "native MTP via EAGLE"),
    ("--speculative-num-steps", "MTP 5/1/6 step count"),
    ("--speculative-eagle-topk", "MTP topk"),
    ("--speculative-num-draft-tokens", "MTP draft token count"),
    ("--speculative-moe-a2a-backend", "draft MoE a2a backend"),
    ("--speculative-moe-runner-backend", "draft MoE runner backend"),
    ("--speculative-adaptive", "adaptive MTP ladder"),
    ("--speculative-adaptive-config", "mounted adaptive JSON path"),
    ("--enable-priority-scheduling", "priority scheduling"),
]

# (flag, value, why)
REQUIRED_CHOICES = [
    ("--moe-runner-backend", "flashinfer_trtllm", "NVFP4 MoE kernel backend"),
    ("--moe-runner-backend", "megamoe", "high-throughput MoE backend"),
    ("--moe-runner-backend", "flashinfer_cutlass", "GLM-5.3 fallback runner"),
    ("--moe-a2a-backend", "megamoe", "DEP4 high-throughput a2a"),
    ("--moe-a2a-backend", "none", "standard allreduce/allgather a2a"),
    ("--kv-cache-dtype", "fp8_e4m3", "FP8 E4M3 KV cache"),
    ("--quantization", "modelopt_fp4", "NVFP4 checkpoint quantization"),
    ("--quantization", "modelopt_mixed", "mixed quant auto-resolution"),
    ("--schedule-policy", "fcfs", "base schedule policy"),
    ("--radix-eviction-policy", "lru", "radix eviction policy"),
    ("--reasoning-parser", "auto", "auto reasoning parser"),
    ("--tool-call-parser", "auto", "auto tool-call parser"),
    ("--cuda-graph-backend-decode", "full", "full decode graphs"),
    ("--cuda-graph-backend-prefill", "disabled", "no prefill graphs"),
]


def main() -> int:
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser(prog="sglang serve", add_help=False)
    ServerArgs.add_cli_args(parser)

    options = {}
    for action in parser._actions:
        for opt in action.option_strings:
            options[opt] = action

    missing = []
    for flag, _why in REQUIRED_FLAGS:
        present = flag in options
        print(f"  {'OK     ' if present else 'MISSING'}  {flag}")
        if not present:
            missing.append(flag)
    if missing:
        print("\nargparser is missing GLM-5.4 flags:", file=sys.stderr)
        for flag in missing:
            print(f"  {flag}: {dict(REQUIRED_FLAGS)[flag]}", file=sys.stderr)
        return 1

    bad = []
    for flag, value, _why in REQUIRED_CHOICES:
        choices = getattr(options[flag], "choices", None)
        if choices is not None and value not in choices:
            bad.append((flag, value))
        print(f"  {'OK     ' if (flag, value) not in bad else 'MISSING'}  {flag}={value}")
    if bad:
        print("\nrequired flag values are not accepted:", file=sys.stderr)
        for flag, value in bad:
            print(f"  {flag}={value}: {dict((f, w) for f, _, w in REQUIRED_CHOICES)[flag]}",
                  file=sys.stderr)
        return 1

    # The GLM Loop architecture is the model this image exists to serve.
    from sglang.srt.models.glm_loop import GlmLoopForConditionalGeneration
    from sglang.srt.models.glm_loop_nextn import GlmLoopForConditionalGenerationNextN

    print(f"  OK      {GlmLoopForConditionalGeneration.__name__}")
    print(f"  OK      {GlmLoopForConditionalGenerationNextN.__name__}")
    print("all GLM-5.4 flags, choices and model classes present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
