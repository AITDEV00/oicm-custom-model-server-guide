#!/usr/bin/env python3
"""Needle-in-a-haystack check at a given prompt length against a running server.

    python3 longctx.py --base http://localhost:8000 --model k2moe375B-0624 --tokens 131072

Builds a ~N-token prompt (repeated filler with a passphrase hidden in the middle),
asks for the passphrase, and reports prompt tokens, wall time and whether the
needle was retrieved. Leave --max-tokens large enough for the reasoning trace. Exit code 1 if the server rejects the request or the
needle is missing.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

FILLER = "The quick brown fox jumps over the lazy dog. "  # ~10 tokens
NEEDLE = "The secret passphrase is PINEAPPLE-7731."
QUESTION = "\n\nQuestion: What is the secret passphrase? Answer with the passphrase only."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, required=True, help="target prompt length")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--max-tokens", type=int, default=1024, help="output budget (reasoning + answer)")
    args = ap.parse_args()

    reps = max(1, args.tokens // 10)
    body = FILLER * (reps // 2) + NEEDLE + " " + FILLER * (reps - reps // 2)
    req = {
        "model": args.model,
        "messages": [{"role": "user", "content": body + QUESTION}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": args.effort},
    }
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(
            urllib.request.Request(
                f"{args.base}/v1/chat/completions",
                data=json.dumps(req).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=args.timeout,
        )
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:400]}")
        return 1
    data = json.load(resp)
    wall = time.time() - t0
    usage = data["usage"]
    content = data["choices"][0]["message"].get("content") or ""
    ok = "PINEAPPLE-7731" in content
    print(
        f"tokens={args.tokens} prompt_tokens={usage['prompt_tokens']} "
        f"completion_tokens={usage['completion_tokens']} wall={wall:.1f}s "
        f"needle={'FOUND' if ok else 'MISSING'} content={content.strip()[:80]!r}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
