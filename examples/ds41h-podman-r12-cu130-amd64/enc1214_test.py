#!/usr/bin/env python3
"""enc1214_test.py -- CPU token-ID parity: the serving path vs the 1214 reference encoder.

The serving path is what the pod does per request: the checkpoint's chat_template.jinja
rendered by transformers (vLLM 0.32 tokenizer_mode=deepseek_v41 uses the same template
machinery) with the request's thinking kwargs. The reference is the 1214 repo's
encoding.py: encode_messages(...) + tokenize_prompt(...). Both are run with the SAME
tokenizer.json; the produced id sequences must match exactly.

Run inside the builder image with /enc1214 mounted (tokenizer files + this file):
  --user 0 -v /tmp/enc1214:/enc1214:z -w /enc1214 builder-r12.1 python enc1214_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import encoding as REF                                    # the 1214 reference
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(HERE, trust_remote_code=True)
TPL = open(os.path.join(HERE, "chat_template.jinja"), encoding="utf-8").read()

CASES = [
    ("plain chat, thinking off", [
        {"role": "user", "content": "Reply with exactly: OK"}], {"thinking": False}),
    ("plain chat, default thinking", [
        {"role": "user", "content": "What is 17*23?"}], {}),
    ("multi-turn with assistant answer", [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "What is 2+2?"}], {"thinking": False}),
    ("parallel tool calls", [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Weather in Dubai and time in Tokyo? Use both tools."}],
        {"thinking": False,
         "tools": [
             {"type": "function", "function": {"name": "get_weather",
              "description": "Get weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
             {"type": "function", "function": {"name": "get_time",
              "description": "Get time",
              "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}}]}),
    ("tool result round", [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Weather in Dubai?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Dubai"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "31C sunny"}],
        {"thinking": False,
         "tools": [{"type": "function", "function": {"name": "get_weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}),
]


def ref_ids(messages, kwargs):
    tools = kwargs.get("tools")
    ref_msgs = json.loads(json.dumps(messages))
    if tools is not None:                        # the reference renders tools on system-role messages
        for m in ref_msgs:
            if m.get("role") == "system":
                m["tools"] = tools
                break
    thinking_mode = "chat" if kwargs.get("thinking") is False else "thinking"
    prompt = REF.encode_messages(ref_msgs, thinking_mode=thinking_mode,
                                 add_default_bos_token=True)
    return REF.tokenize_prompt(prompt, tok), prompt


def serve_ids(messages, kwargs):
    msgs = json.loads(json.dumps(messages))
    extra = {"add_generation_prompt": True}
    if kwargs.get("thinking") is not None:
        extra["thinking"] = bool(kwargs["thinking"])
    if kwargs.get("tools") is not None:
        extra["tools"] = kwargs["tools"]
    enc = tok.apply_chat_template(msgs, tokenize=True, chat_template=TPL, **extra)
    if hasattr(enc, "ids"):                       # tokenizers.Encoding (transformers 5.x)
        return list(enc.ids)
    if hasattr(enc, "get") and enc.get("input_ids") is not None:
        v = enc["input_ids"]
        return list(v[0]) if isinstance(v[0], (list, tuple)) else list(v)
    return list(enc)


def main() -> int:
    bad = 0
    for name, msgs, kw in CASES:
        r_ids, prompt = ref_ids(msgs, kw)
        s_ids = serve_ids(msgs, kw)
        ok = r_ids == s_ids
        print(f"[{'OK ' if ok else 'DIFF'}] {name}: ref {len(r_ids)} ids, serve {len(s_ids)} ids")
        if not ok:
            bad += 1
            n = min(len(r_ids), len(s_ids))
            first = next((i for i in range(n) if r_ids[i] != s_ids[i]), n)
            print(f"    first divergence at {first}: ref {r_ids[first:first+8]} vs serve {s_ids[first:first+8]}")
            print(f"    ref prompt head: {prompt[:200]!r}")
            rt = tok.decode(r_ids[:40]); st = tok.decode(s_ids[:40])
            print(f"    ref toks head: {rt!r}")
            print(f"    serve toks head: {st!r}")
    print(f"encoder parity: {len(CASES) - bad}/{len(CASES)} cases exact")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
