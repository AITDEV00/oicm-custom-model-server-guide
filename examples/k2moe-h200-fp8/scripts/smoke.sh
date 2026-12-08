#!/usr/bin/env bash
# Smoke-test a running k2moe vLLM server: reasoning split, tool calls, long context.
#
#   BASE=http://localhost:8000 MODEL=k2moe375B-0624 /opt/k2moe/scripts/smoke.sh
set -euo pipefail
BASE="${BASE:-http://localhost:8000}"
MODEL="${MODEL:-$(curl -sf "${BASE}/v1/models" | python3 -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')}"
LONG_CTX_TOKENS="${LONG_CTX_TOKENS:-0}"   # e.g. 131072 or 520000; 0 skips

echo "== server: ${BASE}  model: ${MODEL}"
curl -sf "${BASE}/v1/models" | python3 -c 'import sys,json; d=json.load(sys.stdin)["data"][0]; print("max_model_len:", d.get("max_model_len"))'

for effort in high medium low; do
  echo "== chat (reasoning_effort=${effort})"
  curl -sf "${BASE}/v1/chat/completions" -H 'Content-Type: application/json' -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of Japan? Answer in one word.\"}],
    \"max_tokens\": 512, \"temperature\": 0,
    \"chat_template_kwargs\": {\"reasoning_effort\": \"${effort}\"}
  }" | python3 -c '
import sys, json
m = json.load(sys.stdin)["choices"][0]["message"]
r = m.get("reasoning") or m.get("reasoning_content") or ""
c = m.get("content") or ""
print("  reasoning:", repr(r[:120]), "...", len(r), "chars")
print("  content:  ", repr(c[:120]))
assert "<think" not in c and "</think" not in c, "think tags leaked into content"
assert "Tokyo" in c, "unexpected answer"
'
done

echo "== tool call (default template format, parser decides)"
curl -sf "${BASE}/v1/chat/completions" -H 'Content-Type: application/json' -d "{
  \"model\": \"${MODEL}\",
  \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in Tokyo right now? Use the tool.\"}],
  \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get current weather for a city\",
     \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}}, \"required\": [\"city\"]}}}],
  \"tool_choice\": \"auto\", \"max_tokens\": 1024, \"temperature\": 0,
  \"chat_template_kwargs\": {\"reasoning_effort\": \"low\"}
}" | python3 -c '
import sys, json
m = json.load(sys.stdin)["choices"][0]["message"]
tc = m.get("tool_calls") or []
print("  tool_calls:", [(t["function"]["name"], t["function"]["arguments"]) for t in tc])
print("  content:", repr((m.get("content") or "")[:120]))
assert tc and tc[0]["function"]["name"] == "get_weather", "tool call not parsed"
'

if [ "${LONG_CTX_TOKENS}" -gt 0 ]; then
  echo "== long context (~${LONG_CTX_TOKENS} tokens, needle retrieval)"
  python3 "$(dirname "$0")/longctx.py" --base "${BASE}" --model "${MODEL}" --tokens "${LONG_CTX_TOKENS}"
fi
echo "== smoke OK"
