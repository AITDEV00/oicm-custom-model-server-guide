#!/usr/bin/env bash
# smoke-1214.sh -- bounded post-launch smoke for the SINGLE ds41h R12.1 pod (1214 checkpoint).
#
# One variable at a time, sequential, each with its own bounded timeout. Cold JIT work
# (graph precreate on first request) is allowed: the first request gets a long budget.
# On ANY hang: stop sending requests entirely and capture the wedge state (assignment:
# preserve the first failing state; do not redeploy, do not kill the pod).
#
# Usage:  NS=adeo POD=<pod-name> bash smoke-1214.sh        (or DEP=<deployment>)
# Exit 0 = all stages passed. Non-zero = stopped; see the captured evidence paths.
set -uo pipefail

NS="${NS:-adeo}"
DEP="${DEP:-j-94bf13d2-6443-4911-abd8-5aeec6dc759d}"
POD="${POD:-}"
EVID="${EVID:-/tmp/ds41h-smoke-$(date +%H%M%S)}"
mkdir -p "$EVID"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash}"

resolve_pod() {
  if [ -z "$POD" ]; then
    POD=$(kubectl -n "$NS" get pods -l "oip/app=$DEP" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
    [ -n "$POD" ] || POD=$(kubectl -n "$NS" get pods -o name | grep -F "$DEP" | head -1 | cut -d/ -f2)
  fi
  [ -n "$POD" ] || { echo "FATAL: no pod found for $DEP in $NS"; exit 1; }
  echo "pod: $POD (evidence: $EVID)"
}

# post <name> <timeout-s> <json-file> -> 0 ok; 1 = answered but not 200/valid; 2 = timeout/hang
post() {
  local name=$1 tmo=$2 body=$3 out raw code
  out="$EVID/$name.json"; raw="$EVID/$name.raw"
  echo "--- [$name] (timeout ${tmo}s)"
  # ONE request: curl writes body then "\n<http_code>" (-w), so stdout splits cleanly.
  if ! kubectl -n "$NS" exec -i "$POD" -c main -- curl -s -m "$tmo" -w '\n%{http_code}' \
      -X POST http://127.0.0.1:8080/v1/chat/completions \
      -H "Content-Type: application/json" --data-binary @- \
      < "$body" > "$raw" 2>"$EVID/$name.curl"; then
    echo "$name: transport failure/timeout (curl rc nonzero; see $EVID/$name.curl)"; return 2
  fi
  code=$(tail -1 "$raw")
  head -n -1 "$raw" > "$out"
  if [ "$code" != "200" ]; then echo "$name: HTTP ${code:-none} (body in $out)"; return 1; fi
  if grep -q '"content":"",' "$out" 2>/dev/null && ! grep -qE '"content":"[^"]+' "$out"; then
    echo "$name: 200 but EMPTY content"; return 1
  fi
  if ! grep -q '"completion_tokens":' "$out" 2>/dev/null; then
    echo "$name: 200 but no usage/completion_tokens"; return 1
  fi
  echo "$name: OK ($(grep -o '"completion_tokens":[0-9]*' "$out" | head -1))"
  return 0
}

hang_capture() {
  local stage=$1
  echo "!!! HANG at [$stage] -- no further requests. Capturing state."
  kubectl -n "$NS" logs "$POD" -c main > "$EVID/pod-log-at-hang.txt" 2>&1
  kubectl -n "$NS" exec "$POD" -c main -- sh -c \
    "ps -eo pid,pcpu,stat,wchan:30,args | head -40; echo ---; ps -L -p 1 -o tid,pcpu,state | head -20; echo ---; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader" \
    > "$EVID/proc-state-at-hang.txt" 2>&1
  echo "Captured: $EVID/pod-log-at-hang.txt $EVID/proc-state-at-hang.txt"
  echo "DO NOT redeploy or restart; this is the first failing state."
}

json() { printf '%s' "$1" > "$EVID/$2.json"; }

# Stage 1: readiness + engine identity (no inference)
resolve_pod
RD=$(kubectl -n "$NS" get pod "$POD" -o jsonpath='{.status.containerStatuses[0].ready}')
echo "ready=$RD"
[ "$RD" = "true" ] || { echo "pod not ready; aborting before any request"; exit 1; }
kubectl -n "$NS" exec "$POD" -c main -- curl -s -m 10 http://127.0.0.1:8080/health > "$EVID/health.txt" || true
kubectl -n "$NS" exec "$POD" -c main -- curl -s -m 10 http://127.0.0.1:8080/v1/models > "$EVID/models.json" || true
grep -q "\"$MODEL\"\|DeepSeek" "$EVID/models.json" 2>/dev/null || echo "WARN: served model list unexpected (see models.json)"

# Stage 2: FIRST request -- minimal plain chat, thinking=false, no tools, small budget.
# Long timeout: the first mixed step completes deferred graph precreate (cold JIT).
json '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":32,"chat_template_kwargs":{"thinking":false},"stream":false}' stage2-minimal
if ! post stage2-minimal 900 "$EVID/stage2-minimal.json"; then hang_capture stage2-minimal; exit 2; fi

# Stage 3: second sequential request (steady-state liveness, graph replay path).
json '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Count from 1 to 5, digits only."}],"max_tokens":48,"chat_template_kwargs":{"thinking":false},"stream":false}' stage3-second
if ! post stage3-second 300 "$EVID/stage3-second.json"; then hang_capture stage3-second; exit 2; fi

# Stage 4: streaming (SSE) -- tokens must arrive incrementally; bounded.
json '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly: S42"}],"max_tokens":32,"chat_template_kwargs":{"thinking":false},"stream":true}' stage4-stream
echo "--- [stage4-stream] (timeout 300s)"
if ! kubectl -n "$NS" exec -i "$POD" -c main -- curl -s -N -m 300 \
     -X POST http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" --data-binary @- \
     < "$EVID/stage4-stream.json" > "$EVID/stage4-stream.out" 2>&1; then
  hang_capture stage4-stream; exit 2
fi
grep -q "data:" "$EVID/stage4-stream.out" && grep -qE '"content":"?' "$EVID/stage4-stream.out" \
  && echo "stage4-stream: OK ($(grep -c '^data:' "$EVID/stage4-stream.out") chunks)" \
  || { echo "stage4-stream: no streamed content"; hang_capture stage4-stream; exit 2; }

# Stage 5: reasoning on (thinking default) -- separate composition, still bounded.
json '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"stream":false}' stage5-reasoning
if ! post stage5-reasoning 600 "$EVID/stage5-reasoning.json"; then hang_capture stage5-reasoning; exit 2; fi

# Stage 6: parallel tool calls (no execution; parse only).
json '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is the weather in Dubai and the time in Tokyo? Use both tools."}],"max_tokens":256,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}],"tool_choice":"auto","stream":false}' stage6-tools
if ! post stage6-tools 600 "$EVID/stage6-tools.json"; then hang_capture stage6-tools; exit 2; fi
grep -q '"tool_calls"' "$EVID/stage6-tools.json" && echo "stage6-tools: tool_calls present" || echo "stage6-tools: no tool_calls (inspect body)"

# Stage 7: longer prefill (~4K tokens) -- mixed/prefill path exercise, bounded.
python3 - "$EVID/stage7-long.json" "$MODEL" <<'PY'
import json, sys
filler = "The quick brown fox jumps over the lazy dog. " * 420
body = {"model": sys.argv[2],
        "messages": [{"role": "user", "content": "Summarize in one short sentence:\n" + filler + "\nEnd."}],
        "max_tokens": 64, "chat_template_kwargs": {"thinking": False}, "stream": False}
open(sys.argv[1], "w").write(json.dumps(body))
PY
if ! post stage7-long 600 "$EVID/stage7-long.json"; then hang_capture stage7-long; exit 2; fi

echo
echo "ALL SMOKE STAGES PASSED. Evidence: $EVID"
echo "Traffic can now be routed through the normal OICM verification mechanism."
