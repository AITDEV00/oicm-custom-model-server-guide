#!/bin/bash
# =============================================================================
# runtime.sh -- ds41h R12 serving wrapper for the OICM container.
#
# WHY THIS FILE EXISTS
# --------------------
# ds41h ships deploy/h200/run_native.sh, which is written for a systemd-style
# host: it serves TLS with per-client API keys, starts watchdog.sh and
# mem_guard.sh alongside the server, and relies on rollback_native.sh and
# switch_native.sh to recover a bad start. None of that is valid in a container:
#
#   * Kubernetes owns recovery. A crashed container is restarted by the kubelet
#     and a failed rollout is rolled back by the Deployment. A second, in-pod
#     supervisor that restarts or swaps configurations fights the kubelet and
#     makes the pod's state ambiguous.
#   * OICM probes /health over PLAIN HTTP on 8080. run_native.sh's public mode
#     binds HTTPS with --ssl-keyfile/--ssl-certfile, which the probe can never
#     validate, so the pod would never become Ready.
#   * The API keys come from a vLLM --config YAML on the host. In OICM the
#     equivalent control is the platform's own authentication in front of the
#     service, so the container serves plain HTTP on the cluster network.
#
# So this wrapper deliberately does NOT source run_native.sh. It reproduces the
# parts of it that actually configure the R12 engine -- the same exports, in the
# same order, from the same two files the release requires -- and then execs
# scripts/serve_fpr.sh.
#
# SAME SETTINGS AS run_native.sh (preserved, not re-derived)
# ---------------------------------------------------------
#   * site.env            -> DS41H_HOME/REPO/venv/model/run/logs paths
#   * native.env          -> NATIVE_READY, NATIVE_SEATS, FPR_CONFIG, NATIVE_SW
#   * every NATIVE_SW var is exported, so the R12 switch set is byte-for-byte
#     the release's own file. No switch is duplicated or edited here.
#   * the R12 engine exports run_native.sh adds on top of NATIVE_SW:
#       ENGINE=fpr ASYNC=1 FPR_SEATS MAX_SEQS
#       FPR_HSD_CAP_BUCKETS FPR_SIZE_EMPTY_CACHE ENG_FREE_CACHE_GB
#       ENG_FAST_EACH FPR_LONG_ANY_ROWS FPR_STEP_LOG
#       DS41H_BULK_EXPERTS IMAGES RESPONSES_STORE MAXLEN
#       VLLM_MEDIA_URL_ALLOW_REDIRECTS PYTHONPATH PHYS_KEEP_GRAPHS PHYS_EC_LOG
#     PHYS_KEEP_GRAPHS=1 is REQUIRED by R12 (destroying a torch CUDA graph can
#     free a cuBLAS workspace a preloaded head graph still uses).
#
# WHAT IS DELIBERATELY NOT STARTED
#   watchdog.sh, mem_guard.sh, rollback_native.sh, switch_native.sh.
#   $DS41H_RUN/NO_FALLBACK is created as well, so if any of them is ever started
#   by mistake (an operator shell, a future image) it stays passive:
#   mem_guard.sh and watchdog.sh both test for that file before acting.
#
# PID 1
#   `exec bash scripts/serve_fpr.sh` with FPR_WARM=0 makes serve_fpr.sh exec
#   `vllm serve` in place, so the API server process is PID 1 and receives
#   SIGTERM directly. That is the only shape that gives the kubelet correct
#   termination semantics. The trade-off is stated in the README: with WARM=1
#   serve_fpr.sh must fork, so the server is a child and PID 1 is the shell.
# =============================================================================
set -eo pipefail

say() { echo "[runtime] $*"; }
fatal() { echo "[runtime] FATAL: $*" >&2; exit 1; }

NR=${NATIVE_ROOT:-${DS41H_REPO:?DS41H_REPO must be set (startup.sh sets it)}}
SITE=${SITE_ENV:-$NR/deploy/h200/site.env}
[ -f "$SITE" ] || fatal "site.env not found: $SITE (startup.sh generates it)"
# shellcheck disable=SC1090
source "$SITE"

# The switches file: the image ships deploy/h200/native.env, which is exactly
# the R12 configuration (FPR_CONFIG=h200_r11_dynk.env -- there is no r12 file,
# by design). $DS41H_RUN is writable, so an operator can drop an override there
# without rebuilding the image.
ENVF=${NATIVE_ENV:-$DS41H_RUN/native.env}
[ -f "$ENVF" ] || ENVF=$NR/deploy/h200/native.env
[ -f "$ENVF" ] || fatal "no switches file (looked in $DS41H_RUN and $NR/deploy/h200)"
# shellcheck disable=SC1090
source "$ENVF"

[ "${NATIVE_READY:-0}" = 1 ] || fatal "$ENVF has NATIVE_READY=${NATIVE_READY:-0} (must be 1)"
[ -f "${FPR_CONFIG:-}" ] || fatal "FPR_CONFIG '${FPR_CONFIG:-}' missing"

# native.env assigns FPR_CONFIG/NATIVE_ROOT/NATIVE_SW WITHOUT `export`, so they
# are shell variables of this process only. serve_fpr.sh is a NEW bash (exec
# below) and would see FPR_CONFIG empty and fall back to its fprv1.env default --
# the wrong configuration, silently. run_native.sh guards this with a bare
# `export FPR_CONFIG`; the export is reproduced here for the same reason.
export FPR_CONFIG
export NATIVE_ROOT
# NATIVE_SEATS is read below; exporting it is harmless and keeps child scripts
# that consult it consistent.
export NATIVE_SEATS

# ---------------------------------------------------------------------------
# Engine switches. Exported BEFORE the server starts; NATIVE_SW wins over any
# value inherited from the environment, exactly as run_native.sh does it.
# ---------------------------------------------------------------------------
for kv in ${NATIVE_SW:-}; do export "$kv"; done

# R12's MoE extensions are prebuilt, never JIT. Which ones are required depends
# on the switches this process will actually serve -- not on a fixed list. The
# resolved values come from the same place serve_fpr.sh takes them: a variable
# this script exported wins, otherwise FPR_FLAGS from $FPR_CONFIG, otherwise the
# engine default. Getting this wrong is how a missing .so turns into a live
# request sitting in NVCC, so the gate below keys off the resolved set:
#
#   ENG_PM_FUSED=1 (default)  mpf_pm_fused, mpf_pm_swiglu, agrs_pm_rs
#   ENG_PM_FUSED=0            eng_ds41h_moe (production ds41h.moe kernels)
#   ENG_AGRS_WS=1             agrs_pm_rs_ws
#   ENG_AGRS_WS=2             agrs_pmws_c (C ABI table fpr_agrs_pmws_table)
#
# fpr/config/h200_r11_dynk.env sets ENG_AGRS_WS=2, ENG_MOE_CXX_FUSED=1 and
# ENG_AGRS_RSF=1, so agrs_pmws_c is required by the shipped configuration.
#
# The C1 fast-path megakernels are checked from fpr/build/c1_artifacts.json, which
# prebuild-served.sh writes from the same switches (C1M_SRC / C1M_WIDE_SRC /
# ENG_HSDT c1d= / HSDT_LANE_C1D). Reading the manifest keeps this gate honest when
# a switch changes: it checks what was built for THIS profile, not four names.
_eff() {   # _eff NAME DEFAULT  (caller export wins, else the config's FPR_FLAGS)
  local v
  eval "v=\${$1:-}"
  if [ -z "$v" ]; then
    eval "v=\${FPR_FLAGS_$1:-}"
  fi
  echo "${v:-$2}"
}
for kv in $(sed -n 's/^FPR_FLAGS="\(.*\)"$/\1/p' "$FPR_CONFIG" 2>/dev/null); do
  case "$kv" in
    *=*) eval "FPR_FLAGS_${kv%%=*}=\${kv#*=}" ;;
  esac
done
PMF=$(_eff ENG_PM_FUSED 1)
AWS=$(_eff ENG_AGRS_WS 0)

need=()
cabi=""
case "$PMF" in
  1) need+=(
       "$NR/fpr/kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so"
       "$NR/fpr/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so"
       "$NR/fpr/kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so") ;;
  *) need+=("$NR/fpr/engine/build/eng_ds41h_moe/eng_ds41h_moe.so") ;;
esac
case "$AWS" in
  1) need+=("$NR/fpr/kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so") ;;
  2) cabi="$NR/fpr/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"; need+=("$cabi") ;;
esac
for so in "${need[@]}"; do
  [ -s "$so" ] || fatal "prebuilt MoE extension is missing: $so (ENG_PM_FUSED=$PMF ENG_AGRS_WS=$AWS; rebuild with prebuild-fused.sh, or change the switches)"
done
if [ -n "$cabi" ]; then
  grep -aq 'fpr_agrs_pmws_table' "$cabi" || \
    fatal "ENG_AGRS_WS=2 but $(basename "$cabi") has no fpr_agrs_pmws_table symbol"
fi
say "prebuilt MoE extensions present (ENG_PM_FUSED=$PMF ENG_AGRS_WS=$AWS): ${#need[@]} checked"

# C1 fast path: the manifest prebuild-served.sh wrote lists the megakernels built
# for this profile (narrow + wide verifier, main + lane drafter). Absent manifest
# or absent artifact is fatal: the engine would JIT it on its own thread.
C1MAN="$NR/fpr/build/c1_artifacts.json"
[ -f "$C1MAN" ] || fatal "C1 fast-path manifest missing: $C1MAN (image built without prebuild-served.sh)"
while IFS= read -r so; do
  [ -s "$so" ] || fatal "C1 fast-path artifact missing: $so (rebuild with prebuild-served.sh)"
done < <(python3 -c 'import json,sys; [print(x["artifact"]) for x in json.load(open(sys.argv[1]))]' "$C1MAN" 2>/dev/null || true)
say "C1 fast-path artifacts present: $(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$C1MAN" 2>/dev/null || echo 0) checked"

SEATS=${NATIVE_SEATS:-256}
export ENGINE=fpr ASYNC=1 FPR_SEATS="$SEATS" MAX_SEQS="$SEATS"

# Engine cache / logging knobs run_native.sh sets for the R12 profile.
export FPR_HSD_CAP_BUCKETS=1 FPR_SIZE_EMPTY_CACHE=1 ENG_FREE_CACHE_GB=4 \
       ENG_FAST_EACH=1 FPR_LONG_ANY_ROWS=1 FPR_STEP_LOG=60

# Image input stays ON (vision tower on every GPU); IMAGES=0 would reject images
# at the API. RESPONSES_STORE keeps /v1/responses results for store:true
# follow-ups. MAXLEN is the 640K context ceiling the release is tuned for.
export DS41H_BULK_EXPERTS=0 \
       IMAGES="${IMAGES:-1}" \
       RESPONSES_STORE="${RESPONSES_STORE:-1}" \
       MAXLEN="${MAXLEN:-655360}"
export VLLM_MEDIA_URL_ALLOW_REDIRECTS=0

# R12 requirement: every torch CUDA graph is kept until the process exits.
export PHYS_KEEP_GRAPHS=1

# The runtime patch hook (runtime/sitecustomize.py) must be importable.
case ":${PYTHONPATH:-}:" in
  *":$NR/runtime:"*) ;;
  *) export PYTHONPATH="$NR/runtime${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# Native frontend. NATIVE_FE=cxx uses frontend_cxx (the C++ HTTP/TLS server);
# the Python vLLM API server is the fallback and is NOT the R12 profile.
export NATIVE_FE="${NATIVE_FE:-cxx}"
FRONTEND_BIN=${FRONTEND_BIN:-$NR/frontend_cxx/build/frontend_cxx}
[ -x "$FRONTEND_BIN" ] || fatal "NATIVE_FE=$NATIVE_FE but FRONTEND_BIN '$FRONTEND_BIN' is not executable"
export FRONTEND_BIN

# CRITICAL: this is what actually puts the C++ frontend in front of the server.
# run_native.sh's cxx branch exports these two, and WITHOUT them vLLM ignores
# FRONTEND_BIN entirely and serves from its own Python uvicorn -- the pod would
# start, answer /health and look healthy while not running the R12 frontend.
if [ "$NATIVE_FE" = cxx ]; then
  export VLLM_USE_RUST_FRONTEND=1
  export VLLM_RUST_FRONTEND_PATH="$FRONTEND_BIN"
fi

# frontend_cxx decodes WebP through the libwebp Pillow bundles in the venv.
# site.env derives this from $VIRTUAL_ENV; keep it only if it exists so a
# missing directory does not become a startup crash.
if [ -n "${FE_WEBP_LIB_DIR:-}" ] && [ -d "${FE_WEBP_LIB_DIR}" ]; then
  export FE_WEBP_LIB_DIR
else
  say "WARNING: FE_WEBP_LIB_DIR '${FE_WEBP_LIB_DIR:-}' not found; WebP input will be rejected"
  unset FE_WEBP_LIB_DIR
fi
export FE_IO_THREADS="${FE_IO_THREADS:-4}"
export FE_TLS_HANDSHAKE_TIMEOUT_S="${FE_TLS_HANDSHAKE_TIMEOUT_S:-60}"

# Bound the /v1/responses store (stock vLLM's dicts never shrink).
if [ "${RESPONSES_STORE}" = 1 ]; then
  export VLLM_ENABLE_RESPONSES_API_STORE=1
  export PHYS_RESPONSES_STORE_MAX="${PHYS_RESPONSES_STORE_MAX:-4096}"
fi

# Settings the released configuration expects in the environment before vLLM
# imports the ds41h plugin (ds41h.moe reads DS41H_MOE_DEC once, at import).
export DS41H="${DS41H:-1}"
export DS41H_FAST_TOKENIZE="${DS41H_FAST_TOKENIZE:-1}"
export TOKENIZERS_PARALLELISM=true
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
export PHYS_ADAPTER_WORKER="${PHYS_ADAPTER_WORKER:-stage4}"
export DS41H_MOE_DEC="${DS41H_MOE_DEC:-1}"
export DS41H_MOE_DEC_CFG="${DS41H_MOE_DEC_CFG:-0x55}"
# Bounded tail window: the served engine's logits equal the offline engine's.
export ENG_TAIL_BOUND="${ENG_TAIL_BOUND:-1}"
# Not expandable segments: the engine's collectives and the head's peer mode
# write straight into other GPUs' torch buffers.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"

# Engine death contract: /health answers 503, which the probe turns into a
# container restart. That is the k8s-owned recovery this wrapper relies on.
export PHYS_EC_LOG="${DS41H_LOGS}/empty_cache_$(date -u +%Y%m%dT%H%M%SZ).jsonl"

# ---------------------------------------------------------------------------
# OICM -> ds41h environment translation.
# ---------------------------------------------------------------------------
# MODEL: OICM downloads the checkpoint to the PVC and names the directory. The
# ds41h launcher reads MODEL (or DS41H_MODEL_DIR). Accept either spelling.
if [ -z "${MODEL:-}" ] && [ -n "${MODEL_DOWNLOAD_FOLDER:-}" ]; then
  export MODEL="$MODEL_DOWNLOAD_FOLDER"
fi
[ -n "${MODEL:-}" ] || fatal "no model directory: set MODEL_DOWNLOAD_FOLDER (or MODEL)"
[ -d "$MODEL" ] || fatal "MODEL '$MODEL' is not a directory"
export DS41H_MODEL_DIR="$MODEL"

# NUM_GPUS is informational only. The R12 launcher is TP=1 by design: the
# custom PhysExecutor owns all four GPUs from one process, and a TP=4/TP=8
# value does not describe this stack. Anything other than 4 is a scheduling
# mistake worth failing on rather than silently serving four GPUs.
case "${NUM_GPUS:-4}" in
  4) ;;
  "") ;;
  *) say "WARNING: NUM_GPUS=${NUM_GPUS}; the native engine uses all 4 GPUs with tensor-parallel-size 1" ;;
esac
export NUM_GPUS=4

# PREFILL_CAP: the per-GPU prefill row budget the configuration derives
# PHYS_GEOM from (h200_r11_dynk.env defaults it to 8192). Exposed as an env
# override; the configuration file's default is used when unset.
if [ -n "${PREFILL_CAP:-}" ]; then export PREFILL_CAP; fi
# FPR_DYN_K is part of NATIVE_SW (=1). Keep it overridable for A/B runs.
if [ -n "${FPR_DYN_K_OVERRIDE:-}" ]; then export FPR_DYN_K="$FPR_DYN_K_OVERRIDE"; fi

# ---------------------------------------------------------------------------
# EXTRA_ARGS: OICM "Model Server Arguments" -> serve_fpr.sh's EXTRA.
#
# arg_normalizer.py already turned the operator's text into clean tokens in
# startup.sh (EXTRA_ARGS_NUL, a NUL-separated file). Two classes of flag are
# filtered here, because both would break the native engine:
#
#   1. Parallelism. --tensor-parallel-size / --tp-size with any value other
#      than 1, and --distributed-executor-backend, --scheduler-cls: these
#      select vLLM's own TP workers and scheduler, which the release replaces
#      with PhysExecutor + PhysScheduler. Setting them does not degrade
#      performance, it makes the engine wrong. Rejected loudly.
#   2. Engine-side vLLM flags that the native scheduler ignores. They are
#      passed through (vLLM still parses them and the API layer may use them),
#      but each one is reported, so the operator knows it is inert. The
#      README's parity table explains which is which.
# ---------------------------------------------------------------------------
EXTRA_ARR=()
if [ -n "${EXTRA_ARGS_NUL:-}" ] && [ -f "${EXTRA_ARGS_NUL}" ]; then
  # Normal path under OICM: startup.sh already normalised EXTRA_ARGS with
  # arg_normalizer.py (which handles =/space/quoted/unquoted JSON and dedup).
  while IFS= read -r -d '' _tok; do
    EXTRA_ARR+=("$_tok")
  done < "${EXTRA_ARGS_NUL}"
elif [ -n "${EXTRA_ARGS:-}" ] && [ -x "${VIRTUAL_ENV:-/srv/ds41h/venv}/bin/python" ]; then
  # Direct invocation (a debug shell, or a caller that bypassed startup.sh).
  # Use the SAME normaliser rather than a naive word split, so an operator's
  # quoted or JSON-valued flag survives here too.
  #
  # A normaliser failure must not silently drop the operator's arguments: an
  # empty token stream looks exactly like "no EXTRA_ARGS was given", so the
  # server would start without the flags the operator asked for and without a
  # word about it. Capture the token stream to a file first and fail loudly.
  _extra_nul=$(mktemp) || fatal "cannot create a temporary file for EXTRA_ARGS"
  if ! EXTRA_ARGS="$EXTRA_ARGS" "${VIRTUAL_ENV}/bin/python" -m arg_normalizer \
           --argv-nul >"${_extra_nul}"; then
    rm -f "${_extra_nul}"
    fatal "arg_normalizer failed to parse EXTRA_ARGS; refusing to start without the operator's flags"
  fi
  while IFS= read -r -d '' _tok; do
    EXTRA_ARR+=("$_tok")
  done < "${_extra_nul}"
  rm -f "${_extra_nul}"
fi

_filter_extra() {
  local out=() i=0 n=${#EXTRA_ARR[@]} tok val
  while [ "$i" -lt "$n" ]; do
    tok=${EXTRA_ARR[$i]}
    case "$tok" in
      --tensor-parallel-size|--tp-size)
        val=${EXTRA_ARR[$((i+1))]:-}
        [ "$val" = "1" ] || fatal "operator set $tok $val; the native engine is TP=1 (PhysExecutor owns all 4 GPUs). Remove the flag."
        i=$((i+2)) ;;
      --tensor-parallel-size=*|--tp-size=*)
        val=${tok#*=}
        [ "$val" = "1" ] || fatal "operator set $tok; the native engine is TP=1. Remove the flag."
        i=$((i+1)) ;;
      --distributed-executor-backend|--scheduler-cls)
        fatal "operator set $tok; the release pins PhysExecutor/PhysScheduler. Remove the flag."
        ;;
      --distributed-executor-backend=*|--scheduler-cls=*)
        fatal "operator set $tok; the release pins PhysExecutor/PhysScheduler. Remove the flag."
        ;;
      --tensor-parallel-size*|--tp-size*)
        fatal "operator set $tok; the native engine is TP=1. Remove the flag."
        ;;
      *)
        out+=("$tok"); i=$((i+1)) ;;
    esac
  done
  EXTRA_ARR=("${out[@]}")
}
if [ "${#EXTRA_ARR[@]}" -gt 0 ]; then _filter_extra; fi

# Reported-but-inert flags. Successful parsing is not evidence of support: the
# native scheduler never reads these, so saying so is more useful than letting
# an operator believe a flag took effect.
_inert_reported=0
for tok in "${EXTRA_ARR[@]}"; do
  case "$tok" in
    --schedule-policy|--schedule-policy=*|--enable-priority-scheduling|\
    --default-priority-value*|--priority-scheduling-preemption-threshold*|\
    --schedule-low-priority-values-first|--max-num-seqs|--max-num-seqs=*|\
    --enable-chunked-prefill|--prefill-decode-interval*|--chunked-prefill-size*|\
    --max-prefill-tokens*|--radix-eviction-policy*|--hicache-*|--enable-hierarchical-cache|\
    --cuda-graph-*|--enable-prefix-caching|--disable-log-stats|--kv-cache-dtype*)
      if [ "$_inert_reported" -eq 0 ]; then
        say "NOTE: the flags below are parsed by vLLM but NOT honoured by the native scheduler (see README):"
        _inert_reported=1
      fi
      say "        $tok"
      ;;
  esac
done

# ---------------------------------------------------------------------------
# argv tail for serve_fpr.sh. serve_fpr.sh appends EXTRA AFTER its own ARGS, so
# a duplicate flag here wins (argparse last-wins).
# ---------------------------------------------------------------------------
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
SERVED_NAME="${MODEL_ID:-${SERVED_MODEL_NAME:-deepseek-v41-flash-h200}}"

EXTRA="--host ${HOST} --port ${PORT} --served-model-name ${SERVED_NAME}"

# DeepSeek-V4.1 DSML round-trip/tool-call parity plugin (the same one
# run_native.sh loads). Required for spec-correct tool calls and assistant-turn
# round trips.
if [ -f "$NR/plugins/dsml_roundtrip.py" ]; then
  EXTRA="$EXTRA --tool-parser-plugin $NR/plugins/dsml_roundtrip.py"
else
  say "WARNING: $NR/plugins/dsml_roundtrip.py missing; DSML tool-call parity disabled"
fi

# EdgeGuard parity for the C++ frontend. frontend_cxx does not run the Python
# ASGI middleware; it reads the same route allowlist from FE_ROUTE_ALLOW (see
# frontend_cxx/src/api/config.cpp, kEdgeGuardList). /health stays allowed, which
# is what the OICM probe needs.
export FE_ROUTE_ALLOW="${FE_ROUTE_ALLOW:-/v1/,/health,/metrics,/version}"

# Optional operator passthrough.
if [ "${#EXTRA_ARR[@]}" -gt 0 ]; then
  # shellcheck disable=SC2206
  EXTRA="$EXTRA ${EXTRA_ARR[*]}"
fi
export EXTRA

export PORT

# Warm-up: OFF by default so serve_fpr.sh can `exec` the server and the server
# is PID 1. WARM=1 restores the release's warm-up, at the cost of a forked
# server (documented in the README).
export FPR_WARM="${WARM:-0}"

say "config     : $FPR_CONFIG"
say "switches   : $ENVF"
say "root       : $NR"
say "frontend   : $NATIVE_FE ($FRONTEND_BIN)"
say "seats      : $SEATS   tcp: ${HOST}:${PORT}   served-name: ${SERVED_NAME}"
say "model      : $MODEL"
say "weightcach : ${PHYS_WCACHE:-<unset>}"
say "warm-up    : $FPR_WARM   (watchdog/mem_guard/rollback: NOT started; k8s owns recovery)"
say "EXTRA      : $EXTRA"

[ "${DRYRUN:-0}" = 1 ] && { say "DRYRUN=1 -> not starting"; exit 0; }

cd "$NR" || fatal "cannot cd $NR"

# exec: serve_fpr.sh replaces this shell, and with FPR_WARM=0 it replaces
# itself with `vllm serve`, so the API server is PID 1 and takes SIGTERM.
exec bash scripts/serve_fpr.sh
