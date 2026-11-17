# =============================================================================
# OICM Nemotron Transcribe NIM serving image -- AMD64.
#
# Base is NVIDIA's own prebuilt, licensed NIM (distribution is by ngc pull; this
# derivative is ONLY the thin identity + OICM adapter layer). It does NOT build
# what NVIDIA already ships: no python wheels / no CUDA rebuild/ no model weights.
# It DOES satisfy four OICM invariants that the out-of-the-box NIM does not:
#
#   1. Public server on :8080 + /health (OICM kebeuns probes), not NIM's :9000.
#   2. The OICM 'MODEL_ID' is the model id returned by /v1/models. NIM owns its
#      own served model name, so a small read-only HTTP adapter rewrites model ids.
#   3. Model comes from the standard read-only PVC, NOT downloaded at boot.
#      The pinned NIM runtime only validates a mounted workspace (verified in
#      /opt/nim/runtime.py prepare_cached_workspace: it does NOT copy, does NOT
#      write into a local workspace), so startup points NIM_WORKSPACE at the
#      mounted vendor tree, download disabled. The rest of runtime state in /tmp.
#   4. runAsUser=10000, named 'runner' at image build not runtime (read-only /etc).
#
# Keep derivative small: order RAREST-change-first, base shipped /opt/nim and
# cuda compat never repacked. Only 3 tiny adapter files are local to this folder.
# =============================================================================

ARG NIM_BASE_IMAGE=nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0
FROM ${NIM_BASE_IMAGE}

# OICM's Service and probes target 8080. NIM's native backend remains on 19000
# (not exposed on the pod's Service). The adapter forwards requests to NIM on
# 127.0.0.1:19000 and answers /health itself.
EXPOSE 8080

USER root

# --- Build-time runtime account ------------------------------------------------
# NVIDIA documents the NIM running as 1000:1000. OICM requires exact uid/gid
# 10000 + a name lookup in a read-only /etc. Create 'runner' now, fail if the
# base ever adds a clashing 'runner' or reserved numeric identity. Do not
# silently overwrite a future vendor group with same id.
RUN set -eu; \
    getent passwd runner >/dev/null && { \
        echo 'FATAL: existing runner account in vendor image; inspect first' >&2; \
        exit 1; \
    } || true; \
    getent passwd 10000 >/dev/null && { \
        echo 'FATAL: vendor already uses numeric UID 10000; inspect first' >&2; \
        exit 1; \
    } || true; \
    getent group runner >/dev/null && { \
        echo 'FATAL: existing runner group in vendor image; inspect first' >&2; \
        exit 1; \
    } || true; \
    getent group 10000 >/dev/null && { \
        echo 'FATAL: vendor already uses numeric GID 10000; inspect first' >&2; \
        exit 1; \
    } || true; \
    printf 'runner:x:10000:10000:NIM runner:/tmp/runner:/bin/sh\n' >> /etc/passwd; \
    printf 'runner:x:10000:\n' >> /etc/group; \
    mkdir -p /app; \
    chown root:root /app; chmod 0755 /app; \
    passwd -l root >/dev/null

# --- Single-compact-layer OICM adapter ----------------------------------------
# No vendor tree is copied or rewritten. This is deliberately the last copy,
# because it is the ONLY frequently changing local input: rebuilding the adapter
# never touches the expensive NIM/data layers. Each new OICM-style file stays
# executable for arbitrary tenant UID (chmod 0755, not group-only execute).
COPY --chown=0:0 startup.sh oicm_nim_adapter.py arg_normalizer.py /app/
RUN set -eu; \
    chmod 0755 /app/startup.sh /app/oicm_nim_adapter.py /app/arg_normalizer.py; \
    test -s /app/startup.sh; \
    test -s /app/oicm_nim_adapter.py; \
    test -s /app/arg_normalizer.py; \
    test -x /opt/nim/start_server.sh; \
    printf '%s\n' '/opt/nim/start_server.sh' > /app/nim-launcher.sh; \
    chmod 0755 /app/nim-launcher.sh; \
    mkdir -p /tmp/.nim-empty; \
    chmod 1777 /tmp /tmp/.nim-empty

# Numeric identity required: OICM / kube can validate via image alone.
USER 10000:10000

# Default HOME points at a writable temporary path BEFORE the entrypoint starts.
# /etc/passwd stays read-only, so no home directory is assumed to pre-exist;
# startup.sh creates /tmp/runner before anything reads it.
ENV HOME=/tmp/runner \
    MODEL_ID=nvidia/nemotron-transcribe \
    NIM_HTTP_API_PORT=19000 \
    NIM_CACHE_PATH=/tmp/nim-cache \
    NIM_DISABLE_MODEL_DOWNLOAD=true \
    NIM_TAGS_SELECTOR=precision=fp8,concurrency=low \
    OICM_BACKEND_HOST=127.0.0.1 \
    OICM_BACKEND_PORT=19000
WORKDIR /app

# NIM wrapper expects the official bootstrap path and forwards EXTRA_ARGS to it.
# startup.sh execs it last through `/opt/nim/start_server.sh`.
ENTRYPOINT ["/app/startup.sh"]
