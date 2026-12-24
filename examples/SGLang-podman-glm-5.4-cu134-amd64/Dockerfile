# =============================================================================
# OICM SGLang serving image -- GLM-5.4 day-0 release, CUDA 13.4 variant.
#
# Upstream base: docker.io/lmsysorg/sglang:glm-5.4 (amd64 digest pinned below).
# The base is SGLang nightly-dev-20261215-2e64d25d (public commit 4d20da00) on
# CUDA 13.4.1 / cuDNN 9.26 / NCCL 2.31.2, FlashInfer 0.7.8, Python 3.12 venv
# at /opt/sglang. It carries the GLM-5.4 day-0 Blackwell Ultra kernels
# (GlmLoopForConditionalGeneration + NextN/MTP) and the moe-runner-backend
# choices (flashinfer_trtllm, megamoe, flashinfer_cutlass); only the OICM
# harness is added here (entrypoint + arg normalizer).
#
# OICM contract (docs/contract.md):
#   * non-root UID 10000 / GID 0, read-only rootfs safe (caches under /tmp)
#   * HTTP server on port 8080, health endpoint /health (native to SGLang)
#   * model weights arrive on the PVC at $PVC_PATH and are resolved by startup.sh
#   * MODEL_ID sets the served model name; EXTRA_ARGS is normalized
#
# LAYER ORDER (optimized for fast rebuilds and Harbor re-delivery):
#   1. base (digest-pinned, 81 layers) is never re-pushed;
#   2. the flags/model build gate is fixed by the base digest, so it stays
#      cache-stable;
#   3. user + ENV metadata are stable;
#   4. the mutable harness is the LAST COPY layer, in two files
#      (arg_normalizer.py first, startup.sh last), so a harness-only edit
#      rebuilds ~30 KB and re-delivers only the changed top blob(s).
#   `RUN chmod` is deliberately avoided: COPY --chmod sets the mode in the
#   copy's own layer instead of adding another gated layer.
# =============================================================================

# Pinned by amd64 manifest digest so the base cannot change under the tag.
# docker.io/lmsysorg/sglang:glm-5.4 -> amd64 sha256:6c4fadbd01157be28aa5b98fa62254d1f6e403881658bb5bdaba9d96cdaf073d
FROM docker.io/lmsysorg/sglang:glm-5.4@sha256:6c4fadbd01157be28aa5b98fa62254d1f6e403881658bb5bdaba9d96cdaf073d

# OICM's Service and k8s /health probe target 8080.
EXPOSE 8080

# ---------------------------------------------------------------------------
# Build gate: GLM-5.4 flags, backend choices and GLM Loop model classes.
#
# This nightly's `--help` formatter crashes in argparse, so the gate inspects
# the real ServerArgs parser object. A missing flag means a hard startup
# failure on a B300 node, so fail the BUILD and keep the image out of Harbor.
# Left in the image so it can be re-run against a future base.
# ---------------------------------------------------------------------------
COPY --chown=0:0 glm54_flags_check.py /app/glm54_flags_check.py
# -B: keep __pycache__ out of the layer (the source tree is chmod'ed next,
# and the 20 MB of .pyc files would otherwise be copied up into that layer).
RUN python3 -B /app/glm54_flags_check.py

# ---------------------------------------------------------------------------
# OICM runtime user. OICM runs us as exactly uid 10000; the base image has no
# such user. Gid 0 + group-writable dirs keeps the image safe if a tenant
# policy forces a different UID. The runtime rootfs is read-only, so the real
# writable tree is /tmp; startup.sh re-points HOME there.
#
# Permission fix required by this nightly: the editable install points at
# /sgl-workspace/sglang/python/sglang, shipped 0700 root:root, so `import
# sglang` fails as uid 10000 (PermissionError). Make that source tree
# world-readable. It is only the Python package (~177 MB); everything else in
# /sgl-workspace is already 0755.
# ---------------------------------------------------------------------------
RUN set -ex && \
    useradd --uid 10000 --gid 0 runner && \
    chmod -R a+rX /sgl-workspace/sglang/python/sglang && \
    mkdir -p /home/runner /app && \
    chown -R 10000:0 /home/runner /app && \
    chmod -R g=u /home/runner /app && \
    passwd -l root

# Numeric USER so Kubernetes runAsNonRoot can validate it as non-root.
USER 10000

# Caches under /tmp (the only writable mount under OICM's read-only rootfs).
# The base already puts its venv at /opt/sglang/bin on PATH; keep it.
ENV HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/hf \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCH_HOME=/tmp/torch \
    FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer \
    PATH="/tmp/.local/bin:/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

# Top layers: harness only, copied last so edits invalidate nothing expensive.
COPY --chown=10000:0 --chmod=0755 arg_normalizer.py /app/arg_normalizer.py
COPY --chown=10000:0 --chmod=0755 startup.sh /app/startup.sh

# OICM sets no command/args, so the image must launch itself. With the base
# NVIDIA entrypoint + an empty CMD the container would exec bash and exit 0 ->
# CrashLoopBackOff. Replacing ENTRYPOINT is therefore required, not cosmetic.
# startup.sh resolves the model path, pins caches, probes CUDA forward-compat,
# normalizes EXTRA_ARGS, and execs `sglang serve --model-type=llm`.
ENTRYPOINT ["/app/startup.sh"]

LABEL org.opencontainers.image.title="SGLang GLM-5.4 + OICM harness" \
      org.opencontainers.image.version="glm-5.4-cu134-amd64" \
      org.opencontainers.image.base.name="docker.io/lmsysorg/sglang:glm-5.4@sha256:6c4fadbd01157be28aa5b98fa62254d1f6e403881658bb5bdaba9d96cdaf073d" \
      ai.sglang.base="nightly-dev-20261215-2e64d25d" \
      ai.sglang.build.commit="4d20da00217ff520dfe4f4448879d2e93f342cad" \
      ai.oicm.cuda="13.4.1"
