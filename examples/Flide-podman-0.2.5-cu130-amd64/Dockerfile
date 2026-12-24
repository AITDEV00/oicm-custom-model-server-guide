# =============================================================================
# OICM Flide 0.2.5 serving image (CUDA 13.0 / amd64).
#
# The image is the serving runtime only: weights are injected at runtime by
# OICM onto the PVC ($PVC_PATH) and discovered by /app/startup.sh.  It follows
# the OICM container contract:
#   * non-root UID 10000, read-only-rootfs safe (all caches under /tmp)
#   * HTTP server on port 8080
#   * health endpoint /health (served natively by Flide)
#
# Pinned stack:
#   flide==0.2.5 (PyPI wheel with prebuilt sm90 kernel bundles)
#   torch==2.14.1+cu130, torchvision==0.29.1+cu130
#   transformers==5.17.0 (pinned by the vllm-sr/d3-turbo-FP8 model card)
#
# LAYER ORDER (optimized for fast rebuilds and fast Harbor re-delivery):
#   1. OS/user setup is stable and cached early.
#   2. torch/torchvision (large, rarely changes) gets its own layer.
#   3. flide/transformers (smaller, more frequent) gets a separate layer.
#   4. pip check/import smoke test gets a separate layer.
#   5. The mutable harness files (arg_normalizer.py, startup.sh) are the LAST
#      COPY layers, so a startup.sh edit rebuilds only the tiny top layer and
#      the MinIO relay only uploads/imports the changed blobs.
#   .dockerignore keeps docs and delivery scripts out of the build context.
#
# Why python:3.12-slim-bookworm instead of a CUDA base image: this mirrors the
# upstream Flide Dockerfile.  The PyTorch cu130 wheels bundle the CUDA runtime
# libraries; the NVIDIA container runtime injects the host driver (Al Ain H200
# nodes run driver 580.95 / CUDA 13.0).  If a node ever lacks the expected
# driver/libcuda injection, switch only FROM to an nvidia/cuda:13.0.x-runtime
# image; the startup harness and app layout stay unchanged.
# =============================================================================

FROM python:3.12-slim-bookworm

# Stable build-time environment.  Kept before installed dependencies so pip
# never writes bytecode or caches into a layer; changing harness files does not
# touch any of the layers below.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONIOENCODING=utf-8

# Small, stable OS layer: findutils for startup.sh model discovery; libgomp1 is
# a safe runtime dependency for PyTorch/Triton shared libraries on Debian slim.
RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        findutils \
        libgomp1; \
    rm -rf /var/lib/apt/lists/*

# Create the OICM runtime user early: independent of Python dependencies so a
# dependency change never rebuilds it.  Numeric USER lets runAsNonRoot validate
# it; lock the root account.
RUN set -eux; \
    useradd --uid 10000 --gid 0 --no-create-home --shell /usr/sbin/nologin runner; \
    mkdir -p /app /home/runner; \
    chown -R 10000:0 /app /home/runner; \
    chmod -R g=u /app /home/runner; \
    passwd -l root

# --- Layer A: PyTorch / torchvision (large, rarely changes) ------------------
# Declare these ARGs immediately before this RUN so FLIDE_VERSION/transformers
# changes later do not invalidate the large PyTorch layer.
ARG TORCH_VERSION=2.14.1+cu130
ARG TORCHVISION_VERSION=0.29.1+cu130
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
RUN python3 -m pip install --no-cache-dir --no-compile \
        --extra-index-url "${TORCH_INDEX}" \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}"

# --- Layer B: Flide + pinned transformers (smaller, more frequent) ------------
ARG FLIDE_VERSION=0.2.5
ARG TRANSFORMERS_VERSION=5.17.0
RUN python3 -m pip install --no-cache-dir --no-compile \
        "flide==${FLIDE_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}"

# --- Layer C: dependency/import smoke check ----------------------------------
RUN set -eux; \
    python3 -m pip check; \
    python3 -c 'from importlib.metadata import version; import flide, torch, torchvision, transformers, triton; print("flide=%s torch=%s torchvision=%s transformers=%s triton=%s" % (version("flide"), torch.__version__, torchvision.__version__, transformers.__version__, triton.__version__))'

# OICM runtime contract settings.  These are metadata-only layers after the
# expensive installs; the rootfs is read-only under OICM, so every cache points
# at writable /tmp (startup.sh creates the directories at boot as well).
USER 10000
ENV HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/hf \
    HF_HUB_CACHE=/tmp/hf/hub \
    HF_HUB_OFFLINE=1 \
    TRITON_CACHE_DIR=/tmp/triton \
    TRITON_HOME=/tmp \
    FLIDE_CACHE=/tmp/flide \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

LABEL org.opencontainers.image.title="OICM Flide serving image" \
      org.opencontainers.image.description="Flide 0.2.5 System One inference server for OICM (CUDA 13.0, amd64)" \
      org.opencontainers.image.source="https://github.com/OmniJev/Flide" \
      ai.oicm.flide.version="${FLIDE_VERSION}" \
      ai.oicm.base.python="3.12-slim-bookworm" \
      ai.oicm.torch.version="${TORCH_VERSION}" \
      ai.oicm.transformers.version="${TRANSFORMERS_VERSION}"

WORKDIR /app

# --- Top layers: harness files only ------------------------------------------
# Keep the most frequently edited file (startup.sh) as the very last COPY so a
# harness-only rebuild creates just one tiny layer; arg_normalizer.py is less
# frequently touched and stays below it.  Source files are mode 0755, so COPY
# preserves the executable bit without a separate chmod layer.
COPY --chown=10000:0 arg_normalizer.py /app/arg_normalizer.py
COPY --chown=10000:0 startup.sh /app/startup.sh

EXPOSE 8080

# startup.sh resolves the PVC model, pins writable caches, checks CUDA, normalizes
# EXTRA_ARGS, auto-detects stored FP8 checkpoints, and execs `flide serve` on
# 0.0.0.0:8080 with MODEL_ID mapped to --name.
ENTRYPOINT ["/app/startup.sh"]
