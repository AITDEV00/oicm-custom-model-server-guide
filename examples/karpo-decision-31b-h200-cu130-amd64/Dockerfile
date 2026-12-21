# OICM serving image for Karpo Decision 31B FP8 on H200 (Hopper/SM90).
#
# The runtime mirrors upstream deploy/31b/Dockerfile: PyTorch CUDA 13.0 runtime,
# exact serving dependency pins, nginx request-buffering edge and the native
# karpo_decision.serve.server. The image contains no model weights; OICM mounts
# the DataVolume at $PVC_PATH and startup.sh discovers the checkpoint.
#
# Pin: machinepulse-ai/karpo-decision @ 12e2e686cd67b9a0a7028b342134c10ea885408a
ARG KARPO_REPO_URL=https://github.com/machinepulse-ai/karpo-decision.git
ARG KARPO_COMMIT=12e2e686cd67b9a0a7028b342134c10ea885408a

# Digest-pinned upstream runtime base (tag: 2.14.1-cuda13.0-cudnn9-runtime).
FROM docker.io/pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

ARG KARPO_REPO_URL
ARG KARPO_COMMIT

EXPOSE 8080
USER root

# Triton compiles pointwise kernels at runtime and needs gcc/libc6-dev; nginx
# buffers request bodies for the native server; git fetches the pinned source.
RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        git \
        libc6-dev \
        nginx; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -c "import sys; assert sys.version_info >= (3, 12), sys.version"

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# Exact serving pins from upstream deploy/31b/Dockerfile. torch/torchvision/
# triton/CUDA/cuDNN come from the pinned runtime base.
RUN set -eux; \
    pip install \
        accelerate==1.15.0 \
        backports-zstd==1.8.0 \
        hf-xet==1.8.0 \
        huggingface-hub==1.33.0 \
        pillow==13.0.0 \
        pybase64==1.5.2 \
        safetensors==0.8.0 \
        transformers==5.21.0; \
    python3 -c "import torch, torchvision, triton; assert torch.__version__ == '2.14.1+cu130', torch.__version__"

# Fetch and verify the exact source commit; a moved branch cannot affect the build.
RUN set -eux; \
    git clone --filter=blob:none "$KARPO_REPO_URL" /opt/karpo-decision; \
    cd /opt/karpo-decision; \
    git checkout --detach "$KARPO_COMMIT"; \
    test "$(git rev-parse HEAD)" = "$KARPO_COMMIT"; \
    rm -rf .git; \
    pip install --no-deps .; \
    python3 -c "import karpo_decision, karpo_decision.serve.server; print('karpo-decision', karpo_decision.__version__ if hasattr(karpo_decision, '__version__') else 'ok')"

# Add the OICM runtime user (UID 10000). Runtime rootfs is read-only with only
# /tmp, /dev/shm and mounted volumes writable.
RUN set -eux; \
    if ! getent passwd 10000 >/dev/null; then \
        useradd --uid 10000 --gid 0 --home-dir /home/runner --no-create-home --shell /usr/sbin/nologin runner; \
    fi; \
    mkdir -p /home/runner /app; \
    chown -R 10000:0 /home/runner /app; \
    chmod -R g=u /home/runner /app; \
    passwd -l root

USER 10000

ENV HOME=/tmp \
    USER=runner \
    LOGNAME=runner \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    TORCH_HOME=/tmp/torch \
    CUDA_CACHE_PATH=/tmp/nv \
    MODEL_NAME=karpo-decision-31b \
    MAX_LENGTH=32768 \
    PORT=8080 \
    INTERNAL_PORT=18440 \
    PROXY_READ_TIMEOUT=65 \
    EXTRA_ARGS="" \
    KARPO_SERVE_MODE=native \
    KARPO_BATCH_REQUESTS=16 \
    KARPO_BATCH_TOKENS=8192 \
    KARPO_BATCH_WAIT_MS=5

# Copy the harness last so a startup/nginx/batch edit only rebuilds small layers.
COPY --chown=10000:0 --chmod=0755 startup.sh /app/startup.sh
COPY --chown=10000:0 --chmod=0644 nginx.conf.template /app/nginx.conf.template
COPY --chown=10000:0 --chmod=0644 batch_serve.py /app/batch_serve.py

WORKDIR /app
ENTRYPOINT ["/app/startup.sh"]

LABEL org.opencontainers.image.title="Karpo Decision 31B FP8 + OICM harness" \
      org.opencontainers.image.version="31b-fp8-cu130-amd64" \
      org.opencontainers.image.base.name="docker.io/pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime" \
      org.opencontainers.image.source="https://github.com/machinepulse-ai/karpo-decision"
