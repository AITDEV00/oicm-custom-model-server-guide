# OICM SGLang serving image for the Qwen4 preview runtime.
# The model is injected at runtime by OICM; this image contains only the
# upstream CUDA 13.0 serving stack and the standard OICM launch harness.
FROM docker.io/lmsysorg/sglang:qwen4

EXPOSE 8080

USER root

# The qwen4 base already includes git, gcc, curl and Python. Keep its model
# kernels and dependency set unchanged, and add only the OICM runtime user.
RUN set -ex && \
    python3 -c "import sglang; print('SGLang base version:', sglang.__version__)" && \
    useradd --uid 10000 --gid 0 runner && \
    mkdir -p /home/runner /app && \
    chown -R 10000:0 /home/runner /app && \
    chmod -R g=u /home/runner /app && \
    passwd -l root

USER 10000

ENV HOME=/home/runner
ENV PATH="$HOME/.local/bin:$PATH"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# This base supports the unified `sglang serve --model-type` interface used by
# the current harness. startup.sh redirects writable caches to /tmp, discovers
# the PVC model root, normalizes EXTRA_ARGS, and listens on OICM port 8080.
COPY --chown=10000:0 --chmod=0755 startup.sh /app/startup.sh
COPY --chown=10000:0 --chmod=0755 arg_normalizer.py /app/arg_normalizer.py

WORKDIR /app
ENTRYPOINT ["/app/startup.sh"]

LABEL org.opencontainers.image.title="SGLang Qwen4 + OICM harness"
LABEL org.opencontainers.image.version="qwen4-cu130-amd64"
LABEL org.opencontainers.image.base.name="docker.io/lmsysorg/sglang:qwen4"
