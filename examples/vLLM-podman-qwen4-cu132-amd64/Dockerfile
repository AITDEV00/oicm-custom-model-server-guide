# =============================================================================
# OICM vLLM serving image for the Qwen4 preview runtime (CUDA 13.2).
#
# Base: official vllm/vllm-openai:qwen4 release image, built from vLLM commit
# f247de72ba79b767ef778ec3b8ae042f77f56c13 (vLLM 0.1.dev26393+gf247de72b,
# CUDA 13.2.1, Python 3.14, Torch 2.14.0+cu132).  The base already carries the
# complete Qwen4 CUDA/Hopper/Blackwell kernel stack, so this image changes no
# upstream packages or kernels.  It adds only the OICM runtime contract:
#
#   /app/startup.sh         UID 10000 entrypoint: resolves the PVC model root,
#                           redirects writable caches to /tmp (rootfs is
#                           read-only under OICM), normalizes EXTRA_ARGS via
#                           arg_normalizer.py, handles CUDA forward-compat on
#                           older drivers, and execs `vllm serve` on port 8080.
#   /app/arg_normalizer.py  stdlib-only EXTRA_ARGS normalizer shared with the
#                           other vLLM examples.
#
# The model (e.g. Qwen/Qwen4-35B-A3B-FP8) is injected at runtime by OICM; this
# image contains no model weights.  Base identity is asserted at build time so
# an accidental repoint/retag fails the build instead of a GPU pod.
# =============================================================================
FROM docker.io/vllm/vllm-openai:qwen4

EXPOSE 8080

USER root

# Build gate: verify the base is the expected Qwen4 release (version, commit,
# Qwen4 model class, and CUDA 13.2 compat dir) before adding the harness.
RUN set -ex && \
    python3 -c "import vllm; v=vllm.__version__; print('vllm', v); assert v == '0.1.dev26393+gf247de72b', v" && \
    python3 -c "from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration as M; print('Qwen4Exp model class:', M.__name__)" && \
    test -x /usr/local/bin/vllm && \
    test -f /usr/local/cuda/compat/libcuda.so.1

# OICM runs as uid 10000 / gid 0.  The base ships a `vllm` user (uid 2000), so
# add a distinct runner user and keep the dirs group-writable for robustness.
RUN set -ex && \
    (getent group 0 >/dev/null || true) && \
    (id -u runner >/dev/null 2>&1 || useradd --uid 10000 --gid 0 runner) && \
    mkdir -p /home/runner /app && \
    chown -R 10000:0 /home/runner /app && \
    chmod -R g=u /home/runner /app && \
    passwd -l root

USER 10000

ENV HOME=/home/runner
ENV PATH="$HOME/.local/bin:$PATH"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --chown=10000:0 --chmod=0755 startup.sh /app/startup.sh
COPY --chown=10000:0 --chmod=0755 arg_normalizer.py /app/arg_normalizer.py

WORKDIR /app
ENTRYPOINT ["/app/startup.sh"]

LABEL org.opencontainers.image.title="vLLM Qwen4 + OICM harness"
LABEL org.opencontainers.image.version="qwen4-cu132-amd64"
LABEL org.opencontainers.image.base.name="docker.io/vllm/vllm-openai:qwen4"
LABEL org.opencontainers.image.revision="f247de72ba79b767ef778ec3b8ae042f77f56c13"

# Backport upstream vLLM commit 89baea19a4 (PR #64878, MRV2: preserve MTP query
# lengths in idle DP batches). The base image's older MRV2 raises
# "reusing a DP sync taken over a different batch" during DP+MTP dummy warmup.
# Kept at the very end so existing base/harness layers stay cached and only
# these final patch layers change on a rebuild.
USER root
COPY qwen4-dp-idle-mtp.patch /tmp/qwen4-dp-idle-mtp.patch
RUN set -ex && \
    cd /usr/local/lib/python3.14/dist-packages && \
    patch -p1 --batch --forward < /tmp/qwen4-dp-idle-mtp.patch && \
    rm -f /tmp/qwen4-dp-idle-mtp.patch && \
    python3 -c "import inspect, pathlib, vllm.v1.worker.gpu.model_runner as mr; from vllm.v1.worker.gpu.input_batch import InputBatch; assert 'uniform_token_count' in inspect.signature(InputBatch.make_dummy).parameters; src=pathlib.Path(mr.__file__).read_text(); assert 'uniform_token_count=(' in src; print('ok: DP idle-MTP fix 89baea19a4 present')"

# Backport upstream vLLM commit 254f5daec0 (PR #63161, memoize parser-engine
# drop info across requests). The base rebuilds special-token regexes and
# LexerShape for every Qwen4 ParserEngine construction (two engines per Parser,
# twice per API request), adding ~7% API-side latency at 1,000 concurrent
# requests. Kept after the DP patch so only the final patch layers change.
USER root
COPY qwen4-parser-dropinfo-memoize.patch /tmp/qwen4-parser-dropinfo-memoize.patch
RUN set -ex && \
    cd /usr/local/lib/python3.14/dist-packages && \
    patch -p1 --batch --forward < /tmp/qwen4-parser-dropinfo-memoize.patch && \
    rm -f /tmp/qwen4-parser-dropinfo-memoize.patch && \
    python3 -c "import vllm.parser.engine.streaming_parser_engine as spe; assert hasattr(spe, '_compute_drop_info'); ci = spe._compute_drop_info.cache_info(); assert hasattr(ci, 'hits'); import py_compile; py_compile.compile(spe.__file__, doraise=True); print('ok: parser drop-info memoization 254f5daec0 present')"
USER 10000
