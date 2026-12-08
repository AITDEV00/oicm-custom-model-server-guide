# vLLM v0.33.0 (CUDA 13.0, torch 2.14, transformers 5.20) + k2moe patch:
# serves pre-release K2-Horizon checkpoints (XllmForCausalLM / model_type xllm)
# such as K2P-LLM/k2moe375B-0624 (bf16) and K2P-LLM/k2moe375B-0624-FP8
# (compressed-tensors FP8_BLOCK), tested on 8x B300 (sm_103); H200 target.
ARG VLLM_TAG=v0.33.0
FROM docker.io/vllm/vllm-openai:${VLLM_TAG}
ARG VLLM_TAG
ARG README=README.md
ARG IMAGE_TITLE=k2moe-vllm
LABEL org.opencontainers.image.title="${IMAGE_TITLE}" \
      org.opencontainers.image.description="vLLM ${VLLM_TAG} with K2P-LLM k2moe (pre-release K2-Horizon) support" \
      org.opencontainers.image.base.name="docker.io/vllm/vllm-openai:${VLLM_TAG}"

# Overlay the patched vLLM modules onto the installed package.
COPY patches/vllm/ /tmp/k2moe-patches/vllm/
RUN set -eux; \
    SITE="$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"; \
    cp -r /tmp/k2moe-patches/vllm/. "${SITE}/"; \
    find "${SITE}" -name '__pycache__' -type d -prune -exec rm -rf {} +; \
    # Source copy preserves private authoring modes. Loader and tool parser
    # must remain readable to the fixed unattended runtime UID10000.
    chmod 0644 "${SITE}/transformers_utils/configs/k2_horizon.py" \
      "${SITE}/tool_parsers/multi_format_tool_parser.py"; \
    rm -rf /tmp/k2moe-patches; \
    python3 -c 'import vllm.transformers_utils.configs.k2_horizon, vllm.reasoning.k2_horizon_reasoning_parser, vllm.tool_parsers.multi_format_tool_parser; print("k2moe patch import OK")'

# Tests, helper scripts and docs live under /opt/k2moe.
COPY tests/   /opt/k2moe/tests/
COPY scripts/ /opt/k2moe/scripts/
COPY ${README} /opt/k2moe/README.md
# Match OICM's existing model-serving execution contract: runner 10000:10000,
# /tmp as the only runtime-writable home/cache root and no privilege escalation.
# The filesystem may be mounted read-only except platform-provided /tmp,
# /dev/shm and model/license volumes. Do not seed files into runner's build-time
# home: that would encourage a later write to a forbidden /home/runner or /root.
RUN set -eux; \
    groupadd --gid 10000 runner; \
    useradd --uid 10000 --gid 10000 --home-dir /tmp --no-create-home \
      --shell /usr/sbin/nologin runner; \
    chmod 0755 /opt/k2moe/scripts/*.sh; \
    chmod 1777 /tmp; \
    readlink -f /dev/shm >/dev/null; \
    test -r /opt/k2moe/scripts/entrypoint.sh; \
    test -r /usr/local/cuda-13.0/compat/libcuda.so; \
    getent passwd 10000; \
    getent group 10000; \
    setpriv --reuid 10000 --regid 10000 --clear-groups --inh-caps=-all \
      --reset-env env -i HOME=/tmp XDG_CACHE_HOME=/tmp/.cache \
      LANG=C.UTF-8 PATH="$PATH" \
      python3 -c 'import vllm.entrypoints.cli.main, torch; print("rootless vLLM imports OK")'

ENV K2MOE_PATCH_VERSION=4 \
    K2MOE_VLLM_TAG=${VLLM_TAG} \
    HOME=/tmp \
    USER=runner \
    LOGNAME=runner \
    TMPDIR=/tmp \
    TMP=/tmp \
    TEMP=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/hf \
    HF_HUB_CACHE=/tmp/hf/hub \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    UV_CACHE_DIR=/tmp/uv-cache \
    PIP_CACHE_DIR=/tmp/pip-cache \
    VLLM_CACHE_ROOT=/tmp/vllm-cache \
    VLLM_CONFIG_ROOT=/tmp/vllm-config \
    VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/tmp/flashinfer-autotune \
    FLASHINFER_WORKSPACE_BASE=/tmp \
    FLASHINFER_CACHE_DIR=/tmp/.cache/flashinfer \
    FLASHINFER_CUBIN_DIR=/usr/local/lib/python3.12/dist-packages/flashinfer_cubin/cubins \
    FLASHINFER_JIT_CACHE_DIR=/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/providers \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    TORCH_EXTENSIONS_DIR=/tmp/torch-extensions \
    TRITON_CACHE_DIR=/tmp/triton \
    TVM_FFI_CACHE_DIR=/tmp/tvm-ffi \
    HF_XET_CACHE=/tmp/hf/xet \
    HF_TOKEN_PATH=/tmp/hf/token \
    HF_STORED_TOKENS_PATH=/tmp/hf/stored_tokens.json \
    TIKTOKEN_RS_CACHE_DIR=/tmp/tiktoken \
    TOKENIZERS_PARALLELISM=false \
    CUDA_CACHE_PATH=/tmp/.nv/ComputeCache \
    VLLM_DO_NOT_TRACK=1 \
    DO_NOT_TRACK=1

USER 10000:10000
WORKDIR /tmp
# Default CUDA 13.x execution on an older datacenter driver uses the bundled
# compat directory. The entrypoint verifies the host GPU is H200-class before
# setting this path. A platform driver/model test remains mandatory.
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=1
# Enroot turns the Docker ENTRYPOINT into the container's /etc/rc, so the base
# image's ENTRYPOINT ["vllm", "serve"] would swallow any command given to
# `enroot start`. The wrapper keeps `vllm serve` semantics for plain arguments
# but runs an executable (e.g. the bundled serve.sh, bash, python3) when given one.
ENTRYPOINT ["/opt/k2moe/scripts/entrypoint.sh"]
CMD []
