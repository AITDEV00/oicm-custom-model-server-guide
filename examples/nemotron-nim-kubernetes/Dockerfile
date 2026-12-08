ARG NIM_BASE_IMAGE=nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0
FROM ${NIM_BASE_IMAGE}

# This is a small derivative of NVIDIA's prebuilt image, not a source build.
# The named account is created at build time so getpwuid(10000) works when the
# container starts with a read-only /etc. The original entrypoint/CMD is kept.
USER 0:0
RUN set -eu; \
    command -v awk >/dev/null; \
    if awk -F: '($1 == "runner" || $3 == "10000") { found = 1 } END { exit !found }' /etc/passwd; then \
      echo 'runner or UID 10000 already exists in /etc/passwd; inspect the base image' >&2; exit 1; \
    fi; \
    if awk -F: '($1 == "runner" || $3 == "10000") { found = 1 } END { exit !found }' /etc/group; then \
      echo 'runner or GID 10000 already exists in /etc/group; inspect the base image' >&2; exit 1; \
    fi; \
    printf 'runner:x:10000:\n' >> /etc/group; \
    printf 'runner:x:10000:10000:NIM runner:/tmp/runner:/bin/sh\n' >> /etc/passwd

USER 10000:10000
