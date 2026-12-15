# =============================================================================
# BOOTSTRAP-PROVENANCE RECIPE -- NOT the release build path.
#
# This file produced the validated parent image
#   localhost/oicm/ds41h:r12.1-cu130-amd64 (1d6caa36329d)
# that `buildctl bootstrap` derives runtime-base-r12.1 from. It is retained
# because it is the only from-scratch recipe for that parent; the normal
# workflow is `make -C examples build-ds41h-r12-cu130`, which never runs it.
# Its retired overlay/fix variants (Dockerfile.overlay, *-fix, overlay_patch.py)
# live in Git history.
# =============================================================================
# =============================================================================
# OICM serving image for ds41h R12 (DeepSeek-V4.1-Flash, 4x H200 NVL).
#
# ds41h is NOT SGLang and NOT stock vLLM. It is a native C++/CUDA serving stack
# (the FPR engine) that uses vLLM 0.32.0 only as its HTTP/API layer. There is no
# upstream image to derive from, so this file builds the whole runtime.
#
# PIN
#   fork   https://github.com/AITDEV00/ds41h
#   tag    R12    (ANNOTATED: the tag object is 28a42c2c..., the COMMIT it peels
#                  to is 9d6c9673..., which is the pin)
#   commit 9d6c9673ff42b770892dd8f5b29a5611c8bd370e
# The build checks the commit out by SHA and then verifies that the tag PEELS to
# the same SHA. A moved tag fails the build. No `checkout main` exists anywhere.
#
# -----------------------------------------------------------------------------
# LAYER ORDER: the whole point of this file's shape
# -----------------------------------------------------------------------------
# The expensive layers are ordered so that a later code change invalidates as
# little as possible. From most to least stable:
#
#   1  base image (digest-pinned)          changes almost never
#   2  apt toolchain + headers             changes when the package list changes
#   3  uv binary (checksum-pinned)         changes when the version changes
#   4  build-in-image.sh COPY              FETCHES ONLY -- tiny and fast
#   5  source checkout   (cache: /tree)    swaps a commit in seconds
#   6  venv              (cache: uv)       cached while pins are unchanged
#   7  native build      (cache: /tree)    INCREMENTAL across commits
#   8  b2a_r9 + inventory                  seconds
#   9  user, permissions                   after the copy, so chown -R runs once
#  10  harness COPY (startup/runtime/args)  the files you edit most often
#  11  ENV/EXPOSE/LABEL/WORKDIR/ENTRYPOINT
#
# Editing startup.sh, runtime.sh or arg_normalizer.py rebuilds only steps 10-11:
# three small COPY layers and metadata. The build script is copied BEFORE the
# source, so improving it also never invalidates the source/venv/native layers.
#
# -----------------------------------------------------------------------------
# MEASURED OPTIMISATIONS IN THIS FILE (all verified with podman 4.9.3, OCI fmt)
# -----------------------------------------------------------------------------
#  * cache mounts work AND persist across builds, including --no-cache: a marker
#    written in one build was still there in the next.
#  * ARGs expand inside a cache-mount target (target=/uv-${SOMEARG}).
#  * apt's /var/cache/apt is mounted, so re-running the apt layer downloads
#    nothing.
#  * uv's HTTP cache is mounted. Cold, flashinfer-cubin (1.5 GiB) took 5 min;
#    warm, it is a few seconds and uv hardlinks from the cache into the venv.
#  * the source tree and the native build root live in a persistent mount and
#    are copied in/out with tar so MTIMES survive -> ninja/make/cmake rebuild
#    only what the new commit touched.
#  * xgrammar, which build_native.sh recompiles wholesale every run, is skipped
#    once its static archive exists.
#
# -----------------------------------------------------------------------------
# WHY `build-in-image.sh` EXISTS INSTEAD OF INLINE `RUN`
# -----------------------------------------------------------------------------
#  * Podman's OCI builder STRIPS `#`-comment lines from a continued `RUN`. An
#    inline RUN containing an apostrophe and a `)` inside a comment was mangled
#    and failed with `/bin/sh: 1: Syntax error: "(" unexpected`.
#  * `SHELL` is IGNORED for the OCI format (podman warns), so every RUN is
#    /bin/sh = dash: no `source`, no `[[ ]]`, no pipefail, no heredocs. An inline
#    `cmd | tee log` would return tee's status and hide a build failure.
#  * build-in-image.sh is bash (declared by its shebang), is testable on the
#    build host, and has no Dockerfile parsing hazards.
#
# WEIGHTS ARE NOT BUILT HERE. `STEPS=weights` reads the checkpoint, which is not
# in the image; startup.sh builds it on the pod. No model weights are in the
# image at all.
# =============================================================================

# Digest-pinned for the amd64 manifest
#   sha256:a85c9f5af049f0ab679c1669ae6fa8393022886739af7361e85bb96878e8cdd4
# Chosen because ds41h needs GCC >= 13 and this tag ships 13.3.0 plus the cu130
# compat libs. Verified absent from this tag (and installed below): cmake, ninja,
# python3, libssl-dev, zlib1g-dev.
FROM docker.io/nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04@sha256:a85c9f5af049f0ab679c1669ae6fa8393022886739af7361e85bb96878e8cdd4

USER root
ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------------------
# BUILD INPUTS. Changing an ARG invalidates dependent layers down from the
# first RUN that uses it. Parallelism and FORCE_XGR are scoped just before the
# native compile so a parallelism change does not re-download the pinned venv.
# ---------------------------------------------------------------------------
# uv is CHECKSUM-PINNED and its VERSION IS LOAD-BEARING:
#   setup/build-venv.sh runs `uv python install 3.12.15`, and uv embeds its
#   Python download index in the binary. uv 0.11.18 only knows cpython up to
#   3.12.13 and failed with
#       error: No download found for request: cpython-3.12.15-linux-x86_64-gnu
#   3.12.15 is a real CPython release (python.org lists 3.12.0..3.12.16), so the
#   pin is valid and uv was too old. 0.13.13 installs it. Do not downgrade
#   without re-testing.
ARG UV_VERSION=0.13.13
ARG UV_URL=https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-unknown-linux-gnu.tar.gz
ARG UV_SHA256=f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9

# Pinned source. See the header for the annotated-tag detail.
ARG DS41H_REPO_URL=https://github.com/AITDEV00/ds41h.git
ARG DS41H_COMMIT=9d6c9673ff42b770892dd8f5b29a5611c8bd370e
ARG DS41H_TAG=R12

# Vendored third-party frontend sources. These are NOT git submodules of ds41h
# (no .gitmodules under frontend_cxx/); frontend_cxx/third_party/build.sh reads
# them from third_party/dl/ by these exact filenames. Each is checksummed.
ARG ZMQ_URL=https://github.com/zeromq/libzmq/releases/download/v4.3.5/zeromq-4.3.5.tar.gz
ARG ZMQ_SHA256=6653ef5910f17954861fe72332e68b03ca6e4d9c7160eb3a8de5a5a913bfab43
ARG ONIG_URL=https://github.com/kkos/oniguruma/releases/download/v6.9.10/onig-6.9.10.tar.gz
ARG ONIG_SHA256=2a5cfc5ae259e4e97f86b68dfffc152cdaffe94e2060b770cb827238d769fc05
ARG LJT_URL=https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.0/libjpeg-turbo-3.2.0.tar.gz
ARG LJT_SHA256=6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e
ARG SIMDJSON_H_URL=https://raw.githubusercontent.com/simdjson/simdjson/v3.12.3/singleheader/simdjson.h
ARG SIMDJSON_H_SHA256=d930dbc24ecba8fb7fcba534e1932375964bb2fab82a396d3b810b42968c1863
ARG SIMDJSON_CPP_URL=https://raw.githubusercontent.com/simdjson/simdjson/v3.12.3/singleheader/simdjson.cpp
ARG SIMDJSON_CPP_SHA256=17a1e9b70a8cc0a5be3b3e95ddb26838bcebdc8bb6cb93980a9628b065cbaf72

# ---------------------------------------------------------------------------
# 1. Toolchain and headers.
#
#   gcc-13/g++-13  ds41h requires >= 13; the cu130 devel tag already provides
#                  13.3.0 as `gcc`, so this is an assertion, not a second
#                  compiler.
#   cmake + ninja  ABSENT from this tag. frontend_cxx needs CMake >= 3.20 and
#                  every torch JIT extension shells out to ninja.
#   libssl-dev     frontend_cxx builds with -DFE_WITH_TLS=ON.
#   libz-dev       zlib for the HTTP layer.
#   python3        ABSENT from this tag; uv needs a base interpreter.
#   bison/flex/autoconf/automake/libtool  oniguruma builds from its autoconf
#                  tarball; libzmq and libjpeg-turbo use CMake.
#
# The apt cache is mounted, so a rebuild after a package-list change reuses the
# .deb archives. It is NOT kept in the image.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates curl git patch xz-utils \
        build-essential gcc-13 g++-13 gfortran-13 \
        cmake ninja-build pkg-config rsync ccache \
        libssl-dev zlib1g-dev \
        python3 python3-venv; \
    gcc --version 2>&1 | head -n 1; \
    gcc_major=$(gcc -dumpversion | cut -d. -f1); \
    [ "$gcc_major" -ge 13 ] || { echo "FATAL: gcc $gcc_major < 13"; exit 1; }; \
    cmake --version 2>&1 | head -n 1; \
    ninja --version; \
    python3 --version; \
    test -f /usr/include/openssl/ssl.h; \
    test -f /usr/include/zlib.h

# ---------------------------------------------------------------------------
# 2. uv, checksum-verified. See UV_VERSION above for why the version matters.
# ---------------------------------------------------------------------------
RUN set -eux; \
    curl -fsSL "$UV_URL" -o /tmp/uv.tar.gz; \
    echo "$UV_SHA256  /tmp/uv.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/uv.tar.gz -C /tmp; \
    install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv  /usr/local/bin/uv; \
    install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uvx /usr/local/bin/uvx; \
    rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu; \
    uv --version | grep -F "$UV_VERSION"

# ---------------------------------------------------------------------------
# 3. Build-script COPY -- placed ABOVE the source on purpose.
#
#    build-in-image.sh only DOWNLOADS (about 20 KB), so putting it here means an
#    edit to the build logic invalidates just this fetch plus the stages it
#    drives -- never the apt or uv layers above it.
# ---------------------------------------------------------------------------
COPY --chmod=0755 build-in-image.sh /usr/local/bin/build-in-image.sh

# DS41H_HOME / DS41H_REPO / DS41H_BUILD match deploy/h200/site.env.example's
# defaults exactly, so the upstream scripts run unmodified.
ENV DS41H_HOME=/srv/ds41h \
    DS41H_REPO=/srv/ds41h/ds41h \
    DS41H_BUILD=/srv/ds41h/build/native \
    VIRTUAL_ENV=/srv/ds41h/venv \
    UV_CACHE_DIR=/uv-cache \
    UV_PYTHON_INSTALL_DIR=/uv-python \
    UV_LINK_MODE=copy \
    DS41H_LOGS=/srv/ds41h/logs \
    DS41H_RUN=/srv/ds41h/run

# ---------------------------------------------------------------------------
# 4. SOURCE CHECKOUT -> persistent tree, then copied to /srv/ds41h/ds41h.
#
#    The tree lives in a cache mount so the next build can fetch and switch
#    commits incrementally instead of cloning cold. The commit is asserted, and
#    so is the tag->commit peel.
#
#    Changing DS41H_COMMIT changes this layer's cache key (the ARG is used by
#    the script), so a new release re-runs exactly this stage and everything
#    below -- which is the correct dependency.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/tree,sharing=locked \
    DS41H_REPO_URL="$DS41H_REPO_URL" DS41H_COMMIT="$DS41H_COMMIT" \
    /usr/local/bin/build-in-image.sh source

# ---------------------------------------------------------------------------
# 5. Third-party frontend sources into frontend_cxx/third_party/dl/.
#
#    Placed AFTER the checkout (the directory is inside the tree) and BEFORE the
#    venv. These tarballs are small and change only when a version is bumped.
# ---------------------------------------------------------------------------
RUN set -eux; \
    DL=/srv/ds41h/ds41h/frontend_cxx/third_party/dl; \
    mkdir -p "$DL"; \
    curl -fsSL "$ZMQ_URL"  -o "$DL/zeromq-4.3.5.tar.gz"; \
    curl -fsSL "$ONIG_URL" -o "$DL/onig-6.9.10.tar.gz"; \
    curl -fsSL "$LJT_URL"  -o "$DL/libjpeg-turbo-3.2.0.tar.gz"; \
    curl -fsSL "$SIMDJSON_H_URL"   -o "$DL/simdjson.h"; \
    curl -fsSL "$SIMDJSON_CPP_URL" -o "$DL/simdjson.cpp"; \
    cd "$DL"; \
    echo "$ZMQ_SHA256  zeromq-4.3.5.tar.gz"        | sha256sum -c -; \
    echo "$ONIG_SHA256  onig-6.9.10.tar.gz"        | sha256sum -c -; \
    echo "$LJT_SHA256  libjpeg-turbo-3.2.0.tar.gz" | sha256sum -c -; \
    echo "$SIMDJSON_H_SHA256  simdjson.h"          | sha256sum -c -; \
    echo "$SIMDJSON_CPP_SHA256  simdjson.cpp"      | sha256sum -c -; \
    ls -l

# ---------------------------------------------------------------------------
# 6. THE SERVING VENV (uv).
#
#    Not staged through a mount: its image layer is cached by the builder and is
#    the COMMON-CASE hit. The uv HTTP cache IS mounted, so even a forced
#    re-resolve downloads nothing.
#
#    This layer is invalidated by: a base/uv change, or an edit to
#    setup/requirements-serving.txt, setup/overrides-cuda13.txt,
#    setup/requirements-devtools.txt, setup/apply-toolchain-fixes.sh,
#    setup/apply-vllm-patches.sh, or patches/ -- i.e. by dependency changes, not
#    by application code.
# ---------------------------------------------------------------------------
# scripts/env.sh's upstream cache defaults use the writable paths in /cache.
# /tmp contains only temporary build data and is not committed to an image
# layer. Large durable package and native caches get separate mounts below.
#
# Do NOT create anything under /tmp: Kubernetes mounts the emptyDir over it at
# runtime, and a directory baked here is root-owned, so it would mask the mount
# and the uid-10000 process could not create its own state directories inside.
RUN --mount=type=cache,target=/cache/xdg,sharing=locked \
    --mount=type=cache,target=/cache/cuda,sharing=locked \
    set -eux; mkdir -p /cache; chmod 0777 /tmp

# build-venv.sh overwrites UV_CACHE_DIR / UV_PYTHON_INSTALL_DIR to the actual
# paths below. Python is copied OUT of the cache into the image first: uv's venv
# symlinks into ~109 MiB of managed CPython, which must exist in later layers.
# Cache mounts disappear after RUN. Never mount the interpreter in the image.
RUN --mount=type=cache,target=/cache,sharing=locked \
    --mount=type=cache,target=/uv-cache,sharing=locked \
    --mount=type=cache,target=/uv-python,sharing=locked \
    --mount=type=tmpfs,target=/tmp \
    MAX_JOBS="$MAX_JOBS" /usr/local/bin/build-in-image.sh venv

# Native-only build knobs. No early RUN refers to either variable's value.
ARG MAX_JOBS=8
ARG FORCE_XGR=0

# ---------------------------------------------------------------------------
# 7. THE NATIVE STACK (the longest stage) -- incremental across commits.
#
#    frontend, xgrammar, C++ core, native decode, CUDA extensions. /tree is
#    one Git worktree containing brewed source and its ignored compiler output.
#    $DS41H_BUILD is saved in /native-tree. Both build at the runtime /srv path.
#
#    `weights` is excluded: it reads the checkpoint (see the header).
#
#    The script is COPYed HERE, not with build-in-image.sh above, on purpose.
#    Podman keys a layer on the bytes of every instruction above it, so a
#    separate file means editing the native logic rebuilds only this stage
#    instead of also invalidating the ~40-minute venv layer.
# ---------------------------------------------------------------------------
COPY --chmod=0755 build-native.sh /usr/local/bin/build-native.sh

# R7 upstream removed moe_route.cu without removing the two live loaders that
# consume it. Restore the exact upstream shim returned by e251a4f (pure-cxx)
# BEFORE compiling; pure-cxx's new engine is NOT selected.
COPY --chmod=0644 patches/moe-source/moe_route.cu $DS41H_REPO/ds41h/kernels/moe_route.cu

RUN --mount=type=cache,target=/tree,sharing=locked \
    --mount=type=cache,target=/native-tree,sharing=locked \
    --mount=type=cache,target=/cache,sharing=locked \
    --mount=type=cache,target=/ccache,sharing=locked \
    --mount=type=tmpfs,target=/tmp \
    MAX_JOBS="$MAX_JOBS" FORCE_XGR="$FORCE_XGR" \
    /usr/local/bin/build-native.sh

# R12's default is ENG_PM_FUSED=1. The fused Python fallback and the native
# agrs workspace are separate torch extensions; build-native.sh's prebuild list
# can leave their directories empty on this pin. Build them explicitly here so
# the first mixed step never runs NVCC on the engine thread (the fused-mode
# hang at FPR_WARM=0). This is CPU-only and uses the restored moe_route.cu.
COPY --chmod=0755 prebuild-fused.sh /usr/local/bin/prebuild-fused.sh
RUN --mount=type=tmpfs,target=/tmp \
    MAX_JOBS="$MAX_JOBS" /usr/local/bin/prebuild-fused.sh

# The C1 fast path: narrow + wide verifier megakernels and the k=3 / k=7 drafters
# named by the served switches. prebuild_native.py builds the narrow verifier and
# only the s8m_nox2 drafter kind, so the wide verifier and the two r11 drafters
# R12 actually selects were absent and got JIT-compiled on the engine thread.
COPY --chmod=0755 prebuild-served.sh /usr/local/bin/prebuild-served.sh
RUN --mount=type=tmpfs,target=/tmp \
    MAX_JOBS="$MAX_JOBS" /usr/local/bin/prebuild-served.sh

# ---------------------------------------------------------------------------
# 8. Assertions that belong to the image, not the build script: the b2a_r9
#    directory the SHIPPED native.env names, plus a fast sanity check.
#
#    build-native.sh already created the symlink and asserted the modules; this
#    step re-checks from the image's own paths so a broken COPY cannot slip
#    through, and it costs milliseconds.
# ---------------------------------------------------------------------------
RUN set -eux; \
    test -d "$DS41H_BUILD/b2a"; \
    if [ ! -e "$DS41H_BUILD/b2a_r9" ]; then ln -s b2a "$DS41H_BUILD/b2a_r9"; fi; \
    ls -l "$DS41H_BUILD/b2a_r9"; \
    test -n "$(ls "$DS41H_BUILD/b2a_r9" | grep '^fpr_core2b.*\.so$' || true)"; \
    test -x "$DS41H_REPO/frontend_cxx/build/frontend_cxx"; \
    test -f "$DS41H_REPO/fpr/build/prebuilt.env"; \
    test -f /srv/ds41h/PREBUILT_SOS.txt; \
    R="$DS41H_REPO/fpr"; \
    test -s "$R/kernels/moe_prefill/build/mpf_pm_fused/mpf_pm_fused.so"; \
    test -s "$R/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so"; \
    test -s "$R/kernels/agrs/build/agrs_pm_rs/agrs_pm_rs.so"; \
    test -s "$R/kernels/agrs/build/agrs_pm_rs_ws/agrs_pm_rs_ws.so"; \
    test -s "$R/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"; \
    test -s "$R/engine/build/eng_ds41h_moe/eng_ds41h_moe.so"; \
    grep -aq 'fpr_agrs_pmws_table' "$R/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"; \
    test -s "$R/kernels/agrs/build/pmc_src/agrs_pmws_md5.h"; \
    STAMP="$(sed -n 's/.*AGRS_PMWS_SRC_MD5 "\([0-9a-f]*\)".*/\1/p' "$R/kernels/agrs/build/pmc_src/agrs_pmws_md5.h" | head -1)"; \
    test -n "$STAMP"; \
    grep -aq "$STAMP" "$R/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so"; \
    test -s "$R/build/c1_artifacts.json"; \
    while IFS= read -r so; do test -s "$so"; done < <(python3 -c 'import json,sys; [print(x["artifact"]) for x in json.load(open(sys.argv[1]))]' "$R/build/c1_artifacts.json"); \
    test "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$R/build/c1_artifacts.json")" -ge 3; \
    test -n "$(ls "$R/build/torch_extensions/ds41h_fp8_linear/"*.so 2>/dev/null)"; \
    test -s "$R/engine/mixed_cxx/build/head_h1/fpr_mixed_head.so"; \
    test -s "$R/engine/mixed_cxx/build/kernel_capture/kernel_capture_ext.so"; \
    test -s "$R/engine/mixed_cxx/build/triton_replay/triton_replay_ext.so"; \
    echo "native artifacts: OK (six MoE extensions, agrs_pmws_c table + stamp $STAMP, C1 fast path $(python3 -c 'import json,sys; print(",".join(x["name"] for x in json.load(open(sys.argv[1]))))' "$R/build/c1_artifacts.json"), fp8_linear, mixed head H1, capture/replay)"

# ---------------------------------------------------------------------------
# 8b. TRIM what the NATIVE layer leaves behind.
#
#     The large win (flashinfer_cubin, 6.3 GB) is removed inside the venv RUN
#     in build-in-image.sh, because deleting it later would leave the bytes in
#     the earlier layer and still push them to the registry. What remains here
#     is produced by the native stage, so it must be removed after that stage:
#
#       --pycache regenerated by the extensions, and the transient per-step
#         build logs, which are diagnostic only and already served their
#         purpose in the build output.
#
#     No `#` lines below: podman strips comments from a continued RUN, which
#     leaves empty `; \` separators and has broken this recipe before.
# ---------------------------------------------------------------------------
RUN set -eux; \
    SP="$VIRTUAL_ENV/lib/python3.12/site-packages"; \
    test -d "$SP/flashinfer_jit_cache"; \
    test ! -e "$SP/flashinfer_cubin"; \
    find "$VIRTUAL_ENV" -name '__pycache__' -type d -prune -exec rm -rf {} + ; \
    find "$VIRTUAL_ENV" -name '*.pyc' -delete; \
    rm -f /srv/ds41h/build-native*.log /srv/ds41h/logs/*.log; \
    echo "trim complete"

# ---------------------------------------------------------------------------
# 9. OICM runtime user. Positioned AFTER the big copies, and DELIBERATELY NOT
#    recursive over /srv/ds41h.
#
#    The runtime contract is the SGLang example's: uid 10000, primary group 0,
#    root locked, read-only rootfs.
#
#    WHY THERE IS NO `chown -R` / `chmod -R` OVER /srv/ds41h
#      The deployment sets readOnlyRootFilesystem: true, so /srv/ds41h can never
#      be written at runtime -- group-write permission on it is unusable. A
#      recursive chown/chmod over ~30 GB is not free: overlayfs copies every
#      touched inode UP into a new layer, so it roughly doubles the size of the
#      venv and native layers and takes minutes. Nothing is gained.
#      The tree is built as root with normal 0644/0755 modes, which uid 10000
#      can read. startup.sh re-points every writable path (DS41H_HOME, caches,
#      PHYS_WCACHE on the PVC) away from /srv, so read access is all that is
#      needed. The assertion below fails the build if that ever stops being true.
#
#    /app is the only path under root ownership that the entrypoint reads, and
#    it arrives already owned by 10000:0 via COPY --chown below.
# ---------------------------------------------------------------------------
RUN set -eux; \
    useradd --uid 10000 --gid 0 runner; \
    mkdir -p /home/runner; \
    chown 10000:0 /home/runner; \
    chmod g=u /home/runner; \
    passwd -l root; \
    find /srv/ds41h -xdev \
        \( -type d ! -perm -o=rx \) -o \
        \( ! -type d ! -perm -o=r \) \
        > /tmp/unreadable.txt 2>/dev/null || true; \
    if [ -s /tmp/unreadable.txt ]; then \
        echo "FATAL: uid 10000 could not read these; the runtime tree must stay world-readable:" >&2; \
        sed -n '1,20p' /tmp/unreadable.txt >&2; exit 1; \
    fi; \
    rm -f /tmp/unreadable.txt; \
    echo "runtime user ok; /srv/ds41h is world-readable (no recursive chown needed)"

# Numeric USER so Kubernetes runAsNonRoot can validate it.
USER 10000

# HOME for completeness; startup.sh re-points it to /tmp (read-only rootfs).
ENV HOME=/home/runner
# The venv first, so python3/vllm resolve to the pinned set.
ENV PATH="/srv/ds41h/venv/bin:/usr/local/bin:/usr/bin:/bin"
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Air-gap defaults (startup.sh keeps these unless OICM overrides them).
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
# The image's CUDA as 1000*major + 10*minor (cu130 -> 13000): a property of THIS
# base, read by startup.sh's forward-compat probe.
ENV IMAGE_CUDA_VERSION=13000
# Runtime state directories, both on the writable /tmp mount. Only the VARIABLES
# are baked; the directories are created by startup.sh, because the emptyDir is
# mounted over /tmp at run time and must be the writable location.
#
# This layer asserts that nothing was baked under /tmp. An image that ships a
# root-owned /tmp/ds41h masks the mount point on a runtime that pre-populates it
# (podman --tmpfs does; a Kubernetes emptyDir starts empty), and the uid-10000
# process then cannot create DS41H_RUN inside it.
ENV DS41H_LOGS=/tmp/ds41h/logs \
    DS41H_RUN=/tmp/ds41h/run
RUN set -eux; \
    leftovers=$(find /tmp -mindepth 1 -maxdepth 1 -print); \
    if [ -n "$leftovers" ]; then \
        echo "FATAL: this image bakes entries under /tmp, which mask the runtime emptyDir:" >&2; \
        echo "$leftovers" >&2; exit 1; \
    fi; \
    echo "/tmp is empty and mountable by the uid-10000 runtime user"

# OICM's Service and /health probe target 8080.
EXPOSE 8080

# ---------------------------------------------------------------------------
# 10. THE HARNESS -- the files edited most often, so they are LAST, and only
#     these COPYs plus the metadata below are invalidated by such an edit.
# ---------------------------------------------------------------------------
COPY --chown=10000:0 --chmod=0755 startup.sh /app/startup.sh
COPY --chown=10000:0 --chmod=0755 runtime.sh /app/runtime.sh
COPY --chown=10000:0 --chmod=0755 arg_normalizer.py /app/arg_normalizer.py
COPY --chown=10000:0 --chmod=0755 engram_ensure.py /app/engram_ensure.py
# runtime_paths.py is the single owner of the writable-path mapping; startup.sh
# consumes it and test_runtime_paths.py exercises it. They ship together so the
# assertion in the image can never drift from the module that defines the paths.
COPY --chown=10000:0 --chmod=0755 runtime_paths.py /app/runtime_paths.py
COPY --chown=10000:0 --chmod=0644 test_runtime_paths.py /app/test_runtime_paths.py
# verify-loaders.py drives the real loader paths (the import-time hook and the
# engine's own methods). It ships in the image so the verification harness runs
# the same code a reviewer can inspect, not a copy on the host.
COPY --chown=10000:0 --chmod=0755 verify-loaders.py /app/verify-loaders.py

# The path module must be importable by the in-image test and by startup.sh's
# `python3 /app/runtime_paths.py` invocation.
ENV PYTHONPATH=/app

# The base release image bakes an empty, root-owned /tmp/ds41h. A runtime that
# pre-populates the /tmp mount from the image (podman --tmpfs does) then leaves
# that directory owned by root, and the uid-10000 process cannot create its state
# directories inside it. A later layer can delete an inherited path, so remove it
# here and assert that nothing under /tmp remains.
#
# This repeats the assertion in section 9 on purpose: that one covers what THIS
# Dockerfile bakes, this one covers whatever the base image shipped.
RUN set -eux; \
    rm -rf /tmp/ds41h; \
    leftovers=$(find /tmp -mindepth 1 -maxdepth 1 -print); \
    if [ -n "$leftovers" ]; then \
        echo "FATAL: this image bakes entries under /tmp, which mask the runtime emptyDir:" >&2; \
        echo "$leftovers" >&2; exit 1; \
    fi; \
    echo "/tmp is empty and mountable by the uid-10000 runtime user"

WORKDIR /app

ENTRYPOINT ["/app/startup.sh"]

LABEL org.opencontainers.image.title="ds41h R12 (DeepSeek-V4.1-Flash, native FPR engine) + OICM harness"
LABEL org.opencontainers.image.version="r12-cu130-amd64"
LABEL ai.ds41h.writable-tree="tmp-prefix-mapped"
LABEL org.opencontainers.image.base.name="docker.io/nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04@sha256:a85c9f5af049f0ab679c1669ae6fa8393022886739af7361e85bb96878e8cdd4"
LABEL ai.ds41h.repo="https://github.com/AITDEV00/ds41h"
LABEL ai.ds41h.tag="R12"
LABEL ai.ds41h.commit="9d6c9673ff42b770892dd8f5b29a5611c8bd370e"
LABEL ai.ds41h.vllm="0.32.0"
LABEL ai.ds41h.torch="2.13.0"
LABEL ai.ds41h.gpus="4x H200 NVL, TP=1 (PhysExecutor owns all four)"
