#!/bin/bash
# =============================================================================
# build-in-image.sh -- build the ds41h runtime incrementally INSIDE the image.
#
# STAGES (each its own Dockerfile RUN, sharing cache mounts):
#   source    checkout the pinned commit into the persistent tree  (cache: /tree)
#   venv      the pinned package set                               (cache: uv)
#   native    frontend, xgr, core, nd, CUDA extensions             (cache: /tree)
#
# WHY A SCRIPT AND NOT AN INLINE `RUN`
#   1. Podman's OCI builder STRIPS `#`-comment lines out of a continued `RUN`.
#      An inline RUN whose quoting contained an apostrophe and a `)` inside a
#      comment was mangled: the build failed with
#          /bin/sh: 1: Syntax error: "(" unexpected
#      and one attempt even sent a TRUNCATED RUN line. A script file has none of
#      those parser hazards.
#   2. /bin/sh is dash here (podman ignores `SHELL` for the OCI format), so
#      nothing bash-specific works inline. This file declares bash explicitly.
#   3. It can be exercised on the build host without podman.
#
# HOW INCREMENTALITY IS ACHIEVED (each claim measured on 2026-12-08)
#
#   The obvious approach -- compiling inside the cache mount -- is WRONG here.
#   fpr/engine/prebuild_ext.py writes <root>/build/prebuilt.env containing
#   ABSOLUTE paths (IDX2F_BUILD, MOE_V4_BUILD, TORCH_EXTENSIONS_DIR) and the
#   engine SOURCES that file at run time. Building under /tree would record
#   /tree/... and every extension path would be wrong inside the image.
#
#   So the build runs at the FINAL path (/srv/ds41h/...), and the persistent
#   cache mount is used as a staging copy:
#
#       before : /tree            -> /srv/ds41h/ds41h     (tar, keeps mtimes)
#       build  : incremental in place, correct absolute paths
#       after  : /srv/ds41h/...   -> /tree                (next build is warm)
#
#   Preserved MTIMES are the whole point. ninja/make/cmake compare timestamps,
#   so a warm tree reports "nothing to do" for untouched translation units even
#   though the image layer is being rebuilt from scratch. Copying a few GB takes
#   seconds; the recompile it avoids takes hours.
#
#   VENV is deliberately NOT staged through the mount. Its image layer stays
#   cached by the builder as long as the base image, uv version and package
#   files are unchanged (the common case). Its uv HTTP cache IS mounted, so even
#   a forced re-resolve transfers nothing: the 1.5 GiB flashinfer-cubin download
#   measured 5 minutes cold and a few seconds warm.
# =============================================================================
set -euo pipefail

STAGE="${1:?usage: build-in-image.sh <source|venv|native>}"

# Release identity is immutable in the image recipe. Do not read a mutable
# branch or tag name from the environment. These are also Dockerfile ARGs so
# the builder's cache key changes when a deliberate future pin bump occurs.
REPO_URL="${DS41H_REPO_URL:?}"
COMMIT="${DS41H_COMMIT:?}"
TAG="${DS41H_TAG:?}"

TREE=/tree                       # persistent checkout cache mount
WARM_HOME=/native-tree/home      # separate native snapshot mounted by Dockerfile
HOME_DIR=/srv/ds41h              # DS41H_HOME (site.env.example's default)
SRC="$HOME_DIR/ds41h"            # DS41H_REPO
BUILD="$HOME_DIR/build/native"   # DS41H_BUILD
JOBS="${MAX_JOBS:-8}"

say() { echo "[build] $*"; }

# tar both directions: preserves mtimes (this is what makes the build
# incremental), modes, and symlinks -- b2a_r9 must stay a LINK, not become a
# second copy of the modules.
sync_in()  { mkdir -p "$SRC";  ( cd "$TREE" && tar -cf - . ) | ( cd "$SRC"  && tar -xpf - ); }
sync_out() {                   ( cd "$SRC"  && tar -cf - . ) | ( cd "$TREE" && tar -xpf - ); }
fail() { echo "FATAL: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# stage: source
# ---------------------------------------------------------------------------
stage_source() {
  if [ ! -d "$TREE/.git" ]; then
    say "cloning $REPO_URL (first build only)"
    rm -rf "$TREE"; mkdir -p "$TREE"
    git clone -q "$REPO_URL" "$TREE"
  else
    say "reusing the persistent tree at $TREE"
  fi
  cd "$TREE"
  git remote set-url origin "$REPO_URL"

  # Fetch the exact commit: works for a commit that is not a branch tip, and
  # cannot silently land on main.
  if ! git cat-file -e "${COMMIT}^{commit}" 2>/dev/null; then
    say "fetching $COMMIT"
    git fetch -q --depth 1 origin "$COMMIT" 2>/dev/null || git fetch -q origin
  fi
  # -f: the warm worktree also holds IGNORED build output (*.o, build dirs,
  # third_party/dl tarballs) from the previous native stage. A plain checkout
  # aborts when a tracked path would be overwritten. -f updates exactly the
  # tracked files the new pin changed and leaves ignored output untouched, so
  # the timestamps ninja/make compare stay meaningful.
  git checkout -f -q --detach "$COMMIT"

  head=$(git rev-parse HEAD)
  [ "$head" = "$COMMIT" ] || { echo "FATAL: HEAD $head != pin $COMMIT" >&2; exit 1; }
  # R12 is an ANNOTATED tag: refs/tags/R12 is a tag OBJECT (28a42c2c...) while
  # the peeled refs/tags/R12^{} is the commit (9d6c9673...). `ls-remote --tags`
  # prints BOTH lines, so the plain ref must never be compared against the
  # commit -- exactly that mistake failed the first build attempt.
  lsr=$(git ls-remote --tags origin "refs/tags/${TAG}" "refs/tags/${TAG}^{}")
  peeled=$(printf '%s\n' "$lsr" | awk -v p="refs/tags/${TAG}^{}" '$2==p{print $1}')
  [ -n "$peeled" ] || peeled=$(printf '%s\n' "$lsr" | awk -v p="refs/tags/${TAG}" '$2==p{print $1}')
  [ "$peeled" = "$COMMIT" ] || {
    echo "FATAL: tag $TAG peels to $peeled, pin is $COMMIT" >&2; exit 1; }

  say "checked out: $(git log --format='%h %s' -1)   (tag $TAG verified)"
  sync_in
  # Check the copied image tree as well as /tree. This immutable assertion is
  # intentionally below sync_in so it also works for the first empty checkout.
  test "$(git -C "$TREE" rev-parse HEAD)" = "$COMMIT"
  test "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT"
  test "$(git -C "$TREE" status --porcelain --untracked-files=no)" = ""
  test "$(git -C "$SRC" status --porcelain --untracked-files=no)" = ""
  mkdir -p "$HOME_DIR"
  printf '%s\n' "$COMMIT" > "$HOME_DIR/DS41H_COMMIT"
  printf '%s\n' "$TAG"    > "$HOME_DIR/DS41H_TAG"
}

# ---------------------------------------------------------------------------
# stage: venv
# ---------------------------------------------------------------------------
stage_venv() {
  cd "$SRC"
  # build-venv.sh sets UV_CACHE_DIR=$DS41H_HOME/cache/uv and
  # UV_PYTHON_INSTALL_DIR=$DS41H_HOME/python, i.e. INSIDE the image.
  #
  # That is deliberate for Python: uv writes a venv whose bin/python is a
  # SYMLINK into $DS41H_HOME/python. If that directory were a cache mount, the
  # symlink target would vanish when the RUN ends and every later layer would
  # fail with `venv/bin/python: required file not found` (that is exactly how
  # cmake failed here once). So the interpreter is materialised in the layer.
  #
  # The wheel cache is different: it is only an input to resolution, so it is
  # seeded from /uv-cache when present and copied back afterwards for reuse,
  # then deleted from the image to keep the layer small.
  mkdir -p "$HOME_DIR/cache/uv" "$HOME_DIR/python"

  mount_was_empty=0
  if [ -d /uv-python ] && [ -z "$(ls -A "$HOME_DIR/python" 2>/dev/null)" ]; then
    say "seed managed CPython from the cache mount"
    ( cd /uv-python && tar -cf - . ) | ( cd "$HOME_DIR/python" && tar -xpf - )
  fi
  if [ -d /uv-cache ] && [ -z "$(ls -A "$HOME_DIR/cache/uv" 2>/dev/null)" ]; then
    mount_was_empty=1
    ( cd /uv-cache && tar -cf - . ) | ( cd "$HOME_DIR/cache/uv" && tar -xpf - )
  fi

  say "serving venv (Python persisted in the image; wheels cached in the mount)"
  bash setup/build-venv.sh

  # Teach the next build what this one downloaded. Only useful when the mount
  # started empty: a warm mount is already populated.
  if [ -d /uv-python ]; then
    ( cd "$HOME_DIR/python" && tar -cf - . ) | ( cd /uv-python && tar -xpf - )
  fi
  if [ -d /uv-cache ] && [ "$mount_was_empty" = 1 ]; then
    say "populating the wheel cache mount for the next build"
    ( cd "$HOME_DIR/cache/uv" && tar -cf - . ) | ( cd /uv-cache && tar -xpf - )
  fi
  # The wheels are an input, not runtime data: keep them out of the image layer.
  if [ -d /uv-cache ]; then
    rm -rf "$HOME_DIR/cache/uv"
  fi

  # ---------------------------------------------------------------------
  # TRIM inside THIS layer, not in a later one.
  #
  # Deleting a file in a later layer hides it but does not remove its bytes:
  # the earlier layer still carries them, and they are still pushed to the
  # registry. So every removal below happens here, in the same RUN that
  # installed the content. Measured on this pin:
  #
  #   flashinfer_cubin  6295 MB -- prebuilt cubins for Blackwell ONLY
  #       sm107a 17,999   sm100f 14,931   sm103a 4,742   sm100a 4,684
  #       sm90a  ->  0   (counted over all 42,704 .cubin files)
  #     flashinfer selects cubins from torch.cuda.get_device_capability()
  #     (flashinfer/jit/env.py), so on sm_90a (H200) they are never requested.
  #     Without the package, has_flashinfer_cubin() is False and the AOT dir
  #     falls back to $FLASHINFER_CACHE_DIR/cubins. The sm_90a payload this
  #     deployment actually loads is the separate flashinfer-jit-cache-sm90a
  #     package, which is KEPT and asserted at the end of this block.
  #
  #   $HOME_DIR/src     243 MB -- FlashMLA + its cutlass submodule, cloned by
  #     build-venv.sh only to build that sm_90a AOT cache. Nothing in the
  #     native stage, the extensions or prebuilt.env refers to it.
  #
  #   __pycache__       ~435 MB -- .pyc, regenerated on import.
  # ---------------------------------------------------------------------
  SP="$HOME_DIR/venv/lib/python3.12/site-packages"
  if [ -d "$SP/flashinfer_cubin" ]; then
    say "trim: removing flashinfer_cubin (Blackwell-only AOT payload, no sm_90a)"
    rm -rf "$SP/flashinfer_cubin"
  fi
  # AOT cache kbytes are absolute, but the FlashMLA checkout is build-only.
  rm -rf "$HOME_DIR/src"
  find "$SP" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
  find "$HOME_DIR/venv" -name '*.pyc' -delete 2>/dev/null || true

  # Guard: the architecture payload this deployment DOES need must survive,
  # and flashinfer must still import without the Blackwell package.
  test -d "$SP/flashinfer_jit_cache"
  test ! -e "$SP/flashinfer_cubin"
  "$HOME_DIR/venv/bin/python" -c 'import flashinfer
from flashinfer.jit import env as E
assert not E.has_flashinfer_cubin(), "the Blackwell AOT package is still visible"
print("flashinfer", flashinfer.__version__, "-> sm_90a AOT cache only")'

  "$HOME_DIR/venv/bin/python" -c 'import sys, vllm, torch
print("python", sys.version.split()[0])
print("vllm", vllm.__version__)
print("torch", torch.__version__)'
  # Assert, do not merely print: a resolver that quietly picked a different
  # version must fail the BUILD, not surface as a crash on a GPU node.
  "$HOME_DIR/venv/bin/python" -c 'import vllm, torch
assert vllm.__version__ == "0.32.0", vllm.__version__
assert torch.__version__.startswith("2.13.0"), torch.__version__
print("version pins: OK")'
}
# The native stage lives in build-native.sh so that editing it does not
# invalidate this file's COPY layer (and the ~40-minute venv layer below it).

case "$STAGE" in
  source) stage_source ;;
  venv)   stage_venv ;;
  *) echo "FATAL: unknown stage '$STAGE' (native moved to build-native.sh)" >&2; exit 2 ;;
esac
say "stage '$STAGE' done"
