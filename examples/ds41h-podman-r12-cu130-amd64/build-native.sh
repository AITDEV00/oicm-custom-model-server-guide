#!/bin/bash
# =============================================================================
# build-native.sh -- compile the ds41h native stack (frontend, xgrammar, core,
# nd, CUDA extensions) inside the image.
#
# WHY THIS IS A SEPARATE FILE FROM build-in-image.sh
#   The Dockerfile COPYs each build script immediately above the RUN that uses
#   it. Podman keys a layer on the bytes of everything above it, so a single
#   shared script means that editing the native logic also invalidates the
#   ~40-minute venv layer. Keeping the native stage in its own file, COPYed
#   AFTER the venv layer, makes a native-logic edit cost only the native stage.
#
#   build-in-image.sh still holds `source` and `venv` and is unchanged.
#
# HOW INCREMENTALITY WORKS
#   The build must run at the FINAL path (/srv/ds41h/...) because
#   fpr/engine/prebuild_ext.py writes build/prebuilt.env with ABSOLUTE paths
#   that the engine sources at run time; compiling under /tree would record
#   /tree/... and every extension path would be wrong in the image.
#
#   So /tree is a staging copy, not the build directory:
#       before : /tree          -> /srv/ds41h/ds41h      (tar, keeps mtimes)
#       build  : incremental in place, correct absolute paths
#       after  : /srv/ds41h/... -> /tree                 (next build is warm)
#
#   Preserved MTIMES are the whole point: ninja/make/cmake compare timestamps,
#   so a warm tree reports "nothing to do" for untouched translation units
#   even though the layer is being rebuilt. Measured on 2026-12-08:
#       tar copy (mtimes kept) -> [1/1] CC b.o           incremental
#       cp -a     (mtimes kept) -> [1/1] CC b.o          incremental
#       cp -r     (mtimes lost) -> [1/2] CC a.o [2/2] CC b.o   FULL rebuild
#
#   $DS41H_BUILD is archived separately (/native-tree/home/build-root.tar)
#   because it lives outside the source checkout.
# =============================================================================
set -euo pipefail

# Only the commit is needed here: the checkout already happened in the source
# stage and is restored from /tree below.
COMMIT="${DS41H_COMMIT:?}"

TREE=/tree                       # persistent checkout cache mount
WARM_HOME=/native-tree/home      # native snapshot mount (build-root.tar)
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
# Persistent state: restore, build, save.
# ---------------------------------------------------------------------------
restore_native_snapshot() {
  # The source stage's exact Git checkout also carries the ignored compiler
  # output. A pin change updates changed/deleted source mtimes without a copy
  # losing them. Do not re-checkout here: that would reset source chronology.
  say "restore persistent source and compiler state"
  sync_in
  [ -d "$SRC/.git" ] || fail "missing pinned source metadata"
  test "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" || \
    fail "restored tree is at $(git -C "$SRC" rev-parse HEAD), expected $COMMIT"
  test -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" || \
    fail "restored tree has modified tracked files: $(git -C "$SRC" status --porcelain --untracked-files=no | head -5 | tr '\n' ' ')"
  # Cache mounts must never hide the managed Python behind the venv symlink.
  "$HOME_DIR/venv/bin/python" -c 'import sys, vllm, torch, cmake; print(sys.executable, vllm.__version__, torch.__version__)' || \
    fail "the venv is not executable outside the uv cache mounts"
  cmake --version || fail "the venv cmake is not executable"
  mkdir -p "$BUILD"
  # $DS41H_BUILD is outside the source checkout. Keep that whole directory as a
  # sibling archive in a different cache volume, not self-archiving.
  #
  # Use a real `if`: a bare `[ -f ] && tar` as the LAST statement returns 1 on a
  # cold cache, and `set -e` then aborts the whole stage printing no message
  # (that is exactly how this stage failed silently once).
  if [ -f "$WARM_HOME/build-root.tar" ]; then
    tar -C "$BUILD" -xf "$WARM_HOME/build-root.tar"
    say "restored the native build tree from the warm snapshot"
  else
    say "no warm snapshot yet: this build compiles the native stack cold"
  fi
}

save_native_snapshot() {
  # Copy changed state back. Existing timestamps are retained by tar extract.
  # /tree is only Git and source-tree output, never its own snapshot.
  say "saving persistent source and native compiler state"
  sync_out
  mkdir -p "$WARM_HOME"
  rm -f "$WARM_HOME/.build-root.next.tar"
  tar -C "$BUILD" -cf "$WARM_HOME/.build-root.next.tar" .
  mv "$WARM_HOME/.build-root.next.tar" "$WARM_HOME/build-root.tar"
}

# ---------------------------------------------------------------------------
# stage: native
# ---------------------------------------------------------------------------
# Targets that cannot build on this pin, and why. Do not classify an absent
# source as a serving exemption: R7 removed moe_route.cu while retaining BOTH
# production consumers. The restoration overlay compiles those consumers; this
# full recipe also restores the source before entering this build stage.
#
#   moe_x2         BUILDS successfully, but prebuild_ext's _moe_x2_targets()
#                  rebuilds the output tag from a SHORTER key set than
#                  Engine.moe_x2() uses (it omits the MX_*/X2_* switches that
#                  native.env sets), so it looks in x2_..._g2ch9... while the
#                  kernel wrote a differently tagged directory. The engine
#                  calls Engine.moe_x2() itself, which computes the same tag at
#                  run time and reuses the cached build.
#   w8a16_ext      These two DO build once the compat stub is on
#   engram_w8a16   LD_LIBRARY_PATH (added in stage_native above). They stay in
#                  this list only as a safety net: if a future base image drops
#                  /usr/local/cuda/compat, the build continues and the summary
#                  names them, instead of failing on an import-time dlopen that
#                  has nothing to do with the sources. The image can still
#                  serve them, because nvcc is present and the engine JITs a
#                  missing extension on first start -- it is a speed loss, not
#                  a correctness loss, and the build log says so.
#
# The assertion below is the guard: a target that is NOT in this list and fails
# still fails the build, so a genuine regression cannot hide here. R7 removed
# moe_route.cu without updating its live consumers: that is NOT acceptable.
# The smaller source-restoration overlay must always build this extension pair.
KNOWN_UNBUILDABLE="moe_x2 w8a16_ext engram_w8a16_ext"

# Native build: PM_FUSED / prod_moe_ext must no longer be permit-listed; both
# JIT the same mandatory moe_route.cu input along with moe_prefill.cu.
#
# agrs_pmws / agrs_pmws_c, mixed_head, mixed_cxx_head2, kernel_capture and
# triton_replay were all removed after being reproduced. The MoE two are serving
# inputs (ENG_AGRS_WS=2). The other four never had a real defect: they failed with
# `IndexError: list index out of range` inside torch's _get_cuda_arch_flags because
# prebuild_native.py never pinned TORCH_CUDA_ARCH_LIST on a GPU-less host. With the
# pin in place they build in ~12-16 s each (fork commit "build: pin the arch list"),
# and mixed_head is a serving input (ENG_MIXED_HEAD_PRECAPTURE=1).
#
# What is left are the two targets whose SOURCE FILES were deleted by upstream R7
# and which R12 does not use: c1d and c1d_base name kernels/c1mega/c1mega.cu and
# kernels/hsdtail/c1d_base.cu, neither of which exists. The served drafters are the
# c1d3 kinds selected by ENG_HSDT's c1d= / HSDT_LANE_C1D, built by prebuild-served.sh
# (which verifies all four C1 artifacts). Keeping these two entries only stops the
# build from failing on sources that are gone by design; it no longer hides a
# serving input. If upstream ever restores the files, delete the entries and the
# target becomes mandatory again.
KNOWN_UNBUILDABLE_NATIVE="c1d c1d_base"

# Run the two upstream prebuild scripts with the serving configuration's
# environment, exactly as deploy/h200/build_native.sh does for `has ext`, but
# without aborting before the second script when the first reports misses.
build_extensions() {
  local envf="$SRC/deploy/h200/native.env"
  [ -f "$SRC/ds41h/kernels/moe_route.cu" ] || \
    fail "mandatory live MoE source missing: $SRC/ds41h/kernels/moe_route.cu"
  say "CUDA extensions (prebuild_ext.py then prebuild_native.py)"
  (
    set -euo pipefail
    # shellcheck disable=SC1090
    . "$envf"
    # shellcheck disable=SC1090
    . "$FPR_CONFIG"
    for kv in ${FPR_FLAGS:-}; do export "$kv"; done
    for kv in ${NATIVE_SW:-}; do export "$kv"; done
    export PHYS_ENGINE="$FPR_ENGINE" PHYS_ROOT="$SRC/fpr" DS41H_DEPLOY="$SRC" \
           CUDA_VISIBLE_DEVICES= MAX_JOBS="$JOBS" PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$SRC/fpr:$SRC:$SRC/runtime"
    export PREBUILD_W8A16_DEFS=${W8A16_DEFS:-}; unset W8A16_DEFS
    cd "$SRC/fpr"

    # prebuild_ext exits 1 if ANY target misses. Capture the status instead of
    # aborting, then classify what failed.
    local rc=0
    "$HOME_DIR/venv/bin/python" engine/prebuild_ext.py --async --moe-x2 \
      > "$DS41H_LOGS/build_ext.log" 2>&1 || rc=$?
    tail -n 5 "$DS41H_LOGS/build_ext.log"

    if [ "$rc" -ne 0 ]; then
      # The failure lines look like:
      #   prebuild_ext: <name>   <secs> s  ok|ImportError: ...|built, but ...|FAIL
      # A target succeeded when its message starts with "ok".
      local failed unexpected=""
      failed=$(sed -n 's/^prebuild_ext: \([a-z0-9_]*\) .*  \(.*\)$/\1\t\2/p' \
                 "$DS41H_LOGS/build_ext.log" \
               | awk -F'\t' '$2 !~ /^ok/ {print $1}' | sort -u)
      for t in $failed; do
        case " $KNOWN_UNBUILDABLE " in
          *" $t "*) say "  known-unbuildable target failed: $t (ignored)" ;;
          *) unexpected="$unexpected $t" ;;
        esac
      done
      if [ -n "$unexpected" ]; then
        echo "FATAL: prebuild_ext failed on targets that are NOT known-unbuildable:$unexpected" >&2
        grep -E 'prebuild_ext: .*(Error|FAIL|missing)' "$DS41H_LOGS/build_ext.log" >&2 || true
        exit 1
      fi
      say "  every failure is a known-unbuildable target; continuing"
    fi

    # prebuilt.env is written BEFORE the return in prebuild_ext.py, so the
    # environment the engine sources exists even when some targets missed.
    test -f "$SRC/fpr/build/prebuilt.env" || {
      echo "FATAL: prebuild_ext did not write build/prebuilt.env" >&2; exit 1; }

    # The second script covers the extensions prebuild_ext does not, and must
    # run even if the first reported misses.
    "$HOME_DIR/venv/bin/python" "$SRC/deploy/h200/prebuild_native.py" \
      > "$DS41H_LOGS/build_ext_native.log" 2>&1 || {
        # Same treatment as prebuild_ext: allow the known-unbuildable set,
        # fail on anything else. Stale upstream paths (c1d.py points at
        # kernels/c1mega/c1mega.cu while R12 moved it to srv8m/) and some
        # mixed_cxx/triton helpers whose ext() does a live device lookup can
        # be build-host limitations. They must not include a missing required
        # serving input: the engine JITs only an explicitly allowed target on
        # first GPU start. Exact counts are measured by the full-build report,
        # not inferred from this documentation.
        local nfailed unexpected=""
        nfailed=$(sed -n 's/^prebuild_native: \([a-z0-9_]*\) .*  FAIL.*/\1/p' \
                    "$DS41H_LOGS/build_ext_native.log" | sort -u)
        for t in $nfailed; do
          case " $KNOWN_UNBUILDABLE_NATIVE " in
            *" $t "*) say "  known-unbuildable target failed: $t (ignored)" ;;
            *) unexpected="$unexpected $t" ;;
          esac
        done
        if [ -n "$unexpected" ]; then
          tail -n 20 "$DS41H_LOGS/build_ext_native.log" >&2
          echo "FATAL: prebuild_native failed on targets NOT known-unbuildable:$unexpected" >&2
          exit 1
        fi
        tail -n 3 "$DS41H_LOGS/build_ext_native.log"
        say "  every prebuild_native failure is a known-unbuildable target; continuing"
      }
    tail -n 3 "$DS41H_LOGS/build_ext_native.log" || true
  )
}

stage_native() {
  restore_native_snapshot
  cd "$SRC"

  # site.env: the shipped example already defaults DS41H_HOME=/srv/ds41h and
  # DS41H_REPO=$DS41H_HOME/ds41h, i.e. exactly this layout. Only tool paths are
  # pinned so the build does not depend on PATH order.
  if [ ! -f deploy/h200/site.env ]; then
    cp deploy/h200/site.env.example deploy/h200/site.env
    {
      printf '\n'
      printf '%s\n' '# --- image build overrides (added by the OICM Dockerfile) ---'
      printf '%s\n' 'export CXX=/usr/bin/g++'
      printf '%s\n' 'export CC=/usr/bin/gcc'
      printf '%s\n' 'export CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS:-8}'
      printf '%s\n' 'export CMAKE_POLICY_VERSION_MINIMUM=3.5'
    } >> deploy/h200/site.env
  fi
  export SITE_ENV="$SRC/deploy/h200/site.env"
  # shellcheck disable=SC1090
  . "$SITE_ENV"
  mkdir -p "${DS41H_LOGS}"

  # CMake 3.28 rejects zeromq 4.3.5's legacy minimum-version policy. Its source
  # is otherwise valid. I verified this environment override builds zeromq,
  # oniguruma and libjpeg-turbo unchanged with the image's GCC 13.3 toolchain.
  export CMAKE_POLICY_VERSION_MINIMUM=3.5

  # Two extensions (w8a16_ext, engram_w8a16_ext) load libcuda.so.1 at IMPORT
  # time through torch's extension loader, and this build is CPU-only on a host
  # without a GPU driver. The CUDA image ships a stub at
  # /usr/local/cuda/compat/libcuda.so.1, and the build must see it or those two
  # targets fail with `ImportError: libcuda.so.1: cannot open shared object
  # file`. Measured in the base image: dlopen FAILED without this path and
  # LOADED with it. The stub is never used to run a kernel; only the import and
  # link resolve against it.
  if [ -d /usr/local/cuda/compat ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *:/usr/local/cuda/compat:*) ;;
      *) export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
    say "CUDA compat stub on LD_LIBRARY_PATH (libcuda.so.1 for the import-time loads)"
  fi

  # Compiler cache. /ccache is a persistent mount on the native layer; the
  # content check makes an entry valid only for identical preprocessed input, so
  # a changed header or flag misses instead of reusing a stale object.
  if command -v ccache >/dev/null 2>&1 && [ -d /ccache ]; then
    export CCACHE_DIR=/ccache CCACHE_COMPILERCHECK=content
    export CCACHE_BASEDIR="$SRC" CCACHE_NOHASHDIR=1
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_C_COMPILER_LAUNCHER=ccache
    say "ccache enabled ($(ccache -s 2>/dev/null | awk '/cache size/{print}' | tr -s ' '))"
  fi

  # Build ONE step per invocation and persist after each success. Upstream
  # runs all steps in a single shell and only the caller writes the cache
  # mount afterwards, so a failure in a late step (which is how 'ext' failed
  # once) throws away every earlier step's objects. Persisting per step makes
  # a late failure cost one step instead of the whole native stage.
  # 'weights' is excluded: it reads the checkpoint, which is not in the image.
  STEPS_LIST="frontend xgr core nd ext"

  # R12's frontend links ${TP}/lib64/libzmq.a and libjpeg.a, but both CMake
  # projects install into ${TP}/lib on this Ubuntu base. Create the mapping
  # before the upstream build: tar preserves it, no archives are duplicated, and
  # the R12 sources remain unmodified.
  TP="$SRC/frontend_cxx/third_party"
  if [ ! -e "$TP/install/lib64" ]; then
    mkdir -p "$TP/install"
    ln -s lib "$TP/install/lib64"
  fi
  test "$(readlink "$TP/install/lib64")" = "lib"

  # native.env sets PHYS_CXX_BUILD=${DS41H_BUILD}/b2a_r9 and cxx_kv.py imports
  # fpr_kvtables from that path, but build_native.sh only ever writes
  # ${DS41H_BUILD}/b2a. Create the alias BEFORE the build: the 'ext' step
  # imports fpr_kvtables through it and otherwise fails with
  # `ModuleNotFoundError: No module named 'fpr_kvtables'`. A symlink keeps ONE
  # copy of the modules, so a later rebuild of b2a shows through it.
  if [ ! -e "$BUILD/b2a_r9" ]; then
    mkdir -p "$BUILD/b2a"
    ln -s b2a "$BUILD/b2a_r9"
  fi

  for step in $STEPS_LIST; do
    # The CUDA-extension step is driven here, not by upstream's `has ext`
    # branch, because upstream aborts on the FIRST non-zero exit from
    # prebuild_ext.py. That script returns 1 whenever ANY one target misses,
    # and on this pin four targets cannot build for reasons that do not affect
    # serving (see KNOWN_UNBUILDABLE). Upstream would therefore stop before
    # prebuild_native.py ever ran, losing ~25 extensions that DO build.
    if [ "$step" = ext ]; then
      # Save even when ext fails: the other steps' objects and the ~60
      # extensions that DID build must not be thrown away by one bad target.
      # Without this, `set -e` exits before save_native_snapshot and the next
      # build recompiles everything.
      if ! build_extensions; then
        say "ext failed: persisting the extensions that DID build"
        save_native_snapshot || true
        exit 1
      fi
      save_native_snapshot
      say "step 'ext' done"
      continue
    fi
    # xgrammar recompiles every .cc on each invocation and yields one static
    # archive, so skip it when the archive already exists (FORCE_XGR=1 forces
    # a rebuild).
    if [ "$step" = xgr ] && [ -f "$BUILD/xgr/libxgrammar.a" ] && [ "${FORCE_XGR:-0}" != 1 ]; then
      say "xgrammar archive present -> skipping 'xgr'"
      continue
    fi

    say "build_native.sh STEPS=$step MAX_JOBS=$JOBS"
    # No pipe to tee: redirecting keeps the exit code unambiguous.
    if ! STEPS="$step" MAX_JOBS="$JOBS" bash deploy/h200/build_native.sh \
          > "$HOME_DIR/build-native-$step.log" 2>&1; then
      echo "FATAL: build_native.sh failed at step '$step'; last 60 lines:" >&2
      tail -n 60 "$HOME_DIR/build-native-$step.log" >&2
      # Upstream redirects the real compiler/configure error to its own log.
      # Print those too, or the caller sees only a failed step name.
      for log in "$DS41H_LOGS"/*.log "$SRC"/frontend_cxx/third_party/build/*.log; do
        [ -f "$log" ] || continue
        printf '\n===== %s (last 60 lines) =====\n' "$log" >&2
        tail -n 60 "$log" >&2
      done
      # Keep the steps that DID succeed: persist before failing.
      save_native_snapshot || true
      exit 1
    fi
    tail -n 5 "$HOME_DIR/build-native-$step.log"

    # Persist this step's output before starting the next one.
    save_native_snapshot
    say "step '$step' done"
  done

  # Assert the artifacts runtime.sh / switch_native.sh look for.
  test -x "$SRC/frontend_cxx/build/frontend_cxx" || fail "frontend_cxx was not built"
  test -f "$BUILD/xgr/libxgrammar.a"            || fail "libxgrammar.a is missing"
  ls "$BUILD"/b2a/fpr_core2b*.so "$BUILD"/b2a/fpr_sched_py*.so \
     "$BUILD"/b2a/fpr_kvtables*.so > /dev/null || fail "core modules are missing"
  test -f "$SRC/fpr/build/prebuilt.env"         || fail "prebuilt.env is missing"

  # The alias created before the build must now resolve to the real modules.
  test -n "$(ls "$BUILD/b2a_r9" | grep '^fpr_core2b.*\.so$' || true)" || fail "b2a_r9 does not expose fpr_core2b"
  test -n "$(ls "$BUILD/b2a_r9" | grep '^fpr_kvtables.*\.so$' || true)" || fail "b2a_r9 does not expose fpr_kvtables"

  # Inventory for `make verify-ds41h-r12-cu130`.
  {
    printf '%s\n' '# prebuilt extension inventory (generated at image build)'
    find "$SRC/fpr" "$SRC/.torch_ext" -name '*.so' 2>/dev/null | sort || true
  } > "$HOME_DIR/PREBUILT_SOS.txt"
  n=$(grep -c '\.so$' "$HOME_DIR/PREBUILT_SOS.txt" || true)
  say "prebuilt .so count: $n"
  [ "$n" -gt 0 ] || fail "no prebuilt extensions were produced"

  # Warm the cache mount only after compilation and every artifact assertion
  # succeed. /native-tree avoids embedding the target in its own tar archive.
  save_native_snapshot
  say "cache mount warm"
}

stage_native
say "stage 'native' done"
