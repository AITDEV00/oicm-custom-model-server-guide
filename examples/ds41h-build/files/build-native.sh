#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; printf "native build/test failed: exit=%s line=%s command=%s\n" "$rc" "$LINENO" "$BASH_COMMAND" >&2' ERR

export DS41H_HOME=/srv/ds41h
export DS41H_REPO="$DS41H_HOME/ds41h"
export DS41H_BUILD="$DS41H_HOME/build/native"
export DS41H_LOGS=/tmp/ds41h-build-logs
export SITE_ENV="$DS41H_REPO/deploy/h200/site.env"
export CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-8}"
export CCACHE_DIR="$DS41H_HOME/build/ccache"
export CCACHE_COMPILERCHECK=content
export CCACHE_NOHASHDIR=1
export CMAKE_C_COMPILER_LAUNCHER=ccache
export CMAKE_CXX_COMPILER_LAUNCHER=ccache

if [ ! -f "$SITE_ENV" ]; then
  cp "$DS41H_REPO/deploy/h200/site.env.example" "$SITE_ENV"
  {
    echo '# build-time tool paths'
    echo 'export CXX=/usr/bin/g++'
    echo 'export CC=/usr/bin/gcc'
    echo 'export CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS:-8}'
    echo 'export CMAKE_POLICY_VERSION_MINIMUM=3.5'
  } >> "$SITE_ENV"
fi

cd "$DS41H_REPO"
shasum=$(sha256sum fpr/core/src/p0/moe_decide.cpp fpr/core/src/p0/moe_decide.h)
test "$shasum" = "$(cat /opt/ds41h-build/tests/upstream-moe.sha256)" || {
  printf 'upstream R12 MoE source hashes do not match\n' >&2
  exit 1
}
[ ! -L fpr/core/src/p0/moe_decide.cpp ]
[ ! -L fpr/core/src/p0/moe_decide.h ]
STEPS=core,nd MAX_JOBS="${MAX_JOBS:-8}" bash deploy/h200/build_native.sh
[ ! -e "$DS41H_BUILD/b2a_r9" ] || [ "$(readlink -f "$DS41H_BUILD/b2a_r9")" = "$DS41H_BUILD/b2a" ]
ls "$DS41H_BUILD"/b2a_r9/fpr_core2b*.so >/dev/null
ls "$DS41H_BUILD"/b2a_r9/fpr_kvtables*.so >/dev/null
[ -x "$DS41H_REPO/frontend_cxx/build/frontend_cxx" ]
[ -f "$DS41H_REPO/fpr/build/prebuilt.env" ]
cd /opt/ds41h-build/tests
bash test_moe_boundaries.sh
readelf -d "$DS41H_BUILD"/b2a_r9/fpr_core2b*.so > /etc/ds41h-oicm-linkage.txt
test -s /etc/ds41h-oicm-linkage.txt
sha256sum /app/startup.sh /app/runtime.sh \
  "$DS41H_REPO"/packages/nd/fpr/core/src/nd/nd_engine.cpp \
  "$DS41H_BUILD"/b2a_r9/fpr_core2b*.so > /etc/ds41h-oicm-artifacts.sha256
printf 'template route regression and all disclosed boundaries passed; R12 upstream files restored\n'
