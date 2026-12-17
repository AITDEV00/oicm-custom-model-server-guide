#!/bin/sh
# Compile against the shipped frontend's source and library artifacts; do not start an engine.
set -eu
[ "$#" -eq 1 ] || { echo 'usage: verify-frontend.sh MODEL_DIR' >&2; exit 2; }
MODEL=$1
FE=/srv/ds41h/ds41h/frontend_cxx
[ -f "$MODEL/encoding/encoding.py" ]
[ -f "$MODEL/tokenizer.json" ]
[ -f /tmp/ds41h-kit/tools/cases.json ]
[ -f /tmp/frontend-parity.cpp ]
g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -I"$FE/src" -I"$FE/third_party/install/include" \
  /tmp/frontend-parity.cpp \
  "$FE/build/src/render/libfe_render.a" \
  "$FE/build/src/tokenizer/libfe_tokenizer.a" \
  "$FE/build/src/common/libfe_common.a" \
  "$FE/third_party/install/lib/libonig.a" \
  -pthread -o /tmp/frontend-parity
exec /tmp/frontend-parity /tmp/ds41h-kit/tools/cases.json "$MODEL"
