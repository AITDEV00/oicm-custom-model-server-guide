#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
compile() {
  ${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -Werror -I. route_test.cpp "$1" -o "$2"
}
compile moe_decide.cpp "$tmp/good"
"$tmp/good"
sed 's/Tall <= 2048/Tall <= 1365/' moe_decide.cpp > "$tmp/regression.cpp"
compile "$tmp/regression.cpp" "$tmp/regression"
if "$tmp/regression"; then
  echo 'negative control failed: the historical bound still passes' >&2
  exit 1
else
  rc=$?
  [ "$rc" -eq 2 ] || { echo "expected historical-bound failure at 1366, got $rc" >&2; exit 1; }
fi
echo 'negative control correctly rejects 1366 when the historical limit is reintroduced'
echo 'R12 MoE: Tall 1365/1366/2048=v4, 2049=raw, both directions of vcount, multi-row and negative control passed'
