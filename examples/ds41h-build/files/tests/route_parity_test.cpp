#pragma once
#include "moe_decide.h"
#include <cstdint>
#include <iostream>

int moe_route(int window, int64_t rows, int64_t pref_switch, int64_t vcount) {
  fpr::p0::MoeSnap snap{};
  snap.version = fpr::p0::kMoeSnapVersion;
  snap.W = window;
  snap.prefill_moe_switch = pref_switch;
  snap.fork_ok = 1;
  snap.moe_v4 = 1;
  snap.v4_mixed = 1;
  fpr::p0::MoeBucket bucket{};
  bucket.prod = 1;
  bucket.has_ecs = 1;
  bucket.device = 0;
  bucket.R = rows;
  return fpr::p0::moe_decide(snap, bucket, vcount, 0);
}

int route_regression() {
  if (moe_route(1, 1365, 1, 1) != fpr::p0::MOE_FORK_V4) return 1;
  if (moe_route(1, 1366, 1, 1) != fpr::p0::MOE_FORK_V4) return 2;
  if (moe_route(1, 2048, 1, 1) != fpr::p0::MOE_FORK_V4) return 3;
  if (moe_route(1, 2049, 1, 1) != fpr::p0::MOE_FORK_RAW) return 4;
  if (moe_route(1, 1366, 1366, 1366) != fpr::p0::MOE_FORK_V4) return 5;
  if (moe_route(1, 1366, 1366, 1367) != fpr::p0::MOE_PY) return 6;
  if (moe_route(8, 171, 1, 1) != fpr::p0::MOE_FORK_V4) return 7;
  if (moe_route(8, 172, 1, 1) != fpr::p0::MOE_FORK_V4) return 8;
  if (moe_route(4, 514, 1, 1) != fpr::p0::MOE_FORK_RAW) return 9;
  return 0;
}
