# REVIEW 2 — fixes and what the independent cold build proved

Follow-up to the second review. Each item is **confirmed by test**, **source-level risk**, or
**not yet validated**.

---

## 1. Seed integrity (P0) — fixed, and the empirical result is uncomfortable

### The defect

`OUTPUT_TREES` classified whole directories (`fpr/kernels`, `packages/nd/fpr/core/src/nd`) as
compiled output. Those contain real `.cu`, `.cpp`, `.py` files, so an edited kernel was invisible to
the equivalence check, and `rsync` would have written the image's older source over the worktree.

### The fix

The rule is inverted: a path is seedable only if it is a binary artifact **and** sits inside a
build-state directory. Everything else is an input, is compared, and is never written. Seeding now
copies a per-file list from the image (`tar --files-from`), not directories.

### Verified

* `tests/test_seed_gate.py` — 16 path classes plus every source extension under the three formerly
  allowlisted trees; all pass.
* Live: appended a comment to `fpr/kernels/moe_prefill/pm_swiglu.cu`, ran `seed` → **refused**, and
  the file's hash was unchanged afterwards (`27bce006…` before and after).

### The uncomfortable part

A clean tree now refuses too, because `deploy/h200/prebuild_native.py` legitimately differs from the
image's copy. That is correct fail-closed behaviour, but it means the 15 previously "reused"
artifacts were **never actually proven equivalent** — the old check waved them through.

## 2. The cold build proves source-equivalence is not binary-equivalence (new finding)

Independent build: separate root `~/ds41h-cold`, empty CAS, empty ccache, empty native build tree,
no seeding.

```
frontend 31.6s   xgr 26.6s   core 53.2s   nd 32.8s
ext 444.6s   native_ext 467.6s   moe 96.6s   c1 123.6s
COLD_TOTAL 1284.77 s   (21 m 25 s), all 8 phases rc=0, 0 failures
```

That is **4.4× faster than the 95-minute baseline**, cold, with nothing reused.

Then the comparison that matters:

| | |
|---|---|
| artifacts compared (cold vs image-derived) | 72 |
| byte-identical | **7** |
| differing | **65** |

Investigating one pair (`fpr_pagecopy.so`):

* same size (317 000 bytes), same exported symbol count (202);
* two independent cold compiles produced **the identical hash** (`577f0294…`) — the toolchain is
  deterministic;
* `strings` differs by **9 lines**, all source-path spellings: the image's copy embeds
  `../pagecopy.cu`, the cold build embeds `/srv/ds41h/ds41h/fpr/kernels/pagecopy/pagecopy.cu`.

**Conclusion:** the difference is how each loader computed the source path, not compiler flags,
architecture or optimisation. Functionally equivalent; not byte-identical. So:

* seeding is a **development shortcut**, not a release path;
* a release image should be assembled from a cold build;
* "source closure identical" is necessary but demonstrably not sufficient, exactly as the review said.

## 3. Payload contamination (new finding, found by the new gate)

The payload is assembled from the worktree, so build residue shipped. Three real cases:

| Staged junk | Size | Origin |
|---|---|---|
| `fpr/kernels/kernels` | 53 MB of stale objects | directory copied into itself |
| `build/native/native` | 68 MB | the build root copied into itself |
| `.git` | — | a worktree's `.git` is a **file**; the `.git/` exclude matched only directories |

`validate_payload()` now refuses to package anything that is neither git-tracked, a declared
overlay, nor inside a build directory, and it flags a repeated path segment (`X/X`) because that is
the signature of the copy-into-itself bug. Result: payload **7800 → 6512 files**, image re-verified
PASS, and the two duplicate trees are gone from disk.

## 4. No-op invalidation (P0) — fixed

The fingerprint now covers builder image id, runtime-base id, dependency-lock hash, the
orchestrator's own sources, the Containerfiles, the resolved profile and the native API — not just
the worktree. Contributors are hashed separately so a miss explains itself.

Verified: appending a comment to `ops.py` produces

```
compile: rebuild needed -- build environment changed: orchestrator
```

and removing it returns to the recorded state.

`plan` now compares the same fingerprint against the record and reports **"inputs changed since the
recorded descriptors"** instead of presenting stale descriptors as clean.

## 5. Build locks (P1) — the review was right and the old fix was wrong

`torch/utils/file_baton.py` in this image uses:

```python
os.open(self.lock_file_path, os.O_CREAT | os.O_EXCL)   # try_acquire
while os.path.exists(self.lock_file_path): time.sleep(...)   # wait
```

There is **no flock and no owner**. The previous `clear_stale_batons()` acquired an advisory lock,
which always succeeded, and then deleted the file — it could destroy a running build's baton and let
two compilers into one directory.

Now:

* `workspace_lock()` takes an exclusive lock on `<build-root>/locks/workspace.lock` for the whole
  compile; a second `compile` in the same root is refused:
  `another build is running in /home/jyao/ds41h-build`.
* batons are removed **only while that lock is held** (`BUILDCTL_WORKSPACE_LOCK=1`), which is what
  makes "orphaned" a certainty rather than a guess. Without the lock, nothing is touched.
* a `lock.pid` beside a baton is honoured: a live PID means leave it alone.

Verified: a concurrent `compile` is refused cleanly; the first build completes normally.

## 6. Still open

| Item | Status |
|---|---|
| `moe_x2` omitted from the shard plan | **fixed and built** (see below) |
| depfile-based include closure | not done (parser, fails closed) |
| `cuobjdump` device-arch verification | in progress (buildctl_lib/bincompare.py, SASS-based) |
| plan recomputing descriptors per target | partial: environment-level staleness now detected |
| GPU correctness / tok/s | pending, no H200 on this host |

### `moe_x2` — root cause found and closed

The target was **never built** by this tool in any root. Root cause was in my enumerator, not
upstream:

```python
if len(parts) == 2 and ...        # listing line for moe_x2:
moe_x2                 (derived from the loaded module)   # six fields -> dropped
```

`--list` prints a placeholder destination for the one target whose artifact path is only knowable
after it has loaded, so the exact-arity test deleted it from the shard plan. `--only <name>` is a
silent no-op for a name absent from the plan and every shard still exits 0, so nothing ever
reported the loss. The comment above the line described the placeholder; the code did not implement
it.

Fix: the test is `len(parts) >= 2` on the *name* shape. Enumerated count goes 31 → 32 with
`moe_x2` present, and `tests/test_ext_plan.py` pins the parser (placeholder kept, bare word
rejected, informational line rejected).

Built on its own to prove it was never a toolchain problem:

```
$ prebuild_ext.py --async --moe-x2 --only moe_x2
prebuild_ext: moe_x2   39.2 s  ok
```

The artifact is present in the rebuilt image and verification is now **PASS**:

```
verify: PASS bd89f587c6b3   (localhost/r12.1-cold)
```

Caveat worth stating: the ad-hoc build used the default `ENG_MOE_X2` switches, so it produced
`x2_asc0_fastepi1_pre0_slds1_w81`, whereas the reference image carries
`x2_l2p_w10_spol2_asc0_early_arr1_..._w8g21`. The compile is correct; the *variant* is chosen by the
serving switches, and those must be set in the build environment to reproduce the production name.

### Consequence: the two roots assemble different payloads

| | cold | warm |
|---|---|---|
| payload files | 4069 | 6511 |
| under `srv/ds41h/ds41h` | 3353 | 5795 |

2 443 files exist **only** in the warm payload, and they are all the copy-into-itself residue:

```
frontend_cxx/third_party/build/build/...    2376
frontend_cxx/third_party/install/install/...  47
```

`validate_payload()` allows anything inside a build directory, and those are inside
`third_party/build`, so the duplicate level survives the gate. The cold root never had it because it
was never rsynced into itself. The cold image is therefore the cleaner artifact; the warm image is
the one carrying ~2 400 junk files. The gate needs a duplicate-segment rule that also applies
inside build dirs.
