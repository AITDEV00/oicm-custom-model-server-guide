# BUILD_V2_CHANGELOG

Every item below is either **confirmed by test** (a command was run and its output is quoted),
**source-level risk** (found by reading, not yet exercised), or **not yet validated**.

The engine commit under test is `07878ab4a91a`; the reference image is
`localhost/oicm/ds41h:r12.1-cu130-amd64` (`1d6caa36329d`).

---

## P0 — content-addressed store could never serve a hit

**Confirmed by test.** After a successful full build the store held 226 records and every one was
`built`; `hit` was zero. Cause: `arch_markers()` reports the fatbin spelling `sm_90a` while
`lookup()` compared it against the arch-list spelling `9.0a`. Every CUDA artifact therefore failed
its architecture check and was quarantined, so nothing was ever reused:

```
arch ['sm_90','sm_90a'] lacks 9.0a     (83 entries)
arch []                 lacks 9.0a     (14 entries)
```

Fixes:
* `normalize_arch()` maps both spellings to `sm_90a`.
* A published entry records `kind` (`cuda`/`cpu`); a CPU-only pybind module is not required to
  carry a device marker, which previously made 14 modules permanently uncacheable.
* Genuine mismatches are still quarantined.

Result: `hit 277, built 3` on a warm run.

## P0 — a cache hit produced nothing the image could ship

**Confirmed by test.** `loader_shim.load()` returned `_import_from(<cas path>)` and stopped there.
`stage_payload()` assembles the image from the worktree, so a target served from the store had no
`.so` on disk — the image would ship without it and the server would silently JIT at startup.

Fixes:
* `destination()` computes where `torch.utils.cpp_extension.load` would have written the module.
* `materialize()` copies the store entry there atomically (tmp + fsync + `os.replace`), verifying
  the recorded sha256 before trusting an existing file. Copy, never hardlink.
* Modes the shim does not model (`is_python_module=False`, standalone) are delegated to torch with
  an explicit `delegated` record instead of an approximated result.

Verified: after deleting 49 artifacts and all build directories, a rebuild restored all 50 with
`hit 83 / built 0`, and `head_mhc.so` came back byte-identical (`38c6e9a9…`).

## P0 — keys that could never be reproduced

**Confirmed by test.** The include closure followed `#include` into build directories, so the
descriptor depended on generated files. Deleting the build directories changed every key:

* clean tree: `hit 58 / built 23`
* after excluding build outputs from the closure: `hit 83 / built 0`

Also fixed in the same area:
* angle-bracket includes are followed (they were ignored, so a header reached only through `-I`
  was not part of the key);
* an unreadable source or an exceeded cap now **raises** instead of silently returning a partial
  closure — a truncated closure is a key that will serve a stale artifact.

## P0 — targets silently absent from the build plan

**Confirmed by test, three separate instances.** Each produced a build where every shard reported
success and an artifact was simply never made.

1. `--list` was queried without `--async --moe-x2`, which *add* targets → 30 of 32 planned.
2. `moe_x2` prints `(derived from the loaded module)` instead of a path; a filter requiring an
   absolute path dropped exactly that target.
3. `native_target_names()` scraped the table with a regex matching only the `("name", lambda: …)`
   shape, missing the 5 entries that name a builder function (`c1d3`, `c1mega`, `c1idx_host`,
   `engram_w8a16`, `c1d_base`).

Fixes: the flags are passed; the filter is on the name shape; the table is parsed with `ast`, and
`phase_ext` has an optional expected-count gate (`BUILDCTL_EXPECT_EXT`).

## P0 — toolchain identity was the lock file, not the toolchain

**Source-level risk, partially mitigated.** `_toolchain_key()` hashed lock *values*, so a builder
image that drifted from the lock (patched nvcc, newer ptxas, different torch build) would file new
objects under the old key. It now hashes the builder image id plus probed `nvcc`, `ptxas`, torch,
python, gcc and ninja versions, and refuses to proceed if any probe fails.

## P0 — `verify` never ran the verifier

**Confirmed by test.** Two independent ways the check could report success without checking:

* The image's `ENTRYPOINT` is `/app/startup.sh`; a container invoked as `image python3 …` starts the
  model server instead. `--entrypoint` is now explicit.
* The verifier was mounted into `/tmp`, so its own `Path(__file__).parent` resolved to `/tmp`: it
  could not import its sibling `envparse.py` and resolved every relative path against the wrong
  root. The **packaged** verifier at `/app/…` now runs, with `-w /srv/ds41h`.

Reports are written to a host directory (`chmod 0777`, because the deployment uid is not the host
user) so a verdict is auditable after the container is gone, and `--network=none` proves the
verifier needs no network.

## P0 — three verifier defects that produced false results

**Confirmed by test.** These are in `artifact-manifest.py`, not in the build system, but they made
the gate unusable:

* `build/…` entries were resolved against the repo root only. Native artifacts live under
  `/srv/ds41h/build/native`, so four present modules were reported MISSING. Now resolved against
  `DS41H_HOME` as a fallback.
* `symbols()` truncated to the first 400 entries **before** the ABI check searched it, so any symbol
  sorting later was reported missing (`fpr_agrs_pmws_table`).
* `kernel_capture_ext`/`triton_replay_ext` were asserted to export `launch`. Torch builds with
  `-fvisibility=hidden`; those modules export only `PyInit_*`, in the validated image too. The
  assertion now checks the module entry point.

## P0 — `package` skipped without producing the image

**Confirmed by test.** `package --tag …:r12.1-bench` printed "identical payload already built;
skipping" and left the tag nonexistent, so `verify` returned rc=2. It now checks the recorded image
still exists and retags it, and the payload key includes the runtime-base image id.

## P1 — serial drivers left 11 of 12 cores idle

`prebuild_ext` and `prebuild_native` walk their tables one target at a time. Added
`ext_shard.py` (one shard = one process, same loader, same arguments) and a shard planner with a
single global budget. Measured: 4 shards × 2 jobs, 15 concurrent processes at peak including nvcc's
own children.

Correctness note: shards are independent processes so the CAS and `--force-target` had to be
propagated explicitly — `FORCE_TARGETS` is read by each shard, and force matching accepts a target
name as well as a module name (`head_mhc` vs `head_mhc_ext`).

## P1 — memory budget read the wrong field

`cpu_budget()` used `SC_AVPHYS_PAGES` (`MemFree`), which reports 3.3 GiB on a 45 GiB host with page
cache, so the whole build was pinned to **one** job. It now uses `MemAvailable` with a measured
3 GiB per compiler process.

## P1 — a stale torch JIT baton looked like a hang

**Confirmed by test.** `faulthandler` showed the process parked in
`torch/utils/file_baton.py:50 wait` with no compiler running and no CPU use. An interrupted build
leaves `<build_dir>/lock` behind and every later build blocks on it before starting work.
`clear_stale_batons()` acquires each lock non-blocking and only removes the ones nobody holds, so a
live competing build is never disturbed.

## P1 — xgrammar rebuilt on every invocation

`build_native.sh` recompiles all 28 `.cc` files and re-runs `ar` unconditionally. Now stamped on a
digest of the tree plus compiler identity: 57 s → 0.0 s.

## Confirmed by test — CMake 4 breaks the frontend

The image contains `/usr/bin/cmake` 3.28.3 (apt, used by the Dockerfile before the venv existed) and
`/srv/ds41h/venv/bin/cmake` 4.4.4 (pulled in later by a Python dependency). `scripts/env.sh` puts
the venv first, and CMake 4 removed compatibility with `cmake_minimum_required(<3.5)`, which libzmq
4.3.5 uses. The frontend step pins `PATH` to the OS after `env.sh`.

## Confirmed by test — third-party sources are not in git

`frontend_cxx/third_party/dl/*.tar.gz` are downloaded by the Dockerfile and absent from the repo, so
a worktree cannot build the frontend. They are now extracted once from the validated image into the
build root, SHA-256 pinned in `lock/dependencies.lock.json`, and staged into each worktree before
compiling. `compile` is network-free.

## Confirmed by test — uid/gid and environment details

* `tar` restored archive ownership, leaving trees the host user could not delete, so the *next*
  build failed. `TAR_OPTIONS=--no-same-owner --no-same-permissions`.
* `${DS41H_BUILD}` was never expanded, so `PHYS_CXX_BUILD` entered `sys.path` as a literal string and
  `fpr_kvtables` could not import. `envparse.expand_refs()` expands to a fixed point, as bash does.
* `b2a_r9` (the served name of the core) did not exist; the build writes `b2a`.
* `--userns=keep-id` over an 18 GB image stalls for hours in `storage-chown-by-maps`; rootless
  container-root already maps to the invoking user, so `--user 0` is correct and instant.
* `libcuda.so.1` exists only as the stub in `/usr/local/cuda/compat`. glibc caches
  `LD_LIBRARY_PATH` at exec, so it must be set on the container, not from Python.

## Deliberate exclusions

`c1d` and `c1d_base` are excluded with the evidence recorded in `OBSOLETE_TARGETS`: `c1d.ext()`
defaults to `kernels/c1mega/c1mega.cu`, a path upstream R7 moved, and the validated R12.1 image
contains **no** `c1d*.so` — it never built there either. The served drafter is selected by
`ENG_HSDT=c1d=<kind>` and resolved through `c1d3.KINDS3`.

## Not yet validated

* True cold build (empty CAS and empty ccache). Requires deleting caches; not done without
  authorization, and it would destroy the only evidence of the reuse path.
* Byte-identical reproducibility of the packaged image across runs: two consecutive packages of the
  same payload produced different image ids (`a7922b5d…`, `f28142cc…`). The payload content key was
  identical, so the difference is in image assembly (timestamps/metadata), not in the artifacts.
  Reported rather than papered over.
* GPU correctness and inference parity: no H200 on this host.
* Peak RSS per target was estimated (3 GiB) rather than measured per module.
