# QUICKSTART

Everything runs from `examples/ds41h-podman-r12-cu130-amd64/build-system/` (referenced as
`$(DS41H_BUILDCTL)` by the shared examples Makefile). The build root defaults to `~/ds41h-build`
(override with `DS41H_BUILD_ROOT`). Nothing here touches `/srv/podman` or any existing image.

## Once

```bash
export DS41H_BUILD_ROOT=~/ds41h-build
./buildctl doctor        # host, images, profile, caches
./buildctl bootstrap     # dependency image + pinned third-party sources (idempotent, ~30 s)
```

`bootstrap` builds `localhost/oicm/ds41h:runtime-base-r12.1` from the validated R12.1 image, strips
the payload out of it, keeps the checksum-pinned frontend sources, and tags the same image as the
builder. Re-running it is a no-op unless `--force`.

## Reuse what a validated image already compiled

```bash
./buildctl seed --commit 07878ab4a91a            # from the r12.1 image by default
./buildctl seed --commit <sha> --from-image <ref>
```

`seed` hashes the image's whole source closure and compares it with the worktree **before copying
anything**. If any compiled input differs it refuses and names the files. When the closure is
identical it restores the build trees, so the first compile is a cache check rather than a rebuild.

```
seed: source closure identical (705 files); every artifact is reusable
seed: restored 8 trees, 9099 files marked current
```

## Normal development

```bash
./buildctl plan                                  # dirty/clean per target, no compiling
./buildctl compile                               # ~0.3 s when nothing changed
./buildctl compile --force-target head_mhc       # rebuild one target, bypassing the store
./buildctl compile --only core                   # one phase
```

`compile` decides before starting a container: if the input digest and every output match the last
successful compile it returns in ~0.3 s and never launches podman.

## Full release build

```bash
./buildctl build --commit <engine-sha> --tag localhost/oicm/ds41h:r12.1-incremental
./buildctl verify --tag localhost/oicm/ds41h:r12.1-incremental   # independent, fail-closed
./buildctl receipt --tag localhost/oicm/ds41h:r12.1-incremental  # does the receipt still match?
```

`build` = compile → package → verify. `package` is COPY-only: no compiler, no apt, no pip, no
network. `verify` runs the verifier **packaged inside the image** as the deployment uid with a
read-only root, `--network=none` and an empty extension cache, and writes a receipt bound to the
image id, the verifier hashes, the profile hash and the policy version.

## Useful flags

| Flag | Effect |
|---|---|
| `--jobs N` | compiler-process budget; `0` detects from cgroup quota, cores and MemAvailable |
| `--cpu-budget N` | cap on concurrent compilers inside the container |
| `--force` | compile even when the no-op check says current |
| `--force-target a,b` | rebuild these targets only; accepts target or module names |
| `--only <phase>` | one of `frontend xgr core nd ext native_ext moe c1` |
| `--offline` | refuse to pull; everything needed must already be local |

## Cache

```bash
./buildctl cache stats
./buildctl cache gc            # dry-run by default; --apply deletes
```

Quarantined entries are kept under `cas/quarantine/` with a `.reason` file rather than deleted, so a
false rejection is diagnosable.

## If something looks stuck

Compilers not running and no CPU use almost always means a stale torch JIT baton from an interrupted
build. `compile` releases those automatically (it only removes locks nobody holds). If a build is
genuinely slow, check `logs/phase-<name>.log` and the per-shard files next to it.

## Storage

Paths are configurable (`DS41H_BUILD_ROOT`) but the Podman graphroot, runroot and the WSL
distribution are untouched. NVMe migration is deliberately out of scope for this work.
