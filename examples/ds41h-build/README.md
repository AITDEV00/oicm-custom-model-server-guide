# DS41H immutable R12 external OICM adapter builder

This package builds the existing reviewed Harbor base plus the **external OICM
adapter**. It injects only the launcher boundary and execution gate. It does
not change the upstream engine commit, model, graph implementation, data
movement, schedulers, or deployment security contract.

Two exceptions are explicitly required by the reviewed assignment: the
`moe_decide.cpp` and `moe_decide.h` in the final source tree must be byte-identical
to R12 before incremental `core,nd` compilation. The existing historical
`1365` routing limit is reverted to R12's `2048` limit. That is not evidence of
correct inference; it is a source-boundary correction followed by an executable
regression test.

## Inputs

```sh
export DS41H_ENGINE_REPO=/path/to/verified/official/upstream-R12-clone
export DS41H_BUILD_WORK=/private/mode-0700/build-state
export LOCAL_TAG=localhost/ds41h:oicm1214-candidate-1
# DS41H_BASE_IMAGE may name the audited local image alias. Its config ID and
# archived Harbor digest are still checked before any build.

./buildctl doctor
./buildctl plan --commit 9d6c9673ff42b770892dd8f5b29a5611c8bd370e
./buildctl build --commit 9d6c9673ff42b770892dd8f5b29a5611c8bd370e --tag "$LOCAL_TAG"
./buildctl verify --tag "$LOCAL_TAG"
./buildctl receipt --tag "$LOCAL_TAG"
```

`plan` stages the adapter exactly once in a private build context. It receives
only launcher scripts from the authenticated base image; the rest of `/app` is
preserved by the `FROM` stage. Official R12 native/config inputs come from the
commit, rather than a deleted pod or an environment ConfigMap. The sanitized
public-model registry is not a transitive supply-chain dependency.

The native regression compiles real R12 `moe_decide.cpp` and exercises
`1365 <= Tall <= 2048`, both sides of `vcount`, and the removal of `1365` as a
special value. Its `MoeBucket.has_ecs=1` is intentional: `has_ecs AND
vcount <= prefill_moe_switch` is the fork path. Explicit switch arguments test
both at-switch and above-switch routing, preserving the production/Python
fallback without changing global process settings. The `1366`
assertion fails when the tested temporary copy is changed back to the historical
limit; the fixture never changes actual engine source.

The build uses `core,nd` incremental targets against retained native build
artifacts. No CUDA allocation or model generation occurs at build time.

The pinned launcher puts the real virtual-environment `vllm` before the adapter
PATH shim and then uses `exec vllm`. Bash `exec` does not invoke a shell function
named `vllm`. The external adapter consequently exports an `exec` function just
before entering the unchanged launcher: it intercepts only a first argument of
exactly `vllm` and invokes the final-argument normalizer, while every other
operation uses the Bash builtin. No upstream shell or engine file is edited.

Configuration inputs and checksum manifests consumed by UID 10000 are explicitly
delivered with readable permissions. They must not inherit the restrictive mode
of the private build state. Registry credentials and private state stay outside
the image and source tree.

## Runtime verification and publish

Runtime checks use the real shipped `startup.sh` (only its documented
`STARTUP_STOP_AFTER=assert` and `STARTUP_SKIP_CUDA_PROBE=1` verification modes).
They exercise the real import hooks and full required loader set, repeated
passes, child-process reuse, artifact deletion/rebuild and prepared-tree reuse.
The contract is disk-backed `/tmp`, a dummy **read-only** model mount, a
read-only root, UID/GID `10000:10000`, dropped capabilities, `no-new-privileges`,
and `--network=none`. There is no GPU inference claim from this harness.

The launch regression follows the real startup preparation, original argument
normalizer, runtime environment and launcher. It uses the selected `fused`
profile and replaces only the final vLLM executable with a read-only test stub.
The checks cover PID 1, unique normalized arguments, the public model alias,
both middleware entries and the TP=4 rejection before execution. They prove no
model loading, generation or warm-up completion.

Existing Podman credentials remain outside source and build-output logs. Push
requires a digest-pinned destination; a freshly generated local tag or local
digest is **not** a registry receipt:

```sh
export RELEASE_TAG="oicm1214-r12-9d6c9673ff-$(date -u +%Y%m%d%H%M%S)"
./buildctl publish --tag "$LOCAL_TAG" --release-tag "$RELEASE_TAG"
./buildctl receipt --tag "$LOCAL_TAG"
```

`publish` uses the existing Podman credential store only. It pushes the exact
verified local image ID to a unique, non-latest release tag, then discovers the
actual Harbor manifest digest. It pulls that exact digest and compares both the
configuration ID and every root-filesystem diff ID with the local candidate.
The local config ID is never substituted for the registry-manifest digest.
No Kubernetes operation is performed by this package.

The source package does **not** contain a working GPU serving Service yet. The
original target Deployment was deleted before this assignment; rollout remains
a separately evidenced step through the actual OICM workload. Workload identity,
owner reconciliation, readiness, generation, benchmark and rollback evidence are
not implied by a successful local image build.
