# IMAGE_VERIFICATION

`buildctl verify` is independent of assembly, fail-closed, and writes a receipt bound to the exact
image.

## How the verifier is executed

```
podman run --rm --user 10000:0 --read-only --network=none \
  --tmpfs /tmp:rw,size=512m --tmpfs /srv/ds41h/run:rw,size=64m \
  --entrypoint /srv/ds41h/venv/bin/python3 -w /srv/ds41h \
  -v <reports>:/report:rw \
  <image> /app/<verifier> …
```

Each element exists because of a failure that was observed:

| Element | Failure it prevents |
|---|---|
| `--entrypoint` | the image's ENTRYPOINT is `/app/startup.sh`; without this the container starts the model server and the verifier never runs |
| `/app/<verifier>` | running a host copy mounted at `/tmp` makes the script resolve its own root and siblings to `/tmp`, so it verifies the wrong paths |
| `-w /srv/ds41h` | relative lookups miss from the default WORKDIR `/app` |
| `-v …:/report:rw` | `/tmp` inside `--rm` is disposable; a verdict that lives only there cannot be audited |
| `chmod 0777` on that directory | the deployment uid is not the host user, so rootless podman maps it to a subuid |
| `--read-only`, `--network=none`, empty extension cache | verifies the read-only rootfs contract and that nothing is fetched or JIT-compiled |

## Checks

1. `verify-artifacts.py` with the profile default (`ENG_PM_FUSED=1`).
2. `verify-artifacts.py` with `ENG_PM_FUSED=0` (the deployed setting).
3. `artifact-manifest.py` — 63 required artifacts, resolved against the enabled switches.
4. `verify-artifacts.py` as `10000:10000` (not the group-access uid): a verifier that cannot run as
   the deployment user is a failure, not a skip.

## Receipt

Bound to: image id, image digest, `policy` version, verifier sha256s, resolved profile sha256,
artifact-manifest sha256, every check's return code, toolchain identity, verdict.
Change any of them and the old receipt no longer describes this image.

## Verified state

```
verify: PASS f28142cc5a2e -> receipts/f28142cc5a2e-a820a8d0.json
  verify-artifacts.py … rc=0
  verify-artifacts.py … rc=0
  artifact-manifest.py rc=0
  verify-artifacts.py … rc=0
```

## Three verifier defects found and fixed

These are in `artifact-manifest.py` and would have produced false results in either direction:

* `build/…` patterns were anchored to the repo root, so the four native core modules under
  `/srv/ds41h/build/native` were reported MISSING. Now falls back to `DS41H_HOME`.
* `symbols()` truncated to 400 entries before the ABI check searched it, so `fpr_agrs_pmws_table`
  was reported absent from a module that exports it.
* `kernel_capture_ext`/`triton_replay_ext` were asserted to export `launch`; torch builds with
  hidden visibility and they export only `PyInit_*` — in the validated image as well.

## What CPU-only verification cannot certify

GPU initialisation, graph capture, numerical correctness and inference performance. Those need H200
hosts and are explicitly pending. A PASS here means the artifacts, their paths, symbols, ELF
dependencies and architecture are present and correct, not that the model runs correctly.
