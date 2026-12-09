# Optional overlay patch context

Add a future patch here before running `make build-ds41h-r12-overlay`.
Document each added file's purpose, source, validation, and rollback.

- `patch-site/`: importable Python modules. The overlay copies them to
  `/opt/ds41h/patch-site`, which is added to `PYTHONPATH`.
- `files/`: optional read-only immutable payloads at `/opt/ds41h/patches/files/`,
  referenced by a future overlay build stage or harness code.
- CUDA source and compiled artifacts: define a focused build stage. Do not create
  compiled files in the read-only runtime tree during the production start.
- Generated writes: keep them under `/tmp`. Engram tables stay in `/dev/shm`.

`recipes/wcache/before.txt` and `after.txt` are the current source repair.
`overlay_patch.py` applies this exact upstream fragment during image building.
It adds the thread ID to the staging filename. `os.replace` stays atomic.
The `finally` block removes an unsuccessful staging file. Model math is unchanged.
The marker `r12-concurrent-cache-v1` makes a repeated application a no-op.
This fixes the observed shared `.tmpPID` race on `attn8_L0_v1`.

`fpr/tools/wcache.py` is a provenance pointer, not a source backup.
`Dockerfile.overlay` copies the payload to `/opt/ds41h/patches`. Files in
`patch-site/` are copied to `/opt/ds41h/patch-site` and get `PYTHONPATH`.

Test this repair as UID 10000 on a read-only root filesystem:

```bash
podman run --rm --read-only --user 10000:0 --cap-drop=ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,size=64M \
  --entrypoint bash localhost/oicm/ds41h:r12-wcache-restart-fix-cu130-amd64 \
  -c 'cd /app && python3 test_overlay_patches.py'
```

The test reconstructs the exact upstream text in a temporary copy.
It applies the recipe twice. The second call must leave the text unchanged.
It loads the patched module and issues four concurrent `attn8_L0_v1` calls.
It writes no production source. No CUDA or checkpoint is needed.

Rollback means restore the pinned previous image digest. Do not reverse the
recipe in a running container.

Set `DS41H_BASE` to the local verified base, or to an immutable Harbor digest.
Use a new `DS41H_PATCH_TAG` per candidate. Push directly over the corporate
network. Verify the returned manifest digest before deploying. See
[BUILD-STATUS.md](../BUILD-STATUS.md).
