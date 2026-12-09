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

This directory is intentionally free of overrides in the current release.
`Dockerfile.overlay` copies its contents to `/opt/ds41h/patches`. Files in
`patch-site/` are copied to `/opt/ds41h/patch-site` and get `PYTHONPATH`.
The raw payload remains at `/opt/ds41h/patches` for explicit source inspection.

Set `DS41H_BASE` to the local verified base, or to an immutable Harbor digest.
Use a new `DS41H_PATCH_TAG` per candidate. Push directly over the corporate
network. Verify the returned manifest digest before deploying. See
[BUILD-STATUS.md](../BUILD-STATUS.md).
