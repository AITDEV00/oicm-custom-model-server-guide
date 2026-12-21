# vLLM Qwen4 transport helpers

Use `make -f ../Makefile <target>` from the example directory (or run from
`examples/` with `-C`) as the supported entry point.

| Helper | Responsibility | Default behavior |
|--------|---------------|------------------|
| `scripts/deliver-image.sh` | Optional OCI-directory MinIO relay: MinIO → staging node containerd → Harbor | Fallback for cold/off-site publishing. For a small rebuild when the base is already in Harbor, prefer copying only changed OCI files into the staging-node cache and pushing via containerd. Reuses the standard Podman registry auth store when `REG_USER`/`REG_PASS` are unset. |
| `scripts/verify-harbor.py` | Read-only Harbor manifest/config/layer verification | Compares the registry manifest and `rootfs.diff_ids` with the local image; optional `--check-blobs` hashes every blob. |

No credentials are written to this repository or printed by these helpers.
