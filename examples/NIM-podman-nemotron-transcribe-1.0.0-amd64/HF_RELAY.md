# NIM nemotron-transcribe 1.0.0 — Al Ain relay runbook

Chain (proven on sglang 0.5.23 / sglang-omni): **durable Podman docker-archive →
pinned public HF commit → bastion hfs3 → MinIO `oi-deployment-files` →
`pause-push/img-staging` containerd → Harbor**.

This is an **image archive transport**, not model weights or a GPU validation.

## Identities (fill after each leg completes)

| Field | Value |
|---|---|
| Harbor target | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64` |
| Source image config | `sha256:d73c09a0c1d89137a0614e3411057ab0311c72d9a02658c0e540ba8213c98aa6` |
| Raw archive | 29,125,396,480 bytes; SHA-256 `9060a14bd995da1a0e6cc8b2ecd2ac94a792a32e53f2b541bd996ac1212d4249` |
| Docker contents | one exact target entry, config + 83 layer members |
| Public HF repo | `maxJasper/nim-nemotron-transcribe-1.0.0-amd64` |
| Pinned HF revision (what hfs3 used) | `0c7a0cb959d982c3c1095f525b3af12fd7d827a3` |
| HF HEAD after metadata | `9323ef627c78f4dbc77c7ecf3da6bb028cbdb72f` |
| MinIO prefix | `oi-deployment-files/runtime/nim-nemotron-transcribe-1.0.0-hf` |
| hfs3 journal | `/home/oiadmin/hfs3-runs/nim-nemotron-transcribe-1.0.0.db` |
| Harbor manifest digest | `sha256:86671d418f8efb895e8baef4cbb8379a617092483ae7e03dcdf6cd4a19572f70` |

## 1. Export (done on the workstation)

```bash
cd oicm-custom-model-server-guide/examples/NIM-podman-nemotron-transcribe-1.0.0-amd64
TARGET=registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64
podman tag localhost/oicm/nim:nemotron-transcribe-1.0.0-amd64 "$TARGET"
podman save --format=docker-archive -o image-archive/nim-nemotron-transcribe-1.0.0-amd64.tar "$TARGET"
```

## 2. Public HF publication

```bash
umask 077
~/ADEO/litellm/.venv/bin/python3 scripts/upload-public-hf.py
# prints the final commit: pin it in hfs3-maxjasper-nim-nemotron-transcribe-1.0.0-amd64.yaml (revision:) BEFORE step 3
```

## 3. Bastion hfs3 (HF → MinIO)

Run on `oiadmin@10.34.104.99` in `~/hfs3-runs`. S3 creds come from the existing
protected store (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` or the same YAML
keys used by the neighbouring `hfs3-nemotron-*.yaml`). Public HF needs no token.

```bash
cd ~/hfs3-runs
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # existing protected store
hfs3 --config nim-nemotron-transcribe-1.0.0.yaml --status   # journal check, no transfer
hfs3 --config nim-nemotron-transcribe-1.0.0.yaml            # run / resume ingest
```

There is **no `--dry-run`** flag in this hfs3 build (only `--status`, `--gc`).
Do not start the ingest until the HF `revision:` above is pinned to the exact
commit. Progress/verification proof: `--status` on the journal, then the
`_READY.json` object under the prefix.

## 4. MinIO → containerd (staging pod)

Ensure the `pause-push/img-staging` pod is Running on `adeo-gpu-02`:

```bash
kubectl --kubeconfig ~/.kube/alain-oicm.conf apply -f img-staging-pod.yaml
kubectl --kubeconfig ~/.kube/alain-oicm.conf get pod -n pause-push img-staging
```

Presigned download inside the pod (never echo the signed URL):

```bash
# On bastion: mc share download --expire 12h oi-deployment-files/runtime/nim-nemotron-transcribe-1.0.0-hf/nim-nemotron-transcribe-1.0.0-amd64.tar
# Then inside the pod (feed the Share: value on stdin):
kubectl exec -n pause-push img-staging --quiet -- bash -c '
  IFS= read -r URL; curl -skL "$URL" -o /host/tmp/nim-nemotron-transcribe-1.0.0-amd64.tar'
# Verify hash on the node, then import:
kubectl exec -n pause-push img-staging --quiet -- \
  /host/usr/bin/ctr -a /host/run/containerd/containerd.sock -n k8s.io \
  images import /host/tmp/nim-nemotron-transcribe-1.0.0-amd64.tar
```

## 5. containerd → Harbor

```bash
# Protected 0600 user:password file; not in chat/source.
REGISTRY_CREDS_FILE="$HOME/.config/containers/registry-basic"
kubectl exec -i -n pause-push img-staging --quiet -- bash -c '
  IFS= read -r C; T="$1"
  /host/usr/bin/ctr -a /host/run/containerd/containerd.sock -n k8s.io \
    images push --user "$C" "$T"' _ \
  "$TARGET" < "$REGISTRY_CREDS_FILE"
```

## 6. Verify (read-only)

Use the existing Podman auth store with `tests/verify-harbor-image.py`; it
checks the locally built config, expected manifest, and every published blob
without putting credentials on a command line or leaking them to process lists.

```bash
python3 tests/verify-harbor-image.py
```

## Status

- [x] Archive exported and validated (SHA/size/tag/config/83 layers)
- [x] Archive uploaded to HF; Hub LFS `x-linked-etag` == source SHA-256
- [x] hfs3 HF→MinIO completed: 2/2 objects, `verified='hash'`, `_READY.json` READY
- [x] Node download + `sha256sum` on `adeo-gpu-02` matched the source digest
- [x] containerd import: exact target tag, 27.1 GiB, linux/amd64, unpacked
- [x] Harbor push: manifest 200, config.digest matches, 83 layers
- [ ] GPU boot on H200 with materialized FP8 workspace (separate, not done)

## Completion evidence (2026-11-17)

| Leg | Evidence |
|---|---|
| HF | `x-linked-size: 29125396480`; `x-linked-etag: "9060a14b…4249"` |
| hfs3 → MinIO | journal `completed` / `verified='hash'`; `_READY.json` status READY |
| MinIO → node | `curl http=200 size=29125396480 time=277.6s` (~105 MB/s in-cluster) |
| node hash | `sha256sum` = `9060a14bd995…4249` (match) |
| containerd | `ctr images list` shows target tag, 27.1 GiB, `application/vnd.docker.distribution.manifest.v2+json` |
| Harbor push | `elapsed 81.7s`, manifest + config `done` |
| Harbor readback | HTTP 200, `config.digest` = `sha256:d73c09a0c1d8…`, 83 layers |

Notes:
- `ctr images push` needed **`--skip-verify`** (Harbor cert is signed by the internal CA).
- Harbor credential came from the existing Podman store at `/run/user/1001/containers/auth.json`,
  passed to `ctr --user` on protected stdin; never printed.
- Adding HF metadata files after the ingest did **not** disturb the run, because hfs3 was
  pinned to revision `0c7a0cb…`, which still serves the archive.
- The local Podman image was removed by an unrelated `podman image prune -af`; the durable
  docker-archive tar and the published HF/MinIO/Harbor copies were unaffected.

**No model deployment was changed, restarted, or rolled out.** This proves transport and
registry identity only — not GPU inference.
