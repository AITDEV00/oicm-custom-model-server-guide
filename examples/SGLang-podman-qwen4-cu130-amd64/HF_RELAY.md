# SGLang Qwen4 HF relay

This records the Qwen4 Docker runtime archive transport, not model weights,
upstream SGLang signing, or GPU inference validation. The generic procedure is
the [Al Ain image/HF relay runbook](../../../devops-custom-models/docs/oicm/runbooks/alain-image-hf-relay-runbook.md).

## Artifact and identities

| Field | Value |
|---|---|
| Harbor target | `registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:qwen4-cu130-amd64` |
| Source image | `localhost/oicm/sglang:qwen4-cu130-amd64` |
| Source config | `sha256:6a1cd173d9b503d0e653d8b6975a401322f6b8cdf8b5435749af36f6f73e884a` |
| Upstream base | `docker.io/lmsysorg/sglang:qwen4` (SGLang `0.5.24.dev1+gcd1dc28`, amd64, CUDA 13.0) |
| Raw archive | `image-archive/sglang-qwen4-cu130-amd64.tar`; 38,505,088,000 bytes; SHA-256 `050e607bd938bfaeea20ccd0ee6738c1c8238c5a3b3a6106a90bdc1adeeb704f` |
| Docker contents | one exact target entry, config plus 74 uncompressed layer members; aggregate 38,504,851,923 bytes |
| Public HF repo | [`maxJasper/sglang-qwen4-cu130-amd64`](https://huggingface.co/maxJasper/sglang-qwen4-cu130-amd64) |
| Pinned HF revision | `0362047393cfbe9363d25d4a3f695935b433e7e4` |
| HF tree | 5 files; 38,505,090,733 bytes total, including `.gitattributes`, `README.md`, `manifest.sha256`, transfer metadata and the archive |
| MinIO prefix | `oi-deployment-files/runtime/sglang-qwen4-cu130-amd64-hf` |
| MinIO READY | 5 files; 38,505,090,733 bytes; `completed_at=2026-12-17T11:54:58Z`; `verified=hash` |
| MinIO archive ETag | `ce7147d7edea2872654d55e68c2e6167-2296` |
| hfs3 journal (bastion) | `/home/oiadmin/hfs3-runs/sglang-qwen4-cu130-amd64.db` |
| Staging pod | `pause-push/img-staging-qwen4` on `adeo-gpu-02` |
| Harbor manifest | `sha256:46b341b37c375cae306e90f0b6dfe69b2c2a7af11f18472d3531b785c101be7e` |

## Publication status

- [x] Source image built and locally verified
- [x] Durable Docker archive exported and topology/hash validated
- [x] Public HF archive committed; LFS SHA-256 matches the local raw archive
- [x] HF metadata committed (`manifest.sha256`, transfer JSON, README)
- [x] Bastion `hfs3` HF → MinIO ingestion; 5/5 objects verified at 43.2 MiB/s
- [x] MinIO → staging node download, SHA check and containerd import
- [x] Harbor push and read-only identity verification
- [x] `verify-alain.py`: config and all 74 layer diff IDs match the local image

## HF publication

The uploader uses the stored `maxJasper` write token from the HF CLI store and
never prints it. It is idempotent: if the archive is already present with the
expected size and LFS SHA-256, it skips re-upload and only updates metadata.

```bash
umask 077
/home/jyao/.local/share/uv/tools/huggingface-hub/bin/python \
  scripts/upload-public-hf.py
```

The committed archive can be checked through the public Hub API:

```text
https://huggingface.co/maxJasper/sglang-qwen4-cu130-amd64/resolve/0362047393cfbe9363d25d4a3f695935b433e7e4/sglang-qwen4-cu130-amd64.tar
```

## Bastion hfs3 (HF → MinIO)

Run on `oiadmin@10.34.104.99` from `/home/oiadmin/hfs3-runs`. Public HF needs
no token on the bastion. MinIO credentials come from the existing protected
environment (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`), never from this YAML.

The config is also published in the public HF repo so the bastion can fetch it
without `scp` or a shared filesystem:

```bash
cd /home/oiadmin/hfs3-runs
umask 077
curl -fL --retry 3 -o sglang-qwen4-cu130-amd64.yaml \
  https://huggingface.co/maxJasper/sglang-qwen4-cu130-amd64/resolve/main/hfs3-qwen4-cu130-amd64.yaml
sha256sum sglang-qwen4-cu130-amd64.yaml
# efb9416c80321041f7732c81f5d2c827c657716d4e3ef301a919e2ef5263fc72
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # existing protected store
hfs3 --config sglang-qwen4-cu130-amd64.yaml --status     # inspect only
hfs3 --config sglang-qwen4-cu130-amd64.yaml              # run / resume
hfs3 --config sglang-qwen4-cu130-amd64.yaml --status     # verify journal completion
```

The config pins the HF revision above so a moved `main` cannot mix two trees.
It writes a `_READY.json` marker under the MinIO prefix after all five HF files
are verified by hash.

## Staging node and Harbor completion

Completed on 2026-12-17T12:17:48Z. The staging pod downloaded the exact archive,
the node SHA-256 and Docker archive metadata passed, containerd imported the
exact target, and Harbor read back manifest
`sha256:46b341b37c375cae306e90f0b6dfe69b2c2a7af11f18472d3531b785c101be7e`.

For a fresh completion after the MinIO `_READY.json` exists:

```bash
export KUBECONFIG="$HOME/.kube/alain-oicm.conf"
export MC_ALIAS=adeo-oicm-alain
python3 scripts/complete_harbor.py --skip-download --insecure-registry
python3 scripts/verify-alain.py --image localhost/oicm/sglang:qwen4-cu130-amd64 --insecure-registry
```

If the exact image is already imported and only the registry push/readback
needs to be repeated, use `--retry-push` instead of `--skip-download`.
`complete_harbor.py` validates the MinIO `_READY.json`, the exact node Docker
archive (raw SHA-256, tag/config/74 layers and diff IDs), the containerd target
descriptor, and then reads back the registry config/manifest identity. No
deployment is changed or rolled out.

## Non-tar re-delivery alternative

The cold Qwen4 delivery above is complete; do not re-push the verified tag just
to exercise another transport. For a future harness-only re-delivery, the
existing low-delta **OCI-directory MinIO relay** avoids downloading a
monolithic tar from MinIO:

```bash
export REG_USER=... REG_PASS=...   # existing protected registry store
make deliver-sglang-podman-qwen4-oci
```

It runs `podman save --format=oci-dir`, mirrors content-addressed blobs to
MinIO, fetches only missing blobs on the staging node, tars the OCI directory
locally (disk speed, no network), imports it with `ctr`, and pushes blobs to
Harbor. The Harbor leg is already blob-based; the OCI-directory route removes
the MinIO-to-node monolithic tar as well. The shared implementation is
[`SGLang-podman-kimi-k31-pro-cu130-amd64/deliver-image.sh`](../../SGLang-podman-kimi-k31-pro-cu130-amd64/deliver-image.sh);
its `STAGING_POD` is overridden to `img-staging-qwen4` by the Qwen4 Make target.
