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
| hfs3 journal (bastion) | `/home/oiadmin/hfs3-runs/sglang-qwen4-cu130-amd64.db` |
| Staging pod | `pause-push/img-staging-qwen4` on `adeo-gpu-02` |

## Publication status

- [x] Source image built and locally verified
- [x] Durable Docker archive exported and topology/hash validated
- [x] Public HF archive committed; LFS SHA-256 matches the local raw archive
- [x] HF metadata committed (`manifest.sha256`, transfer JSON, README)
- [ ] Bastion `hfs3` HF → MinIO ingestion
- [ ] MinIO → staging node download, SHA check and containerd import
- [ ] Harbor push and read-only identity verification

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

```bash
cd /home/oiadmin/hfs3-runs
cp /path/to/hfs3-alain.yaml sglang-qwen4-cu130-amd64.yaml
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # existing protected store
hfs3 --config sglang-qwen4-cu130-amd64.yaml --status     # inspect only
hfs3 --config sglang-qwen4-cu130-amd64.yaml              # run / resume
hfs3 --config sglang-qwen4-cu130-amd64.yaml --status     # verify journal completion
```

The config pins the HF revision above so a moved `main` cannot mix two trees.
It writes a `_READY.json` marker under the MinIO prefix after all five HF files
are verified by hash.

## Staging node and Harbor continuation

Ensure `pause-push/img-staging-qwen4` is Running on `adeo-gpu-02`, then use the
single reviewed continuation helper:

```bash
export KUBECONFIG="$HOME/.kube/alain-oicm.conf"
export MC_ALIAS=adeo-oicm-alain
python3 scripts/complete_harbor.py --retry-push --insecure-registry
python3 scripts/verify-alain.py --image localhost/oicm/sglang:qwen4-cu130-amd64 --insecure-registry
```

`complete_harbor.py` validates the MinIO `_READY.json`, the exact node Docker
archive (raw SHA-256, tag/config/74 layers and diff IDs), the containerd target
descriptor, and then reads back the registry config/manifest identity. No
deployment is changed or rolled out.
