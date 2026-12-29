# SGLang Qwen4 CUDA 13.0 OICM image

Build:

```bash
make build-sglang-podman-qwen4
```

## File map

| Path | Role |
|------|------|
| `Dockerfile`, `startup.sh`, `arg_normalizer.py` | Runtime image build and OICM non-root serving contract |
| `HF_RELAY.md` | Transport identity, HF publication and continuation instructions |
| `hfs3-maxjasper-sglang-qwen4-cu130-amd64.yaml`, `img-staging-pod.yaml` | Declarative HF -> MinIO -> Harbor transport configuration without credentials |
| [scripts/](scripts/) | First-publication, continuation, protected authentication, and read-only verification helpers |
| `image-archive/` | Local-only raw Docker archive and Hub upload state; **not committed** |

The image is based on `lmsysorg/sglang:qwen4` (SGLang
`0.5.24.dev1+gcd1dc28`, CUDA 13.0) and carries the OICM harness from the
current SGLang examples: UID 10000, port 8080, `/app/startup.sh`, writable
caches under `/tmp`, and `sglang serve --model-type llm`.

## Delivery

Al Ain Harbor target:

```text
registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:qwen4-cu130-amd64
```

The cold transfer uses the verified route:

**durable Podman Docker archive → public HF relay → Al Ain bastion `hfs3` →
MinIO → staging node containerd → Harbor**.

Delivery completed on 2026-12-17. Harbor serves manifest
`sha256:46b341b37c375cae306e90f0b6dfe69b2c2a7af11f18472d3531b785c101be7e`;
the config and all 74 layer diff IDs match the local image.

```bash
# On the workstation
make deliver-sglang-podman-qwen4       # guard/export + HF publication
# On oiadmin@10.34.104.99 in ~/hfs3-runs
hfs3 --config /home/oiadmin/hfs3-runs/sglang-qwen4-cu130-amd64.yaml
# Back on the workstation after the MinIO READY marker exists
make continue-sglang-podman-qwen4 ARGS='--skip-download --insecure-registry'
make verify-sglang-podman-qwen4-harbor
```

For an already-imported node image where only the registry push/readback must
be repeated, use `ARGS='--retry-push --insecure-registry'`.

`scripts/complete_harbor.py` refuses to re-transfer when the exact imported node
archive and target descriptor are already present. `ctr` 1.7.28 requires Basic
`--user` authentication on protected stdin; its child argv remains visible to
privileged same-host process inspection. No credential is stored in this
repository.

No model deployment is changed by this example or its delivery helpers.
