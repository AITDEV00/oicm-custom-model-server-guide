# Build & push

All image build targets live in `examples/Makefile`. Each builds
`--platform=linux/amd64` and tags `oicm/<server>:<ver>-cu129(-amd64)` →
`localhost/oicm/...`.

## Targets

`make -C examples help` is authoritative and lists every target. The families:

| Targets | Image |
|---------|-------|
| `build-vllm-podman-0.24.0`, `build-vllm-podman-0.27.1` | vLLM podman (`0.27.1` adds `vllm[audio]` + librosa) |
| `build-vllm-podman-vibevoice-awq` + `run-`/`benchmark-` | VibeVoice ASR (AWQ int4) on vLLM 0.27.1 |
| `build-sglang-podman-0.5.20/0.5.21/0.5.22/0.5.23-cu130` | SGLang podman CUDA 13.0 versions (`0.5.20` is the image deployed in production) |
| `build-sglang-podman-1.0.0-cu130` | SGLang v1.0.0 (`sglang serve` harness) |
| `build-sglang-podman-glm-5.3-flash` | SGLang podman, `glm-5.3-flash` |
| `build-sglang-podman-kimi-k31-pro` | Kimi-K3.1-Pro (DFLASH) |
| `build-sglang-podman-omni-dev` | SGLang-Omni v0.2.0 |
| `build-sglang-podman-qwen4` | Qwen4 CUDA 13.0 |
| `build-sglang-podman-dev-dsv41` | DeepSeek V4.1 dev base |
| `build-ds41h-r12-cu130`, `build-ds41h-r12-overlay` | DS41H R12 OICM serving image / tested overlay |
| `build-nim-podman-nemotron-transcribe-1.0.0` | NVIDIA NIM nemotron-transcribe |
| `build-cputests`, `build-diagnostics` | CPU/VAD and OICM diagnostic images |

Removed in the 2026-12-17 cleanup (not deployed, recoverable from git history):
the non-podman `build-vllm`/`build-sglang` docker baselines and the vLLM
`0.22.0`/`0.23.0`/`0.25.x`/`minimaxm3`/`nightly` and SGLang `0.5.14`–`0.5.19`
targets.

For v0.5.23, `deliver-sglang-podman-0.5.23-cu130` is the guarded durable
archive/HF first-publication entry point; `continue-sglang-podman-0.5.23-cu130`
is the guarded continuation and `verify-sglang-podman-0.5.23-cu130` is read-only.
`push-sglang-podman-0.5.23-cu130` remains an explicitly slow-direct alternative.
They are deliberately absent from the build-only table; see the workflow below.

## Push workflow

Local `commands.txt` scratch files are not authoritative or tracked. The
canonical procedures publish to:

- **Al Ain** registry — `registry.adeoaiengine.ecouncil.ae/...`
- **Abu Dhabi** Harbor — `harbor.ai.ecouncil.ae`

### Supported Al Ain HF relay (v0.5.23)

For an authorized large-image cold transfer, use the durable Docker archive →
public HF → hfs3/MinIO → Al Ain containerd → Harbor route in the [canonical
runbook](../../../devops-custom-models/docs/oicm/runbooks/alain-image-hf-relay-runbook.md).
The SGLang v0.5.23 delivery was verified on 2026-11-11; image transport does
not create or change a deployment.

The [v0.5.23 example](../../examples/SGLang-podman-v0.5.23-cu130-amd64/HF_RELAY.md)
contains its dedicated `scripts/` upload/import helpers. Complete with actual
registry config/manifest/digest readback, not a successful process observation.

**Source-link caveat:** these repository-relative links work in the source
tree to directories outside MkDocs' `docs/` root. Do not move them into
top-level MkDocs navigation: use the [canonical runbook on
GitHub](https://github.com/AITDEV00/devops-custom-models/blob/main/docs/oicm/runbooks/alain-image-hf-relay-runbook.md)
for the cross-site link instead.

Some commented-out `podman save` / `rsync` transfer steps reference the
historical `adeo@10.34.104.99` host for air-gapped transfer; that account is
not the current access path. Current Al Ain access uses `oiadmin@10.34.104.99`
(also the HF/MinIO relay bastion with `~/hfs3-runs`) and the canonical local
kubeconfig `~/.kube/alain-oicm.conf`, with an SSH tunnel forwarding local port
6443 to the Al Ain API. This **optional Kubernetes API access** is separate
from the HF/MinIO relay.

!!! warning "Credentials"
    `commands.txt` contains registry login credentials. It must remain
    uncommitted / gitignored. Previously exposed registry literals require
    rotation; use only existing protected authentication stores for new work.