# NIM Nemotron Transcribe: collected contract and implementation notes

**Research date:** 2026-11-17 (Al Ain OICM H200 target, amd64).
**Status:** image builds from the already-pulled vendor base and the offline
rootless / read-only / cap-drop / no-network preflight passes
(`make validate-nim-nemotron-transcribe`). No H200 boot, NGC-authenticated model
download, or NIM inference has been executed. Do NOT call this a verified
deployment: section 5 lists the proven items explicitly.

This file deliberately separates three things:

1. OICM's contract for operators.
2. NIM's own materialized-workspace contract (not the plain HF checkpoint layout).
3. Tiny assumptions that must be proven on the actual allocated H200 before
   production. Each item has its source or an explicit "unverified".

## 1. OICM platform contract

Read directly:

- `oicm-custom-model-server-guide/README.md`
- `oicm-custom-model-server-guide/examples/README.md` and `examples/Makefile`
- `examples/vLLM-podman-0.27.1-cu129-amd64/{startup.sh,arg_normalizer.py}`
- `examples/SGLang-podman-v0.5.23-cu130-amd64/{Dockerfile,startup.sh}`
- `examples/SGLang-podman-omni-dev-cu130-amd64/{Dockerfile,startup.sh}`

| OICM requirement | Implication for NIM |
|----------------------|---------------------|
| Read-only rootfs | Build user in `/etc/passwd`; don't edit `/etc` at runtime. |
| UID 10000 (runner) | Image creates named `runner:x:10000:10000` at build time, switches numeric USER. Reject root early. |
| All application writes only under `/tmp` | HOME/TMPDIR/XDG, NIM and compiler caches in `/tmp`; keep NFS PVC read-only. |
| Fixed public port 8080 and `/health` | NIM listens on 19000 inside the image. `/app` proxy uses 8080 and answers `/health`, `/v1/models` + `/v1/audio/*` using NIM's public backend `/v1/health/ready` etc. |
| `MODEL_ID` must be exposed by `/v1/models` | Backend generated ID is looked up and cached. Proxy rewrites `data[].id`, `model` in JSON/multipart request bodies. No raw NIM logging of bodies. |
| Model from `PVC_PATH` | Entrypoint never puts raw HF files into NIM cache. Resolve a dedicated NIM workspace root beneath the PVC; treat it read-only. |
| `INIT_CONTAINER_USE_PVC=True` | PVC root `/pvc-home`. NIM workspace default `/pvc-home/nim-workspace`. |
| `USE_DATA_VOLUME=True` | PVC root `/data-volume`. Same `/nim-workspace` default. |
| `MODEL_ID` points at standard download layout | Optional `/pvc-home/app/download/base_model/models/<MODEL_ID>` is a **source** the operator can pre-materialize. It is not silently used as a substitute NIM workspace. |
| `EXTRA_ARGS` must work | Reuse the existing stdlib normalizer. Allow only documented NIM *resource* flags to native wrapper; use an allowlist, not direct raw appends. Sensitive/body args never logged. |
| Platform GPU names | Al Ain whole-H200 reservation is `nvidia.com/h200`, not the starter `nvidia.com/gpu`; MIG slices do not satisfy NIM's H100/H200 FP8 tuned-preset memory path. |

**Important:** same-name NIM-owned flags (`--served-model-name`, `--model-dir`,
`--host`, `--port`, `--internal-port`) are prohibited by NVIDIA and cannot be
supported merely by forwarding OICM semantics. They cause the small adapter to
exist; the raw NIM still owns its backend port and ID.

## 2. NIM image and deployment evidence

### 2.1 Actual local base image

`nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0` already pulled on `aitdev00`:

| Field | Observed |
|-------|----------|
| Architectures | amd64 |
| Base image created | 2026-11-04 |
| Size | 29.1 GB (31? reader, not compressed registry size) |
| User | `1000:1000` |
| Entrypoint | `/usr/bin/tini -g -- /opt/nim-venv/bin/python /opt/nim/runtime.py` |
| CMD | `/opt/nim/start_server.sh` |
| Local image ID | `sha256:e21bb23fbe3f7e831fb80e5f69838bf1d9cb5f59015e1a28c4ce913525f6b185` |

No server has been started during inspection. The base uses `/opt/nim/workspace`
and `/opt/nim/.cache` by default in NVIDIA documentation; this image moves both
the runtime overlay/backing stores under `/tmp`.

### 2.2 Vendor documentation

NVIDIA docs fetched 2026-11-17:

1. <https://docs.nvidia.com/nim/speech/latest/asr/deploy-asr-models/nemotron-transcribe.html>
2. <https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/asr.html>

Facts documented there:

- 3 *checkpoint* choices: `precision={bf16,fp8,nvfp4}`. `concurrency={low,high}`
  selects resource presets, not a new checkpoint. NVFP4 on a Hopper H200 is
  invalid; use FP8. H200 uses the H100 configuration, **not MIG**.
- H100/H200 and FP8 can use `concurrency=low` (128 lanes, MTP 4 draft, 20 GiB KV)
  or `high` (768 lanes, MTP 3 draft, 20 GiB KV); runtime allocates most VRAM at
  startup. Peak NIM memory is not just `gpu-memory-utilization`.
- CUDA 13.4.1; NIM support matrix says driver 615+ or CUDA forward-compat on
  older supported data-center driver branches 535/570/580/590/595/610.
- Default endpoint is NIM public 9000: `/v1/audio/transcriptions`,
  `/v1/audio/translations`, `/v1/chat/completions`; model optional, `/v1/models`
  tells actual served model ID. Offline WAV/FLAC/Ogg Opus up to one hour; not
  live microphone streaming. `/v1/health/ready` and `/v1/health/live` exist.
- `NIM_HTTP_API_PORT`, `NIM_CACHE_PATH`, `NIM_WORKSPACE`, `NIM_DISABLE_MODEL_DOWNLOAD`,
  `ASR_STARTUP_TIMEOUT`, `ASR_LONG_AUDIO_MAX_ACTIVE`, `ASR_SALM_SPECULATIVE`,
  `ASR_MULTI_TURN` are listed. `NIM_WRITABLE_ROOT` was only found in LLM NIM, not
  this image guide; do not claim it for Speech. `NIM_CACHE_PATH/NIM_WORKSPACE`
  already control cache layout.
- Resource flags allowed to wrapper include precise-specific concurrency tuning:
  `--precision`, `--concurrency`, `--max-num-seqs`,
  `--max-num-batched-tokens`, `--gpu-memory-utilization`,
  `--kv-cache-memory-bytes`, `--api-server-count`, `--max-cudagraph-capture-size`,
  `--data-parallel-size`, `--tensor-parallel-size`, `--pipeline-parallel-size`,
  `--enable-expert-parallel`, `--disable-expert-parallel`, `--enforce-eager`,
  `--enable-chunked-prefill`, `--disable-chunked-prefill`, `--max-model-len`,
  `--max-output-tokens`, `--startup-timeout-seconds`.
- HF public revision `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`
  `2b6209f89bec0da576d69183bfdabb3b6c05ade2` is in
  `devops-custom-models/downloads/oicm/hfs3-nvidia-nemotron-3.5-transcribe-30b-a4b-fp8.yaml`;
  that dry run (26 files / 32.3 GiB) is not a NIM materialized workspace.
- "Reuse Local Models Without Downloads" expects a
  **complete NIM materialized workspace** containing `checkpoint/` and ALL selected
  precision files **including `checkpoint/checksums.blake3`**. Preserve symlinks
  and targets (NIM workspace inside a valid vendor run contains symlinks into cache).
  NIM validates rather than editing it if read-only. Creating it is authorized
  when running the same NIM `1.0.0` with that precision/profile.
- `NIM_WORKSPACE` or a complete checkpoint tree in `NIM_CACHE_PATH` is
  auto-reused, workspace taking precedence. `NIM_DISABLE_MODEL_DOWNLOAD=true`
  forbids any fallback download: missing/wrong-precision/partial/corrupt trees
  must fail clearly, not just attempt NGC and look stalled.
- Even download-disabled NIM startup creates a writable metadata overlay and
  compiler caches. Read-only original PVC workspace cannot alone mean "nothing is
  written anywhere else". The overlay belongs in `/tmp`.

### 2.3 Actual package evidence inside the image

Initial package file scan did not find a large public server tree under `/opt/nim`
beyond `/opt/nim/start_server.sh` and `runtime.py`; the optimized implementation
is distributed as part of the NGC runtime, not as the NeMo source code. Files
under `/usr/local/lib/python3.12/dist-packages/nemotron_transcribe` (including
`data/warmup_speech.wav`) must be checked directly via **shell-only inspection**
of the pulled image without launching the NIM. The starter script at
`examples/nemotron-nim-kubernetes/scripts/inspect-image.sh` is compatible in principle but
uses `docker`; this host normally fronts podman as docker and no image start is
required.

Before implementation finishes, collect (never a secret):

- startup default config, NIM list-model-profiles operation and native CLI help;
- directory presence and writable assumptions for
  `/opt/nim/{workspace,.cache}`, `/opt/nim/.nimhub` (if present);
- compile/cache environment already baked by vendor, rather than overwrite it;
- `/etc/passwd`, `/etc/group` must be checked for numerically used `runner/10000`;
  this specific build guard guards against duplicate account IDs;
- NIM docs native flags source (`nemotron_transcribe` inline help if its
  development CLI itself is streamed; `list-model-profiles` is metadata-safe
  unlike running an inference).

### 2.4 Hugging Face is not a substitute for the NIM workspace

NeMo Speech sources cloned:

- `NeMo-Speech` main `67ecdc0` (November 2026)
- `NeMo-Nemotron` sparse main `a121b64`

The cookbook `NeMo-Nemotron/usage-cookbook/Nemotron-3.5-Transcribe/README.md`
prescribes vLLM `0.32.0` + `nemo_speechlm` plugin and a **different pinned
revision/loader**. The NVIDIA published checkpoints list smart model naming:
`Nemotron3_5TranscribeForConditionalGeneration`. Those are meaningful to an open
vLLM+NeMo build; they do **not** document self-materialization under NIM.
Model/encoder quantization is separately described:
`NeMo-Speech/scripts/speechlm2/quantization/README.md`.

Do not imply this NIM image "just accepts raw HF checkpoint directory" unless
proven. Default startup rejects such a path before any download to avoid
producing a wrong/corrupt serving directory.

## 3. Resolved runtime design (not assumed verified NIM behavior)

### 3.1 Two-file adapter vs direct forks

| Layer | Owns |
|---|---|
| `/app/startup.sh` | fail-closed identity, read-only root/tmp checks, PVC workspace resolution, validates checkpoint checksum list, prepares /tmp runtime/cache, normalizes flags, optional GPU probe output, launches proxy then exec NIM. |
| `/app/oicm_nim_adapter.py` | small stdlib proxy: port 8080, `/health` readiness gate, `/v1/models` ID rewrite; model name rewrite in parseable form bodies; forwards other headers/octets. Not a vLLM-side patch. |
| Native NIM | still official Entrypoint→runtime.py→start_server.sh; its backend listener is 19000 on loopback; no NIM file edits. |

This wrapper is a concession to OICM requirements, not an NVIDIA feature. It
must not blindly impersonate `/v1/models` for request-filtered backends; actual
NIM health/JSON indicates. When network loops are blocked read-only unit use
an explicitly injected mock backend.

### 3.2 PVC runtime layout — **PROVEN read-only works, no copy needed**

The runtime in this image (read from `/opt/nim/runtime.py` inside
`nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0`, not guessed) explicitly supports
a read-only workspace:

```python
def prepare_cached_workspace() -> None:
    """Reuse a complete local workspace without entering nimlib's download path.
    ...
    Both candidate paths are read-only; metadata overlays belong to the backend.
    """
    ...
    os.environ["NIM_WORKSPACE"] = str(local)          # unchanged, stays on PVC
    os.environ["NIM_DISABLE_MODEL_DOWNLOAD"] = "true"
```

So the correct, simple layout (no copy, no bind, no symlink farm):

```text
NIM_WORKSPACE="$PVC_PATH/nim-workspace"   # mounted read-only, vendor tree
NIM_CACHE_PATH="/tmp/nim-cache"           # /tmp, unused when download disabled
NIM_DISABLE_MODEL_DOWNLOAD=true
```

NIM validates the mounted tree (precision + full file set) and never writes into
it. Writable metadata overlays and compiler caches go to the backend's own
/tmp locations, which `startup.sh` points under `/tmp`.

**Verified directly from the vendored source**: `/opt/nim/runtime.py`
`prepare_cached_workspace()` (lines ~291-340) and `inference.py` `main()`
(validate → build command pointing `--model-dir` at the mounted checkpoint dir).
Both only *read* the workspace; neither writes into it. This removes the earlier
copy/bind uncertainty entirely.

### 3.3 Explicit statuses that cannot be inferred from a scaffold

- [x] Creating `runner` UID/GID in derivative image and startup in
        `--user 10000:10000 --read-only --cap-drop ALL --network none` work
        (Podman DRY_RUN passed: identity/PVC/env all correct).
- [ ] Actual /tmp usage and needs writable overlay not root for NIM.
        The startup relocates every documented cache to /tmp; has not been
        verified against an actual NIM boot.
- [ ] Vendor accepts the default checkpoint tree produced by the documented
        `tar -chf -C /opt/nim/workspace .` export path; needs confirmation
        against a real materialized NIM run.
- [ ] NIM binding public 19000 while rootless, and ID disambiguation by adapter.
        Adapter does not attempt to firewall-loopback the backend.
- [ ] H200 real FP8 load supported/correct audio responses, and memory not oversubscribed.
- [ ] dtype/HF source and NIM profile bit identity: plain public `.safetensors`
        is not yet equivalent to this NIM `checkpoint/` + cache packaging.
- [ ] licensing permit derivative/image redistribution and separate NIM EP terms.
- [ ] Streaming / SSE pass-through: the current adapter buffers response bytes;
        SSE semantics must be redesigned before stream=true is usable.

## 4. Node/platform sizing inputs (2026-11-17, inventory already run)

| Node | Status | Recommended action |
|-------|--------|--------------------|
| adeo-gpu-01 | 5/5 H200 and every MIG allocated | no change to unrelated models; if freed, can host a whole H200 SP8 test. |
| adeo-gpu-02 | 8/8 H200 | currently 2 x Qwen3.8 Flash FP8 TP2 pairs consume 4 H200. Do not stop them. |
| adeo-gpu-03 | 8/8 H200 GLM | no direct headroom. |
| adeo-gpu-b300-02 | **8 B300 free** | urgent spare compute but requires explicit qualification as B300 (FP8 high is *planned*, not tuned Hopper profile) matching NIM's 10.3 AMD64 matrix. Not a default for FP8 H100 target. |
| Persistent storage | standard `hfs3` HF-to-MinIO transfer is not equal NIM packaging | pre-materialize with H100/NGC/NIM run using `tar -chf -C /opt/nim/workspace .` then ingest exact materialized tree. |

## 5. What has been proven — and what has NOT

### Proven on this host (no GPU, no network, no NIM launch)

- `bash -n startup.sh`, `bash -n validate-rootless-local.sh`.
- `python3 -m py_compile oicm_nim_adapter.py arg_normalizer.py`.
- 8/8 `unittest` checks in `tests/test_contract.py`:
  - JSON + multipart model-field rewrite preserves binary audio bytes.
  - Canonical normalizer emits NUL-terminated tokens correctly.
  - Startup blocks NIM-owned flags and refuses any write outside /tmp
    (checks for two non-temp probes).
  - Dockerfile uses the vendor base and `USER 10000:10000`, no hidden pip/git.
- Podman build against the already-pulled base `nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0`.
- Negative test as `--user 0:0` → exit 71.
- Negative test as `--user 10000:10000 --read-only=false` — `touch /` still
  refuses (filesystem mode already controls non-temp writes).
- Full offline preflight (`--read-only --cap-drop=ALL --network none`) with
  DRY_RUN=1 prints correct identity (`10000:10000 runner`), PVC path,
  `NIM_TAGS_SELECTOR=precision=fp8,concurrency=low`,
  `NIM_DISABLE_MODEL_DOWNLOAD=true`, internal NIM port 19000 → public 8080.

### NOT proven — must be executed on H200 (or appropriate B300 path)

1. Real NIM boot to `/v1/health/ready=200` against a PVC-mounted pre-materialized
   FP8 workspace (H200 ⇒ H100 profile, `precision=fp8,concurrency=low`).
2. `/v1/audio/transcriptions` through adapter :8080 with a 10-s WAV and a 60 min
   WAV; verify Arabic/English behavior matches the vendor's transcription output
   directly.
3. Streaming responses (`stream=true`): the current adapter buffers the whole
   response body. SSE will either need a pass-through response stream or an
   explicit "streaming not yet supported" claim.
4. Adapter graceful shutdown: the launcher starts the adapter in the background
   and `exec`s the NIM; on SIGTERM only the NIM is signalled. Consider a
   `trap + wait` pattern if container in-place restart matters.
5. NIM native bind: vendor uvicorn listens on `*:19000`. The adapter does not
   firewall-loopback the backend. Confirm whether exposing 19000 is acceptable
   in cluster deployments or whether the NIM itself must be configured to bind
   loopback via a different knob.
6. Actual write behaviour of the NIM/NeMo child at startup: TorchInductor,
   Triton, FlashInfer, HuggingFace Hub journals and backends' own metadata
   overlays. The startup exports relocate all of these under `/tmp`, but only
   an actual NIM boot confirms they all respect that.
7. `/dev/shm` writes are a kernel-provided tmpfs (allowed); a literal "nothing
   but /tmp" claim must exclude kernel/runtime mounts of that nature.

### Bastion

Whole-H200 time would come from authorized reservations in the ADEO cluster.
Use the existing bastion `oiadmin@10.34.104.99` and existing `~/hfs3-runs`
credentials. Never request manually-pasted secrets in chat — read existing
config files in place.
