# NVIDIA NIM — Nemotron Transcribe 1.0.0 (OICM variant)

Wraps the vendor NIM `nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0` with a small
streaming OICM edge so the deployment looks like every other custom-model recipe:

- Public API and health on port `8080` (OICM contract); NIM remains on loopback
  port `19000`. `GET/HEAD /health` maps to NIM `/v1/health/ready`.
- The edge maps client-supplied `MODEL_ID` to the vendor's `SERVED_MODEL_NAME`
  in streamed request bodies, and maps it back in `/v1/models` responses. Audio
  is never buffered: the replacement holds only `len(MODEL_ID)-1` boundary bytes.
  All other request and response bytes pass through unchanged.
- The backend name must match NIM's registration regex `[a-z][a-z0-9_-]{0,63}`;
  a full uppercase/slashed OICM `MODEL_ID` cannot be used as `SERVED_MODEL_NAME`.
  `startup.sh` validates it before starting the NIM.
- The listen backlog is 8192. Do not delete `request_queue_size`: the NIM itself
  supports 768 active requests, but the stdlib-default alias backlog capped a
  256-simultaneous-client burst at 128 successful connections.
- `EXTRA_ARGS` is parsed with the canonical `arg_normalizer.py` (quoted values
  and JSON remain byte-exact).
- `USER 10000:10000`, read-only root fs, `/tmp` is the only writable area;
  POSIX file permissions alone already refuse writes outside `/tmp` for uid
  10000 in this image, regardless of the `--read-only` flag.
- PVC mount is strictly read-only; the NIM workspace is not mutated in place.

## Image build

```bash
make build-nim-podman-nemotron-transcribe-1.0.0   # from examples/
# → localhost/oicm/nim:nemotron-transcribe-1.0.0-amd64
```

The vendor image (≈29 GB, cu13.4, bf16/fp8/nvfp4 precision matrix) is pulled
once. No internet is required at runtime.

## Required PVC layout (read-only bind)

The vendor's `/opt/nim/runtime.py::prepare_cached_workspace` accepts **only**
a fully materialized NIM workspace directory containing a `checkpoint/`
subtree matching the selected profile. A plain HuggingFace model folder is
**NOT** a NIM workspace — it would force a Hub download and fail the read-only
sanity check.

On the PVC (`INIT_CONTAINER_USE_PVC=True`, `USE_DATA_VOLUME=True`):

```
<PVC_ROOT>/nim-workspace/
└── checkpoint/
    ├── manifest.json          # inspect_export gate; decoder precision
    ├── runtime_config.json    # inspect_export gate; runtime profile
    ├── model-*.safetensors    # vendor FP8 weight shards
    └── ... the other vendor-export files
```

The launcher accepts `<PVC_ROOT>/nim-workspace` or
`<PVC_ROOT>/app/download/base_model/nim-workspace`, or an explicit
`NIM_WORKSPACE=/path`. Each must directly contain `checkpoint/manifest.json`
and `checkpoint/runtime_config.json`. Those are NIM `inspect_export()`'s actual
gate files; `checksums.blake3` is part of the export but is not the sole gate.
Keep the vendor export complete: the raw HuggingFace repository is insufficient.

### Producing the workspace (H200/FP8 — intended path)

A NIM workspace is materialized on a *working* GPU host by running the vendor
image against a writable local cache **without** `--read-only`, then saving the
completed directory. Authorized example workflow:

```bash
# 1. Bump tag selector (H200 uses the H100 profile, FP8/concurrency-low):
export NIM_TAGS_SELECTOR=precision=fp8,concurrency=low

# 2. Run NIM against a local writable cache once (initial model download):
docker run --rm -it --gpus all \
    -v "$HOME/.cache/nim:/opt/nim/workspace" \
    -e NIM_TAGS_SELECTOR="${NIM_TAGS_SELECTOR}" \
    -e HF_TOKEN=... \
    -p 19000:9000 \
    nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0

# 3. When /v1/health/ready returns 200, copy the workspace out (preserves attrs):
docker exec nemotron-transcribe \
    tar -chf - -C /opt/nim/workspace . | tar -xf - -C /srv/pvc/nim-workspace/
```

Then:

- Bind `/srv/pvc/nim-workspace` into the OICM pod at `<PVC_ROOT>/nim-workspace`.
- Set `NIM_TAGS_SELECTOR=precision=fp8,concurrency=low`.
- The read-only runtime accepts it in place; no cache rewrite happens.

The local base image inspect confirmed the runtime sets
`NIM_DISABLE_MODEL_DOWNLOAD=true` and uses the workspace directly without
touching it. The Dockerfile `prepare_cached_workspace` call also validates
checksums/profile, so a wrong workspace fails fast.

## Supported tuning knobs

| Knob | Set via | Notes |
|------|---------|------|
| `MODEL_ID` | env | OICM-visible id; rewritten to native name on the fly. |
| `NIM_TAGS_SELECTOR` | env | Vendor profile. H200 ⇒ H100 profile (e.g. `precision=fp8,concurrency=low`). B300 ⇒ `precision=nvfp4` (untested here). |
| `EXTRA_ARGS` | env | Native vLLM-style backend flags from the [NIM resource-flag doc](https://docs.nvidia.com/nim/large-language-models/latest/resource-calculator.html). The launcher blocks `--model-dir`, `--served-model-name`, `--host`, `--port`, `--internal-port` (NIM-owned); `--pipeline-parallel-size>1` is unsupported (MTP). |
| `INIT_CONTAINER_USE_PVC`, `PVC_PATH` | env | Standard OICM PVC / OICM-data-volume contract. |
| `DRY_RUN=1` | env | Validate env + PVC + flags without starting the NIM or adapter. Diagnostic tool for CI / pod readiness probes. |
| Resource numbers | NIM deploy manifest | Whole H200: 128–768 lanes, large KV. MIG 1g.18gb is NOT the target profile. |

`MODEL_ID` is the OICM contract, distinct from the NIM checkpoint selector.
You do not "download this model" by naming a path; the vendor always uses
whatever the profile + `prepare_cached_workspace` resolves.

## Validation status

**Proven without GPU:**

- Image builds from the already-pulled `nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0`
  (local config digest `sha256:e21bb23f…` → derivative `d73c09a0c1d8`).
- `USER=10000:10000`, `/app/startup.sh` entrypoint confirmed.
- `bash -n` passes; `py_compile` on `oicm_nim_adapter.py` and `arg_normalizer.py`
  passes.
- 8/8 unit contract tests pass (`make validate-nim-nemotron-transcribe`):
  - adapter rewrites JSON `model` field and multipart `model` field byte-exactly
    without touching audio bytes;
  - canonical normalizer emits NUL-terminated tokens;
  - startup refuses uid 0 (rc 71), refuses non-temp writes, always sets
    `NIM_DISABLE_MODEL_DOWNLOAD=true`, hard-codes the NIM-owned flag list.
- Identity probe: `podman run --rm --user 10000:10000 ... -c 'touch /; echo $?'`
  refuses with `Permission denied` even when `--read-only` is false (filesystem
  mode already restricts writes outside `/tmp`).
- Dry-run with `--read-only --cap-drop=ALL --network none` performs the full
  PVC discovery, prints correct env, and exits 0.

**Proven in the live Al Ain H200 deployment (2026-11-17):**

- `/health` 200, OICM `MODEL_ID` `/v1/models`, and a real transcription POST
  through port 8080.
- Direct NIM :19000 accepted 256/256 concurrent requests; before the edge's
  larger listen backlog, :8080 accepted only 128/256. This was an edge backlog,
  not a NIM 768-request concurrency limit.
- The alias does not buffer streaming responses; SSE is streamed to the client.
  Client disconnects emit one log line rather than a traceback flood.
- Startup discovers and validates both required NIM checkpoint files directly
  under the mounted PVC workspace. This particular live PVC uses
  `NIM_WORKSPACE=/data-volume`, not a `nim-workspace` wrapper.
- The alias terminates via the startup script's exit trap when the NIM exits.

**Verified after the backlog fix (live 256- and 768-way 8080 bursts):**
256/256 and then **768/768** requests succeeded with non-empty transcripts,
no resets, no tracebacks or container restarts. At 768 concurrency, the alias
processed 8359.68 audio-seconds in 4.491 wall-seconds = **1861.6x aggregate RTF**
versus direct NIM's **1544.4x** (5.413 s) on the same boot. This verifies the
edge accepts the full configured concurrent pool and adds no measured throughput
penalty; these short micro-bursts are not sustained-load SLOs.

See [RESEARCH.md](./RESEARCH.md) for the source evidence chain and the
workspace-root deployment script for a current, validated recipe.
**Current manifest:** `sha256:136b529297e99305271f9c08bf086014333cee081f8dc3218deda3cf70d6445`.
Benchmark details and raw-data locations are recorded in the root
`NIM-MATERIALIZATION-FINDINGS.md`. Distinct hash variants of one source speech
utterance are not independent-speaker audio or a sustained-load test.

## Licensing

The vendor NIM and Nemotron model family ship under NVIDIA's separate
NIM / Open Model / Community Model licenses. Redistribution of the vendor
image and weights is independent of this OICM adapter; ensure your registry
and downstream use comply with those terms before push/deploy.

## Delivering the image to Al Ain Harbor

This image is delivered via the public-HF → bastion hfs3 → MinIO → containerd →
Harbor relay (the same proven route as the SGLang variants). See
[HF_RELAY.md](./HF_RELAY.md) for the exact runbook, and
[hfs3-maxjasper-nim-nemotron-transcribe-1.0.0-amd64.yaml](./hfs3-maxjasper-nim-nemotron-transcribe-1.0.0-amd64.yaml) / [img-staging-pod.yaml](./img-staging-pod.yaml)
for the declarative transport configs. The uploader is
[scripts/upload-public-hf.py](./scripts/upload-public-hf.py).

```bash
make build-nim-podman-nemotron-transcribe-1.0.0
# export + verify archive, then:
umask 077; ~/ADEO/litellm/.venv/bin/python3 scripts/upload-public-hf.py
```

## Files

```
NIM-podman-nemotron-transcribe-1.0.0-amd64/
├── Dockerfile   # Full vendor-based recipe
├── Dockerfile.workspace-fix  # small delta: active launcher + alias only
├── startup.sh   # non-root guards, workspace/flag checks, alias + NIM launch
├── oicm_health_alias.py  # active stdlib streaming :8080 OICM edge
├── oicm_nim_adapter.py   # obsolete reference for old unit tests only; removed in image
├── arg_normalizer.py    # copied verbatim from vLLM-podman-0.27.1-cu129-amd64/
├── RESEARCH.md  # source evidence + validation journal
├── HF_RELAY.md  # delivery runbook to Al Ain Harbor
├── hfs3-maxjasper-nim-nemotron-transcribe-1.0.0-amd64.yaml  # bastion HF->MinIO ingest config (no creds)
├── img-staging-pod.yaml  # pause-push staging pod for MinIO->containerd
├── scripts/
│   └── upload-public-hf.py  # verified public HF archive publisher
├── tests/
│   ├── test_contract.py  # legacy adapter/arg-normalizer tests
│   ├── test_health_alias.py # active streaming/name-map/concurrency tests
│   └── verify-harbor-image.py # compare pinned config and every remote blob
└── validate-rootless-local.sh  # full offline preflight
```
