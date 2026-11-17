# NIM Nemotron-Transcribe 1.0.0 — Materialization Findings (VERIFIED, 2026-11-17)

## OICM edge redesign and 256-way comparison (2026-11-18)

The OICM edge is now a small streaming health/model-name forwarder on :8080,
not the old whole-body buffering adapter. It maps `/health` to NIM
`/v1/health/ready`, maps `MODEL_ID` to the backend model name in streamed
request bodies, and maps the backend name to `MODEL_ID` in `/v1/models`.
All other request/response bytes are preserved. Offline tests cover both
mapping directions, a needle straddling body-chunk boundaries, multipart audio,
chunked uploads, and aborted uploads with one-line/no-traceback disconnect logs.

**Vendor constraint that changes the design:** NIM's frontend does not accept
`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` as its internal registration ID.
After N3NT warmup it exits with:
`model ID is invalid or duplicated ... expected [a-z][a-z0-9_-]{0,63}`. NIM keeps
the vendor-compliant `SERVED_MODEL_NAME=nvidia-nemotron-3p5-transcribe`, and
startup.sh rejects any backend-name override outside that regex. The OICM name
must therefore be translated at the HTTP edge; SERVED_MODEL_NAME cannot simply
be set to an uppercase/slashed OICM MODEL_ID.

**The 128 cap was at the alias, not NIM concurrency.** On pod
`j-3fb782ae-36cc-45a4-9f65-2a8fdb2029fa-7655d94c5b-92j88` (manifest
`sha256:fa94460b25bccba24496dfce080cbfecb6aeab483a83e5ce167ff24693167f56`),
the identical 256-request, 256-distinct-speech-clip concurrent harness showed:
direct NIM :19000: **256/256 successes**, wall 1.89 s, 1478× aggregate audio
seconds/wall-second; alias :8080: **128 successes + 128 connection resets**,
wall 4.34 s, 321×. The live NIM frontend config was
`max_active_requests=768`, `max_queued_requests=792`, and was not the cap.
The alias's Python `socketserver` listen backlog was raised via
`QuietServer.request_queue_size=8192` (`TCPServer.server_activate` passes it
to `socket.listen`). The local 256-way no-reset test passed afterward. The
node-wide ListenOverflows count alone was not treated as causal proof; the
A/B port comparison was the decisive evidence.

Corrected image manifest:
`sha256:136b529297e99305271f9c08bf086014333cee081f8dc3218deda3cf70d6445`;
config `sha256:606b2956a03ae18365c0c1687f4856ca2a23c85860e72432ea13b51f91481a95`.
Offline rootless/network-isolated contract and preflight passed; this exact
image runs on pod `j-3fb782ae-36cc-45a4-9f65-2a8fdb2029fa-84d7f6f7bd-98vwj`.

**The 128 limit is fixed live. 256-way :8080 passed 256/256, zero errors,
zero restarts, zero tracebacks, and all 256 responses contained non-empty text.**
The first post-boot alias run after that pod's internal warmup finished measured
2786.56 audio-seconds in 5.497 s = **506.9x aggregate RTF** (p50 5.369 s, p95
5.422 s). This is a cold/post-jit burst, not a sustained throughput figure.
Later same-boot runs, again all 256 non-empty transcriptions, measured:

| Path | Wall (s) | Aggregate RTFx | Completed requests/s | p50 / p95 (s) | GPU max |
|---|---:|---:|---:|---:|---:|
| Direct NIM :19000 | 3.938 | 707.6 | 65.01 | 3.217 / 3.293 | 96% |
| Streaming alias :8080 | 3.718 | 749.5 | 68.86 | 3.567 / 3.636 | 100% |

Alias throughput is not a bottleneck in this measured burst. The earlier 1.89-s
1478x result was on an already-active separate boot, so cold/warm comparisons
are not valid. These are short bursts, not sustained SLOs.

**768-way live acceptance also passed through :8080: 768 requests, 768
hash-distinct WAV payloads, 768/256 HTTP 200 responses, all 768 with non-empty
transcripts, zero transport/NIM errors, and 0 container restarts.**
Two same-boot warm bursts show no alias throughput loss; the observed variability
is run scheduling/JIT, not a buffering/rewriting compatibility layer:

| Path | Wall (s) | Audio seconds | Aggregate RTFx | Requests/s | p50 / p95 / max (s) | GPU max |
|---|---:|---:|---:|---:|---:|---:|
| Alias :8080 | 4.491 | 8359.68 | **1861.6** | 171.0 | 3.417 / 4.026 / 4.098 | 100% |
| Direct NIM :19000 | 5.413 | 8359.68 | **1544.4** | 141.9 | 4.325 / 5.056 / 5.217 | 100% |

This demonstrates that port :8080 can pass all 768 simultaneously-offered
requests corresponding to NIM's `max_active_requests=768` configuration. It is
not proof of simultaneous GPU execution of all 768, and is not a sustained SLO.

Raw result JSON and complete pod logs are stored in
`/tmp/nim-alias-logs-20261118/` on aitdev00. Inbound audio and engine responses
are streamed in 64 KiB blocks, not buffered. Only a successful tiny JSON
`/v1/models` response is read whole so its id and Content-Length can be swapped
and recomputed. Model-name upload rewriting retains at most `len(MODEL_ID)-1`
bytes to handle cross-block boundaries. The standalone stress harness is
`/tmp/nim-oicm-stress-20261117/nim_audio_threads.py` supporting `--concurrency N`.

The threaded harness had `time.times()` instead of `os.times()` and read shared
state before its workers initialized it; both bugs are fixed. It generates full
real-speech clips in-pod from the NIM's `warmup_speech.wav` using distinct
rotations and PCM gains: these are hash-distinct variants of one source utterance,
not hundreds of independent recordings or utterances. Distinct real-speech
corpora are required for corpus-generalized WER/RTF claims and sustained sizing.

Everything below was executed on aitdev00 (workstation, WSL2, RTX 4090 48 GB) and
the Al Ain OICM cluster. Commands are verbatim from the working runs. Log lines
quoted verbatim. This file is the single source of truth for repeating the job.

---

## Harbor image correction — built, pushed, verified (2026-11-17)

Live pod `j-3fb782ae-36cc-45a4-9f65-2a8fdb2029fa-7b56644b78-mrzx5` was
subsequently inspected through its same read-only PVC model subPath mount. The
actual directories are `/data-volume/checkpoint/ctc`, `dflash2`, `llm_backbone`,
`mtp_draft`, and `/data-volume/_READY.json`. Directly on disk are EXACTLY:

```
/data-volume/checkpoint/manifest.json
/data-volume/checkpoint/runtime_config.json
```

This is a root-mounted workspace; the previous source-prefix diagnosis was
wrong. There is no `/data-volume/nim-workspace/` directory. Without
NIM_WORKSPACE an otherwise valid checkpoint was skipped. ConfigMap
`configmap-3fb782ae-36cc-45a4-9f65-2a8fdb2029fa-main` must therefore set
`NIM_WORKSPACE=/data-volume`. The short concrete deploy script is
`deploy/AL_AIN/oicm1101-deploy-mod-nim-nemotron-transcribe-root-workspace.sh`.
Its selected profile is `precision=fp8,concurrency=high` for creation on the
whole H200 at operator request; no measured high-profile boot has yet been claimed.
Default is live dry-run, `--apply` patches only workspace/profile and restarts
if needed, `--restart` cycles an already-correct failed pod. Model ID, mounts,
GPU, resources, and secrets are not touched. Do not move or download the
  files again. Read-only helper pod `nim-workspace-inspect-g8u83` was deleted.

The corrected `startup.sh` was rebuilt as **one final layer** on the existing
83-layer OICM NIM image via `Dockerfile.workspace-fix`. All parent rootfs
layers remained identical. No MinIO relay or image archive was used.

```
make -C devops-custom-models build-nim-workspace-fix
make -C devops-custom-models validate-nim-workspace-fix
make -C devops-custom-models push-nim-workspace-fix
make -C devops-custom-models verify-nim-workspace-fix
```

Image kept its OICM tag:
`registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64`

```
Harbor manifest: sha256:5c1fcc8aa712b6fc36f180a7b8bf463d224b131307ad23969971d99910864179
Image config:    sha256:7e780a4bcdb7702acc72b9021dc443d18404273a502aa20b6342e023c6dd40bc
Startup rootfs:  sha256:1fe5a654cf3a3ddec7925e067811d0ae2e81bf277e17901880b2aaf95dd7ba3c
Remote blob:     sha256:c2d2010595167d8aa6147f96b8b7e8b9f824c5c9670667f26af6aaf3fec22865
Remote delta:    6,283 compressed bytes; 83 parent layers deduplicated.
```

Tests: 8 contract tests passed; mock PVC containing ONLY `manifest.json` and
`runtime_config.json` accepted; no-network/read-only-root/UID-10000 preflight
passed. Root UID failed closed as expected. Parent digest is intentionally
pinned in the Makefile; update `NIM_PARENT_DIGEST` for deliberate rebases.
Registry layer blobs are compressed: their digests are distinct from local
uncompressed RootFS digests. All prior startup-gate-only tests pass; production
H200 inference with this new image still needs real deployment validation.

---

## 0. What actually WORKS (headline result)

**The NVIDIA NIM Nemotron-Transcribe 1.0.0 image fully boots on an RTX 4090,
downloads its own workspace from NGC, and serves live transcription.**

Proof captured from the live container on 2026-11-17 ~16:08-16:20 UTC:

```
(APIServer pid=297) INFO:     Application startup complete.
(EngineCore pid=418) INFO 11-17 16:11:20 [gpu_worker.py:860] Free memory on
  device (46.36/47.99 GiB) on startup. Desired GPU memory utilization is
  (0.9, 43.19 GiB). Actual usage is 32.88 GiB for consumed memory
  (weights + non-torch), 2.08 GiB for peak activation, and 0.47 GiB for
  CUDAGraph memory. ... Current kv cache memory in use is 8.23 GiB.
```

Live endpoint checks (container port **19000**, NOT 9000):

```
$ podman exec nim-materialize curl -s http://localhost:19000/v1/health/ready
{"object":"health.response","message":"ready","status":"ready"}

$ podman exec nim-materialize curl -s http://localhost:19000/v1/models | head -c 300
{"object":"list","data":[{"id":"nvidia-nemotron-3p5-transcribe","object":"model",
 "created":0,"owned_by":"nvidia",
 "git_sha":"7b9379b523eda28fa58b63aee045a79498d31ea3",
 "model_sha":"853177204c7f129dde37678f5155f6cda45dc4d793fdf57264126e76ece88105",
 "capability":"transcription","streaming":false,"streaming_output":true,...
```

Live transcription (correct model id from /v1/models; the HF-style name 404s):

```
$ podman exec nim-materialize curl -s -X POST \
    http://localhost:19000/v1/audio/transcriptions \
    -F "file=@/usr/local/lib/python3.12/dist-packages/nemotron_transcribe/data/warmup_speech.wav" \
    -F "model=nvidia-nemotron-3p5-transcribe" \
    -F "language=en" -F "response_format=json"
{"text":"Because you were sleeping instead of conquering, the lovely rose
 princess has become a fiddle without a bow, while poor Shaggy sits there
 a cooing dove."}
```

The warmup wav lives IN the image at:
`/usr/local/lib/python3.12/dist-packages/nemotron_transcribe/data/warmup_speech.wav`
(348364 bytes).

**FP8 on Ada (sm_89) works** despite vendor docs centering Hopper/Blackwell.
The 4090 auto-selected profile `portable-sm89-amd64-fp8-hr9a-upstream-ctc32k-portable`.

**Vendor loader accepts the workspace via blake3 validation.** The exact pod-side
gate (`inspect_export` + `profile.workspace().validate_path`) was run against the
exported pristine tree and PASSED (see §7).

---

## 1. NGC key + endpoint facts (verbatim)

- Key read from `~/.ngc/nvapi.key` (mode 600, outside repo).
- `nvapi-...` format. Validated via:
  ```
  curl -s -H "Authorization: Bearer $KEY" https://api.ngc.nvidia.com/v2/users/me
  -> HTTP 200, body {"user":{"id":4764448,...,"name":"SenseiRice",
       "email":"sensei1rice@gmail.com",...}}
  ```
- NIM downloads via nimlib's NGC artifact URI scheme, not the public REST
  catalog. Public REST probes (`/v2/models/nemotron-transcribe`,
  `/v2/orgs/nvidia/models?...`) all return 404 — EXPECTED, not a key problem.
- The real download endpoint the vendor code hits (seen verbatim in logs):
  ```
  https://api.ngc.nvidia.com/v2/models/nim/nvidia/nemotron-transcribe/versions/fp8-26.10.6/files
  ```
- Key was generated in NGC UI org `hello-world` (dropdown "s ... hello-world"),
  scoped to **NGC Catalog**, expiration 12 months (11/17/2027). It works for the
  artifact download regardless of the org-family REST paths returning 404.

---

## 2. Exact working materialization command (verbatim)

```bash
IMG=registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64
WDRV=$(ls -d /usr/lib/wsl/drivers/nv_dispi.inf_amd64_* 2>/dev/null | head -1)
KEY=$(cat ~/.ngc/nvapi.key)

mkdir -p ~/nim-mat/workspace ~/nim-mat/cache
podman unshare chown 10000:10000 ~/nim-mat/workspace ~/nim-mat/cache

nohup podman run --rm \
  --name nim-materialize \
  --entrypoint /opt/nim/start_server.sh \
  --device /dev/dxg \
  -v /usr/lib/wsl:/usr/lib/wsl:ro \
  -v "$HOME/nim-mat/workspace:/opt/nim/workspace" \
  -v "$HOME/nim-mat/cache:/tmp/nim-cache" \
  -e LD_LIBRARY_PATH="/usr/lib/wsl/lib:${WDRV}" \
  -e NGC_API_KEY \
  -e NIM_DISABLE_MODEL_DOWNLOAD=false \
  -e NIM_TAGS_SELECTOR="precision=fp8,concurrency=low" \
  "$IMG" > ~/nim-mat/materialize.log 2>&1 &
```

Notes:
- `--entrypoint /opt/nim/start_server.sh` OVERRIDES the OICM image entrypoint.
  Without it, our OICM `/app/startup.sh` runs (it requires 10000:10000 and a PVC
  path and refuses everything else) — `id` inside default image returns
  "[startup] FATAL: PVC root /pvc-home not present".
- `start_server.sh` (verbatim, 204 B) is:
  ```
  #!/bin/sh
  set -eu
  exec /opt/nim-venv/bin/python /opt/nim/runtime.py "$@"
  ```

---

## 3. The five traps hit and their exact fixes

### Trap A: entrypoint override
First attempt launched `"$IMG" /opt/nim/start_server.sh` (positional arg). It
still ran our OICM `/app/startup.sh` because that's the image ENTRYPOINT; the arg
became its argv. Fix: `--entrypoint /opt/nim/start_server.sh`.

### Trap B: NIM_DISABLE_MODEL_DOWNLOAD baked TRUE
The OICM Dockerfile sets `NIM_DISABLE_MODEL_DOWNLOAD=true` (line ~88) for the
read-only production mode. The vendor runtime reads it and REFUSES to download,
erroring:
```
ValueError: NIM_DISABLE_MODEL_DOWNLOAD is enabled, but no local checkpoint
exists. Mount a complete materialized workspace containing checkpoint/ at
NIM_WORKSPACE or NIM_CACHE_PATH ... No models will be downloaded.
```
Fix: `-e NIM_DISABLE_MODEL_DOWNLOAD=false` on the materialization run only.

### Trap C: bind-mount ownership (os error 13)
Rootless podman maps container uid 10000 to a subordinate host uid. Host dirs
owned by jyao (1001) are NOT writable by container uid 10000. Symptom:
```
raise ManifestDownloadError(f"Error downloading manifest: {err}") from err
nimlib.exceptions.ManifestDownloadError: Error downloading manifest: I/O error
Permission denied (os error 13)
```
Fix: `podman unshare chown 10000:10000 ~/nim-mat/workspace ~/nim-mat/cache`.
Verified host dir owner becomes `109999` (the mapped container uid).
`podman unshare` is ALSO required for later host-side edits to tree files
owned by 109999 (plain `cp` res from jyao silently fails).

### Trap D: cache must be host-mounted BEFORE any symlink export
The vendor downloads blobs into `/tmp/nim-cache/ngc/hub/models--nim--nvidia--nemotron-transcribe/blobs/...`
then assembles `checkpoint/` as SYMLINKS pointing at those container paths.
If `/tmp/nim-cache` is inside the container (ephemeral), the symlink targets die
with the container. Fix: mount `-v "$HOME/nim-mat/cache:/tmp/nim-cache"` from the
first launch.

### Trap E: transient `error decoding response body`
The nimlib download has **1 attempt** per run (log: `Download failed after 1
attempts. Last exception: error decoding response body`). It aborts the whole
manifest download mid-way. Fix: simply re-run the container — the blob cache
resumes per-file (already-downloaded files are skipped verbatim from cache).
Observed crossing attempts: 29 blobs -> 33 -> 35 -> 37.

---

## 4. The workspace structure (verbatim listing)

The materialized workspace root contains a single `checkpoint/` dir. The export
tree self-contained (de-referenced) holds exactly **37 files**:

```
checkpoint/
  .node.sha256
  SHA256SUMS
  build-report.md
  calibration_record.json
  chat_guard_ids.json
  chat_template.jinja
  checksums.blake3
  config.json
  ctc/head_provenance.json
  ctc/timestamp_head.json
  ctc/timestamp_head.safetensors
  ctc/tokenizer.model
  dflash2/config.json
  dflash2/model.safetensors
  generation_config.json
  hf_quant_config.json
  llm_backbone/config.json
  manifest.json
  manifest.json.before-ctc-bf16-20261023T040012044093Z.bak
  model-00001-of-00004.safetensors
  model-00002-of-00004.safetensors
  model-00003-of-00004.safetensors
  model-00004-of-00004.safetensors
  model.safetensors.index.json
  mtp_draft/config.json
  mtp_draft/generation_config.json
  mtp_draft/model-00001-of-00001.safetensors
  mtp_draft/model.safetensors.index.json
  mtp_draft/mtp_draft_summary.json
  mtp_draft/tokenizer.json
  mtp_draft/tokenizer_config.json
  perception.safetensors
  processor_config.json
  registration.json
  runtime_config.json
  tokenizer.json
  tokenizer_config.json
```

Byte total: 39,220,602,880 (39.2 GB / 36.5 GiB). The four main FP8 shards alone
account for most of it; `dflash2/model.safetensors` is a separate component that
has NO equivalent on the HF repo (see §8).

The vendor's own in-tree `SHA256SUMS` file contains 5 sha256 lines (the 4 model
shards + perception.safetensors). `.node.sha256` carries the same shard hashes.

---

## 5. The SYMLINK footprints — how the export loses files (verbatim)

Materialized `checkpoint/` entries are symlinks into the cache, e.g.:
```
manifest.json -> /tmp/nim-cache/ngc/hub/models--nim--nvidia--nemotron-transcribe/blobs/c20ca7a3102dc5a034d16c32278036d5
runtime_config.json -> /tmp/nim-cache/ngc/hub/models--nim--nvidia--nemotron-transcribe/blobs/640e8e54dedad6a9ce2f63e6ee881be1
```
A naive `cp -aL workspace/checkpoint export/checkpoint` SILENTLY writes nothing
usable on the host because the link targets are container paths (`/tmp/nim-cache/...`)
that don't exist on the host. Result: `export/checkpoint` ends up 20 K, 0 files,
`manifest.json not found`.

Fix (verbatim python that worked): read each symlink, strip the `/tmp/nim-cache/`
prefix, resolve under the host cache root `~/nim-mat/cache`, and copy with
`shutil.copy2(..., follow_symlinks=True)`. Outcome: `copied: 37`, `missing: 0`.

An earlier `tar -chf` attempt printed `File removed before we read it` for every
entry — do NOT use tar to deref; use the prefix-map copy.

---

## 6. pod-side validation gate (the REAL contract) — verbatim

The NIM does NOT require `checkpoint/checksums.blake3`. It requires TWO files in
`checkpoint/` via `nemotron_transcribe.artifact_root.inspect_export`:

```python
def inspect_export(artifact):
    artifact = pathlib.Path(artifact)
    if not artifact.is_dir(): raise ValueError(...)
    if not (artifact / "manifest.json").is_file(): raise ValueError("artifact {a} has no manifest.json")
    if not (artifact / "runtime_config.json").is_file(): raise ValueError("artifact {a} has no runtime_config.json")
    runtime = json_object(artifact / "runtime_config.json").get("runtime", {})
    return Export(path=artifact, decoder_precision=decoder_precision(artifact), profile_name=str(runtime.get("profile_name","")))
```

`decoder_precision()` reads `manifest.json["components"]["decoder"]["precision"]`
and accepts only `("nvfp4","fp8","bf16")`.

The full pod gate (what our export PASSED):
```python
manifest = nimutils.get_model_manifest()    # this PROBES CUDA to pick a profile
profile  = manifest.get_profile()
tags     = profile.tags()                    # name=nemotron-transcribe, model_type=safetensors
assert export.decoder_precision == tags.get('precision')   # fp8 must match
profile.workspace().validate_path(str(workspace))          # blake3 per-file check
```
`validate_path` checks each file against the vendor `model_manifest.yaml`
**blake3** checksums (NOT sha256). On the rebindered tree it raised:
```
Exception: checksum: checksum mismatch for file: checkpoint/manifest.json;
expected: 729acff674e3012ab228ff53de600fcceb92c21b63cd89406df8adf2b19774ad,
observed: 59fbffb76c6f1d83c4d9f87dae07fbf06d327e54cbdaa980969beac773791c40
```
That `729acff6...` value is the blake3 checksum of the *pristine* `manifest.json`
from the vendor FP8 `model_manifest.yaml`. My wrong `rebind` mutated the file, so
validate_path rejected it. Key lesson: validate_path uses **blake3**, not sha256 —
don't cross-compare hash algorithms, and don't mutate vendor-signed files.

Runtime values captured from the working export:
- `manifest.json` -> `components.decoder.precision == "fp8"`
- `runtime_config.json` -> `runtime.profile_name` was the 4090 auto-pick:
  `rtx-pro-6000-sm120-fp8-hr9a-upstream-ctc32k-c800` for the rebindered copy
  (the *pristine* vendor `runtime_config.json` has its own factory profile_name;
  my export's runtime_config was auto-created during download on the 4090).
- profile for H200/H100 (Hopper) = `h100-sm90-fp8-hr9a-upstream-ctc32k-c768`
  (H200_SM90 is `dataclasses.replace(H100_SM90, part="h200-sm90", alias_of=H100)`).

`nimutils.get_model_manifest()` REQUIRES a CUDA device — running it with no GPU
raises `RuntimeError: topology requires 1 CUDA-visible GPUs`. Run the gate test
with `--device /dev/dxg` + WSL driver mounts.

---

## 7. DO NOT MANUALLY REBIND — the launcher rebinds itself the per-start way

This is the crucial lesson that cost a cycle. `artifact_root.rebind()` rewrites
`checkpoint/manifest.json`'s `runtime_config_sha256` and `profile_name` in place
(and the doc says rebind acts "on an export COPY ... the export of record is
never modified"). If you rebind the manifest you break the vendor blake3 chain.

The 4090 boot log proves the launcher auto-creates a per-start overlay and
rebinds WITHOUT touching the export:
```
ARTIFACT_ROOT part=portable-sm89-amd64 export=checkpoint precision=fp8
  profile=portable-sm89-amd64-fp8-hr9a-upstream-ctc32k-portable
  rebound=yes seen=[checkpoint=fp8]
...
model_tag: /tmp/n3nt-artifact-overlay
```

**Ship the pristine tree. The H200 pod will rebind itself to h100-sm90-fp8-... at
boot.** Any manual h100 rebind done host-side is wrong and must be reverted
(§6's checksum mismatch is exactly what my wrong rebind produced and I had to
undo it via `podman unshare cp` of the original blob back into place).

After revert, re-running the §6 gate gave:
```
decoder_precision : fp8
recorded profile   : rtx-pro-6000-sm120-fp8-hr9a-upstream-ctc32k-c800
VALIDATE_PATH      : PASS
```
(pristine factory profile_name restored; the H200 will rebind it at boot.)

---

## 8. Why the PVC's HF repo can NEVER serve this NIM

PVC tree at `/data-volume/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8/` is
the HF public repo (26 files, 33 GB, has `_READY.json` from our hfs3 relay). The
vendor FP8 profile requires 37 files. Overlap = 13.

**HF lacks manifest/runtime_config entirely** (the two the loader actually
reads) plus `dflash2/model.safetensors` (a separate component with NO HF
equivalent at all), `manifest.json.before-ctc-bf16-*.bak`, `calibration_record.json`,
`registration.json`, `processor_config.json`, etc. HF also renames files:
`model-ctc-bf16.safetensors` -> expected `ctc/timestamp_head.safetensors`;
`model-mtp-fp8.safetensors` -> expected `mtp_draft/model-*.safetensors`.

Conclusion: the 33 GB of weights already on the PVC are the same FP8 numbers,
but they can't be re-arranged into a valid NIM workspace. You must ship the 37-file
tree separately.

40 Gi PVC constraint: you cannot hold both HF (33 GB) and workspace (36.5 GiB) at
once. **The workspace REPLACES the HF tree** (it's a subset of the weights plus the
missing NIM-only files). Either switch the model sync source or delete HF from PVC
after the workspace is in. Both trees ~coexist in MinIO.

---

## 9. Resource numbers on the 4090 (Hopper/H200 planning)

From the live boot:
- weights + non-torch: 32.88 GiB
- peak activation: 2.08 GiB
- CUDA graph pool: 0.47 GiB
- KV cache in use: 8.23 GiB (fp8_e4m3 kv cache dtype)
- max_model_len: 73728
- vLLM version: 0.29.0+5013de39.dev (this 1.0.0 NIM, not 0.32 as cookbook README says)
- kv cache_memory suggestion from log: `8176445133` min, `11576400384` to fill
- gpu_memory_utilization default 0.9 (43.19 GiB on 48 GiB card)

These transfer to H200 (141 GB) comfortably — the FP8 tree fits many times over.
Some resources may be tuned via `--kv-cache-memory-bytes`, `--max-num-batched-tokens`,
`--gpu-memory-utilization` (named in README resource flags).

---

## 10. MinIO relay (Al Ain) — workstation can write DIRECTLY (no bastion needed)

The `mc` CLI on the workstation (`/home/linuxbrew/.linuxbrew/bin/mc`) already has
`~/.mc/config.json` with alias **`adeo-oicm-alain`** pointing at
`https://minio-api.adeoaiengine.ecouncil.ae`.

Write probe (executed + cleaned up, working):
```bash
mc cp --insecure /tmp/probe.txt adeo-oicm-alain/oicm-adeo-oicm-models/models/nim-workspace-probe.txt
mc cat --insecure adeo-oicm-alain/oicm-adeo-oicm-models/models/nim-workspace-probe.txt
mc rm --insecure adeo-oicm-alain/oicm-adeo-oicm-models/models/nim-workspace-probe.txt
```

This means: MinIO API is routed/reachable from the workstation across the
internet/private path, and `mc --insecure` (self-signed CA) works. **You do NOT
need to scp to the bastion first** to get a file into that MinIO bucket — `mc cp`
directly works. (hfs3 is only on the bastion for HF->MinIO; we already have the
tree locally.)

Existing bucket layout (top): `oicm-adeo-oicm-models/models/{Cloudflare,CohereLabs,Kimi-K3,PaddlePaddle,Qwen,RadixArk,nvidia,...}`.

---

## 11. The OICM pod wiring (from live pod `j-91e19715-...`, ns adeo)

```yaml
PVC: data-vol-...-model-qphwy  -> 40 Gi longhorn-rwx-crypto-retain (RWX, encrypted)
Mounts:
  /data-volume              <- PVC
  /app/models/base_model    <- same PVC
  /app/download             <- emptyDir
  /app/output               <- emptyDir
  /tmp                      <- emptyDir
  /dev/shm                  <- dshm
  /etc/ssl/certs/ca.crt     <- oi-custom-ca-bundle ConfigMap
```

envFrom: `configmap-91e19715-...-main` + `secrets-...-main`.
Resolved env (from configmap data):


```


INIT_CONTAINER_USE_PVC=False
USE_DATA_VOLUME=True
PVC_PATH=/data-volume
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B   # no -FP8 suffix!
MODEL_DOWNLOAD_PATH=/app/models/base_model
LORA_DOWNLOAD_PATH=/app/models/loras
```

The main container runs my `/app/startup.sh` (UID 10000:10000 guard, read-only
root, /tmp jail) which then `exec /opt/nim/start_server.sh`. My startup.sh gates
on `checkpoint/{manifest,runtime_config}.json` existing under the PVC — which is
why the loop currently exit-70s. After the workspace is on the PVC it will pass
and the vendor code runs the §6 gate against the mounted tree.

GPU pattern matching a stuck pod inspection: reader pod needs tolerations
`tenant=adeo (NoSchedule+NoExecute)`, `target=k8s (both)`, `nvidia.com/gpu
NoSchedule`, nodeSelector `kubernetes.io/hostname: adeo-gpu-02` (same node as the
real pod for PV cache), imagePullPolicy IfNotPresent.

---

## 12. podman `load` is NOT a read operation

Re-loading the 29 GB tar wrote the store to 63 GB (`du -sh
~/.local/share/containers/storage` AFTER = 63G). The load process showed
`rchar/wchar ~= 99.6/99.4 GB` and ~40% CPU for 13 min. The tar holds
**uncompressed tar layers** (`tar -tf`, not `-tzf`), so podman re-reads, digests,
and re-writes ~3x the archive size to materialize blobs + overlay chain. NVMe is
not the bottleneck; digest+decompress CPU and the ~100 GB of intermediate I/O are.
Plan for it; don't assume `load` is cheap.

The NIM layers of interest: layer 68 = `/opt/nim/runtime.py`, layer 48 =
`nemotron_transcribe/` package under dist-packages, layer 71 = second copy of
runtime.py + start_server.sh, layer 77 = `model_manifest.yaml`, layer 76 =
`VERSION` (`1.0.0-build.1`). All uncompressed tar blobs.

---

## 13. Image/env inventory (what's baked)

FROM the OICM Dockerfile (vendored by me), lines ~85-90:
```
NIM_CACHE_PATH=/tmp/nim-cache
NIM_DISABLE_MODEL_DOWNLOAD=true
HF_HUB_OFFLINE=1  (translated only by HF python client, not the Rust nimlib)
```
Entrypoint `/app/startup.sh`, user 10000:10000. `PORTS` set by vendor:
`NIM_HTTP_API_PORT` default used by vendor is 9000; I set 19000 in OICM entry.

For a *materialization* run bypass the OICM startup and force:
```
--entrypoint /opt/nim/start_server.sh
-e NIM_DISABLE_MODEL_DOWNLOAD=false
-e NIM_TAGS_SELECTOR="precision=fp8,concurrency=low"
```

---

## 14. Files of record on disk now (aitdev00)

- `~/nim-mat/workspace/checkpoint/` -> symlink tree (UNSAFE to copy directly; targets are container paths)
- `~/nim-mat/cache/ngc/hub/models--nim--nvidia--nemotron-transcribe/{blobs,snapshots}` -> 40 GB of real blob data
- `~/nim-mat/export/checkpoint/` -> 37 files, 39.2 GB, de-referenced self-contained tree (this is the authoritative artifact)
- `~/nim-mat/nim-workspace-fp8-pristine.tar` -> 39,220,602,880 bytes, sha256 `677d8d6ddf0299c6da3a64f30d958570785e137380ed6763cb6b1c0bf01457ab`, contains `checkpoint/` with 37 files + 5 dirs = 42 tar entries
- `~/nim-mat/materialize.log` -> full vendor download + boot log
- `~/.ngc/nvapi.key` -> NGC personal key (600)
- Exported MinIO path: `adeo-oicm-alain/oicm-adeo-oicm-models/models/nvidia/nemotron-nim-workspace-fp8-1.0.0/nim-workspace-fp8-pristine.tar`

---

## 15. Remaining phases (status at time of writing)

1. ✅ Materialize NIM workspace (37 files, 37 GB) on aitdev00 — DONE
2. ✅ Vendor-gate verify (VALIDATE_PATH: PASS on pristine export) — DONE
3. ✅ Tar + sha256 — DONE
4. ~ Upload to Al Ain MinIO — STARTED (mc cp from workstation -> adeo-oicm-alain/oicm-adeo-oicm-models/models/nvidia/nemotron-nim-workspace-fp8-1.0.0/) — may still be running
5. ☐ Get tree onto the PVC (swap model sync source OR replace PVC contents)
6. ☐ Rebuild OICM image with corrected startup.sh (the checksums.blake3 gate was wrong; real gate is manifest.json + runtime_config.json)
7. ☐ Redeploy on H200 (profile will auto-rebind via artifact_root at boot)
8. ☐ API validate via adapter: `/health`, `/v1/models`, ASR transcription

(End of file — written by Code Agent, 2026-11-17.)
