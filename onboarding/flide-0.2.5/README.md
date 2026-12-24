# Flide 0.2.5 OICM onboarding catalog entry

Registers the generic **Flide 0.2.5** System One inference image in the OICM
model-server catalog:

- image: `openinnovationai/platform/mlops/mlops-serving/flide:0.2.5-cu130-amd64`
  (tenant-relative; OICM prepends its registry host)
- family: `OICM Default` (Flide is not one of the platform's other engine
  families: vLLM, SGLang, TGI, Llama CPP, Ray Serve, text-embeddings-inference,
  OI Serve, Infinity)
- health check: `/health`
- task routes: `Zero-Shot Classification`, `Text Classification`, `Generic` all
  map to `/v1/systemone` (matching the Karpo decision-model catalog precedent)
- metrics: disabled (`ENABLE_METRICS="false"`), because Flide exposes `/health`,
  `/v1/models`, `/v1/systemone`, and `/stats` but no Prometheus `/metrics`
  endpoint; `supported_auto_scaling_metrics` is therefore empty.

## Server arguments

`config.json` exposes only flags Flide actually accepts:

| UI label | Flide flag | Default | Notes |
|---|---|---|---|
| `quantize` | `--quantize` | *(empty)* | `fp8` / `int8`; empty lets `startup.sh` auto-detect stored FP8 (`vllm-sr/d3-turbo-FP8`). Set `fp8` explicitly in deployment `EXTRA_ARGS`. |
| `tp` | `--tp` | `1` | Tensor parallelism; 1 fits `d3-turbo-FP8` (31.9 GB) on one H200. |
| `max-media-mb` | `--max-media-mb` | `64` | Decoded image/video size ceiling. |

`--model` is supplied by `/app/startup.sh` from `$PVC_PATH` (or
`MODEL_DOWNLOAD_FOLDER`), and `--name` comes from OICM's `MODEL_ID`. Do not add
`--model-path` or `--served-model-name`: those are SGLang/vLLM flags and Flide
rejects them. `--host` / `--port` are fixed to `0.0.0.0:8080` by the harness.

`inference_arguments` is empty: Flide requests carry `state` and `questions`
to `/v1/systemone` rather than sampling parameters.

## Files

| File | Purpose |
|---|---|
| `example.env` | Template for credentials and catalog settings (tracked) |
| `.env` | Local credentials + settings (gitignored; create from `example.env`) |
| `config.json` | Server arguments, task base URLs, scaling metrics |
| `README.md` | This file |

## Validate and onboard

```bash
cd onboarding
cp flide-0.2.5/example.env flide-0.2.5/.env
# edit flide-0.2.5/.env with OICM_HOST, AUTH_BASE_URL and admin credentials

# Preview the payload (no request sent)
./onboard.sh --config flide-0.2.5 --dry-run

# Schema check without valid credentials:
#   401 Invalid token => payload schema is valid
#   400 Validation error => fix the named field(s) before onboarding
./onboard.sh --config flide-0.2.5 --dry-run > /tmp/flide-payload.json
curl -sk -X POST "$OICM_HOST/api/v1/model_servers" \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer invalid' \
  -d @/tmp/flide-payload.json

# Publish the catalog entry (after the Harbor tag exists)
./onboard.sh --config flide-0.2.5
```

Onboarding only adds the catalog record; it does not deploy anything. The
catalog entry `flide` / `0.2.5-cu130-amd64` was onboarded successfully on
2026-12-21 (`onboard.sh --config flide-0.2.5`, HTTP 200). The deployment
procedure (1× H200, `MODEL_ID`, `EXTRA_ARGS=--quantize=fp8`, PVC model
prerequisite, smoke checks) lives in
[`../../examples/Flide-podman-0.2.5-cu130-amd64/OICM-H200-LAUNCH.md`](../../examples/Flide-podman-0.2.5-cu130-amd64/OICM-H200-LAUNCH.md).
