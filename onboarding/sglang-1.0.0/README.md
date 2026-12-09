# SGLang 1.0.0 — OICM engine config

Catalog entry for the SGLang **v1.0.0** serving image on CUDA 13.0 (Al Ain,
amd64). One image serves every model; the model arrives at runtime on the OICM
PVC.

| Field | Value |
|-------|-------|
| Name | SGLang |
| Version | `1.0.0-cu130-amd64` |
| Family | `SGLang` |
| Devices | `nvidia` |
| Task Types | Text Generation, Image-Text-to-Text, Text Embedding |
| LoRA | Text Generation |
| Multi-node | `true` |
| Health check | `/health` |
| Startup command | empty (the image entrypoint runs) |

Image (tenant-relative, as OICM pulls it):

```
openinnovationai/platform/mlops/mlops-serving/sglang:1.0.0-cu130-amd64
```

## Onboard

```bash
cd ..
cp sglang-1.0.0/example.env sglang-1.0.0/.env   # then fill in the credentials
./onboard.sh --config sglang-1.0.0 --dry-run
./onboard.sh --config sglang-1.0.0
```

Offboard:

```bash
./offboard.sh --config sglang-1.0.0 --list   # list, delete nothing
./offboard.sh --config sglang-1.0.0          # interactive delete
```

## What changed from the 0.5.23 profile

`config.json` here describes the **1.0.0** flag surface, checked against
`sglang @ 6669378d33` (`v1.0.0-3`), `srt/arg_groups/fields/*.py`. All 60 flags
exist, and every `options` list is copied from the field's own choices. Three
0.5.23 entries had to go:

| 0.5.23 entry | 1.0.0 status | Use instead |
|---|---|---|
| `--enable-ep` | **Removed.** `--ep-size` alone enables expert parallelism. | `ep-size` |
| `--enable-dp-attention` | Never was a 1.0.0 flag; the real knob is different. | `--attn-dp-size` (alias `--attention-data-parallel-size`) |
| `--max-model-len` | Not a 1.0.0 flag (that is vLLM naming). | `--context-length` |

`--sampling-backend` was also dropped: the field is `no_cli=True` in 1.0.0, so
it is internal and cannot be set from the platform.

New 1.0.0 knobs added because they matter for serving:

| Flag | Why |
|---|---|
| `--cuda-graph-max-bs-decode` | 1.0.0 splits prefill and decode graph sizing; this replaces `--cuda-graph-max-bs`. |
| `--disable-prefill-cuda-graph` | Explicit prefill-graph control, same split. |
| `--prefill-decode-interval` / `-min-bs` | Adaptive prefill/decode scheduling. |
| `--page-size` + `--radix-eviction-policy` | Paged prefix matching and eviction choice. |
| `--fp4-gemm-backend` | NVFP4 GEMM selection (`auto` gives `flashinfer_cutedsl` on SM100, `marlin` on SM80-SM90). |
| `--moe-a2a-backend` | MoE all-to-all transport; `none` keeps the standard dispatcher. |
| `--enable-hierarchical-cache` + `hicache-*` | Host-RAM KV tier. `--hicache-size` is **gigabytes per rank**. |
| `--quantization-param-path` | Calibrated FP8 KV scales. Unset scales default to 1.0. |

## Two hard conflicts worth knowing before you fill the form

Both are enforced at startup, so a bad pair is a failed boot, not a silent
downgrade.

1. **`--schedule-policy lpm` with priority scheduling aborts.**
   `validation_hook.py` asserts `schedule_policy in ('fcfs','lof')` whenever
   priority scheduling is enabled. Choose one, not both.

2. **Two-batch overlap needs attention DP.** With `--moe-a2a-backend none`,
   `--enable-two-batch-overlap` raises unless `--attn-dp-size` is set.

`--chunked-prefill-size` must also be divisible by `--page-size`.

## Scope reminder

Onboarding adds the **catalog entry** only. It does not deploy, and it does not
make any engine serve requests. Those still need the model artifacts on the PVC
and a successful pod boot.

`onboard.sh` is idempotent here: it looks up an existing entry by `name` + `tag`
and `PATCH`es it rather than creating a duplicate. Re-running after a wrong
field is therefore safe.

## Verification status

Onboarded to Al Ain OICM on **2026-12-08**. Read back from the platform:

| Field | Value |
|---|---|
| Model server id | `080024fb-ebdc-471c-8c0c-298ad0ddde47` |
| name / tag | `SGLang` / `1.0.0-cu130-amd64` |
| enabled | `true` |
| devices | `nvidia: openinnovationai/platform/mlops/mlops-serving/sglang:1.0.0-cu130-amd64` |
| task_types | Text Generation, Image-Text-to-Text, Text Embedding |
| server_arguments | 60, all unique, `model_path` required |
| tasks_base_url | `/v1`, `/v1`, `/v1/embeddings` |
| startup_command | `null` (image entrypoint runs) |

Offline checks that preceded the POST: every one of the 60 flags exists in the
1.0.0 source, every `options` value matches the source choice list, and a
`POST` with a deliberately invalid token returned `401 Invalid token` rather
than `400 Validation error` — which is what proves the payload schema is
accepted.

Re-running is safe: `onboard.sh` matches on name + tag and `PATCH`es instead of
creating a duplicate.
