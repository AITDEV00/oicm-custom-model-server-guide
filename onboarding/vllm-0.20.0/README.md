# vLLM 0.20.0 — OICM engine config

Upstream reference bundle, kept here to prove the shared `onboard.sh` handles a
differently-shaped engine (multi-task, LoRA-enabled, multi-node) with no script
changes.

| Field | Value |
|-------|-------|
| Name | vLLM |
| Version | 0.20.0 |
| Family | `vLLM` |
| Devices | `nvidia` |
| Task Types | Text Generation, Image-Text-to-Text, Text Embedding, Text Ranking, Automatic Speech Recognition |
| Multi-node | `true` |
| Health check | `/health` |

## Onboard

```bash
cd ..
./onboard.sh --config vllm-0.20.0 --dry-run
./onboard.sh --config vllm-0.20.0
```

## Note on the image reference

`example.env` from upstream specifies
`nvidia=openinnovationai/platform/mlops/mlops-serving/vllm:0.20.0-nvidia`,
which is a **relative** image reference. Point it at the full Harbor path for
this cluster before onboarding:

```
nvidia=registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/vllm:0.20.0-nvidia
```

That edit was deliberately left to you rather than silently rewritten, because
whether that tag exists in Al Ain Harbor has not been verified here.

## Differences from the NIM engine

Kept as a contrast so the shared script's flexibility is documented:

- **Family is populated** (`vLLM`), because it is one of the platform's enum
  values — unlike the NIM, which is none of them.
- **Five task types** including ASR, because vLLM genuinely serves chat,
  embeddings, rerank and transcription.
- **`multinode_inference_support=true`** and LoRA configuration present.
- **`config.json` is 38 KB** with 42 server arguments; the NIM's has 12.
- **Authentication is identical** — the shared script handles both.
