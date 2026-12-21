# OICM Model Server Onboarding (generic, multi-engine)

Registers inference engines on the OICM platform via
`POST /api/v1/model_servers`, giving each image a catalog entry with declared
task types (e.g. **Automatic Speech Recognition**, Text Generation).

One copy of `onboard.sh` / `offboard.sh` serves **any number of engines**.
Each engine is a subfolder holding only its own configuration:

```
onboarding/                         # this folder (inside oicm-custom-model-server-guide)
├── onboard.sh                      # shared — never edit per engine
├── offboard.sh                     # shared
├── .gitignore                      # excludes every */.env
├── nim-nemotron-transcribe-1.0.0/  # one engine
│   ├── example.env                 #   template (tracked)
│   ├── .env                        #   your credentials (IGNORED)
│   ├── config.json                 #   server_arguments, inference_arguments, tasks_base_url
│   └── README.md                   #   engine-specific notes
└── vllm-0.20.0/                    # another engine, same layout
    ├── example.env
    ├── config.json
    └── README.md
```

## Usage

```bash
./onboard.sh --list                                  # which engines exist
./onboard.sh --config <engine> --dry-run             # preview the payload
./onboard.sh --config <engine>                       # prompts, then POSTs
./offboard.sh --config <engine> --list               # list servers, delete nothing
./offboard.sh --config <engine>                      # interactive delete
```

Adding an engine is just:

```bash
mkdir my-engine && cd my-engine
cp ../some-engine/example.env .           # then fill in the values
cp ../some-engine/config.json .
cp example.env .env                        # your credentials (gitignored)
cd .. && ./onboard.sh --config my-engine --dry-run
```

Nothing in the shared scripts is engine-specific, so no script edit is needed.

### Invocation modes

| Mode | Behaviour |
|---|---|
| `./onboard.sh --config X` | Explicit engine selection. **Preferred.** |
| `cd X && ../onboard.sh` | Legacy/self-contained: the working directory is used if it holds a `.env` or `example.env`. |
| `./onboard.sh` (no config) | **Refuses** and lists engines — silently onboarding the wrong engine is worse than an error. |

A relative `--config` resolves against this folder, so it works from anywhere:

```bash
/home/jyao/ADEO/mlops/oicm-custom-model-server-guide/onboarding/onboard.sh --config vllm-0.20.0 --dry-run
```

## Requirements

`bash` 3.2+, `curl`, `jq`, `uuidgen`. All present on this workstation.

## How the payload is built

`onboard.sh` sources `<engine>/.env`, then merges `<engine>/config.json`:

```
POST {OICM_HOST}/api/v1/model_servers      Authorization: Bearer <token>
  id, name, tag, family,
  devices: {device: "registry/…/image:tag"},   ← a DICT, not a list
  task_types: [...],                            ← exact platform enum strings
  server_arguments: [...],                      ← engine CLI flags
  inference_arguments: [{inference_task, arguments[]}],
  tasks_base_url: [{inference_task, base_url}],
  health_check_endpoint, enable_metrics, enabled,
  supported_auto_scaling_metrics, lora_config, lora_modules_separator,
  supported_tasks_with_lora_adapters, supported_models_architectures,
  multinode_inference_support, startup_command
```

Authentication uses the **`admin`** realm
(`{AUTH_BASE_URL}/realms/admin/protocol/openid-connect/token`, `client_id=admin`).
That is what the upstream bundle does and it is preserved unchanged.

## Validating a payload before onboarding

Cheapest check — post it with a deliberately invalid token:

```bash
curl -sk -X POST "$OICM_HOST/api/v1/model_servers" \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer invalid' \
  -d @payload.json
```

- **400** `{"message":"Validation error","errors":[…]}` → a real schema problem.
  `errors[].loc` names the exact field and path, e.g.
  `["inference_arguments",0,"arguments",2,"required"]`.
- **401** `Invalid token` → **schema is valid**; only auth is missing.

This is how the NIM bundle was validated. It caught a genuine bug: an invented
`"optional": true` on an inference argument, where the API requires
`"required": false`.

## Onboarding is not deploying

`POST /api/v1/model_servers` adds the **catalog entry** — the record that makes
an image selectable with given task types. A running deployment is a different
object (`POST /api/v1/workspaces/{ws}/deployments`, `deployment_type:
"Custom Docker Image"`), created when someone deploys.

Neither step makes an engine able to serve actual requests: that still needs the
engine's model artifacts on the PVC and a successful pod boot. Onboarding alone
changes no running workload.

## Engines in this folder

| Engine | Task types | Notes |
|---|---|---|
| `nim-nemotron-transcribe-1.0.0` | Automatic Speech Recognition | NVIDIA NIM vendor image. Needs a materialized NIM workspace on the PVC. No GPU boot yet — resources unmeasured. |
| `sglang-0.5.23` | Text Generation, Image-Text-to-Text, Text Embedding | SGLang v0.5.23 cu130 amd64 Al Ain image; LoRA on Text Generation. |
| `sglang-1.0.0` | Text Generation, Image-Text-to-Text, Text Embedding | SGLang v1.0.0 cu130 amd64 Al Ain image; 1.0.0 flag surface (60 args). LoRA on Text Generation. Onboarded 2026-12-08. |
| `vllm-0.20.0` | Text Generation, Image-Text-to-Text, Text Embedding, Text Ranking, Automatic Speech Recognition | Upstream reference bundle, used here to prove the shared script handles a differently-shaped engine. |
| `vllm-qwen4` | Text Generation, Image-Text-to-Text, Text Embedding, Text Ranking | Al Ain vLLM Qwen4 cu132 amd64 image; 54 flags verified against the image; 436 architectures; onboarded 2026-12-18. |
| `karpo-decision-31b-h200` | Zero-Shot Classification, Text Classification, Generic (all -> `/v1/systemone`) | Native + baked BatchRunner Karpo Decision 31B FP8 H200 image (`31b-fp8-cu130-amd64-batch`); OICM Default family; onboarded 2026-12-18 (`cf0c1bf4-db38-46f6-869b-c7bb6f338237`), replacing prior entries. `Zero-Shot Classification` is accepted by the model-server API even though the `/api/v1/model_servers/tasks` helper omits it. |

## Provenance

`onboard.sh` and `offboard.sh` originate from the upstream `vllm-0.20.0.zip`
bundle. The changes here are additive
only:

- `--config`/`-c` engine selection, with a refusal when ambiguous
- `--list` / `--engines` engine discovery
- `config.json` resolved from the **engine** folder rather than the script folder
- fuller `--help`, and a clear hint when `.env` is missing

The payload construction, authentication, and deletion logic are untouched.
