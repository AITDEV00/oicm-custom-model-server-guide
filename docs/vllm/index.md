# vLLM images

Production vLLM serving images, each under `examples/vLLM-podman-<ver>-cu129-amd64/`.
Every folder contains three files:

| File | Purpose |
|------|---------|
| `Dockerfile` | Production serving image — installs `vllm[audio]==<ver>`, creates `runner` (uid 10000, gid 0), `USER 10000` |
| `startup.sh` | Hardened entrypoint — volume resolution, model discovery, CUDA forward-compat probe, EXTRA_ARGS normalization |
| `arg_normalizer.py` | Pure-stdlib normalizer that turns OICM `EXTRA_ARGS` into final argv |

## Versions

| Version | Base image | Notes |
|---------|-----------|-------|
| [v0.24.0](v0.24.0.md) | `vllm/vllm-openai:v0.24.0-cu129` | NVFP4 W4A4 models |
| [v0.27.1](v0.27.1.md) | `vllm/vllm-openai:v0.27.1-cu129` | `vllm[audio]` + librosa |
