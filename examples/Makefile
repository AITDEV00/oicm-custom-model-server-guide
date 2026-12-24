SHELL :=/bin/bash

.DEFAULT_GOAL=help

help: # Show this help
	@egrep -h '\s#\s' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?# "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'


build-vllm: # Build custom model server image for vLLM
	@docker build --platform=linux/amd64 -t oicm/vllm:0.19.0 -f vLLM/Dockerfile vLLM

build-vllm-podman-0.22.0: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.22.0 -t oicm/vllm:0.22.0 -f vLLM-podman-0.22.0-cu129-amd64/Dockerfile vLLM-podman-0.22.0-cu129-amd64
	@podman tag oicm/vllm:0.22.0 localhost/oicm/vllm:0.22.0-cu129

build-vllm-podman-0.23.0: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.23.0 -t oicm/vllm:0.23.0 -f vLLM-podman-0.23.0-cu129-amd64/Dockerfile vLLM-podman-0.23.0-cu129-amd64
	@podman tag oicm/vllm:0.23.0 localhost/oicm/vllm:0.23.0-cu129

build-vllm-podman-0.24.0: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.24.0 -t oicm/vllm:0.24.0 -f vLLM-podman-0.24.0-cu129-amd64/Dockerfile vLLM-podman-0.24.0-cu129-amd64
	@podman tag oicm/vllm:0.24.0 localhost/oicm/vllm:0.24.0-cu129

build-vllm-podman-0.25.0: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.25.0 -t oicm/vllm:0.25.0 -f vLLM-podman-0.25.0-cu129-amd64/Dockerfile vLLM-podman-0.25.0-cu129-amd64
	@podman tag oicm/vllm:0.25.0 localhost/oicm/vllm:0.25.0-cu129

build-vllm-podman-0.25.1: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.25.1 -t oicm/vllm:0.25.1 -f vLLM-podman-0.25.1-cu129-amd64/Dockerfile vLLM-podman-0.25.1-cu129-amd64
	@podman tag oicm/vllm:0.25.1 localhost/oicm/vllm:0.25.1-cu129

build-vllm-podman-0.27.1: ## Build custom model server image for vLLM using Podman (vllm[audio] + librosa)
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.27.1 -t oicm/vllm:0.27.1 -f vLLM-podman-0.27.1-cu129-amd64/Dockerfile vLLM-podman-0.27.1-cu129-amd64
	@podman tag oicm/vllm:0.27.1 localhost/oicm/vllm:0.27.1-cu129

build-vllm-podman-minimaxm3: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 -t oicm/vllm:minimaxm3-cu129-amd64 -f vLLM-podman-minimaxm3-cu129-amd64/Dockerfile vLLM-podman-minimaxm3-cu129-amd64
	@podman tag oicm/vllm:minimaxm3-cu129-amd64 localhost/oicm/vllm:minimaxm3-cu129-amd64

build-vllm-podman-nightly: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 -t oicm/vllm:nightly-cu129-amd64 -f vLLM-podman-nightly-cu129-amd64/Dockerfile vLLM-podman-nightly-cu129-amd64
	@podman tag oicm/vllm:nightly-cu129-amd64 localhost/oicm/vllm:nightly-cu129-amd64


# save-vllm-podman: # Save vLLM Podman image to tar file for transfer
# 	@podman save -o vllm-0.22.0-cu129.tar localhost/oicm/vllm:0.22.0-cu129

# transfer-vllm-podman-0.22.0: # Transfer vLLM Podman image tar to remote server
# 	@rsync -vP --append-verify -e "ssh -c aes128-gcm@openssh.com" vllm-0.22.0-cu129.tar adeo@10.34.104.99:/home/adeo/vllm

build-sglang: # Build custom model server image for SGLang
	@docker build --platform=linux/amd64 -t oicm/sglang:0.5.9-cu129 -f sglang/Dockerfile SGLang

build-sglang-podman-0.5.14: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.14-cu129-amd64 -f SGLang-podman-v0.5.14-cu129-amd64/Dockerfile SGLang-podman-v0.5.14-cu129-amd64
	@podman tag oicm/sglang:0.5.14-cu129-amd64 localhost/oicm/sglang:0.5.14-cu129-amd64

build-sglang-podman-0.5.15: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.15.post1-cu129-amd64 -f SGLang-podman-v0.5.15-cu129-amd64/Dockerfile SGLang-podman-v0.5.15-cu129-amd64
	@podman tag oicm/sglang:0.5.15.post1-cu129-amd64 localhost/oicm/sglang:0.5.15.post1-cu129-amd64

build-sglang-podman-0.5.16: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.16-cu129-amd64 -f SGLang-podman-v0.5.16-cu129-amd64/Dockerfile SGLang-podman-v0.5.16-cu129-amd64
	@podman tag oicm/sglang:0.5.16-cu129-amd64 localhost/oicm/sglang:0.5.16-cu129-amd64

build-sglang-podman-0.5.17: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.17-cu129-amd64 -f SGLang-podman-v0.5.17-cu129-amd64/Dockerfile SGLang-podman-v0.5.17-cu129-amd64
	@podman tag oicm/sglang:0.5.17-cu129-amd64 localhost/oicm/sglang:0.5.17-cu129-amd64

build-sglang-podman-0.5.18: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.18-cu129-amd64 -f SGLang-podman-v0.5.18-cu129-amd64/Dockerfile SGLang-podman-v0.5.18-cu129-amd64
	@podman tag oicm/sglang:0.5.18-cu129-amd64 localhost/oicm/sglang:0.5.18-cu129-amd64

build-sglang-podman-0.5.19: # Build custom model server image for SGLang using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.19-cu129-amd64 -f SGLang-podman-v0.5.19-cu129-amd64/Dockerfile SGLang-podman-v0.5.19-cu129-amd64
	@podman tag oicm/sglang:0.5.19-cu129-amd64 localhost/oicm/sglang:0.5.19-cu129-amd64

build-sglang-podman-0.5.19-cu130: # Build custom model server image for SGLang using Podman (CUDA 13.0 base, R580-era compat libs)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.19-cu130-amd64 -f SGLang-podman-v0.5.19-cu130-amd64/Dockerfile SGLang-podman-v0.5.19-cu130-amd64
	@podman tag oicm/sglang:0.5.19-cu130-amd64 localhost/oicm/sglang:0.5.19-cu130-amd64

build-sglang-podman-v0.5.19-glm53-dcp: # Build GLM-5.x DSA/DCP image (v0.5.19-cu130 + only PR #31821, frozen patch)
	@podman build --platform=linux/amd64 -t oicm/sglang:v0.5.19-cu130-glm53-dcp-f1eb59f54f-amd64 -f SGLang-podman-v0.5.19-cu130-amd64-glm53-dcp/Dockerfile SGLang-podman-v0.5.19-cu130-amd64-glm53-dcp
	@podman tag oicm/sglang:v0.5.19-cu130-glm53-dcp-f1eb59f54f-amd64 localhost/oicm/sglang:v0.5.19-cu130-glm53-dcp-f1eb59f54f-amd64

build-sglang-podman-v0.5.19-kimi-k3: # Build Kimi-K3 kv-free fix image (v0.5.19-cu130 + only PR #38982, frozen patch)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.19-cu130-amd64-kimi-k3 -f SGLang-podman-v0.5.19-cu130-amd64-kimi-k3/Dockerfile SGLang-podman-v0.5.19-cu130-amd64-kimi-k3
	@podman tag oicm/sglang:0.5.19-cu130-amd64-kimi-k3 localhost/oicm/sglang:0.5.19-cu130-amd64-kimi-k3

build-sglang-podman-glm-5.3-flash: # Build custom model server image for SGLang (GLM-5.3-Flash) using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:glm-5.3-flash-cu129-amd64 -f SGLang-podman-glm-5.3-flash-cu129-amd64/Dockerfile SGLang-podman-glm-5.3-flash-cu129-amd64
	@podman tag oicm/sglang:glm-5.3-flash-cu129-amd64 localhost/oicm/sglang:glm-5.3-flash-cu129-amd64

build-sglang-podman-qwen38flashnext: # Build custom model server image for SGLang (Qwen3.8-FlashNext) using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:qwen38flashnext-cu129-amd64 -f SGLang-podman-qwen38flashnext-cu129-amd64/Dockerfile SGLang-podman-qwen38flashnext-cu129-amd64
	@podman tag oicm/sglang:qwen38flashnext-cu129-amd64 localhost/oicm/sglang:qwen38flashnext-cu129-amd64

build-sglang-podman-dev-dsv41: # Build SGLang dev-dsv41 image (DeepSeek V4.1, cu130, lmsysorg/sglang:dev-dsv41 base)
	@podman build --platform=linux/amd64 -t oicm/sglang:dev-dsv41-cu130-amd64 -f SGLang-podman-dev-dsv41-cu130-amd64/Dockerfile SGLang-podman-dev-dsv41-cu130-amd64
	@podman tag oicm/sglang:dev-dsv41-cu130-amd64 localhost/oicm/sglang:dev-dsv41-cu130-amd64

build-sglang-podman-0.5.21-cu130: # Build custom model server image for SGLang v0.5.21 (CUDA 13.0 base, quiet startup harness)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.21-cu130-amd64 -f SGLang-podman-v0.5.21-cu130-amd64/Dockerfile SGLang-podman-v0.5.21-cu130-amd64
	@podman tag oicm/sglang:0.5.21-cu130-amd64 localhost/oicm/sglang:0.5.21-cu130-amd64

push-sglang-podman-0.5.21-cu130: # Tag + push SGLang v0.5.21 cu130 image to Al Ain Harbor
	@podman tag localhost/oicm/sglang:0.5.21-cu130-amd64 registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.21-cu130-amd64
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.21-cu130-amd64

# Pre-staged for the v0.5.22 release (harness is version-agnostic; only the
# upstream base tag in the Dockerfile's FROM line moves). If lmsysorg has not
# published v0.5.22-cu130 yet, the build will fail at the FROM pull -- adjust
# that single line, nothing else, once the tag exists.
build-sglang-podman-0.5.22-cu130: # Build custom model server image for SGLang v0.5.22 (CUDA 13.0 base, quiet startup harness)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.22-cu130-amd64 -f SGLang-podman-v0.5.22-cu130-amd64/Dockerfile SGLang-podman-v0.5.22-cu130-amd64
	@podman tag oicm/sglang:0.5.22-cu130-amd64 localhost/oicm/sglang:0.5.22-cu130-amd64

push-sglang-podman-0.5.22-cu130: # Tag + push SGLang v0.5.22 cu130 image to Al Ain Harbor
	@podman tag localhost/oicm/sglang:0.5.22-cu130-amd64 registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.22-cu130-amd64
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.22-cu130-amd64

build-sglang-podman-0.5.23-cu130: # Build custom model server image for SGLang v0.5.23 (CUDA 13.0 base, quiet startup harness)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.23-cu130-amd64 -f SGLang-podman-v0.5.23-cu130-amd64/Dockerfile SGLang-podman-v0.5.23-cu130-amd64
	@podman tag oicm/sglang:0.5.23-cu130-amd64 localhost/oicm/sglang:0.5.23-cu130-amd64

# SGLang v1.0.0 (first 1.x release). Same harness as v0.5.23, but the base is
# lmsysorg/sglang:v1.0.0-cu130 and startup.sh launches through `sglang serve
# --model-type=<llm|diffusion>`. See the example's README.md for the verified
# flag/env table and the base-tag choice (-cu130 vs -cu130-runtime).
build-sglang-podman-1.0.0-cu130: # Build custom model server image for SGLang v1.0.0 (CUDA 13.0 base, sglang serve harness)
	@podman build --platform=linux/amd64 -t oicm/sglang:1.0.0-cu130-amd64 -f SGLang-podman-v1.0.0-cu130-amd64/Dockerfile SGLang-podman-v1.0.0-cu130-amd64
	@podman tag oicm/sglang:1.0.0-cu130-amd64 localhost/oicm/sglang:1.0.0-cu130-amd64

# --- SGLang v1.0.0 delivery to Al Ain Harbor --------------------------------
#
# Two routes. Use `deliver-` for a real publication; `push-` only when the
# layers are already in Harbor or the image is small enough to tolerate the
# direct path.
#
# deliver- : MinIO relay. The image is 39.5 GB on disk, but every byte except
#   the two harness files comes from the pinned upstream base. The relay works
#   on an OCI directory, keeps it on the node as a blob cache, and moves only
#   blobs S3 does not already hold, so a harness-only rebuild re-delivers in
#   minutes instead of hours.
#   Requires: mc alias (adeo-oicm-alain), the Al Ain kubeconfig, a storage
#   node with ~55 GB free, and REG_USER/REG_PASS in the environment.
#
# push- : direct `podman push` from this workstation. Measured ~2.2 MB/s with
#   0% layer dedupe, so it re-uploads the whole 39.5 GB uncompressed. It is
#   kept because it is the simplest recovery path when the relay is unavailable.
#
# Harbor target: registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/
#   mlops/mlops-serving/sglang:1.0.0-cu130-amd64
#
SGLANG_100_IMAGE := localhost/oicm/sglang:1.0.0-cu130-amd64
SGLANG_100_REPO  := openinnovationai/platform/mlops/mlops-serving/sglang
SGLANG_100_TAG   := 1.0.0-cu130-amd64
SGLANG_100_DIR   := SGLang-podman-v1.0.0-cu130-amd64

# First publication goes through the MinIO relay, never a direct push.
deliver-sglang-podman-1.0.0-cu130: # Ship SGLang v1.0.0 image to Al Ain Harbor via MinIO relay (idempotent, resumable)
	@$(SGLANG_100_DIR)/deliver-image.sh \
		$(SGLANG_100_IMAGE) $(SGLANG_100_REPO) $(SGLANG_100_TAG)

# Recovery path only. Re-uploads every layer uncompressed (~5 h cold).
push-sglang-podman-1.0.0-cu130: # Direct podman push of SGLang v1.0.0 (slow, no dedupe; prefer deliver-)
	@podman tag $(SGLANG_100_IMAGE) registry.adeoaiengine.ecouncil.ae/$(SGLANG_100_REPO):$(SGLANG_100_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(SGLANG_100_REPO):$(SGLANG_100_TAG)

# Read-only: compares the registry manifest against the LOCAL image digests.
# No hardcoded digests, so it works for any tag. --check-blobs hashes all
# layers and reads the whole image back from the registry.
verify-sglang-podman-1.0.0-cu130-harbor: # Read-only Harbor check: manifest and layer digests vs the local image
	@$(SGLANG_100_DIR)/verify-harbor.py --insecure-registry \
		--image $(SGLANG_100_IMAGE) --repo $(SGLANG_100_REPO) --tag $(SGLANG_100_TAG) $(ARGS)

# Offline smoke test: no GPU, no model, no registry. Confirms the image boots
# the harness, resolves the base version, and that `sglang serve` parses both
# backends' flags. The CUDA probe is expected to fail on a GPU-less host; that
# branch is what the test asserts on.
verify-sglang-podman-1.0.0-cu130: # Offline check: image version + sglang serve flag surface
	@echo '--- image sglang version ---'
	@podman run --rm --entrypoint python3 oicm/sglang:1.0.0-cu130-amd64 -c "import sglang; print(sglang.__version__)"
	@echo '--- sglang serve accepts --model-type (llm) ---'
	@podman run --rm -e HOME=/tmp --entrypoint sglang oicm/sglang:1.0.0-cu130-amd64 serve --model-type llm --help >/dev/null && echo '  ok: llm help'
	@echo '--- sglang serve accepts --model-type (diffusion) ---'
	@podman run --rm -e HOME=/tmp --entrypoint sglang oicm/sglang:1.0.0-cu130-amd64 serve --model-type diffusion --help >/dev/null && echo '  ok: diffusion help'
	@echo '--- harness syntax (no GPU path) ---'
	@podman run --rm --entrypoint bash oicm/sglang:1.0.0-cu130-amd64 -n /app/startup.sh && echo '  ok: bash -n'

# --- Flide 0.2.5 (generic System One engine, CUDA 13.0, H200) -----------------
#
# Generic Flide 0.2.5 image: weights stay on the OICM PVC, startup.sh discovers
# the checkpoint, maps MODEL_ID -> --name, pins caches to /tmp, and auto-detects
# stored compressed-tensors FP8 (needed for vllm-sr/d3-turbo-FP8 on Flide 0.2.5).
#
# Harbor target: registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/
#   mlops/mlops-serving/flide:0.2.5-cu130-amd64
FLIDE_DIR   := Flide-podman-0.2.5-cu130-amd64
FLIDE_TAG   := 0.2.5-cu130-amd64
FLIDE_IMAGE := localhost/oicm/flide:$(FLIDE_TAG)
FLIDE_REPO  := openinnovationai/platform/mlops/mlops-serving/flide

.PHONY: build-flide-podman-0.2.5-cu130 verify-flide-podman-0.2.5-cu130 \
	deliver-flide-podman-0.2.5-cu130 push-flide-podman-0.2.5-cu130 \
	verify-flide-podman-0.2.5-cu130-harbor

build-flide-podman-0.2.5-cu130: # Build OICM Flide 0.2.5 image (CUDA 13.0, amd64; layer-cache friendly)
	@podman build --pull=missing --platform=linux/amd64 -t oicm/flide:$(FLIDE_TAG) -f $(FLIDE_DIR)/Dockerfile $(FLIDE_DIR)
	@podman tag oicm/flide:$(FLIDE_TAG) $(FLIDE_IMAGE)

verify-flide-podman-0.2.5-cu130: # Offline check: versions/imports, flide serve flags, harness syntax, OICM contract
	@echo '--- image versions/imports ---'
	@podman run --rm --entrypoint python3 $(FLIDE_IMAGE) -c "from importlib.metadata import version; import flide, torch, torchvision, transformers; print('flide', version('flide')); print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('transformers', transformers.__version__)"
	@echo '--- pip check ---'
	@podman run --rm --entrypoint python3 $(FLIDE_IMAGE) -m pip check
	@echo '--- flide serve help ---'
	@podman run --rm --entrypoint flide $(FLIDE_IMAGE) serve --help >/dev/null && echo '  ok: flide serve --help'
	@echo '--- harness syntax ---'
	@podman run --rm --entrypoint bash $(FLIDE_IMAGE) -n /app/startup.sh && echo '  ok: bash -n'
	@echo '--- arg normalizer ---'
	@podman run --rm --entrypoint bash $(FLIDE_IMAGE) -c "EXTRA_ARGS='--quantize fp8 --tp 1' python3 -m arg_normalizer --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert \"--quantize=fp8\" in d[\"tokens\"] and \"--tp=1\" in d[\"tokens\"], d; print(\"  ok: normalizer\")'"
	@echo '--- startup dry-run (FP8 auto-detect, MODEL_ID, fixed port) ---'
	@podman run --rm --entrypoint bash $(FLIDE_IMAGE) -c 'mkdir -p /tmp/model; printf "%s" "{\"quantization_config\":{\"quant_method\":\"compressed-tensors\",\"format\":\"float-quantized\",\"config_groups\":{\"g\":{\"weights\":{\"num_bits\":8}}}}}" > /tmp/model/config.json; PVC_PATH=/tmp MODEL_ID=test/model FLIDE_SKIP_GPU_CHECK=1 FLIDE_DRY_RUN=1 /app/startup.sh | tee /tmp/startup.out; grep -q -- "--quantize=fp8" /tmp/startup.out && grep -q -- "--name=test/model" /tmp/startup.out && grep -q -- "--port=8080" /tmp/startup.out && echo "  ok: startup dry-run"'
	@echo '--- image contract ---'
	@img_user=$$(podman image inspect --format '{{.Config.User}}' $(FLIDE_IMAGE)); \
	 img_ports=$$(podman image inspect --format '{{json .Config.ExposedPorts}}' $(FLIDE_IMAGE)); \
	 img_entry=$$(podman image inspect --format '{{json .Config.Entrypoint}}' $(FLIDE_IMAGE)); \
	 test "$$img_user" = "10000" || { echo "FAIL: User=$$img_user (want 10000)"; exit 1; }; \
	 echo "$$img_ports" | grep -q '8080/tcp' || { echo "FAIL: ExposedPorts=$$img_ports"; exit 1; }; \
	 echo "$$img_entry" | grep -q '/app/startup.sh' || { echo "FAIL: Entrypoint=$$img_entry"; exit 1; }; \
	 echo "  ok: User=10000 ExposedPorts=8080/tcp Entrypoint=/app/startup.sh"

deliver-flide-podman-0.2.5-cu130: # Ship Flide image to Al Ain Harbor via MinIO relay (idempotent, resumable)
	@$(FLIDE_DIR)/deliver-image.sh $(FLIDE_IMAGE) $(FLIDE_REPO) $(FLIDE_TAG)

push-flide-podman-0.2.5-cu130: # Direct podman push fallback (slow, no layer dedupe; prefer deliver-)
	@podman tag $(FLIDE_IMAGE) registry.adeoaiengine.ecouncil.ae/$(FLIDE_REPO):$(FLIDE_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(FLIDE_REPO):$(FLIDE_TAG)

verify-flide-podman-0.2.5-cu130-harbor: # Read-only Harbor check: manifest and layer diff_ids vs the local image
	@$(FLIDE_DIR)/verify-harbor.py --insecure-registry \
		--image $(FLIDE_IMAGE) --repo $(FLIDE_REPO) --tag $(FLIDE_TAG) $(ARGS)

# --- SGLang GLM-5.4 (CUDA 13.4 day-0 image, B300 / Blackwell Ultra) -----------
#
# OICM wrapper over lmsysorg/sglang:glm-5.4 (pinned by amd64 digest). Weights
# stay on the OICM PVC; startup.sh discovers the checkpoint, pins caches to
# /tmp, maps MODEL_ID -> --served-model-name, and launches `sglang serve`.
#
# Harbor target: registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/
#   mlops/mlops-serving/sglang:glm-5.4-cu134-amd64
SGLANG_GLM54_DIR   := SGLang-podman-glm-5.4-cu134-amd64
SGLANG_GLM54_TAG   := glm-5.4-cu134-amd64
SGLANG_GLM54_IMAGE := localhost/oicm/sglang:$(SGLANG_GLM54_TAG)
SGLANG_GLM54_REPO  := openinnovationai/platform/mlops/mlops-serving/sglang

.PHONY: build-sglang-podman-glm-5.4 verify-sglang-podman-glm-5.4 \
	deliver-sglang-podman-glm-5.4 push-sglang-podman-glm-5.4 \
	verify-sglang-podman-glm-5.4-harbor

build-sglang-podman-glm-5.4: # Build OICM SGLang GLM-5.4 image (CUDA 13.4, amd64; digest-pinned base)
	@podman build --pull=missing --platform=linux/amd64 -t oicm/sglang:$(SGLANG_GLM54_TAG) -f $(SGLANG_GLM54_DIR)/Dockerfile $(SGLANG_GLM54_DIR)
	@podman tag oicm/sglang:$(SGLANG_GLM54_TAG) $(SGLANG_GLM54_IMAGE)

verify-sglang-podman-glm-5.4: # Offline check: sglang version/flags, harness syntax, arg normalizer, OICM contract
	@echo '--- image sglang version ---'
	@podman run --rm --entrypoint python3 $(SGLANG_GLM54_IMAGE) -c "import sglang; print(sglang.__version__)"
	@echo '--- GLM-5.4 parser gate (flags, choices, GLM Loop model classes) ---'
	@podman run --rm --entrypoint python3 $(SGLANG_GLM54_IMAGE) /app/glm54_flags_check.py
	@echo '--- sglang serve dispatch (--model-type llm --dry-run) ---'
	@podman run --rm -e HOME=/tmp --entrypoint sglang $(SGLANG_GLM54_IMAGE) serve --model-type llm --dry-run --model-path /tmp 2>/dev/null | grep -q -- 'sglang serve --model-type llm' && echo '  ok: serve dispatch'
	@echo '--- harness syntax ---'
	@podman run --rm --entrypoint bash $(SGLANG_GLM54_IMAGE) -n /app/startup.sh && echo '  ok: bash -n'
	@echo '--- arg normalizer ---'
	@podman run --rm --entrypoint bash $(SGLANG_GLM54_IMAGE) -c "EXTRA_ARGS='--tp-size 4 --mem-fraction-static 0.88' python3 -m arg_normalizer --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert \"--tp-size=4\" in d[\"tokens\"] and \"--mem-fraction-static=0.88\" in d[\"tokens\"], d; print(\"  ok: normalizer\")'"
	@echo '--- image contract ---'
	@img_user=$$(podman image inspect --format '{{.Config.User}}' $(SGLANG_GLM54_IMAGE)); \
	 img_ports=$$(podman image inspect --format '{{json .Config.ExposedPorts}}' $(SGLANG_GLM54_IMAGE)); \
	 img_entry=$$(podman image inspect --format '{{json .Config.Entrypoint}}' $(SGLANG_GLM54_IMAGE)); \
	 test "$$img_user" = "10000" || { echo "FAIL: User=$$img_user (want 10000)"; exit 1; }; \
	 echo "$$img_ports" | grep -q '8080/tcp' || { echo "FAIL: ExposedPorts=$$img_ports"; exit 1; }; \
	 echo "$$img_entry" | grep -q '/app/startup.sh' || { echo "FAIL: Entrypoint=$$img_entry"; exit 1; }; \
	 echo "  ok: User=10000 ExposedPorts=8080/tcp Entrypoint=/app/startup.sh"

deliver-sglang-podman-glm-5.4: # Ship SGLang GLM-5.4 image to Al Ain Harbor via MinIO relay (idempotent, resumable)
	@$(SGLANG_GLM54_DIR)/deliver-image.sh $(SGLANG_GLM54_IMAGE) $(SGLANG_GLM54_REPO) $(SGLANG_GLM54_TAG)

push-sglang-podman-glm-5.4: # Direct podman push fallback (slow, no layer dedupe; prefer deliver-)
	@podman tag $(SGLANG_GLM54_IMAGE) registry.adeoaiengine.ecouncil.ae/$(SGLANG_GLM54_REPO):$(SGLANG_GLM54_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(SGLANG_GLM54_REPO):$(SGLANG_GLM54_TAG)

verify-sglang-podman-glm-5.4-harbor: # Read-only Harbor check: manifest and layer diff_ids vs the local image
	@$(SGLANG_GLM54_DIR)/verify-harbor.py --insecure-registry \
		--image $(SGLANG_GLM54_IMAGE) --repo $(SGLANG_GLM54_REPO) --tag $(SGLANG_GLM54_TAG) $(ARGS)

# --- ds41h R12.1 (native C++/CUDA FPR engine, DeepSeek-V4.1-Flash) ------------
#
# NOT an SGLang release and NOT stock vLLM: ds41h runs vLLM 0.32.0 only as its
# HTTP/API layer and replaces the scheduler and executor with native C++/CUDA.
# All building goes through the incremental buildctl backend in
# $(DS41H_DIR)/build-system: persistent build root, content-addressed cache,
# pinned dependency images, minimal OCI assembly, exact-variant verification.
# Nothing needs a GPU: compilation targets SM90a with CUDA_VISIBLE_DEVICES=.
#
# The engine commit is resolved from the actual intended checkout (not the old
# upstream pin): set DS41H_ENGINE_REPO to the fork and DS41H_ENGINE_REF to a
# commit, or let it default to that checkout's HEAD.
DS41H_DIR        ?= ds41h-podman-r12-cu130-amd64
DS41H_BUILDCTL   := $(DS41H_DIR)/build-system/buildctl
DS41H_ENGINE_REPO ?= $(HOME)/ADEO/llm/ds41h
DS41H_ENGINE_REF ?= $(shell git -C $(DS41H_ENGINE_REPO) rev-parse HEAD 2>/dev/null)
DS41H_BUILD_ROOT ?= $(HOME)/ds41h-build
DS41H_JOBS       ?= 0
DS41H_REGISTRY   ?= registry.adeoaiengine.ecouncil.ae
DS41H_REPO       ?= openinnovationai/platform/mlops/mlops-serving/ds41h
DS41H_TAG        ?= r12.1-final-h200x4-cu130-$(shell date +%Y%m%d)-$(shell git -C $(DS41H_ENGINE_REPO) rev-parse --short=7 HEAD 2>/dev/null)
DS41H_IMAGE      ?= localhost/oicm/ds41h:$(DS41H_TAG)
# A clean release never reuses the canonical incremental root: it gets its own
# per-tag root, so it starts with an empty CAS/ccache and no binary seeding.
DS41H_RELEASE_ROOT ?= $(HOME)/ds41h-release

.PHONY: doctor-ds41h-r12-cu130 bootstrap-ds41h-r12-cu130 plan-ds41h-r12-cu130 \
	build-ds41h-r12-cu130 verify-ds41h-r12-cu130 verify-oicm-ds41h-r12-cu130 \
	push-ds41h-r12-cu130 verify-ds41h-r12-cu130-harbor release-ds41h-r12-cu130 \
	release-ds41h-r12-cu130-clean clean-ds41h-r12-cu130

doctor-ds41h-r12-cu130: # DS41H: host, images, profile and cache diagnostics
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" doctor

bootstrap-ds41h-r12-cu130: # DS41H: pin/extract the dependency images once (idempotent)
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" bootstrap

plan-ds41h-r12-cu130: # DS41H: show why each target is dirty or clean (no compiling)
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" plan --commit "$(DS41H_ENGINE_REF)"

build-ds41h-r12-cu130: # DS41H: incremental compile -> profile -> package -> verify
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" --jobs "$(DS41H_JOBS)" \
		build --commit "$(DS41H_ENGINE_REF)" --tag "$(DS41H_IMAGE)"

verify-oicm-ds41h-r12-cu130: # DS41H: OICM runtime contract (identity, read-only root, real startup path)
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" verify --tag "$(DS41H_IMAGE)"

verify-ds41h-r12-cu130: # DS41H: verify the final image (exact variants, ABI, OICM contract, deployment uid)
	@"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" verify --tag "$(DS41H_IMAGE)"

push-ds41h-r12-cu130: # DS41H: push the VERIFIED immutable image ID; gate refuses stale/FAIL receipts
	@id="$$(podman inspect --format '{{.Id}}' "$(DS41H_IMAGE)" 2>/dev/null)"; \
	test -n "$$id" || { echo "no local image $(DS41H_IMAGE); run make build-ds41h-r12-cu130"; exit 1; }; \
	"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" receipt --tag "$(DS41H_IMAGE)" || \
		{ echo "push: REFUSED -- no current PASS receipt for $(DS41H_IMAGE)"; exit 1; }; \
	echo "pushing $$id as $(DS41H_REGISTRY)/$(DS41H_REPO):$(DS41H_TAG)"; \
	podman push --digestfile "$(DS41H_BUILD_ROOT)/logs/push-digest-$(DS41H_TAG).txt" \
		"$$id" "$(DS41H_REGISTRY)/$(DS41H_REPO):$(DS41H_TAG)" && \
	test -s "$(DS41H_BUILD_ROOT)/logs/push-digest-$(DS41H_TAG).txt" && \
	echo "registry digest: $$(cat "$(DS41H_BUILD_ROOT)/logs/push-digest-$(DS41H_TAG).txt")"

verify-ds41h-r12-cu130-harbor: # DS41H: read-only Harbor check (manifest + config diff_ids vs local)
	@"$(DS41H_DIR)/verify-harbor.py" --insecure-registry \
		--image "$(DS41H_IMAGE)" --repo "$(DS41H_REPO)" --tag "$(DS41H_TAG)" $(ARGS)

release-ds41h-r12-cu130: # DS41H: incremental build, verify, then the gated push (in order)
	@$(MAKE) build-ds41h-r12-cu130 && $(MAKE) push-ds41h-r12-cu130

release-ds41h-r12-cu130-clean: # DS41H: cold release: fresh empty root, no seeding -> build -> gated push
	@root="$(DS41H_RELEASE_ROOT)"; \
	test -z "$$(ls -A "$$root" 2>/dev/null)" || \
		{ echo "release root $$root is not empty; move it aside (it holds a previous release)"; exit 1; }; \
	"$(DS41H_BUILDCTL)" --build-root "$$root" bootstrap && \
	"$(DS41H_BUILDCTL)" --build-root "$$root" --jobs "$(DS41H_JOBS)" \
		build --commit "$(DS41H_ENGINE_REF)" --tag "$(DS41H_IMAGE)" && \
	"$(DS41H_BUILDCTL)" --build-root "$$root" receipt --tag "$(DS41H_IMAGE)" && \
	id="$$(podman inspect --format '{{.Id}}' "$(DS41H_IMAGE)")" && \
	podman push --digestfile "$$root/logs/push-digest-$(DS41H_TAG).txt" \
		"$$id" "$(DS41H_REGISTRY)/$(DS41H_REPO):$(DS41H_TAG)" && \
	"$(DS41H_DIR)/verify-harbor.py" --insecure-registry \
		--image "$(DS41H_IMAGE)" --repo "$(DS41H_REPO)" --tag "$(DS41H_TAG)" && \
	echo "registry digest: $$(cat "$$root/logs/push-digest-$(DS41H_TAG).txt")"

clean-ds41h-r12-cu130: # DS41H: cleanup PREVIEW (add APPLY=1 to delete); never touches the release roots
	@if [ "$(APPLY)" = "1" ]; then \
		"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" cache gc --apply; \
	else \
		"$(DS41H_BUILDCTL)" --build-root "$(DS41H_BUILD_ROOT)" cache gc; \
		echo "(preview only; run with APPLY=1 to delete)"; \
	fi

# The completed 2026-11-11 artifact did NOT use the old OCI-directory relay.
# This target is an intentional first-HF-publication entry point: an existing
# worktree tar is checked by expected raw SHA256 and source image config before
# admission. It never rebuilds an unrelated image over the completed evidence.
deliver-sglang-podman-0.5.23-cu130: # Export existing image and publish its Docker archive to the authorized public HF relay
	@SGLang-podman-v0.5.23-cu130-amd64/scripts/publish_docker_archive.py

continue-sglang-podman-0.5.23-cu130: # Read HF→MinIO evidence, optionally resume node→Harbor; never launch another live writer
	@SGLang-podman-v0.5.23-cu130-amd64/scripts/complete_harbor.py $(ARGS)

verify-sglang-podman-0.5.23-cu130: # Read-only Harbor manifest/config readback (no upload/import/push/deployment)
	@SGLang-podman-v0.5.23-cu130-amd64/scripts/verify-alain.py --insecure-registry $(ARGS)

push-sglang-podman-0.5.23-cu130: # Direct workstation push (historical/small/cached only; protected auth preflight required)
	@REGISTRY='registry.adeoaiengine.ecouncil.ae' DIRECT_PUSH_CONFIRMED_ALLOW_SLOW=required EXTRA_FLAGS='--tls-verify=false' \
	SGLang-podman-v0.5.23-cu130-amd64/scripts/harbor-auth.sh push-only localhost/oicm/sglang:0.5.23-cu130-amd64

# Kimi-K3.1-Pro. NOT a v0.5.x release build: no tagged SGLang release can load
# this model (v0.5.23 has no KimiK31ForConditionalGeneration and no 'kimi_k31'
# model_type). Derived from the official preview image, which upstream builds
# from the kimi-k3.1-day-0 branch with docker/k31.Dockerfile (10 FlashMLA ops,
# FlashInfer DynBlock at 1024 experts, Rust TreeCore, Prims-TS, DeepGEMM,
# patched Dynamo). See the example's README.md.
build-sglang-podman-kimi-k31-pro: # Build Kimi-K3.1-Pro (DFLASH) serving image from lmsysorg/sglang:dev-kimi-k31-pro
	@podman build --platform=linux/amd64 -t oicm/sglang:kimi-k31-pro-cu130-amd64 -f SGLang-podman-kimi-k31-pro-cu130-amd64/Dockerfile SGLang-podman-kimi-k31-pro-cu130-amd64
	@podman tag oicm/sglang:kimi-k31-pro-cu130-amd64 localhost/oicm/sglang:kimi-k31-pro-cu130-amd64

verify-sglang-podman-kimi-k31-pro: # Re-run all 3 K3.1 build gates against the built image (no GPU needed)
	@echo '--- gate 1: compiled K3.1 components (upstream verify_image.py) ---'
	@podman run --rm -e HOME=/tmp --entrypoint python3 oicm/sglang:kimi-k31-pro-cu130-amd64 /opt/k31-image/verify_image.py
	@echo '--- gate 2: KimiK31 model class + config registration ---'
	@podman run --rm -e HOME=/tmp --entrypoint python3 oicm/sglang:kimi-k31-pro-cu130-amd64 -c "from sglang.srt.models.kimi_k3 import KimiK31ForConditionalGeneration as K; print('  ', K.__name__)"
	@echo '--- gate 3: DFLASH flag set in the argparser ---'
	@podman run --rm -e HOME=/tmp --entrypoint python3 oicm/sglang:kimi-k31-pro-cu130-amd64 /app/k31_flags_check.py

# Delivery goes through MinIO, NOT podman push (same reasoning as omni-dev: the
# direct path is 0.14 MB/s per TCP connection and re-uploads every layer
# uncompressed). This image's Dockerfile puts the OICM harness LAST as a single
# COPY, so a script edit rebuilds in ~6 s / 2 layers; deliver-image.sh then
# moves only the changed blob. First delivery ~35 min, re-delivery ~3 min.
deliver-sglang-podman-kimi-k31-pro: build-sglang-podman-kimi-k31-pro # Ship K3.1 image to Al Ain Harbor via MinIO relay
	@SGLang-podman-kimi-k31-pro-cu130-amd64/deliver-image.sh \
		localhost/oicm/sglang:kimi-k31-pro-cu130-amd64 \
		openinnovationai/platform/mlops/mlops-serving/sglang \
		kimi-k31-pro-cu130-amd64

# Only correct when every layer already exists in Harbor. Prefer deliver-* .
push-sglang-podman-kimi-k31-pro: # Tag + podman push K3.1 image (slow; prefer deliver)
	@podman tag localhost/oicm/sglang:kimi-k31-pro-cu130-amd64 registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:kimi-k31-pro-cu130-amd64
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:kimi-k31-pro-cu130-amd64

build-sglang-podman-omni-dev: # Build SGLang-Omni v0.2.0 serving image (cu130, lmsysorg/sglang 0.5.22 base)
	@podman build --platform=linux/amd64 -t oicm/sglang-omni:0.2.0-cu130-amd64 -f SGLang-podman-omni-dev-cu130-amd64/Dockerfile SGLang-podman-omni-dev-cu130-amd64
	@podman tag oicm/sglang-omni:0.2.0-cu130-amd64 localhost/oicm/sglang-omni:0.2.0-cu130-amd64

# Delivery goes through MinIO, NOT podman push. Direct push measured 2.2 MB/s
# from this box and re-uploads every layer uncompressed (0 percent dedupe even
# against layers Harbor already has as gzip): ~5 h for this image. The relay is
# ~60 min because the node talks to Harbor in-cluster.
deliver-sglang-podman-omni-dev: build-sglang-podman-omni-dev # Ship SGLang-Omni image to Al Ain Harbor via S3 relay (~60 min)
	@SGLang-podman-omni-dev-cu130-amd64/deliver-image.sh \
	        localhost/oicm/sglang-omni:0.2.0-cu130-amd64 \
	        openinnovationai/platform/mlops/mlops-serving/sglang-omni \
                0.2.0-cu130-amd64

# Only correct when the layers already exist in Harbor. Prefer deliver-* instead.
push-sglang-podman-omni-dev: # Tag + podman push SGLang-Omni image (slow; prefer deliver)
	@podman tag localhost/oicm/sglang-omni:0.2.0-cu130-amd64 registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang-omni:0.2.0-cu130-amd64
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang-omni:0.2.0-cu130-amd64

build-cputests: # Build CPU + Silero-VAD diagnostic image
	@podman build --platform=linux/amd64 -t cpu-vad-diag:latest -f cputests/Dockerfile cputests

build-diagnostics: # Build lightweight OICM diagnostic image
	@podman build --platform=linux/amd64 -t oicm/diagnostics:latest -f diagnostics/Dockerfile diagnostics


# podman save -o diagnostics-oicm.tar localhost/oicm/diagnostics:latest
# rsync -vP --append-verify -e "ssh -c aes128-gcm@openssh.com" diagnostics-oicm.tar adeo@10.34.104.99:/home/adeo
build-vllm-podman-vibevoice-awq: ## Build custom model server image for VibeVoice ASR (AWQ int4) on vLLM 0.27.1
	@podman build --platform=linux/amd64 -t oicm/vllm:vibevoice-awq-0.27.1 -f vLLM-podman-vibevoice-awq-0.27.1-cu129-amd64/Dockerfile vLLM-podman-vibevoice-awq-0.27.1-cu129-amd64
	@podman tag oicm/vllm:vibevoice-awq-0.27.1 localhost/oicm/vllm:vibevoice-awq-0.27.1-cu129

# Run VibeVoice ASR locally (GPU, host network). EXTRA_ARGS follow the model
# card recommendations: --trust-remote-code and --dtype float16 are INJECTED BY
# startup.sh (see image), so they are not repeated here. We deliberately do NOT
# pass --quantization awq_marlin: vLLM auto-promotes AWQ to Marlin on SM90/SM120
# (verified in engine log: "Using MarlinLinearKernel for AutoAWQMarlinLinearMethod").
# --no-enable-prefix-caching matches upstream: the plugin salts every audio item
# with a random value to bypass prefix caching, so enabling it is pure overhead.
run-vllm-podman-vibevoice-awq: ## Run VibeVoice ASR container locally (GPU)
	@podman rm -f vibevoice-asr >/dev/null 2>&1 || true
	@podman run -d --name vibevoice-asr \
	  --device nvidia.com/gpu=all --security-opt label=disable \
	  --network host \
	  -v /srv/shared/download/hf/lemuriandezapada/VibeVoice-ASR-awq-int4:/pvc-home/model:ro,Z \
	  -e INIT_CONTAINER_USE_PVC=True -e PVC_PATH=/pvc-home \
	  -e MODEL_ID=vibevoice \
	  -e EXTRA_ARGS="--max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --enable-chunked-prefill --port 8321" \
	  localhost/oicm/vllm:vibevoice-awq-0.27.1-cu129
	@echo "vibevoice-asr starting on http://localhost:8321 (model load ~3.5 min)"
	@echo "follow with: podman logs -f vibevoice-asr"

benchmark-vibevoice-awq: ## Run RTF benchmark against a running vibevoice-asr container
	@python3 vLLM-podman-vibevoice-awq-0.27.1-cu129-amd64/rtf_benchmark.py \
	  --base-url http://localhost:8321 \
	  --audio-dir /home/jyao/ADEO/vibevoice.cpp/audio --runs 3 --warmup 1

# NVIDIA NIM base (nemotron-transcribe 1.0.0). Vendor model-loading semantics
# are preserved: the served checkpoint comes from a read-only PVC-mounted NIM
# workspace (NOT raw HuggingFace shards). Adapter rewrites OICM API :8080 onto
# the vendor's :19000. Root filesystem is required read-only; uid:gid 10000.
# GPU runtime is gated on a materialized FP8/H200 workspace (whole-GPU).
build-nim-podman-nemotron-transcribe-1.0.0: # Build NVIDIA NIM nemotron-transcribe 1.0.0 (vendor base, uid 10000, read-only root)
	@podman build --platform=linux/amd64 -t localhost/oicm/nim:nemotron-transcribe-1.0.0-amd64 -f NIM-podman-nemotron-transcribe-1.0.0-amd64/Dockerfile NIM-podman-nemotron-transcribe-1.0.0-amd64

validate-nim-nemotron-transcribe: # Offline semantic guards for NIM 1.0.0 (no GPU, no network, no NIM boot)
	@IMAGE=localhost/oicm/nim:nemotron-transcribe-1.0.0-amd64 NIM-podman-nemotron-transcribe-1.0.0-amd64/validate-rootless-local.sh

# Active edge-only delta; its parent is the first validated OICM/workspace fix.
build-nim-workspace-alias:
	@podman build --pull=never -f NIM-podman-nemotron-transcribe-1.0.0-amd64/Dockerfile.workspace-fix -t localhost/oicm-nim:nemotron-transcribe-1.0.0-amd64 NIM-podman-nemotron-transcribe-1.0.0-amd64

validate-nim-workspace-alias: build-nim-workspace-alias
	@bash NIM-podman-nemotron-transcribe-1.0.0-amd64/tests/test-workspace-startup.sh localhost/oicm-nim:nemotron-transcribe-1.0.0-amd64

verify-nim-workspace-alias:
	@python3 NIM-podman-nemotron-transcribe-1.0.0-amd64/tests/verify-harbor-image.py
