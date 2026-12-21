SHELL :=/bin/bash

.DEFAULT_GOAL=help

help: # Show this help
	@egrep -h '\s#\s' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?# "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

build-vllm-podman-0.24.0: # Build custom model server image for vLLM using Podman
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.24.0 -t oicm/vllm:0.24.0 -f vLLM-podman-0.24.0-cu129-amd64/Dockerfile vLLM-podman-0.24.0-cu129-amd64
	@podman tag oicm/vllm:0.24.0 localhost/oicm/vllm:0.24.0-cu129

build-vllm-podman-0.27.1: ## Build custom model server image for vLLM using Podman (vllm[audio] + librosa)
	@podman build --platform=linux/amd64 --build-arg VLLM_VERSION=0.27.1 -t oicm/vllm:0.27.1 -f vLLM-podman-0.27.1-cu129-amd64/Dockerfile vLLM-podman-0.27.1-cu129-amd64
	@podman tag oicm/vllm:0.27.1 localhost/oicm/vllm:0.27.1-cu129

# --- vLLM Qwen4 CUDA 13.2 image ---------------------------------------------
# Derived from the official vllm/vllm-openai:qwen4 release base (CUDA 13.2.1,
# vLLM 0.1.dev26393+gf247de72b) plus the OICM harness and the DP-idle-MTP
# (89baea19a4) and parser drop-info memoization (254f5daec0) patches.
# Build uses --pull=never so the locally verified base cannot be repointed.
VLLM_QWEN4_DIR    := vLLM-podman-qwen4-cu132-amd64
VLLM_QWEN4_IMAGE  := localhost/oicm/vllm:qwen4-cu132-amd64
VLLM_QWEN4_BUILD  := oicm/vllm:qwen4-cu132-amd64
VLLM_QWEN4_REPO   := openinnovationai/platform/mlops/mlops-serving/vllm
VLLM_QWEN4_TAG    := qwen4-cu132-amd64

build-vllm-podman-qwen4: # Build the Qwen4 vLLM CUDA 13.2 image from the locally pulled qwen4 base
	@podman build --pull=never --platform=linux/amd64 -t $(VLLM_QWEN4_BUILD) -f $(VLLM_QWEN4_DIR)/Dockerfile $(VLLM_QWEN4_DIR)
	@podman tag $(VLLM_QWEN4_BUILD) $(VLLM_QWEN4_IMAGE)

verify-vllm-podman-qwen4: # Offline checks for the Qwen4 vLLM image (no GPU or model required)
	@echo '--- vllm version ---'
	@podman run --rm --entrypoint python3 $(VLLM_QWEN4_BUILD) -c "import vllm; v=vllm.__version__; print(v); assert v=='0.1.dev26393+gf247de72b', v"
	@echo '--- Qwen4Exp model class ---'
	@podman run --rm --entrypoint python3 $(VLLM_QWEN4_BUILD) -c "from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration as M; print(M.__name__)"
	@echo '--- vllm serve help (CPU target) ---'
	@podman run --rm -e HOME=/tmp -e VLLM_TARGET_DEVICE=cpu --entrypoint vllm $(VLLM_QWEN4_BUILD) serve --help >/dev/null && echo '  ok: vllm serve --help'
	@echo '--- startup syntax ---'
	@podman run --rm --entrypoint bash $(VLLM_QWEN4_BUILD) -n /app/startup.sh && echo '  ok: startup.sh syntax'
	@echo '--- arg normalizer ---'
	@podman run --rm --entrypoint python3 -e HOME=/tmp $(VLLM_QWEN4_BUILD) -c "import sys; sys.path.insert(0,'/app'); import arg_normalizer; r=arg_normalizer.normalize('--tensor-parallel-size 4 --max-model-len=16384'); assert '--tensor-parallel-size=4' in r['tokens'] and '--max-model-len=16384' in r['tokens'], r; print('  ok: arg_normalizer')"
	@echo '--- runtime user ---'
	@podman run --rm --entrypoint id $(VLLM_QWEN4_BUILD) | grep -q '^uid=10000' && echo '  ok: uid 10000'

# First publication uses the OCI-directory MinIO -> containerd -> Harbor relay.
# Reuses standard Podman auth store (or REG_USER/REG_PASS) and prints no secrets.
deliver-vllm-podman-qwen4: deliver-vllm-podman-qwen4-oci # Ship vLLM Qwen4 image to Al Ain Harbor via MinIO relay

deliver-vllm-podman-qwen4-oci: # Low-delta OCI-directory MinIO relay; no monolithic tar download
	@$(VLLM_QWEN4_DIR)/scripts/deliver-image.sh $(VLLM_QWEN4_IMAGE) $(VLLM_QWEN4_REPO) $(VLLM_QWEN4_TAG)

verify-vllm-podman-qwen4-harbor: # Read-only Harbor manifest/config/diff_id verification
	@$(VLLM_QWEN4_DIR)/scripts/verify-harbor.py --insecure-registry --image $(VLLM_QWEN4_IMAGE) --repo $(VLLM_QWEN4_REPO) --tag $(VLLM_QWEN4_TAG) $(ARGS)

push-vllm-podman-qwen4: # Direct vLLM Qwen4 push to Al Ain Harbor (slow; recovery only)
	@podman tag $(VLLM_QWEN4_IMAGE) registry.adeoaiengine.ecouncil.ae/$(VLLM_QWEN4_REPO):$(VLLM_QWEN4_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(VLLM_QWEN4_REPO):$(VLLM_QWEN4_TAG)

build-sglang-podman-glm-5.3-flash: # Build custom model server image for SGLang (GLM-5.3-Flash) using Podman
	@podman build --platform=linux/amd64 -t oicm/sglang:glm-5.3-flash-cu129-amd64 -f SGLang-podman-glm-5.3-flash-cu129-amd64/Dockerfile SGLang-podman-glm-5.3-flash-cu129-amd64
	@podman tag oicm/sglang:glm-5.3-flash-cu129-amd64 localhost/oicm/sglang:glm-5.3-flash-cu129-amd64

build-sglang-podman-qwen4: # Build the Qwen4 SGLang CUDA 13.0 image from the locally pulled qwen4 base
	@podman build --pull=never --platform=linux/amd64 -t oicm/sglang:qwen4-cu130-amd64 -f SGLang-podman-qwen4-cu130-amd64/Dockerfile SGLang-podman-qwen4-cu130-amd64
	@podman tag oicm/sglang:qwen4-cu130-amd64 localhost/oicm/sglang:qwen4-cu130-amd64

verify-sglang-podman-qwen4: # Offline checks for the Qwen4 image (no GPU or model required)
	@podman run --rm --entrypoint python3 oicm/sglang:qwen4-cu130-amd64 -c "import sglang; print('SGLang:', sglang.__version__)"
	@podman run --rm -e HOME=/tmp --entrypoint sglang oicm/sglang:qwen4-cu130-amd64 serve --model-type llm --help >/dev/null && echo '  ok: unified LLM serve CLI'
	@podman run --rm --entrypoint bash oicm/sglang:qwen4-cu130-amd64 -n /app/startup.sh && echo '  ok: startup.sh syntax'

# First publication uses the durable Docker archive -> public HF -> bastion hfs3 ->
# MinIO -> containerd -> Harbor relay. The publisher validates the source image
# and archive, then calls upload-public-hf.py with the protected write token.
deliver-sglang-podman-qwen4: # Export and publish Qwen4 Docker archive to public HF relay
	@SGLang-podman-qwen4-cu130-amd64/scripts/publish_docker_archive.py

continue-sglang-podman-qwen4: # Complete Qwen4 MinIO -> containerd -> Harbor; first run ARGS='--skip-download --insecure-registry'
	@SGLang-podman-qwen4-cu130-amd64/scripts/complete_harbor.py $(ARGS)

deliver-sglang-podman-qwen4-oci: # Low-delta OCI-directory MinIO relay; no monolithic tar download
	@SGLang-podman-qwen4-cu130-amd64/scripts/deliver-image.sh \
		localhost/oicm/sglang:qwen4-cu130-amd64 \
		openinnovationai/platform/mlops/mlops-serving/sglang \
		qwen4-cu130-amd64

verify-sglang-podman-qwen4-harbor: # Read-only Qwen4 Harbor manifest/config verification
	@SGLang-podman-qwen4-cu130-amd64/scripts/verify-alain.py --insecure-registry $(ARGS)

push-sglang-podman-qwen4: # Direct Qwen4 push to Al Ain Harbor (measured slow; recovery only)
	@REGISTRY='registry.adeoaiengine.ecouncil.ae' DIRECT_PUSH_CONFIRMED_ALLOW_SLOW=required EXTRA_FLAGS='--tls-verify=false' \
	SGLang-podman-qwen4-cu130-amd64/scripts/harbor-auth.sh push-only localhost/oicm/sglang:qwen4-cu130-amd64

build-sglang-podman-dev-dsv41: # Build SGLang dev-dsv41 image (DeepSeek V4.1, cu130, lmsysorg/sglang:dev-dsv41 base)
	@podman build --platform=linux/amd64 -t oicm/sglang:dev-dsv41-cu130-amd64 -f SGLang-podman-dev-dsv41-cu130-amd64/Dockerfile SGLang-podman-dev-dsv41-cu130-amd64
	@podman tag oicm/sglang:dev-dsv41-cu130-amd64 localhost/oicm/sglang:dev-dsv41-cu130-amd64

build-sglang-podman-0.5.20-cu130: # Build custom model server image for SGLang v0.5.20 (CUDA 13.0 base, quiet startup harness)
	@podman build --platform=linux/amd64 -t oicm/sglang:0.5.20-cu130-amd64 -f SGLang-podman-v0.5.20-cu130-amd64/Dockerfile SGLang-podman-v0.5.20-cu130-amd64
	@podman tag oicm/sglang:0.5.20-cu130-amd64 localhost/oicm/sglang:0.5.20-cu130-amd64

push-sglang-podman-0.5.20-cu130: # Tag + push SGLang v0.5.20 cu130 image to Al Ain Harbor
	@podman tag localhost/oicm/sglang:0.5.20-cu130-amd64 registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.20-cu130-amd64
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/sglang:0.5.20-cu130-amd64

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

# --- ds41h R12 (native C++/CUDA FPR engine, DeepSeek-V4.1-Flash) ------------
#
# NOT an SGLang release and NOT stock vLLM: ds41h runs vLLM 0.32.0 only as its
# HTTP/API layer and replaces the scheduler and executor with native C++/CUDA.
# There is no upstream image, so this image builds the runtime from source at a
# pinned commit:
#     https://github.com/AITDEV00/ds41h  tag R12
#     commit 9d6c9673ff42b770892dd8f5b29a5611c8bd370e
# The Dockerfile asserts both the commit and the tag, so building from `main`
# is impossible.
#
# Image size: unlike the SGLang example (mostly one upstream layer), this image
# carries the venv (~25G), the native tree and the prebuilt CUDA extensions. It
# is built for 4x H200 NVL and serves with tensor-parallel-size 1 -- the custom
# PhysExecutor drives all four GPUs from one process.
DS41H_IMAGE := localhost/oicm/ds41h:r12-cu130-amd64
DS41H_REPO  := openinnovationai/platform/mlops/mlops-serving/ds41h
DS41H_TAG   := r12-cu130-amd64
DS41H_DIR   := ds41h-podman-r12-cu130-amd64

# The build clones and compiles; a cold build is long (venv ~25G, then the
# native stack). Nothing here needs a GPU: build_native.sh runs CUDA_VISIBLE_
# DEVICES= and the venv install is CPU-only.
build-ds41h-r12-cu130: # Build the ds41h R12 OICM serving image (source build at the pinned commit)
	@podman build --platform=linux/amd64 -t oicm/ds41h:r12-cu130-amd64 -f $(DS41H_DIR)/Dockerfile $(DS41H_DIR)
	@podman tag oicm/ds41h:r12-cu130-amd64 $(DS41H_IMAGE)

# Extend the exact local rofix image, or set BASE to an immutable Harbor digest.
# PATCH_CONTEXT is optional. Put importable new Python modules in patch-site/.
DS41H_BASE := localhost/oicm/ds41h:r12-rofix-inputs-20261209-cu130-amd64
DS41H_PATCH_TAG := r12-next-cu130-amd64
build-ds41h-r12-overlay: # Build a tested overlay; BASE pins the preserved base
	@podman build --platform=linux/amd64 \
		--build-arg BASE=$(DS41H_BASE) --build-context patches=$(DS41H_DIR)/patches \
		-t localhost/oicm/ds41h:$(DS41H_PATCH_TAG) -f $(DS41H_DIR)/Dockerfile.overlay $(DS41H_DIR)

push-ds41h-r12-overlay: # Direct corporate-network push of a NEW overlay tag. Digest is printed
	@podman push --tls-verify=false --digestfile /tmp/ds41h-overlay-manifest-digest.txt \
		localhost/oicm/ds41h:$(DS41H_PATCH_TAG) registry.adeoaiengine.ecouncil.ae/$(DS41H_REPO):$(DS41H_PATCH_TAG)

verify-ds41h-r12-overlay-harbor: # Compare the pushed overlay config and layer IDs against the local image
	@$(DS41H_DIR)/verify-harbor.py --insecure-registry \
		--image localhost/oicm/ds41h:$(DS41H_PATCH_TAG) --repo $(DS41H_REPO) --tag $(DS41H_PATCH_TAG)

# Historical optional relay. Prefer the direct corporate-network targets below;
# the user has explicitly selected that path. Delivery does not mutate configs.
deliver-ds41h-r12-cu130: # Optional historical MinIO relay, for slow/off-site links only
	@$(DS41H_DIR)/deliver-image.sh $(DS41H_IMAGE) $(DS41H_REPO) $(DS41H_TAG)

# Recovery path only, when the relay is unavailable. Expect hours.
push-ds41h-r12-cu130: # Direct podman push of ds41h R12 (recovery only; slow, no dedupe)
	@podman tag $(DS41H_IMAGE) registry.adeoaiengine.ecouncil.ae/$(DS41H_REPO):$(DS41H_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(DS41H_REPO):$(DS41H_TAG)

# Read-only. Compares the registry manifest against the LOCAL image digests and,
# critically, the registry CONFIG BLOB's rootfs.diff_ids against the local
# RootFS.Layers. Comparing manifest layer digests (compressed) against local
# diff_ids (uncompressed) always fails and is NOT what this does.
verify-ds41h-r12-cu130-harbor: # Read-only Harbor check: manifest + config rootfs.diff_ids vs the local image
	@$(DS41H_DIR)/verify-harbor.py --insecure-registry \
		--image $(DS41H_IMAGE) --repo $(DS41H_REPO) --tag $(DS41H_TAG) $(ARGS)

# Offline smoke test: no GPU, no model, no registry. Confirms the pinned commit,
# the venv versions, the native artifacts, the b2a_r9 directory the shipped
# native.env names, and that all three harness scripts parse.
verify-ds41h-r12-cu130: # Offline check: commit pin, venv versions, native artifacts, harness syntax
	@echo '--- exact immutable Git tree state, commit and tag ---'
	@podman run --rm -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0='*' \
		--entrypoint bash oicm/ds41h:r12-cu130-amd64 -c 'test "$$(git -C /srv/ds41h/ds41h rev-parse HEAD)" = 9d6c9673ff42b770892dd8f5b29a5611c8bd370e && test -z "$$(git -C /srv/ds41h/ds41h status --porcelain --untracked-files=no)" && test "$$(cat /srv/ds41h/DS41H_COMMIT)" = 9d6c9673ff42b770892dd8f5b29a5611c8bd370e && test "$$(cat /srv/ds41h/DS41H_TAG)" = R12 && echo "  ok: exact R12 commit and clean tracked tree"'
	@echo '--- venv versions (vllm 0.32.0 / torch 2.13.0) ---'
	@podman run --rm --entrypoint /srv/ds41h/venv/bin/python oicm/ds41h:r12-cu130-amd64 -c \
		"import sys,vllm,torch;print(sys.version.split()[0],vllm.__version__,torch.__version__);assert vllm.__version__=='0.32.0';assert torch.__version__.startswith('2.13.0')"
	@echo '--- native artifacts ---'
	@podman run --rm --entrypoint bash oicm/ds41h:r12-cu130-amd64 -c \
		"test -x /srv/ds41h/ds41h/frontend_cxx/build/frontend_cxx && echo '  ok: frontend_cxx'; \
		 test -f /srv/ds41h/build/native/xgr/libxgrammar.a && echo '  ok: libxgrammar.a'; \
		 ls /srv/ds41h/build/native/b2a_r9/fpr_core2b*.so >/dev/null && echo '  ok: fpr_core2b via b2a_r9'; \
		 test -f /srv/ds41h/ds41h/fpr/build/prebuilt.env && echo '  ok: prebuilt.env'; \
		 test -f /srv/ds41h/PREBUILT_SOS.txt && echo '  ok: extension inventory'; \
		 test -f /srv/ds41h/ds41h/frontend_cxx/third_party/install/lib64/libzmq.a && echo '  ok: vendored lib64 mapping'"
	@echo '--- native core imports in the pinned venv ---'
	@podman run --rm --entrypoint /srv/ds41h/venv/bin/python oicm/ds41h:r12-cu130-amd64 -c \
		"import sys;sys.path.insert(0,'/srv/ds41h/build/native/b2a_r9');import fpr_kvtables,fpr_sched_py,fpr_core_py,fpr_core2b;print('  ok: core, scheduler, KV-table extensions')"
	@echo '--- read-only runtime user and tree ---'
	@podman run --rm --read-only --tmpfs /tmp --entrypoint python oicm/ds41h:r12-cu130-amd64 -c \
		"import os;assert os.getuid()==10000;assert open('/srv/ds41h/DS41H_COMMIT').read().strip()=='9d6c9673ff42b770892dd8f5b29a5611c8bd370e';print('  ok: uid 10000 reads the pinned tree with a read-only rootfs')"
	@echo '--- image contract ---'
	@test "$$(podman inspect --format '{{.Config.User}}' oicm/ds41h:r12-cu130-amd64)" = 10000
	@test "$$(podman inspect --format '{{.Config.Entrypoint}}' oicm/ds41h:r12-cu130-amd64)" = '[/app/startup.sh]'
	@podman inspect oicm/ds41h:r12-cu130-amd64 | grep -q 'ai.ds41h.commit'
	@echo '  ok: user 10000, entrypoint /app/startup.sh, commit label present'
	@echo '--- harness syntax (no GPU path) ---'
	@podman run --rm --entrypoint bash oicm/ds41h:r12-cu130-amd64 -c \
		"bash -n /app/startup.sh && bash -n /app/runtime.sh && python3 -c 'import ast;ast.parse(open(\"/app/arg_normalizer.py\").read())' && echo '  ok: bash -n + python parse'"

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

# --- Karpo Decision 31B FP8 on H200 (native server + OICM/nginx harness) ------
# Pin: machinepulse-ai/karpo-decision @ 12e2e686cd67b9a0a7028b342134c10ea885408a
# Base: pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime (digest pinned).
# The FP8 checkpoint is pre-quantized: no --fp8 and no --triton-attention on H200.
KARPO_H200_DIR   := karpo-decision-31b-h200-cu130-amd64
KARPO_H200_BUILD := oicm/karpo-decision:31b-fp8-cu130-amd64
KARPO_H200_IMAGE := localhost/oicm/karpo-decision:31b-fp8-cu130-amd64
KARPO_H200_REPO  := openinnovationai/platform/mlops/mlops-serving/karpo-decision
KARPO_H200_TAG   := 31b-fp8-cu130-amd64
KARPO_H200_BATCH_TAG   := 31b-fp8-cu130-amd64-batch
KARPO_H200_BATCH_BUILD := oicm/karpo-decision:$(KARPO_H200_BATCH_TAG)
KARPO_H200_BATCH_IMAGE := localhost/oicm/karpo-decision:$(KARPO_H200_BATCH_TAG)

build-karpo-decision-31b-h200: # Build the Karpo Decision 31B FP8 H200 image from the locally pulled base
	@podman build --pull=never --platform=linux/amd64 -t $(KARPO_H200_BUILD) -f $(KARPO_H200_DIR)/Dockerfile $(KARPO_H200_DIR)
	@podman tag $(KARPO_H200_BUILD) $(KARPO_H200_IMAGE)

build-karpo-decision-31b-h200-batch: # Build the Karpo H200 image with baked BatchRunner (new immutable tag)
	@podman build --pull=never --platform=linux/amd64 -t $(KARPO_H200_BATCH_BUILD) -f $(KARPO_H200_DIR)/Dockerfile $(KARPO_H200_DIR)
	@podman tag $(KARPO_H200_BATCH_BUILD) $(KARPO_H200_BATCH_IMAGE)

verify-karpo-decision-31b-h200: # Offline checks for the Karpo image (no GPU or model required)
	@echo '--- python stack and pins ---'
	@podman run --rm --read-only --tmpfs /tmp:rw --entrypoint python3 $(KARPO_H200_BUILD) -c "import torch, torchvision, triton, transformers, accelerate, safetensors, karpo_decision, karpo_decision.serve.server; assert torch.__version__ == '2.14.1+cu130', torch.__version__; assert transformers.__version__ == '5.21.0', transformers.__version__; print('  ok: stack imports and versions')"
	@echo '--- karpo server CLI ---'
	@podman run --rm --read-only --tmpfs /tmp:rw -e HOME=/tmp --entrypoint python3 $(KARPO_H200_BUILD) -m karpo_decision.serve.server --help >/dev/null && echo '  ok: karpo_decision.serve.server --help'
	@echo '--- startup syntax and checkpoint discovery ---'
	@podman run --rm --read-only --tmpfs /tmp:rw --entrypoint bash $(KARPO_H200_BUILD) -c "bash -n /app/startup.sh; mkdir -p /tmp/model/MachinePulseAI/karpo-decision-31B-FP8; touch /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/decision_config.json /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/config.json /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/readout.safetensors; USE_DATA_VOLUME=True PVC_PATH=/tmp/model KARPO_VALIDATE_ONLY=1 /app/startup.sh | grep -F 'Discovered Karpo checkpoint'" && echo '  ok: startup syntax and discovery'
	@echo '--- nginx template as uid 10000 ---'
	@podman run --rm --read-only --tmpfs /tmp:rw --entrypoint bash $(KARPO_H200_BUILD) -c "mkdir -p /tmp/nginx_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi; sed -e 's/__PORT__/8080/g' -e 's/__INTERNAL_PORT__/18440/g' -e 's/__PROXY_READ_TIMEOUT__/65/g' /app/nginx.conf.template > /tmp/nginx.conf; nginx -t -c /tmp/nginx.conf" && echo '  ok: nginx config'
	@echo '--- runtime user and no weights ---'
	@podman run --rm --entrypoint id $(KARPO_H200_BUILD) | grep -q '^uid=10000' && echo '  ok: uid 10000'
	@podman run --rm --entrypoint bash $(KARPO_H200_BUILD) -c 'test ! -e /data-volume && test ! -e /models' && echo '  ok: no model volume baked'

verify-karpo-decision-31b-h200-batch: # Offline checks for the baked-BatchRunner image
	@echo '--- batch image stack and pins ---'
	@podman run --rm --read-only --tmpfs /tmp:rw --entrypoint python3 $(KARPO_H200_BATCH_BUILD) -c "import torch, transformers, karpo_decision, karpo_decision.serve.server; assert torch.__version__ == '2.14.1+cu130'; assert transformers.__version__ == '5.21.0'; print('  ok: stack imports and versions')"
	@echo '--- startup/batch syntax and batch presence ---'
	@podman run --rm --read-only --tmpfs /tmp:rw --entrypoint bash $(KARPO_H200_BATCH_BUILD) -c "bash -n /app/startup.sh; test -f /app/batch_serve.py; python3 -c \"import ast; ast.parse(open('/app/batch_serve.py').read()); print('  ok: startup and batch_serve.py syntax')\"; mkdir -p /tmp/model/MachinePulseAI/karpo-decision-31B-FP8; touch /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/decision_config.json /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/config.json /tmp/model/MachinePulseAI/karpo-decision-31B-FP8/readout.safetensors; USE_DATA_VOLUME=True PVC_PATH=/tmp/model KARPO_VALIDATE_ONLY=1 /app/startup.sh | grep -F 'Discovered Karpo checkpoint'" && echo '  ok: startup discovery'
	@echo '--- runtime user and no weights ---'
	@podman run --rm --entrypoint id $(KARPO_H200_BATCH_BUILD) | grep -q '^uid=10000' && echo '  ok: uid 10000'
	@podman run --rm --entrypoint bash $(KARPO_H200_BATCH_BUILD) -c 'test ! -e /data-volume && test ! -e /models' && echo '  ok: no model volume baked'

deliver-karpo-decision-31b-h200: deliver-karpo-decision-31b-h200-oci # Ship Karpo image to Al Ain Harbor via MinIO relay

deliver-karpo-decision-31b-h200-oci: # OCI-directory MinIO relay; requires REG_USER/REG_PASS in protected env
	@$(KARPO_H200_DIR)/scripts/deliver-image.sh $(KARPO_H200_IMAGE) $(KARPO_H200_REPO) $(KARPO_H200_TAG)

deliver-karpo-decision-31b-h200-batch: # Ship baked-BatchRunner Karpo image via MinIO OCI relay
	@$(KARPO_H200_DIR)/scripts/deliver-image.sh $(KARPO_H200_BATCH_IMAGE) $(KARPO_H200_REPO) $(KARPO_H200_BATCH_TAG)

verify-karpo-decision-31b-h200-harbor: # Read-only Harbor manifest/config/diff_id verification
	@$(KARPO_H200_DIR)/scripts/verify-harbor.py --insecure-registry --image $(KARPO_H200_IMAGE) --tag $(KARPO_H200_TAG) $(ARGS)

verify-karpo-decision-31b-h200-batch-harbor: # Verify new batch tag in Harbor
	@$(KARPO_H200_DIR)/scripts/verify-harbor.py --insecure-registry --image $(KARPO_H200_BATCH_IMAGE) --tag $(KARPO_H200_BATCH_TAG) $(ARGS)

push-karpo-decision-31b-h200: # Direct podman push (measured slow; recovery only)
	@podman tag $(KARPO_H200_IMAGE) registry.adeoaiengine.ecouncil.ae/$(KARPO_H200_REPO):$(KARPO_H200_TAG)
	@podman push --tls-verify=false registry.adeoaiengine.ecouncil.ae/$(KARPO_H200_REPO):$(KARPO_H200_TAG)
