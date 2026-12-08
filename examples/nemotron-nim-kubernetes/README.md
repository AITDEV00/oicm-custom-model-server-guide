# Nemotron 3.5 Transcribe NIM: Kubernetes starter

Research date: 17 November 2026. Target: one H100/H200, NVIDIA's FP8 NIM,
UID/GID `10000:10000`, user/group name `runner`, and a read-only container root.

## Status: scaffold, not a verified deployment

NVIDIA documents its unmodified image running as `1000:1000`. It does not
document this Speech NIM image running as `10000:10000` with a fully read-only
root and all application writes relocated under `/tmp`. The manifests and
Dockerfile here are a **starting point requiring validation on your actual image,
GPU node, driver and Kubernetes cluster**. We could not pull or run the NIM,
build this derivative, or execute a GPU/Kubernetes inference test in the
preparation environment.

In particular, `NIM_WRITABLE_ROOT` is documented for a different product,
NVIDIA's LLM/VLM NIM, not confirmed for this Speech image. It is included as a
candidate and may be ignored. `NIM_CACHE_PATH` and `NIM_WORKSPACE` do appear in
the Nemotron Transcribe documentation. Even when environment variables are
present, the exact image may use additional hard-coded paths or override them.
Do not represent this scaffold as proven to confine every write to `/tmp`.

The image adds the user and group to `/etc/passwd` and `/etc/group` **at image
build time**; it does not require writing `/etc` at runtime. This addresses
name resolution for numeric UID 10000. We assumed UID 10000 because the request
specified group ID 10000 but did not specify a UID. If your policy mandates a
different UID, change the Dockerfile, Kubernetes security context and volume
ownership together.

## What you do and do not need to build

NVIDIA already publishes the prebuilt image:

```text
nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0
```

You do **not** have to compile the model or build the NVIDIA NIM from source.
The normal NVIDIA installation is to pull that image, provide an NGC key and a
writable cache, and start it. On first startup it downloads the selected model
assets. The image and the model assets are separate downloads. NVIDIA reports
about **35.9 GiB** of disk cache for FP8 and about **38 GiB** for the image;
leave additional space for downloads, temporary files, caches and logs.

The supplied Dockerfile creates a **thin derivative** solely to add the named
identity. It preserves NVIDIA's existing entrypoint and CMD. It does not
rebuild NVIDIA's server, include model weights, or guarantee that NVIDIA
supports your custom image. A derived image has its own digest/signature; it
does not retain the NVIDIA signature as its own image signature.

Check the [NVIDIA Speech NIM prerequisites](https://docs.nvidia.com/nim/speech/latest/get-started/prerequisites.html)
and [NIM image terms](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/containers/nemotron-transcribe/latest).
The Speech NIM prerequisites list NVIDIA AI Enterprise licensing. The
checkpoint has separate OpenMDW terms. Verify your entitlement and terms for
the image and any redistribution to your registry.

## Prerequisites

- An H100/H200 Kubernetes node with a working NVIDIA driver, Container Toolkit,
  GPU Operator/device plugin and `nvidia.com/gpu` allocatable. NVIDIA documents
  H200 as using the H100 FP8 profile. Follow the specific
  [Transcribe support matrix](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/asr.html):
  the image uses CUDA 13.4.1; driver/forward-compatibility rules are specific.
- Docker or another compatible image build tool, plus access to NVIDIA NGC and
  a registry that your cluster can pull from. The commands below use Docker.
- An NGC API key with the access NVIDIA requires for the model artifacts.
  Registry authentication used to pull the container is distinct from the
  `NGC_API_KEY` passed to the running container for model downloads.
- A node with sufficient local disk and memory. The sample requests 50 GiB of
  ephemeral storage, allows an `/tmp` emptyDir of 100 GiB, and caps the NIM
  container at 120 GiB ephemeral storage. These are placeholders, not a vendor
  sizing guarantee. The NIM uses host RAM for uploads and concurrency too.
- A Kubernetes namespace where your user may create a Deployment, Service and
  Secret. The optional persistent variant also needs a suitable CSI volume.

## 1. Build and publish the user-only derivative

Run from this directory. Choose your own registry/repository below. `runner`
and numeric IDs must be unused in the NVIDIA base image; the build fails with
a diagnostic if either name or number is already taken. Inspect the base
image before resolving any conflict; do not silently create duplicate IDs.

```bash
# Input is hidden in an interactive Bash terminal. Do not use `set -x`.
read -r -s -p 'NGC API key: ' NGC_API_KEY; echo
export NGC_API_KEY

printf '%s' "$NGC_API_KEY" | \
  docker login nvcr.io --username '$oauthtoken' --password-stdin

export PRIVATE_IMAGE='registry.example.com/your-team/nemotron-transcribe-runner:1.0.0'
docker pull nvcr.io/nim/nvidia/nemotron-transcribe:1.0.0
docker build --pull -t "$PRIVATE_IMAGE" -f Dockerfile .

# Authenticate separately to your own registry if necessary.
docker push "$PRIVATE_IMAGE"
```

For reproducibility, record the base image digest and use an approved digest
in your own build pipeline rather than relying on a mutable tag. NVIDIA's
official image CMD is `/opt/nim/start_server.sh` in the published layer
metadata. Verify the exact image you pull, since tags and packaging may change:

```bash
docker image inspect "$PRIVATE_IMAGE" \
  --format 'User={{json .Config.User}} Entrypoint={{json .Config.Entrypoint}} Cmd={{json .Config.Cmd}}'

# Shell-only inspection: does not start the NIM or require a GPU.
bash scripts/inspect-image.sh "$PRIVATE_IMAGE"
```

Review and follow applicable image and model licenses when inspecting or
redistributing files. `scripts/inspect-image.sh` runs a shell and reads files;
it does not prove NIM startup or its write behavior.

## 2. Configure the manifest

Edit **one** value in `k8s/base/kustomization.yaml`: set `images[0].newName`
to the repository part of your image. Set `newTag` if you changed the tag.
For example, for `registry.corp.example/ai/nemotron-transcribe-runner:1.0.0`:

```yaml
images:
  - name: registry.example.com/your-team/nemotron-transcribe-runner
    newName: registry.corp.example/ai/nemotron-transcribe-runner
    newTag: 1.0.0
```

Both containers are transformed together. Add `imagePullSecrets` to the Pod
if your cluster cannot already pull your **derived-image registry**. If your
cluster contains several GPU types, add the node selector matching your real
H100/H200 node label. Update CPU, RAM and storage limits to fit your node.

The default selector is `precision=fp8,concurrency=high`. For a first
low-concurrency comparison, change it to `precision=fp8,concurrency=low`.
Hopper H100/H200 use FP8 or BF16, not native Blackwell NVFP4.

The deployment uses `Recreate` because a one-GPU node cannot normally start a
second one-GPU rollout pod while the old one occupies the GPU. Expect
downtime during replacement. No external ingress or authentication is set up;
the included Service is `ClusterIP` for controlled internal access.

## 3. Create the Secret and deploy

The following commands mutate **your Kubernetes cluster**. Run them only in the
intended context. The key is read from the shell environment; do not paste the
literal token into a manifest or commit it. Control access to Kubernetes
Secrets and to the Pod environment according to your cluster policy.

```bash
kubectl config current-context
kubectl create namespace nemotron-asr --dry-run=client -o yaml | kubectl apply -f -

kubectl -n nemotron-asr create secret generic nim-ngc-key \
  --from-literal=NGC_API_KEY="$NGC_API_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -

# Preview the complete rendered objects and verify image names before applying.
kubectl kustomize k8s/base
kubectl apply -k k8s/base
kubectl -n nemotron-asr rollout status deployment/nemotron-transcribe --timeout=70m
kubectl -n nemotron-asr logs deployment/nemotron-transcribe -c nim --follow
```

The base deployment uses an `emptyDir` at `/tmp`. The downloaded model cache
survives a **container restart in the same Pod**, but is lost when the Pod is
deleted or replaced. Startup can involve downloading many gigabytes and
compiling/warming kernels; the startup probe allows up to 60 minutes. Tune
probe and backend startup timeouts to your environment.

### Optional: retain the model cache across Pod replacement

Instead of the base, use the persistent overlay:

```bash
kubectl kustomize k8s/persistent
kubectl apply -k k8s/persistent
```

It adds a 100 GiB `ReadWriteOnce` PVC mounted **inside** `/tmp` at
`/tmp/nim-cache`. Other temporary runtime state stays on the `/tmp` emptyDir.
Set `storageClassName` in `k8s/persistent/pvc.yaml` if needed. `fsGroup: 10000`
can make volumes group-writable only when the volume and CSI driver support
the necessary permission handling; provision ownership/access appropriately,
especially on root-squashed NFS. Check mounting order and access with your CSI
driver. The overlay is intended for one replica; use a separate cache per
replica or a deliberately supported shared-cache design when scaling.

NVIDIA says a complete materialized workspace can also be pre-staged and
`NIM_DISABLE_MODEL_DOWNLOAD=true` used for download-disabled startup. Its
procedure requires **all** selected-profile files including
`checkpoint/checksums.blake3`; a blob cache alone is insufficient. See the
[vendor procedure](https://docs.nvidia.com/nim/speech/latest/asr/deploy-asr-models/nemotron-transcribe.html#reuse-local-models-without-downloads).
The NIM still needs writable runtime/compiler locations and disabling model
downloads does not imply all networking or telemetry is disabled.

## 4. Verify identity, filesystem and the endpoint

```bash
kubectl -n nemotron-asr get pods -l app=nemotron-transcribe
bash scripts/check-pod.sh

# In a separate terminal:
kubectl -n nemotron-asr port-forward service/nemotron-transcribe 9000:9000
```

```bash
curl -fsS http://127.0.0.1:9000/v1/health/ready
curl -fsS http://127.0.0.1:9000/v1/models

# Replace with an actual WAV, FLAC or Ogg Opus recording.
curl -fsS http://127.0.0.1:9000/v1/audio/transcriptions \
  -F 'file=@arabic.wav' \
  -F 'language=ar'
```

The response is a transcript JSON object. The model field is optional for a
single-model NIM; if supplied, use the exact ID reported by `/v1/models`.
The image supports offline complete-file input, not live microphone streaming.

Review startup logs, configured security context, the image entrypoint and
runtime mounts. `readOnlyRootFilesystem: true` protects the image's root
filesystem, but it does **not** make all kernel/runtime-provided mounts
read-only: Kubernetes/container runtimes typically expose writable `/dev`,
`/dev/shm`, or `/proc` mounts. The scaffold adds no writable application
volume outside `/tmp`, but does not claim those runtime mounts are absent.
If your policy forbids every writable mount outside `/tmp`, inspect and resolve
those runtime mounts with your platform team; do not infer compliance from the
Pod YAML alone. Node/GPU driver behavior must also be assessed separately.

NVIDIA's LLM NIM documentation warns that JIT-generated code may need an
**executable** writable filesystem. That statement is not a guarantee for this
Speech image, but check whether your `/tmp` mount is `noexec` if kernel loading
fails. If it is, reconcile that requirement with your policy; do not silently
weaken security settings. The stock Docker example uses `--ipc=host`; this
Kubernetes scaffold deliberately does not request host IPC. If the target
image requires a larger shared-memory mount, its security impact and path must
be resolved with your platform team.

NVIDIA recommends an open-file limit of 65,536 at high load and warns below
4,096. Kubernetes has no standard container `ulimits` field: arrange the limit
through your node/container runtime configuration, and inspect `ulimit -n`.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `ImagePullBackOff` | Image name, internal registry access and `imagePullSecrets`. |
| Pod remains `Pending` | GPU device plugin/available GPU, node selector, CPU/RAM and ephemeral-storage reservations, PVC binding. |
| Init container cannot write `/tmp/nim-cache` | Check `fsGroup`, volume driver permissions and PVC ownership; no root init container is supplied. |
| Download/auth failure | `nim-ngc-key`, NGC entitlement and egress. Do not print the key into logs. |
| Read-only or permission error under `/opt`, `/run`, `/var`, or `/etc` | The image may use a hard-coded path or ignore an assumed variable. Inspect its shipped startup files and obtain the image-specific supported relocation. Keep the strict policy; do not claim success by disabling read-only root or mounting writable volumes outside `/tmp`. |
| `getpwuid()` cannot resolve UID 10000 | Verify the derived image was built/pushed, the Pod uses it, and `runner` exists in `/etc/passwd`. |
| Shared object or JIT failure | Inspect whether the temporary/cache mount allows execution and whether the image needs shared memory. |
| No ready endpoint / repeated restarts | Inspect `kubectl describe pod`, `kubectl logs -c nim --previous`, storage, driver compatibility, backend/startup timeouts and GPU allocations. |

## Source code and further reading

- [NVIDIA NIM deployment guide](https://docs.nvidia.com/nim/speech/latest/asr/deploy-asr-models/nemotron-transcribe.html)
- [NVIDIA Speech NIM Helm guide](https://docs.nvidia.com/nim/speech/latest/deployment/helm.html)
- [NVIDIA NeMo Speech repository](https://github.com/NVIDIA-NeMo/Speech)
- [Open vLLM repository](https://github.com/vllm-project/vllm)
- [NVIDIA Nemotron Transcribe cookbook](https://github.com/NVIDIA-NeMo/Nemotron/tree/main/usage-cookbook/Nemotron-3.5-Transcribe)
- [NVIDIA model card and open vLLM instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8)
- [NVIDIA LLM/VLM NIM writable-path documentation](https://docs.nvidia.com/nim/large-language-models/_2.0.13/2.0.13/reference/environment-variables.html)
- [Simplismart benchmark and deployment offering](https://simplismart.ai/blog/nvidia-nemotron-3-5-transcribe)

The NeMo Speech and vLLM repositories expose the open serving path. They are
not established as the complete source of the separately optimized NIM image.
NVIDIA's NGC catalog describes the NIM container under NVIDIA proprietary
software terms. Inspect the files actually shipped in your image where the
license permits; some components may be scripts, packages or binaries, and an
image is not necessarily a complete buildable source repository.

Simplismart publishes an inference-service offer and has public GitHub forks,
but the research behind this scaffold did not find an open-source image or
repository identified as containing the full 3,747 RTFx Nemotron serving
stack. Its article offers managed/customer-cloud/on-prem deployment. Ask the
company for its precise licensing and delivery terms if that path is relevant.

## Local static checks

```bash
python3 scripts/validate-manifests.py
bash -n scripts/inspect-image.sh
bash -n scripts/check-pod.sh
```

These checks inspect the files in this scaffold. They do not replace `kubectl`
server-side validation, an image build, a GPU start, a filesystem audit, or a
real Arabic transcription/concurrency test.
