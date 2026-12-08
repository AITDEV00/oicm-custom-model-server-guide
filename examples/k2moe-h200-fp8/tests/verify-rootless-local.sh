#!/usr/bin/env bash
# Rootless/read-only regression tests for this image; no GPU or model is loaded.
# Usage: run this script on the host with IMAGE_REF=localhost/<tested-tag>.
set -euo pipefail
IMAGE_REF="${IMAGE_REF:?Set IMAGE_REF to the candidate image tag}"
command -v docker >/dev/null

run_tmp_probe() {
  local user_opts=("$@")
  docker run --rm --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges "${user_opts[@]}" \
    --tmpfs /tmp:rw,nosuid,nodev,mode=1777 \
    --tmpfs /dev/shm:rw,nosuid,nodev,exec,size=5g \
    "${IMAGE_REF}" python3 -c '
import grp, importlib, os, pwd
assert (os.geteuid(), os.getegid()) == (10000, 10000)
assert pwd.getpwuid(10000).pw_dir == "/tmp"
assert grp.getgrgid(10000).gr_name == "runner"
required = {
 "HOME": "/tmp", "TMPDIR": "/tmp", "XDG_CACHE_HOME": "/tmp/.cache",
 "HF_HOME": "/tmp/hf", "HF_HUB_CACHE": "/tmp/hf/hub",
 "UV_CACHE_DIR": "/tmp/uv-cache", "PIP_CACHE_DIR": "/tmp/pip-cache",
 "VLLM_CACHE_ROOT": "/tmp/vllm-cache",
 "VLLM_CONFIG_ROOT": "/tmp/vllm-config",
 "FLASHINFER_WORKSPACE_BASE": "/tmp",
 "TORCH_EXTENSIONS_DIR": "/tmp/torch-extensions",
 "TVM_FFI_CACHE_DIR": "/tmp/tvm-ffi",
}
for key, expected in required.items(): assert os.environ[key] == expected, key
for key in ["HF_XET_CACHE", "HF_TOKEN_PATH",
            "HF_STORED_TOKENS_PATH", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"]:
    assert os.environ[key].startswith("/tmp/"), key
from flashinfer.jit import env as flashinfer_env
from pathlib import Path
assert flashinfer_env.FLASHINFER_CUBIN_DIR == Path("/usr/local/lib/python3.12/dist-packages/flashinfer_cubin/cubins")
assert flashinfer_env.FLASHINFER_CACHE_DIR == Path("/tmp/.cache/flashinfer")
assert any(p.is_file() for p in flashinfer_env.FLASHINFER_CUBIN_DIR.rglob("*.cubin"))
providers = [p for p in flashinfer_env.FLASHINFER_AOT_PROVIDERS
             if p.provider_id == "sm90a"]
assert providers, ("actual sm90a provider not discovered", flashinfer_env.FLASHINFER_AOT_PROVIDERS)
loader = providers[0]
manifest = Path(loader.jit_cache_dir).parent / "manifest.json"
assert manifest.is_file(), ("missing AOT provider manifest", loader.jit_cache_dir)
assert any(p.suffix == ".so" for p in loader.jit_cache_dir.rglob("*.so"))
print("FLASHINFER_AOT_SM90A_PROVIDER", loader.provider_id, str(loader.jit_cache_dir), manifest)
print("INSTALLED_ASSET_ROOTS", flashinfer_env.FLASHINFER_CUBIN_DIR, loader.jit_cache_dir)
vllm = importlib.import_module("vllm")
import vllm.entrypoints.cli.main, torch
from vllm.config import CacheConfig, SpeculativeConfig
assert CacheConfig(block_size=16, cache_dtype="fp8_e4m3").cache_dtype == "fp8_e4m3"
spec = SpeculativeConfig(method="ngram", num_speculative_tokens=1,
                         prompt_lookup_min=3, prompt_lookup_max=5)
assert (spec.method, spec.num_speculative_tokens) == ("ngram", 1)
from vllm.transformers_utils.configs import K2HorizonConfig
from vllm.transformers_utils.config import get_config
# Exact runtime loader: checkpoint layout plus native compressed-tensors null
# fields and vLLM lazy registration, without model tensors or HF network.
import json, tempfile
minimum = {"architectures":["XllmForCausalLM"], "model_type":"xllm",
 "quantization_config":{"quant_method":"compressed-tensors",
  "quantization_status":"compressed","ignore":[None],
  "config_groups":{"group_0":{"weights":{"strategy":"block",
    "block_structure":[128,128],"num_bits":8,"scale_dtype":None,"zp_dtype":None},
   "input_activations":{"strategy":"group","dynamic":True,"group_size":128}}}}}
with tempfile.TemporaryDirectory(dir="/tmp") as path:
  with open(path + "/config.json", "w") as stream: json.dump(minimum, stream)
  native = get_config(path, trust_remote_code=False, hf_overrides_kw={
      "max_position_embeddings":524288, "eos_token_id":250019})
assert isinstance(native, K2HorizonConfig)
assert (native.max_position_embeddings, native.eos_token_id) == (524288, 250019)
assert native.quantization_config == minimum["quantization_config"]
from vllm.model_executor.models import ModelRegistry
assert "K2HorizonForCausalLM" in ModelRegistry.get_supported_archs()
from vllm.reasoning import ReasoningParserManager
assert ReasoningParserManager.get_reasoning_parser("k2_horizon")
from vllm.tool_parsers import ToolParserManager
assert ToolParserManager.get_tool_parser("multi_format").__name__ == "MultiFormatToolParser"
print("ROOTLESS_IMPORTS_OK", vllm.__version__, torch.__version__)
print("NATIVE_CONFIG_TOOL_REASONING_AND_OPTIONS_OK; H200 acceptance remains separate")
'
}

printf 'Checking non-root native source readability (full model metadata checked from PVC during inventory)\n'
docker run --rm --network none --read-only --user 10000:10000 --entrypoint python3 \
  "${IMAGE_REF}" -c '
from pathlib import Path
for path in Path("/usr/local/lib/python3.12/dist-packages/vllm").rglob("*"):
    if path.is_file() and ("k2_horizon" in str(path) or "multi_format_tool_parser" in path.name):
        assert path.stat().st_mode & 0o004, (oct(path.stat().st_mode), str(path))
print("NON_ROOT_NATIVE_SOURCE_READABILITY_OK")
'

expect_exit() {
  local expected="$1"
  shift
  set +e
  "$@"
  local got="$?"
  set -e
  if [[ "$got" -ne "$expected" ]]; then
    printf 'Expected exit %s, got %s: %s\n' "$expected" "$got" "$*" >&2
    exit 1
  fi
}

run_tmp_probe
run_tmp_probe --user 10000:10000 --group-add 39 --group-add 44 --group-add 104 --group-add 109 --group-add 110
expect_exit 71 docker run --rm --network none --read-only --user 0:0 \
  --tmpfs /tmp:rw,mode=1777 "${IMAGE_REF}" /usr/bin/id
expect_exit 72 docker run --rm --network none --read-only --user 10000:0 \
  --tmpfs /tmp:rw,mode=1777 "${IMAGE_REF}" /usr/bin/id
set +e
docker run --rm --network none --read-only --user 10000:10000 \
  --tmpfs /tmp:ro,mode=1777 "${IMAGE_REF}" /usr/bin/id
readonly_tmp_rc="$?"
set -e
[[ "$readonly_tmp_rc" -ne 0 ]] || {
  echo 'Read-only /tmp unexpectedly accepted without failure' >&2
  exit 1
}
printf 'EXPECTED_READONLY_TMP_REJECTION rc=%s (mkdir or explicit writability guard)\n' "$readonly_tmp_rc"
expect_exit 70 docker run --rm --network none --read-only \
  --user 10000:10000 --tmpfs /tmp:rw,mode=1777 \
  -e VLLM_CACHE_ROOT=/opt/uv/cache "${IMAGE_REF}" /usr/bin/id
printf 'PASS: non-root, supplemental groups, denied-root, inescapable tmpfs and stale-cache contracts\n'
printf 'NOT TESTED: GPUs, model weights, 512K kernels, FP8 quality, EOS/chat correctness or CUDA-compatibility libraries\n'
