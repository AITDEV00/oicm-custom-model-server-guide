"""Upload the validated, pristine NIM FP8 workspace to `maxJasper` on HF.

Only the 37-file tree under checkpoint/ is uploaded. No symlinks are followed to
container paths: an earlier prefix-map copy produced this self-contained export.
The previous image relay repo is intentionally not modified.

Prerequisites:
- NIM workspace already passed vendor validate_path on the pristine export
- HF CLI write token is already stored in ~/.cache/huggingface/token
- run one upload only, with a single HF worker for the large shards
"""
from pathlib import Path
import hashlib
import json
import time
from huggingface_hub import HfApi

REPO = 'maxJasper/nemotron-transcribe-3.5-fp8-nim'
SOURCE = Path.home() / 'nim-mat/export'
EXPECTED = {
    '.node.sha256', 'SHA256SUMS', 'build-report.md', 'calibration_record.json',
    'chat_guard_ids.json', 'chat_template.jinja', 'checksums.blake3', 'config.json',
    'ctc/head_provenance.json', 'ctc/timestamp_head.json',
    'ctc/timestamp_head.safetensors', 'ctc/tokenizer.model',
    'dflash2/config.json', 'dflash2/model.safetensors', 'generation_config.json',
    'hf_quant_config.json', 'llm_backbone/config.json', 'manifest.json',
    'manifest.json.before-ctc-bf16-20261023T040012044093Z.bak',
    'model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors',
    'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors',
    'model.safetensors.index.json', 'mtp_draft/config.json',
    'mtp_draft/generation_config.json', 'mtp_draft/model-00001-of-00001.safetensors',
    'mtp_draft/model.safetensors.index.json', 'mtp_draft/mtp_draft_summary.json',
    'mtp_draft/tokenizer.json', 'mtp_draft/tokenizer_config.json',
    'perception.safetensors', 'processor_config.json', 'registration.json',
    'runtime_config.json', 'tokenizer.json', 'tokenizer_config.json',
}

assert SOURCE.is_dir(), f'Missing export directory: {SOURCE}'
local_files = {str(p.relative_to(SOURCE)) for p in SOURCE.rglob('*') if p.is_file()}
expected_tree = {f'checkpoint/{n}' for n in EXPECTED}
assert local_files == expected_tree, (
    f'Tree differs from validated export. Missing={expected_tree-local_files}; extra={local_files-expected_tree}')
assert not any(p.is_symlink() for p in SOURCE.rglob('*')), 'Export must contain real files, no symlinks'

checkpoint = SOURCE / 'checkpoint'
manifest = json.loads((checkpoint / 'manifest.json').read_text())
runtime = json.loads((checkpoint / 'runtime_config.json').read_text())
precision = manifest['components']['decoder']['precision']
assert precision == 'fp8'
print(f'Validated local 37-file workspace. Decoder precision={precision}', flush=True)
print(f'Runtime profile={runtime["runtime"]["profile_name"]}', flush=True)

token = Path.home().joinpath('.cache/huggingface/token').read_text().strip()
api = HfApi(token=token)
who = api.whoami()
assert who['name'].casefold() == 'maxjasper', f'Expected maxJasper, got {who["name"]}'
role = who.get('auth', {}).get('accessToken', {}).get('role')
assert role in {'write', 'admin'}, f'HF write permission required; role={role}'
api.create_repo(REPO, repo_type='model', private=False, exist_ok=True)
assert not api.repo_info(REPO, repo_type='model').private, 'hfs3 relay needs public read access'
print(f'Using existing write-capable token for {who["name"]}. Target={REPO} (public)', flush=True)

print('Verifying uploaded objects after remote LFS indexing (not a deep local rehash).', flush=True)
# upload_large_folder is resumable and computes LFS hashes per object. Four 8-16 GiB
# shards are anticipated; large SHA-256 printing is enabled for checkpoint records.
api.upload_large_folder(
    repo_id=REPO,
    repo_type='model',
    folder_path=SOURCE,
    allow_patterns=['checkpoint/**'],
    num_workers=1,
    print_report_every=30,
)

local = {str(p.relative_to(SOURCE)): p for p in SOURCE.rglob('*') if p.is_file()}
for attempt in range(60):
    tree = api.list_repo_tree(REPO, repo_type='model', recursive=True, expand=True)
    remote = {x.path: x for x in tree if getattr(x, 'type', None) == 'file'}
    expected_remote = {f'checkpoint/{n}' for n in EXPECTED}
    if expected_remote <= set(remote):
        missing = [n for n in expected_remote if remote[n].size != local[n[len('checkpoint/'):]].stat().st_size]
        if not missing:
            break
    print(f'[verify] waiting for remote indexing, attempt {attempt+1}/60', flush=True)
    time.sleep(20)
else:
    raise RuntimeError('HF tree is incomplete after upload')

lfs_verified = []
for name in EXPECTED:
    r = remote[f'checkpoint/{name}']
    p = local[f'checkpoint/{name}']
    assert r.size == p.stat().st_size
    if r.lfs:
        # Recompute ONLY LFS-backed object hashes; the use of LFS is what verifies
        # large files bytes, not skipped upload chunks.
        with p.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        assert r.lfs.sha256 == digest, f'LFS sha mismatch: {name}'
        lfs_verified.append(name)
print(f'Remote file sizes verified for all {len(EXPECTED)} objects.', flush=True)
print(f'LFS SHA-256 independently verified for {len(lfs_verified)} large objects:', flush=True)
for name in lfs_verified: print(f'  {name}', flush=True)

core_commit = api.repo_info(REPO, repo_type='model').sha
print(f'Core workspace revision: {core_commit}', flush=True)
(SOURCE / 'WORKSPACE-TRANSFER.json').write_text(json.dumps({
    'artifact': 'NIM nemotron-transcribe FP8 model workspace',
    'ngc_artifact': 'fp8-26.10.6',
    'file_count': len(EXPECTED),
    'path_prefix': 'checkpoint/',
    'decoder_precision': precision,
    'factory_profile_name': runtime['runtime']['profile_name'],
    'supplier': 'NVIDIA NIM 1.0.0 materialized and vendor-validated',
    'core_revision_without_provenance': core_commit,
}, indent=2) + '\n')
print('Metadata staged in WORKSPACE-TRANSFER.json (no credentials).', flush=True)
print('NEXT: upload provenance README + WORKSPACE-TRANSFER.json separately, then pin the final commit.', flush=True)
