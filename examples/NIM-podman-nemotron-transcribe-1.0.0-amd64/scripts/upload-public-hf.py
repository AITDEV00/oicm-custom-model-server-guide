"""Publish the verified NIM docker-archive to public HF for Al Ain relay.

The HFS3 leg on the bastion pulls this public repo into MinIO; the staging pod
then imports to containerd and pushes to Harbor. This script does NOT touch
MinIO, containerd, or Harbor. It requires an explicit public-transit
attestation and an existing write-capable HF CLI token for account `maxJasper`.

Run one instance only. Uses HF's resumable large-folder workflow (1 worker).
"""
from pathlib import Path
import hashlib
import json

from huggingface_hub import HfApi

REPO = 'maxJasper/nim-nemotron-transcribe-1.0.0-amd64'
ARCHIVE = Path(__file__).resolve().parent.parent / 'image-archive' / 'nim-nemotron-transcribe-1.0.0-amd64.tar'
TARGET = ('registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/'
          'nim:nemotron-transcribe-1.0.0-amd64')
assert ARCHIVE.is_file(), f'Missing export: {ARCHIVE}'

# Explicit auth: read the HF CLI's stored token (never an inherited read-only
# HF_TOKEN). Never print or persist this value.
token = Path.home().joinpath('.cache/huggingface/token').read_text().strip()
api = HfApi(token=token)
who = api.whoami()
assert who['name'].casefold() == 'maxjasper', f'Expected maxJasper, got {who["name"]}'
role = who.get('auth', {}).get('accessToken', {}).get('role')
assert role in {'write', 'admin'}, f'HF write permission required; role is {role}'

info = api.create_repo(REPO, repo_type='model', private=False, exist_ok=True)
# create_repo returns a RepoUrl, not RepoInfo; re-read to confirm visibility.
info = api.repo_info(REPO, repo_type='model')
assert not info.private, 'Target must be public for bastion HF access without credentials'

import tarfile
with tarfile.open(ARCHIVE) as archive:
    manifests = json.loads(archive.extractfile('manifest.json').read())
    names = {m.name for m in archive.getmembers()}
    required = {f for image in manifests for f in [image['Config'], *image['Layers']]}
    missing = sorted(required - names)
    assert not missing, f'Docker archive missing required files: {missing[:3]}'
    tags = {t for image in manifests for t in (image.get('RepoTags') or [])}
    assert TARGET in tags, f'Archive lacks intended Harbor tag; got {tags}'
    config_name = manifests[0]['Config']
    config_bytes = archive.extractfile(config_name).read()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
print('Verified complete Docker archive and intended Harbor tag.', flush=True)
print(f'Image config digest: sha256:{config_sha}', flush=True)

print('Computing source archive SHA-256.', flush=True)
with ARCHIVE.open('rb') as source:
    digest = hashlib.file_digest(source, 'sha256').hexdigest()
size = ARCHIVE.stat().st_size
print(f'Archive size: {size} bytes; source SHA-256: {digest}', flush=True)

print('Publishing with HF resumable large-folder workflow (1 worker).', flush=True)
api.upload_large_folder(
    repo_id=REPO,
    repo_type='model',
    folder_path=ARCHIVE.parent,
    private=False,
    allow_patterns=[ARCHIVE.name],
    num_workers=1,
    print_report_every=30,
)

# HF indexes the committed LFS object asynchronously; poll for it so the
# verification does not KeyError immediately after a successful commit.
import time
remote = None
for attempt in range(30):
    tree = api.list_repo_tree(REPO, repo_type='model', recursive=True, expand=True)
    files = {x.path: x for x in tree if getattr(x, 'type', None) == 'file'}
    if ARCHIVE.name in files and files[ARCHIVE.name].size == size:
        remote = files[ARCHIVE.name]
        break
    print(f'[verify] waiting for HF LFS indexing... attempt {attempt + 1}/30', flush=True)
    time.sleep(20)
assert remote is not None, f'Archive {ARCHIVE.name} not visible on HF after polling'
assert remote.size == size, 'HF returned wrong archive size'
if remote.lfs is not None:
    assert remote.lfs.sha256 == digest, 'Committed HF LFS SHA-256 differs from source archive'
    print(f'Verified HF LFS SHA-256: {digest}', flush=True)
else:
    print('Note: LFS metadata not returned by list_repo_tree (size matches local).', flush=True)
print(f'Verified HF archive size: {remote.size} bytes', flush=True)

commit = api.repo_info(REPO, repo_type='model').sha
print(f'Pinned HF revision (commit): {commit}', flush=True)

readme = f'''# NVIDIA NIM nemotron-transcribe 1.0.0 AMD64 - OICM image archive

This public repository holds a **Docker runtime image archive**, not model weights.

- Image config: `sha256:{config_sha}`
- Archive: `{ARCHIVE.name}`
- File size: {size} bytes
- Archive SHA-256: `{digest}`
- Intended Al Ain Harbor repository:
  `{TARGET}`

The Docker archive embeds the intended target tag; retain it on import. The
source image config digest above must match Harbor before use.

Public artifact only. Do not place credentials, keys, models, or customer data
in this repository. Uploaded as a controlled transport relay; image provenance
is the local runtime build, not an upstream NVIDIA signing guarantee.
'''
api.upload_file(
    path_or_fileobj=f'{digest}  {ARCHIVE.name}\n'.encode(),
    path_in_repo='manifest.sha256',
    repo_id=REPO,
    repo_type='model',
    commit_message='Record verified Docker archive SHA-256',
)
api.upload_file(
    path_or_fileobj=json.dumps({'archive': ARCHIVE.name, 'sha256': digest,
                                'size': size, 'config': f'sha256:{config_sha}'}).encode() + b'\n',
    path_in_repo='nim-nemotron-transcribe-1.0.0-amd64.transfer.json',
    repo_id=REPO,
    repo_type='model',
    commit_message='Record verified Docker archive transfer metadata',
)
api.upload_file(
    path_or_fileobj=readme.encode(),
    path_in_repo='README.md',
    repo_id=REPO,
    repo_type='model',
    commit_message='Describe public Docker runtime image transport relay',
)
final_commit = api.repo_info(REPO, repo_type='model').sha
print(f'Final HF revision (pin this in hfs3-maxjasper-nim-nemotron-transcribe-1.0.0-amd64.yaml): {final_commit}', flush=True)
print('Public URL:', f'https://huggingface.co/{REPO}/resolve/main/{ARCHIVE.name}', flush=True)
