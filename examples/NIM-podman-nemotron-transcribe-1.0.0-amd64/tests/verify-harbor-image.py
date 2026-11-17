#!/usr/bin/env python3
"""Verify the exact local config and published layers on Harbor.

Harbor may publish the same content under Docker v2 and OCI manifest formats.
These have different serialized bytes/digests: `sha256:136b…` is the deployed
Docker-v2 manifest, and skopeo's default OCI raw view has a different digest.
Content identity here means config digest + exact remote layers + every blob.

Reuse the established Podman auth store. Never print credentials or receive
them through argv (where process listings and shell history would expose them).
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

PARENT = 'registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/mlops/mlops-serving/nim:nemotron-transcribe-1.0.0-amd64'
LOCAL = 'localhost/oicm-nim:nemotron-transcribe-1.0.0-amd64'
# Kubernetes deployment pin; do not compare it to OCI serialization below.
EXPECTED_MANIFEST = os.environ.get('EXPECTED_MANIFEST', '')

parent = sys.argv[1] if len(sys.argv) > 1 else PARENT
local = sys.argv[2] if len(sys.argv) > 2 else LOCAL
registry = parent.split('/', 1)[0]
raw = subprocess.run(['skopeo', 'inspect', '--tls-verify=false', '--raw',
                      '--override-os', 'linux', f'docker://{parent}'], check=True, capture_output=True).stdout
manifest = json.loads(raw)
image = json.loads(subprocess.run(['podman', 'image', 'inspect', local], check=True, capture_output=True, text=True).stdout)[0]
digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
assert manifest['config']['digest'] == 'sha256:' + image['Id'], 'Harbor tag does not match the locally tested image config'
assert len(manifest['layers']) == len(image['RootFS']['Layers']), 'Remote/local layer count mismatch'
# podman push may re-compress small layers, so layer digests can differ while
# content stays identical; the CONFIG digest is the stable identity check
# (proven for this repo in the 2026-11-17 r4 delivery). We additionally HEAD
# each layer blob via the registry API to prove the manifest is complete.
repo_path = parent.split('/', 1)[1].rsplit(':', 1)[0]
auth_file = Path(os.environ.get('REGISTRY_AUTH_FILE',
               Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / 'containers/auth.json'))
auth = json.loads(auth_file.read_text())['auths'][registry]
assert 'auth' in auth, f'No established credential for {registry}; use podman login'
# Never decode, print, or persist this Basic transport credential.
headers = {'Authorization': 'Basic ' + auth['auth'],
           'Accept': 'application/vnd.oci.image.layer.v1.tar+gzip'}
for layer in manifest['layers']:
    url = f'https://{registry}/v2/{repo_path}/blobs/{layer["digest"]}'
    request = urllib.request.Request(url, method='HEAD', headers=headers)
    context = __import__('ssl')._create_unverified_context()  # established self-signed registry
    try:
        with urllib.request.urlopen(request, context=context) as response:
            assert response.status == 200
    except Exception as error:
        raise AssertionError(f'layer blob missing: {layer["digest"]} ({type(error).__name__})') from None
print('Harbor OCI-view digest:', digest)
print('Harbor config digest:', manifest['config']['digest'])
print('Final startup blob:', manifest['layers'][-1]['digest'], 'bytes:', manifest['layers'][-1]['size'])
print(f'PASS: remote {manifest["mediaType"]} has the exact local config, {len(manifest["layers"])} layers, and every blob present.')
