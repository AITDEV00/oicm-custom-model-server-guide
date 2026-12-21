#!/usr/bin/env python3
"""Read-only verification of the Al Ain Harbor Karpo Decision tag against the local image.

The registry manifest lists compressed layer digests, while Podman's
RootFS.Layers holds uncompressed diff_ids. The valid check is registry
config.rootfs.diff_ids against the local RootFS.Layers, after the config
digests match. No credentials are printed and nothing is written.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import urllib.error
import urllib.request

REGISTRY = 'registry.adeoaiengine.ecouncil.ae'
REPO = 'openinnovationai/platform/mlops/mlops-serving/karpo-decision'
DEFAULT_IMAGE = 'localhost/oicm/karpo-decision:31b-fp8-cu130-amd64'


def local_manifest(image: str) -> tuple[str, list[str], int]:
    raw = subprocess.run(
        ['podman', 'image', 'inspect', image],
        check=True, capture_output=True, text=True,
    ).stdout
    doc = json.loads(raw)[0]
    config_digest = doc.get('Id', '')
    if not config_digest.startswith('sha256:'):
        config_digest = 'sha256:' + config_digest
    layers = doc.get('RootFS', {}).get('Layers', [])
    return config_digest, layers, int(doc.get('Size', 0) or 0)


def credentials(store: str | None) -> tuple[str, str]:
    named = Path(store).expanduser() if store else None
    if named and not named.suffix == '.json':
        raw = named.read_text().strip()
        user, sep, secret = raw.partition(':')
        if not (sep and user and secret):
            raise SystemExit('Protected file must be user:password')
        return user, secret
    paths = [named] if named else [
        Path('/run/user') / str(os.getuid()) / 'containers/auth.json',
        Path.home() / '.docker/config.json',
        Path.home() / '.config/containers/auth.json',
    ]
    for candidate in paths:
        if candidate and candidate.is_file():
            content = candidate.read_text()
            if content.startswith('authfile:'):
                return credentials(content.removeprefix('authfile:').strip())
            doc = json.loads(content)
            if doc.get('credStore') or doc.get('credsStore'):
                raise SystemExit('Protected credential helper configured; use its standard registry tooling.')
            entry = (doc.get('auths') or {}).get(REGISTRY)
            if isinstance(entry, dict) and entry.get('auth'):
                try:
                    raw = base64.b64decode(entry['auth'], validate=True).decode()
                except (ValueError, UnicodeDecodeError, binascii.Error):
                    raise SystemExit('Invalid inline basic auth in protected store') from None
                user, sep, secret = raw.partition(':')
                if sep:
                    return user, secret
    raise SystemExit('Protected registry store not configured.')


def query(url: str, headers: dict, ctx: ssl.SSLContext):
    request = urllib.request.Request(url, headers=headers)
    try:
        return urllib.request.urlopen(request, context=ctx, timeout=90)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'Registry GET returned HTTP {exc.code}; body suppressed') from None


def verify(store: str | None, image: str, tag: str | None, check_blobs: bool,
           tls_ca: str | None, insecure: bool) -> int:
    user, secret = credentials(store)
    auth = base64.b64encode(f'{user}:{secret}'.encode()).decode()
    headers = {
        'Authorization': 'Basic ' + auth,
        'Accept': 'application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json',
    }
    ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context(cafile=tls_ca)
    image_tag = tag or image.rsplit(':', 1)[-1]
    ref = f'{REGISTRY}/{REPO}:{image_tag}'
    config_digest, local_diff_ids, size = local_manifest(image)

    print(f'local image : {image}')
    print(f'local config: {config_digest}')
    print(f'local layers: {len(local_diff_ids)}')
    print(f'local size  : {size / 1024**3:.2f} GiB')
    print(f'registry ref: {ref}')

    with query(f'https://{REGISTRY}/v2/{REPO}/manifests/{image_tag}', headers, ctx) as response:
        if response.status != 200:
            raise SystemExit(f'manifest GET returned {response.status}')
        body = response.read()
        served_digest = response.headers.get('Docker-Content-Digest')
    manifest = json.loads(body)
    served_config = (manifest.get('config') or {}).get('digest')
    served_layers = manifest.get('layers', [])

    failures = []
    if served_config != config_digest:
        failures.append(f'config digest: registry {served_config} != local {config_digest}')
    if not failures:
        with query(f'https://{REGISTRY}/v2/{REPO}/blobs/{served_config}', headers, ctx) as response:
            if response.status != 200:
                raise SystemExit(f'config blob GET returned {response.status}')
            served_cfg = json.loads(response.read())
        remote_diff_ids = served_cfg.get('rootfs', {}).get('diff_ids', [])
        if len(remote_diff_ids) != len(local_diff_ids):
            failures.append(f'layer count: registry {len(remote_diff_ids)} != local {len(local_diff_ids)}')
        elif remote_diff_ids != local_diff_ids:
            bad = [i for i, (a, b) in enumerate(zip(remote_diff_ids, local_diff_ids)) if a != b]
            failures.append(f'layer diff_ids differ at {len(bad)} of {len(local_diff_ids)} positions (first: {bad[0]})')
    if failures:
        for failure in failures:
            print(f'FAIL: {failure}', file=sys.stderr)
        return 1

    print(f'PASS: manifest served, Docker-Content-Digest={served_digest}')
    print('PASS: config matches local image')
    print(f'PASS: all {len(served_layers)} layer diff_ids match local image')

    if check_blobs:
        print('Checking blobs (downloads the whole image)...')
        for item in [manifest['config'], *manifest.get('layers', [])]:
            digest = item['digest']
            expected_size = item['size']
            h = hashlib.sha256()
            read = 0
            with query(f'https://{REGISTRY}/v2/{REPO}/blobs/{digest}', headers, ctx) as response:
                while chunk := response.read(16 * 1024 * 1024):
                    h.update(chunk)
                    read += len(chunk)
            if read != expected_size:
                print(f'FAIL: {digest} size {read} != {expected_size}', file=sys.stderr)
                return 1
            if h.hexdigest() != digest.split(':', 1)[1]:
                print(f'FAIL: {digest} SHA-256 mismatch', file=sys.stderr)
                return 1
        print(f'PASS: config and all {len(served_layers)} blobs hashed cleanly')

    print('RUNTIME IMAGE ONLY: no deployment was changed')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auth-store', help='Standard auth.json, authfile:<file>, or protected user:password file')
    parser.add_argument('--image', default=DEFAULT_IMAGE, help='local podman image ref')
    parser.add_argument('--tag', help='registry tag (default: tag on --image)')
    parser.add_argument('--check-blobs', action='store_true', help='also download and hash config plus all layers')
    parser.add_argument('--tls-ca-bundle', help='trusted CA bundle')
    parser.add_argument('--insecure-registry', action='store_true', help='scoped Al Ain Harbor TLS exception')
    args = parser.parse_args()
    if args.tls_ca_bundle and args.insecure_registry:
        parser.error('choose --tls-ca-bundle or --insecure-registry, not both')
    return verify(args.auth_store, args.image, args.tag, args.check_blobs,
                  args.tls_ca_bundle, args.insecure_registry)


if __name__ == '__main__':
    raise SystemExit(main())
