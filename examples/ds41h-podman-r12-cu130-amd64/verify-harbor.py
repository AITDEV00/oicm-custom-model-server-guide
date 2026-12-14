#!/usr/bin/env python3
"""Read-only verification of an Al Ain Harbor ds41h tag against a local image.

Choose either a LOCAL Podman image or an exported OCI directory with `--oci-dir`.
The latter matches the MinIO/containerd relay. No hardcoded digests are used.
Exported OCI config bytes may differ from Podman's local image ID, so each
source's actual config digest is compared independently from its rootfs.

THE COMPARISON THAT MATTERS (do not "simplify" it):
  The registry manifest lists COMPRESSED layer blob digests. `podman image
  inspect` RootFS.Layers holds UNCOMPRESSED diff_ids. Comparing those two arrays
directly ALWAYS fails, even on a perfectly good push. The only valid check is
the registry CONFIG BLOB's `rootfs.diff_ids` against the local RootFS.Layers,
  which is what this script does once the config digests already match.

Nothing is written, imported, pushed or deployed. Credentials are read from the
existing protected environment (REG_USER / REG_PASS) or the podman login, and
are never printed.

Usage:
  ./verify-harbor.py --insecure-registry --image localhost/oicm/ds41h:r12-cu130-amd64
  ./verify-harbor.py --insecure-registry --image ... --check-blobs

Options:
  --repo   registry repository path (default: the ds41h mlops-serving path)
  --tag    registry tag, default: the tag on --image
  --check-blobs  also download and hash the config + every layer (reads the
                 whole image back; tens of GB)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.request

DEFAULT_REGISTRY = "registry.adeoaiengine.ecouncil.ae"
DEFAULT_REPO = "openinnovationai/platform/mlops/mlops-serving/ds41h"


def local_manifest(image: str) -> tuple[str, list[str], int, list[dict] | None]:
    """Return (config_digest, ordered diff_ids, uncompressed_size) from Podman."""
    raw = subprocess.run(
        ["podman", "image", "inspect", image],
        check=True, capture_output=True, text=True,
    ).stdout
    doc = json.loads(raw)[0]
    config_digest = doc.get("Id", "")
    if not config_digest.startswith("sha256:"):
        config_digest = "sha256:" + config_digest
    layers = doc.get("RootFS", {}).get("Layers", [])
    return config_digest, layers, int(doc.get("Size", 0) or 0), None


def oci_manifest(directory: str) -> tuple[str, list[str], int, list[dict]]:
    """Validate and read the exact OCI export that the relay transfers.

    Index, image-manifest and config blobs are small, so hashing all three here
    prevents an index mismatch from being silently accepted. Layer compressed
    bytes need not be re-downloaded locally: the registry has the same OCI
    manifest/config identifiers and the diff IDs are independently compared.
    """
    root = os.path.abspath(directory)

    def blob(digest: str) -> bytes:
        algorithm, sep, expected = digest.partition(":")
        if sep != ":" or algorithm != "sha256" or len(expected) != 64:
            raise SystemExit(f"unsupported OCI digest: {digest!r}")
        path = os.path.join(root, "blobs", algorithm, expected)
        try:
            data = open(path, "rb").read()
        except OSError as exc:
            raise SystemExit(f"cannot read OCI blob {digest}: {exc.strerror}") from None
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"OCI blob digest mismatch: {digest}")
        return data

    # index.json is not itself in blobs/sha256; read it directly. Every
    # content-addressed index member, including manifest and config, is hashed.
    index_path = os.path.join(root, "index.json")
    with open(index_path, "rb") as source:
        index = json.load(source)
    manifests = index.get("manifests") or []
    if len(manifests) != 1:
        raise SystemExit("expected exactly one image manifest in OCI index")
    manifest = json.loads(blob(manifests[0]["digest"]))
    if manifest.get("config", {}).get("mediaType") not in (
            "application/vnd.oci.image.config.v1+json",
            "application/vnd.docker.container.image.v1+json"):
        raise SystemExit("OCI manifest does not contain a supported image config")
    config_digest = manifest["config"]["digest"]
    cfg = json.loads(blob(config_digest))
    diff_ids = cfg.get("rootfs", {}).get("diff_ids") or []
    if not diff_ids or len(diff_ids) != len(manifest.get("layers", [])):
        raise SystemExit("OCI config and manifest layer counts do not match")
    # The recipe records uncompressed size separately; that informational
    # total is not an OCI-standard config field and does not affect identity.
    return config_digest, diff_ids, 0, manifest.get("layers", [])


def registry_get(url: str, auth: str, ctx: ssl.SSLContext):
    request = urllib.request.Request(url, headers={
        "Authorization": "Basic " + auth,
        "Accept": ("application/vnd.oci.image.manifest.v1+json,"
                   "application/vnd.docker.distribution.manifest.v2+json"),
    })
    try:
        return urllib.request.urlopen(request, context=ctx, timeout=120)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Registry GET {url.split('/v2/')[-1]} -> HTTP "
                         f"{exc.code} (body suppressed)") from None


def resolve_credentials(registry: str) -> tuple[str, str]:
    """Return (user, secret) from REG_USER/REG_PASS, else the podman auth store.

    The workstation is normally already logged in (``podman login``), so
    re-typing a credential podman holds on disk only adds a failure mode and a
    reason to paste secrets into shell history. Nothing here prints or writes
    the secret.
    """
    user = os.environ.get("REG_USER", "")
    secret = os.environ.get("REG_PASS", "")
    if user and secret:
        return user, secret

    candidates = [
        os.environ.get("REGISTRY_AUTH_FILE"),
        f"/run/user/{os.getuid()}/containers/auth.json",
        os.path.expanduser("~/.config/containers/auth.json"),
        os.path.expanduser("~/.docker/config.json"),
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            doc = json.load(open(path))
        except Exception:
            continue
        if doc.get("credStore") or doc.get("credsStore"):
            raise SystemExit("A credential helper is configured; export "
                             "REG_USER and REG_PASS instead.")
        entry = (doc.get("auths") or {}).get(registry) or {}
        blob = entry.get("auth")
        if not blob:
            continue
        raw = base64.b64decode(blob).decode()
        u, sep, s = raw.partition(":")
        if sep:
            print(f"registry auth: reusing podman login for {registry} "
                  f"(user {u})", file=sys.stderr)
            return u, s

    raise SystemExit(
        f"No registry credential for {registry}. Run 'make login' "
        f"(podman login {registry}) or export REG_USER and REG_PASS. "
        "No default credential is stored in this repository."
    )


def verify(image: str, registry: str, repo: str, tag: str, check_blobs: bool,
           insecure: bool, tls_ca: str | None, oci_dir: str | None) -> int:
    user, secret = resolve_credentials(registry)
    auth = base64.b64encode(f"{user}:{secret}".encode()).decode()
    ctx = (ssl._create_unverified_context() if insecure
           else ssl.create_default_context(cafile=tls_ca))

    if oci_dir:
        config_digest, layers, size, expected_manifest_layers = oci_manifest(oci_dir)
    else:
        config_digest, layers, size, expected_manifest_layers = local_manifest(image)
    ref = f"{registry}/{repo}:{tag}"
    print(f"source      : {'OCI export ' + oci_dir if oci_dir else image}")
    print(f"source config: {config_digest}")
    print(f"source layers: {len(layers)}")
    if size:
        print(f"Podman image size: {size / 1024**3:.2f} GiB")
    print(f"registry ref: {ref}")

    with registry_get(f"https://{registry}/v2/{repo}/manifests/{tag}",
                      auth, ctx) as resp:
        if resp.status != 200:
            raise SystemExit(f"manifest GET returned {resp.status}")
        body = resp.read()
        served_digest = resp.headers.get("Docker-Content-Digest")

    manifest = json.loads(body)
    served_config = (manifest.get("config") or {}).get("digest")
    served_layers = [l["digest"] for l in manifest.get("layers", [])]

    failures: list[str] = []
    if served_config != config_digest:
        failures.append(f"config digest: registry {served_config} != source "
                        f"{config_digest}")
    if expected_manifest_layers is not None:
        expected_blobs = [(item["digest"], item["size"])
                          for item in expected_manifest_layers]
        served_blobs = [(item["digest"], item["size"])
                        for item in manifest.get("layers", [])]
        if expected_blobs != served_blobs:
            failures.append("ordered compressed OCI layer identities differ from source")

    # Comparing manifest layer digests against `podman image inspect` Layers is
    # WRONG and always fails: the manifest lists COMPRESSED blob digests, while
    # the local Layers array holds the UNCOMPRESSED diff_ids. The authoritative
    # comparison is registry config.rootfs.diff_ids vs local RootFS.Layers.
    # Only fetch the config blob when the config digest itself matched, so we
    # never compare content that is already known to be a different image.
    if not failures:
        with registry_get(
                f"https://{registry}/v2/{repo}/blobs/{served_config}",
                auth, ctx) as resp:
            if resp.status != 200:
                raise SystemExit(
                    f"config blob GET returned {resp.status} for {served_config}")
            served_cfg = json.loads(resp.read())
        remote_diff_ids = served_cfg.get("rootfs", {}).get("diff_ids", [])
        if len(remote_diff_ids) != len(layers):
            failures.append(f"layer count: registry {len(remote_diff_ids)} != "
                            f"local {len(layers)}")
        elif remote_diff_ids != layers:
            bad = [i for i, (a, b)
                   in enumerate(zip(remote_diff_ids, layers)) if a != b]
            failures.append(
                f"layer diff_ids differ at {len(bad)} of {len(layers)} "
                f"positions (first: index {bad[0]})")

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1

    print(f"PASS: manifest served, Docker-Content-Digest={served_digest}")
    print(f"PASS: config matches source image")
    if expected_manifest_layers is not None:
        print("PASS: ordered compressed OCI layers match source manifest")
    print(f"PASS: all {len(served_layers)} layer diff_ids match source image")

    if check_blobs:
        print("Checking blobs (this downloads the whole image)...")
        for item in [manifest["config"], *manifest.get("layers", [])]:
            digest = item["digest"]
            expected_size = item["size"]
            h = hashlib.sha256()
            read = 0
            with registry_get(f"https://{registry}/v2/{repo}/blobs/{digest}",
                              auth, ctx) as resp:
                while chunk := resp.read(16 * 1024 * 1024):
                    h.update(chunk)
                    read += len(chunk)
            if read != expected_size:
                print(f"FAIL: {digest} size {read} != {expected_size}",
                      file=sys.stderr)
                return 1
            if h.hexdigest() != digest.split(":")[1]:
                print(f"FAIL: {digest} SHA-256 mismatch", file=sys.stderr)
                return 1
        print(f"PASS: config and all {len(served_layers)} blobs hashed cleanly")

    print("RUNTIME IMAGE ONLY: no deployment was changed")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="local Podman image ref")
    source.add_argument("--oci-dir", help="exported OCI directory used by the relay")
    p.add_argument("--registry", default=DEFAULT_REGISTRY)
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--tag", help="registry tag (default: tag on --image)")
    p.add_argument("--check-blobs", action="store_true",
                   help="also download and hash config + every layer")
    p.add_argument("--tls-ca-bundle", help="trusted CA bundle, if available")
    p.add_argument("--insecure-registry", action="store_true",
                   help="scoped to the Al Ain Harbor certificate only")
    a = p.parse_args()
    if a.tls_ca_bundle and a.insecure_registry:
        p.error("choose --tls-ca-bundle or --insecure-registry, not both")
    tag = a.tag or (a.image.rsplit(":", 1)[1] if a.image and ":" in a.image else "latest")
    return verify(a.image or a.oci_dir, a.registry, a.repo, tag, a.check_blobs,
                  a.insecure_registry, a.tls_ca_bundle, a.oci_dir)


if __name__ == "__main__":
    sys.exit(main())
