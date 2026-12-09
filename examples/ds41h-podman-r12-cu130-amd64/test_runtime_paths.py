#!/usr/bin/env python3
"""Tests for runtime_paths.py: the path mapping, the copy fidelity and the
value that survives the launch chain.

Run with the image's own interpreter so the shells used below are the shells the
container runs:

    /srv/ds41h/venv/bin/python test_runtime_paths.py

The style matches test_engram_ensure.py: plain asserts, no pytest (the image does
not ship it). Part 2 needs the release tree at DS41H_IMAGE_HOME and is skipped
with a clear message when it is absent, so the unit tests stay runnable anywhere.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import runtime_paths as rp

FAILED: list[str] = []


def check(name: str, fn) -> None:
    try:
        fn()
    except AssertionError as exc:
        FAILED.append(f"{name}: {exc}")
        print(f"FAIL {name}: {exc}")
    else:
        print(f"ok   {name}")


# ---------------------------------------------------------------------------
# Part 1: the mapping itself
# ---------------------------------------------------------------------------
def test_remap_uses_prefixes_not_names() -> None:
    """Every absolute reference under a mapped root is rewritten, whatever its
    name. This is the property that replaces a list of extension names."""
    image = Path("/srv/ds41h")
    pairs = rp.remap_pairs(image, Path("/tmp/tree"))
    text = "\n".join([
        "export TORCH_EXTENSIONS_DIR=/srv/ds41h/ds41h/fpr/build/torch_extensions",
        "export IDX2F_BUILD=/srv/ds41h/ds41h/fpr/engine/build/idx2f",
        "export C1M_WIDE_BUILD=build_s8mc_k7_r11v15",
        "export MOE_X2_BUILD=/srv/ds41h/ds41h/fpr/engine/build/moe_x2",
        "export AN_EXTENSION_ADDED_LATER=/srv/ds41h/build/native/future",
    ])
    out = rp.remap(text, pairs)
    assert "/srv/ds41h" not in out, out
    assert "/tmp/tree/ds41h/fpr/build/torch_extensions" in out, out
    assert "/tmp/tree/ds41h/fpr/engine/build/idx2f" in out, out
    assert "/tmp/tree/ds41h/fpr/engine/build/moe_x2" in out, out
    assert "/tmp/tree/build/native/future" in out, out
    # a relative value has no prefix and must be left alone
    assert "C1M_WIDE_BUILD=build_s8mc_k7_r11v15" in out, out


def test_remap_respects_name_boundaries() -> None:
    """A mapped root must not eat a longer SIBLING: /image/build2 is not
    /image/build. A path inside the mapped root does move, by design."""
    with tempfile.TemporaryDirectory() as root:
        image = Path(root) / "image"
        pairs = rp.remap_pairs(image, Path(root) / "tree")
        sibling = f"{image}/build2/keep"
        assert rp.remap(f"export X={sibling}", pairs) == f"export X={sibling}"
        inside = f"{image}/build/native/keep"
        moved = rp.remap(f"export X={inside}", pairs)
        assert moved == f"export X={Path(root)}/tree/build/native/keep", moved


def test_remap_is_idempotent() -> None:
    """A reused tree is remapped again; that must be a no-op."""
    pairs = rp.remap_pairs(Path("/srv/ds41h"), Path("/tmp/tree"))
    once = rp.remap("export X=/srv/ds41h/ds41h/fpr", pairs)
    assert rp.remap(once, pairs) == once, once


def test_manifest_targets_reads_any_variable() -> None:
    """The writable check is derived from the manifest, not from a name list."""
    with tempfile.TemporaryDirectory() as root:
        manifest = Path(root) / "prebuilt.env"
        manifest.write_text(
            "export IDX2F_BUILD=/tmp/a\n"
            "export TORCH_EXTENSIONS_DIR=/tmp/b\n"
            "export SOMETHING_NEW=/tmp/c\n"
            "# export COMMENTED=/tmp/d\n"
            "export RELATIVE=not/absolute\n"
        )
        got = rp.manifest_targets(manifest)
        assert got == [
            ("IDX2F_BUILD", Path("/tmp/a")),
            ("TORCH_EXTENSIONS_DIR", Path("/tmp/b")),
            ("SOMETHING_NEW", Path("/tmp/c")),
            ("RELATIVE", Path("not/absolute")),
        ], got


# ---------------------------------------------------------------------------
# Part 2: the copy preserves what the build system inspects
# ---------------------------------------------------------------------------
def _fake_image(root: Path) -> Path:
    image = root / "image"
    fpr = image / "ds41h" / "fpr"
    (fpr / "build" / "torch_extensions" / "route2_ext").mkdir(parents=True)
    (fpr / "kernels" / "moe_stream").mkdir(parents=True)
    # an executable, as the frontend binary and the compiler wrappers are
    lib = fpr / "build" / "torch_extensions" / "route2_ext" / "route2_ext.so"
    lib.write_bytes(b"prebuilt")
    lib.chmod(0o755)
    # a source with a distinctive, old mtime
    source = fpr / "kernels" / "moe_stream" / "route2.cu"
    source.write_text("// source\n")
    os.utime(source, (1_000_000_000, 1_000_000_000))
    # a symbolic link, as $DS41H_BUILD/b2a_r9 is
    (image / "build" / "native").mkdir(parents=True)
    (image / "build" / "native" / "b2a").mkdir()
    (image / "build" / "native" / "b2a_r9").symlink_to("b2a")
    # the generated manifest, naming build-time absolute paths
    (fpr / "build" / "prebuilt.env").write_text(
        f"export IDX2F_BUILD={image}/ds41h/fpr/engine/build/idx2f\n"
        f"export MOE_V4_BUILD={image}/ds41h/fpr/engine/build/moe_v4\n"
        f"export TORCH_EXTENSIONS_DIR={image}/ds41h/fpr/build/torch_extensions\n"
    )
    (image / "DS41H_COMMIT").write_text("deadbeef\n")
    return image


def test_mirror_preserves_modes_mtimes_and_links() -> None:
    with tempfile.TemporaryDirectory() as root:
        image = _fake_image(Path(root))
        dest = Path(root) / "tree"
        rp.mirror(image, dest, "deadbeef")

        copy_lib = dest / "ds41h/fpr/build/torch_extensions/route2_ext/route2_ext.so"
        assert copy_lib.is_file(), copy_lib
        assert copy_lib.stat().st_mode & stat.S_IXUSR, "executable bit lost"
        assert copy_lib.read_bytes() == b"prebuilt", "content changed"

        copy_src = dest / "ds41h/fpr/kernels/moe_stream/route2.cu"
        assert copy_src.stat().st_mtime == 1_000_000_000, "mtime lost"

        copy_link = dest / "build/native/b2a_r9"
        assert copy_link.is_symlink(), "symlink became a copy"
        assert os.readlink(copy_link) == "b2a", os.readlink(copy_link)

        # the engine's interpreter and venv are deliberately NOT copied
        assert not (dest / "venv").exists(), "the venv must stay read-only"

        # mirror() alone must leave a usable tree: the manifest inside the copy
        # may not name the read-only originals
        manifest = dest / "ds41h/fpr/build/prebuilt.env"
        text = manifest.read_text()
        assert str(image) not in text, f"manifest still names the image: {text}"
        assert str(dest) in text, text
        for name, path in rp.manifest_targets(manifest):
            assert rp.inside(path, dest), f"{name}={path} is outside the writable tree"


def test_mirror_reuses_a_matching_tree_and_rebuilds_a_stale_one() -> None:
    with tempfile.TemporaryDirectory() as root:
        image = _fake_image(Path(root))
        dest = Path(root) / "tree"

        assert rp.mirror(image, dest, "deadbeef")[0] == "copied"
        marker = dest / "ds41h" / "marker"
        marker.write_text("runtime state\n")      # stands for a rebuilt extension

        assert rp.mirror(image, dest, "deadbeef")[0] == "reused"
        assert marker.exists(), "a matching tree must be reused"

        assert rp.mirror(image, dest, "newcommit")[0] == "copied"
        assert not marker.exists(), "an image change must rebuild the tree"


def test_rewrite_leaves_an_already_mapped_manifest_alone() -> None:
    """Remapping is idempotent: a reused tree is remapped again."""
    with tempfile.TemporaryDirectory() as root:
        image = _fake_image(Path(root))
        dest = Path(root) / "tree"
        rp.mirror(image, dest, "deadbeef")
        pairs = rp.remap_pairs(image, dest)
        assert rp.rewrite_manifests(dest, pairs) == [], "a mapped manifest was rewritten again"


# ---------------------------------------------------------------------------
# Part 3: the assertion fails closed
# ---------------------------------------------------------------------------
def _assert(manifest: Path, env: dict[str, str], *, allow: list[Path],
            allow_exact: list[tuple[str, Path]] = (), writable: list[Path] = ()) -> int:
    """Run the assertion exactly as startup.sh does, through the CLI."""
    with tempfile.TemporaryDirectory() as tmp:
        env_file = Path(tmp) / "env.txt"
        env_file.write_text("".join(f"{k}={v}\n" for k, v in env.items()))
        argv = ["assert", "--manifest", str(manifest), "--env-file", str(env_file)]
        for root in allow:
            argv += ["--allow-root", str(root)]
        for name, path in allow_exact:
            argv += ["--allow-exact", f"{name}={path}"]
        for path in writable:
            argv += ["--writable", str(path)]
        return rp.main(argv)


def test_assert_only_allows_tmp_and_the_engram_exception() -> None:
    """A generated write outside /tmp fails; the Engram variable is the only
    exception, and only inside its own root."""
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        tree = root / "tree"          # stands in for /tmp/ds41h/tree
        tree.mkdir()
        image = root / "image"
        image.mkdir()
        manifest = root / "prebuilt.env"
        manifest.write_text(f"export TORCH_EXTENSIONS_DIR={tree}/ext\n")
        shm = root / "shm"

        assert _assert(manifest, {"TMPDIR": f"{tree}/tmp"}, allow=[tree]) == 0

        # the defect: a manifest value that still points at the read-only image
        stale = root / "stale.env"
        stale.write_text(f"export TORCH_EXTENSIONS_DIR={image}/ext\n")
        assert _assert(stale, {}, allow=[tree]) == 1, \
            "a manifest target inside the read-only image must fail"

        # an inherited cache variable outside /tmp is a generated write too
        assert _assert(manifest, {"TRITON_CACHE_DIR": f"{image}/triton"},
                       allow=[tree]) == 1, \
            "an inherited cache variable outside /tmp must fail"

        # the Engram exception, and only under its own root
        assert _assert(manifest, {"DS41H_ENGRAM_HOST_DIR": str(shm)},
                       allow=[tree], allow_exact=[("DS41H_ENGRAM_HOST_DIR", shm)]) == 0
        assert _assert(manifest, {"DS41H_ENGRAM_HOST_DIR": f"{image}/shm"},
                       allow=[tree], allow_exact=[("DS41H_ENGRAM_HOST_DIR", shm)]) == 1, \
            "the Engram exception must not cover another directory"

        # The exact eight read-only OICM inputs rejected by the first H200
        # deployment, plus the existing model input and a library list.
        assert _assert(manifest, {"VIRTUAL_ENV": f"{image}/venv",
                                  "MODEL": "/model",
                                  "ENGRAM_MODEL": "/data-volume",
                                  "HF_HOME": "/app/models/base_model",
                                  "LORA_DOWNLOAD_PATH": "/app/models/loras",
                                  "MODEL_DOWNLOAD_PATH": "/app/models/base_model",
                                  "NODE_EXTRA_CA_CERTS": "/etc/ssl/certs/ca.crt",
                                  "PIP_CERT": "/etc/ssl/certs/ca.crt",
                                  "PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH":
                                      "/projected-volume-lease-service-account/token",
                                  "REQUESTS_CA_BUNDLE": "/etc/ssl/certs/ca.crt",
                                  "SSL_CERT_FILE": "/etc/ssl/certs/ca.crt",
                                  "LD_LIBRARY_PATH": f"{image}/lib:/usr/lib"},
                       allow=[tree]) == 0

        # Exemptions use exact names. A derived output variable must not inherit
        # read-only status merely because its name ends with a checkpoint suffix.
        assert "PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH_BACKUP" \
            not in rp.READ_ONLY_ENV
        assert rp.env_targets({
            "PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH_BACKUP": f"{image}/dump"
        }) == [("PROJECTED_VOLUME_SERVICE_ACCOUNT_PATH_BACKUP",
                Path(f"{image}/dump"))]

        # Existing ccache and humming lock files failed the previous probe.
        # Production source code must neither reserve nor delete these names.
        ccache_lock = tree / "ccache" / "lock"
        humming_lock = tree / "humming" / "tmp" / "lock"
        for lock in (ccache_lock, humming_lock):
            lock.parent.mkdir(parents=True)
            lock.write_bytes(b"owned-by-another-process")
        assert _assert(manifest, {"CCACHE_DIR": str(ccache_lock.parent),
                                  "HUMMING_TMP_DIR": str(humming_lock.parent)},
                       allow=[tree]) == 0
        assert ccache_lock.read_bytes() == b"owned-by-another-process"
        assert humming_lock.read_bytes() == b"owned-by-another-process"

        # SITE_ENV is a file startup.sh GENERATES each start: it is a write
        # target, so a value outside the writable roots must fail and a value
        # inside them must pass.
        assert _assert(manifest, {"SITE_ENV": f"{image}/site.env"},
                       allow=[tree]) == 1, \
            "a SITE_ENV override outside /tmp must fail; it is generated output"
        assert _assert(manifest, {"SITE_ENV": f"{tree}/site.env"},
                       allow=[tree]) == 0, \
            "a SITE_ENV under the writable roots must be checked and pass"

        # a relative write name resolves against the CURRENT directory (that is
        # how the engine's builders treat it), so the RESULT is checked: a name
        # resolving inside the tree passes, one escaping it fails.
        cwd = os.getcwd()
        os.chdir(tree)                     # the release directory in this test
        try:
            assert _assert(manifest, {"C1M_BUILD": "build_s8mc"},
                           allow=[tree]) == 0, \
                "a relative build name resolving inside the tree must pass"
            escape = root / "escape"
            escape.mkdir()
            (escape / "leak").mkdir()
            assert _assert(manifest, {"C1M_BUILD": "../../escape/leak"},
                           allow=[tree]) == 1, \
                "a relative value that escapes the writable roots must fail"
        finally:
            os.chdir(cwd)


def test_assert_fails_closed_on_missing_inputs() -> None:
    """No environment snapshot, no manifest or no allow-root must be refused.

    argparse exits 2 on a missing required option and the command returns 1 on
    every other refusal; both are failures, so the test accepts neither a 0 nor a
    silently ignored value.
    """
    def refused(argv: list[str]) -> bool:
        try:
            return rp.main(argv) != 0
        except SystemExit as exc:          # argparse refused the invocation
            return exc.code != 0

    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        manifest = root / "prebuilt.env"
        manifest.write_text(f"export X={root}/x")
        env_file = root / "env.txt"
        env_file.write_text("")

        assert refused(["assert", "--manifest", str(manifest),
                        "--allow-root", str(root)]), \
            "a missing --env-file must be refused"
        assert refused(["assert", "--manifest", str(manifest),
                        "--env-file", str(root / "absent"),
                        "--allow-root", str(root)]), \
            "an absent environment snapshot must be refused"
        assert refused(["assert", "--manifest", str(root / "absent.env"),
                        "--env-file", str(env_file)]), \
            "a missing manifest must be refused"
        assert refused(["assert", "--manifest", str(manifest),
                        "--env-file", str(env_file)]), \
            "an empty --allow-root must be refused"


def test_assert_reports_a_permission_failure() -> None:
    """A real permission error is reported, not swallowed."""
    if os.getuid() == 0:
        print("     skip: running as root")
        return
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        locked = root / "locked"
        locked.mkdir()
        manifest = root / "prebuilt.env"
        manifest.write_text(f"export TORCH_EXTENSIONS_DIR={locked}/ext\n")
        locked.chmod(0o500)
        try:
            assert _assert(manifest, {}, allow=[root]) == 1, \
                "an unwritable directory must fail"
        finally:
            locked.chmod(0o700)


# ---------------------------------------------------------------------------
# Part 4: the value that survives the launch chain
# ---------------------------------------------------------------------------
def test_effective_environment_after_env_sh_and_prebuilt_env() -> None:
    """Source the two files serve_fpr.sh sources, in order, and inspect the
    FINAL values. This is the defect: prebuilt.env wins over env.sh."""
    image_home = Path(os.environ.get("DS41H_IMAGE_HOME", "/srv/ds41h"))
    env_sh = image_home / "ds41h" / "scripts" / "env.sh"
    if not env_sh.is_file():
        print(f"     skip: {env_sh} absent (run inside the image)")
        return

    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        tree = root / "tree"
        emitted = subprocess.run(
            [os.environ.get("PYTHON", "python3"), str(Path(rp.__file__)), "mirror",
             "--image-root", str(image_home), "--dest-root", str(tree),
             "--stamp-file", str(image_home / "DS41H_COMMIT"),
             "--emit", f"DS41H_REPO={image_home}/ds41h",
             "--emit", f"TORCH_EXTENSIONS_DIR={image_home}/ds41h/fpr/build/torch_extensions",
             "--emit", f"IDX2F_BUILD={image_home}/ds41h/fpr/engine/build/idx2f",
             "--emit", f"MOE_V4_BUILD={image_home}/ds41h/fpr/engine/build/moe_v4"],
            check=True, capture_output=True, text=True,
        ).stdout

        # Reproduce serve_fpr.sh's order exactly: env.sh, then prebuilt.env.
        script = "\n".join([
            "set -eo pipefail",
            emitted,                                     # mirror()'s assignments
            f"export DS41H_HOME={root}/home",
            f"export VIRTUAL_ENV={image_home}/venv",
            'source "$DS41H_REPO/scripts/env.sh"',
            'source "$DS41H_REPO/fpr/build/prebuilt.env"',
            'for v in TORCH_EXTENSIONS_DIR IDX2F_BUILD MOE_V4_BUILD; do',
            '  printf "%s=%s\\n" "$v" "${!v}"',
            'done',
        ])
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

        final = dict(line.split("=", 1) for line in result.stdout.strip().splitlines())
        for name, value in final.items():
            assert not value.startswith(str(image_home)), \
                f"{name}={value} still points into the read-only image"
            assert value.startswith(str(tree)), f"{name}={value} is outside {tree}"
            rp.probe(Path(value))            # create, read back, and remove a private probe file
        print(f"     final: {final}")


def test_no_source_tree_target_remains_in_the_mirror() -> None:
    """Static assertion: after the mapping, nothing the engine reads for write
    purposes is under /srv, /app, /home, /root or the model volume."""
    image_home = Path(os.environ.get("DS41H_IMAGE_HOME", "/srv/ds41h"))
    manifest = image_home / "ds41h" / "fpr" / "build" / "prebuilt.env"
    if not manifest.is_file():
        print(f"     skip: {manifest} absent (run inside the image)")
        return

    with tempfile.TemporaryDirectory() as root:
        tree = Path(root) / "tree"
        rp.mirror(image_home, tree, "stamp")
        for name, path in rp.manifest_targets(tree / "ds41h/fpr/build/prebuilt.env"):
            for forbidden in (image_home, Path("/app"), Path("/home"), Path("/root")):
                assert not rp.inside(path, forbidden), f"{name}={path} under {forbidden}"
            print(f"     {name}={path}")


def main() -> int:
    tests = [
        ("remap uses prefixes, not names", test_remap_uses_prefixes_not_names),
        ("remap respects name boundaries", test_remap_respects_name_boundaries),
        ("remap is idempotent", test_remap_is_idempotent),
        ("manifest targets read any variable", test_manifest_targets_reads_any_variable),
        ("mirror preserves modes/mtimes/links", test_mirror_preserves_modes_mtimes_and_links),
        ("mirror reuse and invalidation", test_mirror_reuses_a_matching_tree_and_rebuilds_a_stale_one),
        ("manifest rewrite is idempotent", test_rewrite_leaves_an_already_mapped_manifest_alone),
        ("assert allows only /tmp + Engram", test_assert_only_allows_tmp_and_the_engram_exception),
        ("assert fails closed on bad input", test_assert_fails_closed_on_missing_inputs),
        ("assert reports permission failure", test_assert_reports_a_permission_failure),
        ("effective environment after the launch chain",
         test_effective_environment_after_env_sh_and_prebuilt_env),
        ("no write target outside the tree", test_no_source_tree_target_remains_in_the_mirror),
    ]
    for name, fn in tests:
        check(name, fn)
    print()
    if FAILED:
        print(f"FAILED {len(FAILED)} test(s):")
        for line in FAILED:
            print(f"  {line}")
        return 1
    print(f"all {len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
