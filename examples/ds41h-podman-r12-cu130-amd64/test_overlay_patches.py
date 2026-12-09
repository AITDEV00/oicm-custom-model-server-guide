#!/usr/bin/env python3
"""Verify the exact upstream cache patch without writing the image source."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import overlay_patch
import torch


def main() -> None:
    recipe = Path("/opt/ds41h/patches/recipes/wcache")
    if not recipe.is_dir():
        recipe = Path(__file__).parent / "patches/recipes/wcache"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        module = root / "wcache.py"
        installed = Path(os.environ.get("PHYS_ROOT", "/srv/ds41h/ds41h/fpr"))
        installed = installed / "tools" / "wcache.py"
        before = (recipe / "before.txt").read_text()
        after = (recipe / "after.txt").read_text()
        # Turn the patched installed module into its exact upstream text in a
        # temporary copy. The source tree and its files remain read-only.
        patched = installed.read_text()
        assert patched.count(after) == 1, "the installed repair is absent"
        upstream = patched.replace(after, before, 1)
        assert before in upstream, "the original staging fragment is absent"
        original = root / "upstream-wcache.py"
        original.write_text(upstream)
        module.write_text(original.read_text())
        overlay_patch.replace_checked(module, before, after,
                                      marker="r12-concurrent-cache-v1")
        overlay_patch.replace_checked(module, before, after,
                                      marker="r12-concurrent-cache-v1")
        assert installed.read_text() == patched, \
            "the test wrote the read-only installed source"
        spec = importlib.util.spec_from_file_location("test_wcache", module)
        wcache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wcache)
        wcache.ROOT = str(root)
        barrier = threading.Barrier(4)

        def build():
            barrier.wait(timeout=30)
            return {"data": torch.ones(3)}

        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda _: wcache.cached("attn8_L0_v1", build),
                                    range(4)))
        assert all(torch.equal(out["data"], torch.ones(3)) for out in outputs)
        assert (root / "attn8_L0_v1.pt").is_file()
        assert not list(root.glob("*.tmp*")), "cache staging file remains"
        print("PASS exact original-to-patched cache recipe and four concurrent writes")


if __name__ == "__main__":
    main()
