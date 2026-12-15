"""One shard of a prebuild pass: build the named targets, then exit.

The engine's own drivers (`prebuild_ext.py`, `prebuild_native.py`) walk their target table
serially: each `load()` blocks until Ninja has finished that module. On a 12-core host that
leaves 11 cores idle for most of the wall clock, because a single module is only a few
translation units. Sharding across processes is how the cores get used, and it changes nothing
about what is built -- every shard calls the same loader with the same arguments.

Each shard is a fresh interpreter, so it installs the CAS shim itself. Publication is
per-key flocked on the store side, so two shards finishing at once cannot corrupt an entry.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from pathlib import Path


def _pkg():
    p = os.environ.get("BUILDCTL_PKG", "/buildctl")
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: ext_shard <ext|native> <target> [target ...]", file=sys.stderr)
        return 2
    kind, targets = argv[0], argv[1:]
    pkg = _pkg()

    from buildctl_lib import compile_in as C            # the in-container env resolver
    # The shard inherits its target list from the parent, and so must inherit the force set:
    # otherwise `--force-target` silently does nothing for every sharded phase.
    force = {t.strip() for t in os.environ.get("FORCE_TARGETS", "").split(",") if t.strip()}
    C.install_shim(kind, force)                          # same CAS, same toolchain key, per shard

    env = C._env()
    os.environ.update(env)
    if kind == "ext":
        os.environ.update(C._ext_env(env))
        os.environ.pop("W8A16_DEFS", None)
    os.environ["MAX_JOBS"] = os.environ.get("BUILDCTL_SHARD_JOBS", "2")

    log = Path(os.environ.get("BUILDCTL_LOG_DIR", "/logs")) / f"shard-{os.getpid()}.log"

    real_out = sys.stdout

    class Tee:
        """Mirror the driver's output to this shard's log and to the real stdout.

        The console write must go to the captured handle, not to sys.stdout: sys.stdout is this
        object once it is installed, so printing through it would recurse until the stack dies.
        """

        def __init__(self):
            self.f = log.open("w")

        def write(self, s):
            self.f.write(s)
            self.f.flush()
            real_out.write(s)
            real_out.flush()
            return len(s)

        def flush(self):
            self.f.flush()
            real_out.flush()

        def isatty(self):
            return False

    tee = Tee()
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = tee  # type: ignore[assignment]
    try:
        if kind == "ext":
            mod = importlib.import_module("engine.prebuild_ext")
            sys.argv = ["prebuild_ext.py", "--async", "--moe-x2", "--only", ",".join(targets)]
            rc = mod.main()
        else:
            spec = importlib.util.spec_from_file_location(
                "prebuild_native_shard", str(C.REPO / "deploy/h200/prebuild_native.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.argv = ["prebuild_native.py", *targets]
            try:
                spec.loader.exec_module(mod)
                rc = 0
            except SystemExit as e:
                rc = int(e.code or 0)
    except BaseException:  # noqa: BLE001
        tee.write(traceback.format_exc())
        rc = 1
    finally:
        sys.stdout, sys.stderr = old
        tee.flush()
    print(json.dumps({"shard": os.getpid(), "kind": kind, "targets": targets, "rc": rc}), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
