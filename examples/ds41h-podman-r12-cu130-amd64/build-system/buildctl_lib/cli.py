"""buildctl command line.

One front door. Every subcommand is idempotent and safe to re-run; `build` is the normal entry
point and skips anything already up to date.
"""
from __future__ import annotations

import argparse
import sys

from . import config, ops, seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="buildctl", description=__doc__.splitlines()[0])
    ap.add_argument("--build-root", default=None, help="override DS41H_BUILD_ROOT")
    ap.add_argument("--offline", action="store_true", help="refuse any network operation")
    ap.add_argument("--jobs", default="0", type=int,
                    help="compiler-process budget (0 = detect: cgroup quota, else cores, else memory)")
    ap.add_argument("--memory-budget", default="", help="soft cap in GiB; lowers jobs when set")
    ############################################################ subcommands
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check the host, images, profile and caches")
    sd = sub.add_parser("seed", help="reuse compiled artifacts of a validated image (hash-gated)")
    sd.add_argument("--from-image", dest="from_image", default="localhost/oicm/ds41h:r12.1-cu130-amd64")
    sd.add_argument("--commit", required=True)
    b = sub.add_parser("bootstrap", help="build the immutable runtime base once (idempotent)")
    b.add_argument("--parent-image", default="")
    b.add_argument("--force", action="store_true")

    pr = sub.add_parser("profile", help="resolve the serving profile and exact kernel variants")
    pr.add_argument("--commit", default="")
    pr.add_argument("--force", action="store_true", help="re-resolve even when the stored profile matches")
    pl = sub.add_parser("plan", help="show why each target is dirty or clean (no compiling)")
    pl.add_argument("--commit", default="")

    c = sub.add_parser("compile", help="compile into the persistent build root")
    c.add_argument("--cpu-budget", dest="cpu_budget", type=int, default=0,
                   help="max concurrent compiler processes (0 = detect from cgroup and memory)")
    c.add_argument("--commit", default="")
    c.add_argument("--only", default="", help="run one phase (frontend|xgr|core|nd|ext|native_ext|moe|c1)")
    c.add_argument("--force-target", default="", help="comma-separated module names to rebuild")
    c.add_argument("--wait", type=float, default=0,
                   help="seconds to wait for a concurrent build in the same root (0 = fail fast)")
    c.add_argument("--force", action="store_true",
                   help="compile even when the no-op check says the outputs are current")

    pk = sub.add_parser("package", help="assemble the image from the verified payload")
    pk.add_argument("--commit", default="")
    pk.add_argument("--tag", default="localhost/oicm/ds41h:r12.1-incremental")
    pk.add_argument("--force", action="store_true")

    v = sub.add_parser("verify", help="verify the final image and write a receipt")
    v.add_argument("--tag", default="localhost/oicm/ds41h:r12.1-incremental")

    rc = sub.add_parser("receipt", help="show whether a receipt still matches the live image")
    rc.add_argument("--tag", default="", help="only this image tag")

    ca = sub.add_parser("cache", help="cache statistics or garbage collection")
    ca.add_argument("action", choices=("stats", "gc"))
    ca.add_argument("--apply", action="store_true", help="actually delete (default is dry-run)")

    bd = sub.add_parser("build", help="compile -> package -> verify")
    bd.add_argument("--commit", default="")
    bd.add_argument("--tag", default="localhost/oicm/ds41h:r12.1-incremental")
    bd.add_argument("--only", default="")
    bd.add_argument("--force-target", default="")
    bd.add_argument("--skip", nargs="*", default=[], help="steps to skip")
    bd.add_argument("--force", action="store_true")

    a = ap.parse_args(argv)
    if a.build_root:
        import os
        os.environ["DS41H_BUILD_ROOT"] = a.build_root
    p = config.default_paths()

    table = {
        "doctor": ops.cmd_doctor, "bootstrap": ops.cmd_bootstrap, "plan": ops.cmd_plan,
        "seed": seed.cmd_seed,
        "compile": ops.cmd_compile, "package": ops.cmd_package, "verify": ops.cmd_verify,
        "receipt": ops.cmd_receipt, "cache": ops.cmd_cache, "build": ops.cmd_build,
        "profile": ops.cmd_profile,
    }
    try:
        return table[a.cmd](p, a)
    except SystemExit as e:
        # SystemExit carries either an int or a message; the message form is how a command reports
        # a refusal, and int() on it would replace a clear error with a traceback.
        if isinstance(e.code, str):
            print(f"buildctl {a.cmd}: {e.code}", file=sys.stderr)
            return 2
        if e.code not in (0, None):
            print(f"buildctl {a.cmd}: failed ({e.code})", file=sys.stderr)
        return int(e.code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
