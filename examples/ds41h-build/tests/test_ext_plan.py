"""The shard plan must contain every target the driver would build.

`--only <name>` is a no-op for a name that is not in the plan, and each shard still exits 0, so a
target dropped while enumerating is silently never built. That is how `moe_x2` went missing from
every image this tool produced: the driver prints a six-word placeholder as its destination, and the
enumerator required exactly two fields.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from buildctl_lib.compile_in import ext_target_names  # noqa: E402


def _parse(listing: str) -> list[str]:
    """The body of ext_target_names(), applied to a captured listing."""
    names = []
    for ln in listing.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0].replace("_", "").isalnum() and not parts[0].endswith(":"):
            names.append(parts[0])
    return names


def main() -> int:
    fails = 0
    real = [
        "eng_rowexp              /srv/ds41h/ds41h/fpr/engine/build/eng_rowexp/eng_rowexp.so",
        "moe_x2                 (derived from the loaded module)",
        "kv_manager: using /srv/ds41h/ds41h/fpr/build/kvtables",
    ]
    got = _parse("\n".join(real))
    if got != ["eng_rowexp", "moe_x2"]:
        fails += 1
        print(f"FAIL placeholder destination dropped: {got}")
    else:
        print("ok   name with a multi-word placeholder destination is kept")

    if _parse("only_one") != []:
        fails += 1
        print("FAIL a line with no destination was accepted")

    if _parse("kv_manager: using /tmp/x") != []:
        fails += 1
        print("FAIL an informational line was accepted as a target")

    # Offline check of the real driver: only meaningful where the tree is present.
    if Path("/srv/ds41h/ds41h/fpr/engine/prebuild_ext.py").exists():
        n = ext_target_names()
        if "moe_x2" not in n:
            fails += 1
            print(f"FAIL live listing has {len(n)} targets and no moe_x2")
        else:
            print(f"ok   live listing: {len(n)} targets, moe_x2 present")
    else:
        print("skip live listing (tree not mounted)")

    print(f"\n{'FAILURES: ' + str(fails) if fails else 'all checks passed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
