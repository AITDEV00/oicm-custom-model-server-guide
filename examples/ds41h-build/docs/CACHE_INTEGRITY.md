# CACHE_INTEGRITY

## What a key is

`sha256` of a canonical descriptor (`cas.key_of`):

| Field | Why it is in the key |
|---|---|
| `sources` | content of every source file the loader was given |
| `includes` | content of every file reachable through `#include`, quoted **and** angled, **excluding build outputs** |
| `cflags` / `cuda_cflags` / `ldflags` / `include_dirs` | the exact command line |
| `module` / `with_cuda` / `is_python_module` | module identity and link mode |
| `build_dir_rel` | relative to the mount root, so a different host path is the same target |
| `toolchain` | builder image id + probed `nvcc`, `ptxas`, torch, python, gcc, ninja, arch, native API |

The engine commit is **not** in the key. It is recorded as provenance.

## Rules the store enforces

* **Publish is atomic.** Built aside in `.<key>.tmp<pid>`, fsynced, then `os.replace`. An interrupted
  build cannot leave an entry that looks valid.
* **Retrieval re-verifies.** Size, sha256, module name and architecture are checked on every lookup.
  A failure quarantines the entry (kept under `cas/quarantine/` with a `.reason`) and returns a miss,
  so the target rebuilds instead of being served corrupt.
* **Per-key lock.** Publishing one key is serialized; a second writer finds the entry and returns it.
* **Materialization verifies.** A hit is copied to the loader's real destination atomically and is
  not trusted if an existing file's sha256 differs from the record.
* **Fail closed on an incomplete closure.** An unreadable source or an exceeded include cap raises;
  it never returns a partial closure that would produce a key with a missing dependency.

## Two defects that made the store useless, and their tests

**Architecture spelling.** `arch_markers()` returns `sm_90a`; `lookup()` compared it with `9.0a`.
Every CUDA artifact was quarantined on read, forever. Test: after a full build, count the records —
before the fix `{'built': 226}` and `hit` absent; after, `{'hit': 277, 'built': 3}`.

**Keys that depended on their own outputs.** The closure followed includes into build directories.
Test: delete every build directory and all 50 artifacts, rebuild.
* before: `hit 58 / built 23`
* after: `hit 83 / built 0`, and `head_mhc.so` returned byte-identical (`38c6e9a9…`).

## What is deliberately not cached

* `is_python_module=False` and standalone loads — the shim delegates them to torch and records
  `delegated`, because a cached `.so` is not the result of those calls.
* Anything whose closure cannot be proven complete.

## Known weakness

`_include_closure` parses `#include` lines rather than reading a compiler depfile. It is
conservative (it follows both quoted and angled forms, and fails on anything unreadable) but it is
not the compiler's own view. Moving to `-MMD` depfiles emitted during the build is the correct next
step; it is listed as a risk, not claimed as done.
