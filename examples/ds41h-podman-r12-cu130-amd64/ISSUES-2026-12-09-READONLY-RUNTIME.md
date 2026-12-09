# Worker-agent task: fix every R12 writable path and prove OICM compliance

**Priority:** P0. The current image cannot start its engine.

**Date:** 2026-12-09.

**Assigned work:** Audit, correct, and test the image. Do not modify the live Deployment unless the owner explicitly approves it.

## 1. Restrictions

Keep the R12 source and dependency pins unchanged unless a separate defect requires a change.

Do not disable the optimized decode or candidate paths to obtain a successful startup.

Do not disable failures, change errors to warnings, or mask stack traces.

Do not change `readOnlyRootFilesystem` to `false`.

Do not make the checkpoint PVC writable to solve cache-location defects.

Do not use `chmod`, `chown`, or `setfacl` to make `/srv`, `/app`, `/home`, or `/root` writable.

Do not use a privileged container or run as root.

Do not rebuild the inference engine unless the harness correction proves to require it.

Keep the prebuilt `.so` files. Do not force every CUDA extension to rebuild at pod startup.

Return a list of changed files, tests, and remaining risks. Include exact runtime evidence.

## 2. Required read

Read the [OICM platform contract](../../docs/contract.md).

Read the [startup-path guide](../../docs/reference/startup.md).

Read the [R12 image recipe](README.md).

Read [startup.sh](startup.sh), [runtime.sh](runtime.sh), [Dockerfile](Dockerfile), and [Dockerfile.engram-fix](Dockerfile.engram-fix).

Read the effective launch chain:

1. `startup.sh` generates the site configuration.
2. `runtime.sh` selects the R12 profile.
3. `/tmp/ds41h/tree/scripts/env.sh` defines writable caches.
4. `/tmp/ds41h/tree/scripts/serve_fpr.sh` subsequently sources `fpr/build/prebuilt.env`.
5. `prebuilt.env` currently restores absolute `/srv` paths.
6. `vllm serve` uses those paths in both the API process and `EngineCore`.

The final script overrides earlier variables. Test the post-source environment, not merely `startup.sh` exports.

## 3. Evidence reviewed

| Evidence | Coverage |
| --- | --- |
| [Previous-container log](../../../crashlogs/ds41h-r12-h200-20261209/read-only-crash-previous.log) | Full first attempt from 11:48:41Z through 12:58:20Z. |
| [Next-container log](../../../crashlogs/ds41h-r12-h200-20261209/read-only-crash-current.log) | Restarted container beginning at 12:58:25Z. |
| [Second-container crash log](../../../crashlogs/ds41h-r12-h200-20261209/read-only-crash-second-container.log) | Complete later attempt from 12:59:54Z through 13:01:08Z. |
| [Live pod contract](../../../crashlogs/ds41h-r12-h200-20261209/pod-status.yaml) | Snapshot captured during the incident. |
| [Initial incident notes](../../../crashlogs/ds41h-r12-h200-20261209/READ-ONLY-FILESYSTEM.md) | Initial list of read-only failures. |

The first container had exit code 1 at 12:58:21Z. The saved termination record precedes the last later crash.

A complete later attempt confirms the identical `ds41h_candidates`, `ds41h_sparse_decode`, and fatal `route2_ext` failures. It started at 12:59:54Z and failed at 13:01:01Z.

The terminal check observed three restarts at 13:01:35Z. That pod status is captured for context, not used as attribution for a new failure.

This is a Python engine-start failure. The runtime process exited. Do not describe this as a Linux kernel crash.

Readiness connection refusals occurred before a health listener existed. Do not treat a readiness probe as the crash origin.

Following an `Errno 30` trace does not replace a root-cause audit. Later loaders may write through explicit build paths.

## 4. Issues from the logs

### P0-1: The prebuilt extension cache has a read-only path

**Status: confirmed. Nonfatal in three calls, fatal in the next required call.**

| First log time | Module or directory | Observed effect |
| --- | --- | --- |
| 12:56:35Z | `ds41h_candidates/lock` | `ds41h candidates: extension unavailable; keeping stock kernels` |
| 12:56:35Z | `ds41h_sparse_decode/lock` | `ds41h attn: building the sparse decode extension failed; keeping stock FlashMLA decode` |
| 12:57:18Z | Both paths in the engine subprocess | Both optimized paths failed again. |
| 12:58:14Z | `route2_ext/lock` | Engine startup failed with `OSError: [Errno 30]`. |

This shared attempted lock directory was fixed for all three:

`/srv/ds41h/ds41h/fpr/build/torch_extensions`

The mirrored tree's `prebuilt.env` still contained:

- `TORCH_EXTENSIONS_DIR=/srv/ds41h/ds41h/fpr/build/torch_extensions`
- `IDX2F_BUILD=/srv/ds41h/ds41h/fpr/engine/build/idx2f`
- `MOE_V4_BUILD=/srv/ds41h/ds41h/fpr/engine/build/moe_v4`

The same prebuilt cache also contains `moe_raw_ext`. Include it in validation before the next loader fails.

FlashMLA fallback must not be accepted as correct R12 operation. Stock candidate kernels are also not acceptable.

The hood exposes the optional optimized path, but it cannot acquire its lock. The current fallback message is therefore expected from this defect, not a GPU incompatibility.

PyTorch uses a lock file around its JIT no-change check. A prebuilt `.so` does not guarantee a read-only cache path works.

### P0-2: Writable-tree mode does not redirect every active path

**Status: confirmed for the prebuilt manifest. Other write targets require audit.**

The pod uses `MIRROR=1`. It copied source and prebuilt files into `/tmp/ds41h/tree`.

The script retained read-only absolute values in that manifest. This contradicts the assumption that it needs only read access.

These unwritable directories were reported before startup:

- `/srv/ds41h/ds41h/fpr/engine/build/idx2f`
- `/srv/ds41h/ds41h/fpr/engine/build/moe_v4`
- `/srv/ds41h/ds41h/fpr/build/torch_extensions`
- `/srv/ds41h/build/native`
- `/srv/ds41h/ds41h/fpr`

The last four paths did not produce an observed `Errno 30` in the saved logs. Do not claim they failed. Audit where each active loader writes.

Do not hardcode only the three currently failing extension names. Resolve all configurable cache and explicit build directories.

Mirror the complete writable runtime repository. Preserve file timestamps, executable bits, and symbolic links. Do not copy only selected kernel files.

Rewrite every path in the effective runtime environment and generated manifests into `/tmp`.

Do not only export an earlier variable. Fix the value that survives the full launch chain.

Keep the Python interpreter, venv, and immutable release sources read-only. All generated output belongs under `/tmp`.

If staged build files contain absolute source or output paths, correct the runtime paths. Compile only stale or missing artifacts.

Do not accept a manifest that points writable output to `/srv`, `/app`, `/home`, `/root`, or the checkpoint PVC.

### P1-1: The cache preflight gives a false assurance

**Status: confirmed behavior, supported by logs and script comments.**

The startup reported all above paths as unwritable. It nevertheless said normal startup was unaffected.

That prediction was wrong. Two optional modules fell back, and a required module stopped the engine.

Require an early failure for unresolved writable output. Fail before the long weight conversion starts.

Fail on unexpected read-only-output messages. Do not hide them under an `MIRROR=1` suggestion.

Validate the runtime environment after sourcing the exact files used by the engine.

Check directory creation, lock creation, and deletion under `/tmp`. Check inherited child processes too.

### P1-2: The read-only checkpoint causes repeated weight conversion

**Status: observed in both container logs. This is operational behavior, not an `Errno 30` error.**

The live `/data-volume` mount is read-only. This matches platform model delivery and is not itself a defect.

The startup warned: `the weight cache lands in /tmp and is rebuilt each restart`.

The first recorded weight conversion took approximately 30 minutes. Memory-backed Engram tables cannot preserve this cache.

All generated inference artifacts must use `/tmp`. Do not move them onto the read-only checkpoint volume.

This behavior makes repeated crashes very expensive. Treat it as a remediation cost and a capacity input.

Do not change the model mount to read-write without a separately approved platform decision.

## 5. Review items outside the observed crash

These items need review but lack proof of failure in the saved logs.

| Item | Required review |
| --- | --- |
| `DS41H_BUILD=/srv/ds41h/build/native` | It supplies compiled native modules. Preserve readable imports. Move any build or cache writes into `/tmp`. |
| `IDX2F_BUILD` and `MOE_V4_BUILD` | Redirect their absolute directories before their loaders run. |
| `DS41H_ENGRAM_HOST_DIR=/dev/shm` | Required for the approximately 195 GiB host tables. Validate use and size, but do not move this cost into normal cache storage. |
| Native JIT components | Inspect all explicit kernel build directories reached by the selected `h200_r11_dynk.env` profile. |
| `MIRROR=0` | Do not treat it as a supported default while writable output depends on `/srv`. Prove the default behavior or remove the bypass. |
| `FailedToRetrieveImagePullSecret` | The named GitLab secret was unavailable, but Harbor successfully pulled this image. Verify the intended secret without adding a dummy credential. |
| Duplicate plugin installation warnings | Do not classify them as failures without evidence. |

Do not invent unrelated defects. R12 selected TP=1, four H200 GPUs, and its native executor. Preserve these choices.

`fp8_ds_mla` logs a precision warning. This is the selected configuration, not an observed read-only failure.

The startup shows two different `max model len` values during configuration resolution. The backend used the requested 524288. Review only if testing proves incorrect behavior.

## 6. Work completed before this report

Do not repeat the following diagnostics unless the new test requires them.

Both packed Engram tables for layers 1 and 14 were created. The R12 reader accepted both.

The previous incorrect checkpoint model-path lookup was already corrected outside this writable-cache defect.

The row counter reached the end once for each of the two tables. It was not an infinite Engram-generation loop.

No `OOMKilled` reason or container out-of-memory exit was observed in the saved incident evidence.

These results are not proof of engine-ready serving. Carve-out and model initialization did not finish.

## 7. Worker deliverables

1. One write-path inventory. Include every generated file, cache, lock, log, socket, compiler output, and temporary directory.
2. One table mapping each final runtime path to `/tmp` or the approved Engram location.
3. One harness correction. Limit native engine changes to separately documented requirements.
4. Automated environment assertions. Run them before the long initialization.
5. Unit tests for final-path resolution and preservation of the prebuilt artifacts.
6. An isolated runtime test with `readOnlyRootFilesystem: true` and the normal non-root constraints.
7. A fresh-cold-start test. Test at least one complete already-initialized restart if environment permits.
8. Updated image documentation and a corrected failure mode list.
9. A complete log of the final cold start. Include the actual optimized-path successes.
10. No live deployment or benchmarking action without explicit owner approval.

Use a new immutable image tag. Do not silently mutate a tag that might serve other workloads.

Keep the R12 version, CUDA version, GPU topology, and release configuration visible in the report.

## 8. Acceptance criteria

### Filesystem and OICM contract

- Run with UID 10000, `runAsNonRoot: true`, no privilege escalation, and dropped capabilities.
- Keep `readOnlyRootFilesystem: true` for the entire test.
- Serve plain HTTP on port 8080.
- Supply a `GET /health` endpoint with correct readiness behavior.
- Resolve the model from the platform-provided PVC path.
- Expose `MODEL_ID` in `/v1/models` and responses.
- Keep offline and telemetry controls effective.
- Use `/tmp` for all inference-generated cache and temporary output.
- Keep `/dev/shm` available for its approved memory-backed Engram purpose.
- Do not request privileged execution, a read-write root filesystem, or a writable checkpoint.
- Do not write into other image locations, even if a scratch mount happens to permit it.
- Preserve correct PID 1 behavior and native engine frontend startup.

### Optimized startup

- Both the API-side patch and `EngineCore` load `ds41h_candidates` successfully.
- The sparse-decode extension loads successfully in both processes.
- `EngineCore` loads `route2_ext` successfully.
- `moe_raw_ext` and subsequent active extensions have correct writable locations.
- Required native `.so` imports from approved read-only locations remain functional.
- Prebuilt artifacts are reused when valid. Mandatory CUDA recompilation does not occur on every start.
- No `OSError [Errno 30]`, `PermissionError`, or unapproved writable path occurs.
- No fallback-to-stock-candidates or fallback-to-stock-FlashMLA message occurs.
- The engine becomes healthy. `GET /health` returns HTTP 200 only when the engine is usable.
- A small real `/v1/models` or inference smoke test succeeds before declaring readiness.
- All four allocated GPUs are used by the native engine with TP=1.
- The next initialized restart does not repeat the same lock-file failure.

### Evidence and operability

- Save current and previous container logs before any pod restart.
- Assert expected loader success explicitly. A silent log is insufficient proof of optimized operation.
- Record resolved cache paths, model path, port, and UID in diagnostics without exposing credentials.
- Measure fresh `/tmp` usage after weight conversion, runtime mirror, writable caches, and JIT artifacts.
- Measure peak memory while both Engram tables are populated.
- Verify that a new `/tmp` does not leave stale artifacts. Verify that an already-processed restart reuses valid data.
- Do not validate performance against a fallback engine.
- Do not deploy a working proof with the fallback still present in a child process.

If a later unrelated failure appears, report it with its full traceback. Do not call the environment correct while startup continues failing.
