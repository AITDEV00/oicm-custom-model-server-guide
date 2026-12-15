# GPU_CORRECTNESS_RESULTS.md — outstanding (no H200 available to this session)

**Status: NOT RUN.** No four-H200 instance was authorized or reachable from this workstation.
Everything below is the prepared procedure, the acceptance criteria that must be met before any
benchmark number is quoted, and the one open question that only a GPU can settle. Nothing here
is a result.

---

## 0. Why this file exists empty

The R12.1 image is now complete in the sense that matters statically: every artifact the
resolved switches select is present, hashed and load-tested as uid 10000. That is a packaging
result. It says nothing about whether the kernels compute correct output on an H200, and in
particular it does not license enabling `ENG_MOE_CXX_FUSED=1`: `mixed_cxx_moe.py` states that
PROD_FUSED in C++ "diverges late", and the C++ dispatcher was changed in `50111f1`.

## 1. Configurations to test, one variable at a time

`ENG_AGRS_WS=2` in all three (it is what the served config sets).

| Arm | `ENG_PM_FUSED` | `ENG_MOE_CXX_FUSED` | Native MoE variant reached |
|---|---|---|---|
| A | 0 | 1 | `MOE_PY` → unfused production MoE (`eng_ds41h_moe`) |
| B | 1 | 0 | `MOE_PROD_RSF` (agrs reduce-scatter), fused not entered |
| C | 1 | 1 | `MOE_PROD_FUSED` (the C++ fused path; the one with the known divergence note) |

Trace the variant each arm actually selects from the engine log (`moe variant ...`) and from
`ds41h_megakernel_gate_total` for the gate classes; a configuration that reports arm C but logs
`MOE_PY` has not tested what it claims.

## 2. Per configuration, before anything is measured

| Check | How | Pass |
|---|---|---|
| Engine starts | pod ready, `/v1/models` 200 | yes |
| All prebuilt libraries load | `verify-artifacts.py` (uid 10000) + `verify-loaders.py` | exit 0 |
| No unexpected JIT | §4 of `GPU_INITIALIZATION_REPORT.md` | no `nvcc`/`ninja` for 10 min |
| No ABI mismatch | `ds41h_megakernel_gate_total` present, text log shows `nd_api ok` | 328 both sides |
| No mixed-step stall | 200 mixed steps with a 120 s per-request timeout | none time out |
| Both spec depths execute | k=3 and k=7 counters both advance | both > 0 |
| Both C1 verifiers execute | narrow for NRM 4, wide for NRM 8 | both > 0 |
| Prefix cache | same prompt twice, second TTFT ≪ first, identical continuation | yes |
| Repeat stability | 50 sequential requests | no failure, no latency trend |

## 3. Numerical comparison (the reason this file is not skippable)

Reference: arm A (`ENG_PM_FUSED=0`), which uses production's own kernels through
`eng_ds41h_moe`.

Compare A vs B vs C on the same prompts with temperature 0, and record per token position:

- route IDs and top-k set (per layer, per rank)
- expert histogram / offsets / permutation
- padding rows
- quantization scales (W4A8 and FP8 shared slices)
- output logits (max abs / max rel difference) and the first divergent position

Tolerance: bitwise is **not** required where atomic accumulation makes order nondeterministic;
state the measured tolerance instead of assuming one. What is required is that the greedy
continuation is identical over 2,048 tokens for the BRRR prompt and for two other prompts. Any
arm that changes the greedy output is not a performance option.

Special attention to the `Tall` range in question: with `kMoeV4OneMaxT`, the C++ and Python
selectors now agree at 1365, whereas the C++ used to switch to `MOE_FORK_V4` up to 2048.

## 4. The open `moe_decide` question — and the A/B that settles it

Commit `50111f1` changed the C++ bound from `Tall <= 2048` to `Tall <= 1365`. The reasons:

- `moe_decide.h` says the file is "line by line = mixed_cxx_moe.decide(drv, s)", and that
  reference uses 1365 (`mixed_cxx_moe.py:169`, `:230`, `:236`, `one_max_t=1365`).
- `route2.cu` documents 1365 as `route2_one_max_t`, the bound of its single-kernel branch.
- Upstream introduced 2048 only in `495dba5` (R11) for the C++ copy, with no corresponding change
  on the Python side, so the two dispatchers have disagreed since R11.

What is **not** established: which bound is faster, or which is correct, for Tall in
(1365, 2048]. Prepare two binaries differing only in that constant and test:

| Shape (Tall) | Compare |
|---|---|
| 1364, 1365, 1366, 2048, 2049 | selected variant, output equality vs arm A, step latency, workspace bytes requested |
| reachable mixed shapes | sample the real `Tall` distribution from the request log and test its quartiles |

Decision rule: keep 1365 if outputs are equal on both and latency is within noise; keep the
faster one if they differ only in latency; keep 1365 if `MOE_FORK_V4` at 2048 produces wrong
output. Do not change the constant again without this evidence.

## 5. What must be true before a tok/s number is quoted

- The arm's greedy output equals arm A over 2,048 tokens.
- The zero-JIT check of §2 passed for that arm.
- Exactly one request was active (verified from the engine's own running-request count, not from
  the client).
- `ND_ACCSTAT` acceptance and `ND_EVPROF` step latency were taken from the same request.

## 6. Blocker

No isolated four-H200 SXM deployment was available, and production must not be restarted or
modified without explicit authorization. When an instance is authorized, the sequence is: static
verification (already done) → §2 per arm → §3 → §4 → `BENCHMARK_RESULTS.md`.
