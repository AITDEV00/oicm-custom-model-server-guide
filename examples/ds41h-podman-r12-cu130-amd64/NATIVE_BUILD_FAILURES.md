# NATIVE_BUILD_FAILURES.md — the six failed `prebuild_native` targets, reproduced

Build under test: `localhost/oicm/ds41h:r12.1-cu130-amd64`
(`1d6caa36329d88601abcde7c1c6c5b1e165ef20c0112bf75cb230310e4429f1e`), engine `50111f1`.

```
prebuild_ext:    32 / 32 built
prebuild_native: 36 / 42 in 2309 s
failed: mixed_head, c1d, c1d_base, mixed_cxx_head2, kernel_capture, triton_replay
```

The image build log only retains three lines of `prebuild_native` output, so each target was
re-run in the finished image with the serving environment and an uncaught traceback. Raw
`str(e)[-300:]` from the build discards the stack; nothing below is inferred from it.

---

## Summary

| Target | Real error | Category | Runtime consequence |
|---|---|---|---|
| `mixed_head` | `IndexError: list index out of range` in torch `_get_cuda_arch_flags` | **F** unexpected failure (arch list not pinned) | **Mandatory.** JIT of `head_h1.cpp` on the engine thread at start |
| `mixed_cxx_head2` | same `IndexError` | F (arch list) | Not used by R12: `ENG_MIXED_HEAD_KIND` unset → H1, not H2 |
| `kernel_capture` | same `IndexError` | F (arch list) | Imported by `mixed_cxx_attn` for CuTe-DSL launch capture |
| `triton_replay` | same `IndexError` | F (arch list) | Imported by `mixed_cxx_attn` for Triton launch replay |
| `c1d` | `FileNotFoundError: fpr/kernels/c1mega/c1mega.cu` | **E** obsolete target, source deleted | None — R12 uses the `c1d3` kinds |
| `c1d_base` | `FileNotFoundError: fpr/kernels/hsdtail/c1d_base.cu` | E obsolete | None |

Four of the six were a **single missing environment pin**, not four defects. Two were targets
whose sources upstream deleted in R7.

---

## 1. The four `IndexError` targets

Reproduced with the exact build environment (`CUDA_VISIBLE_DEVICES=`, `LD_LIBRARY_PATH`
including the CUDA compat stub, `PREBUILD_W8A16_DEFS` unset):

```
prebuild_native: mixed_head        2.0 s  FAIL IndexError: list index out of range
prebuild_native: mixed_cxx_head2   0.0 s  FAIL IndexError: list index out of range
prebuild_native: kernel_capture    0.0 s  FAIL IndexError: list index out of range
prebuild_native: triton_replay     0.0 s  FAIL IndexError: list index out of range
prebuild_native: 38 / 42 in 2 s; failed [all four]
```

Full traceback (the build log truncates it):

```
File ".../torch/utils/cpp_extension.py", line 3005, in _write_ninja_file_to_build_library
    cuda_flags = common_cflags + COMMON_NVCC_FLAGS + _get_cuda_arch_flags(extra_cuda_cflags)
File ".../torch/utils/cpp_extension.py", line 2714, in _get_cuda_arch_flags
    arch_list[-1] += '+PTX'
IndexError: list index out of range
```

`_get_cuda_arch_flags` builds its list from visible devices; the build host has none, and
`prebuild_native.py` never set `TORCH_CUDA_ARCH_LIST`. `prebuild_ext.py` does
(`os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")`, line 166) which is why its 32 targets
all built. These four pass `with_cuda=True`, so they take the CUDA-flag path even though
their sources are `.cpp`.

Proof it is only the pin — same image, same shell, one variable added:

```
$ TORCH_CUDA_ARCH_LIST=9.0a prebuild_native.py mixed_head mixed_cxx_head2 kernel_capture triton_replay
prebuild_native: mixed_head         14.2 s  ok .../head_h1/fpr_mixed_head.so
prebuild_native: mixed_cxx_head2    16.2 s  ok .../head_h2/fpr_mixed_head2.so
prebuild_native: kernel_capture     12.1 s  ok .../kernel_capture/kernel_capture_ext.so
prebuild_native: triton_replay      11.7 s  ok .../triton_replay/triton_replay_ext.so
prebuild_native: failed []
```

Fix: fork `dd0bf5c` pins the list in `prebuild_native.py`.

### Which of the four R12 actually needs

- `mixed_head` — **yes.** `ENG_MIXED_HEAD_PRECAPTURE=1` and `ENG_MIXED_CXX_HEAD=1` are both in
  the served configuration; `mixed_cxx_head.py` loads `head_h1.cpp` as `fpr_mixed_head` for the
  H1 mixed-step head. It was the one genuinely mandatory artifact among the four, and its
  build directory in the shipped image held nothing.
- `mixed_cxx_head2` — **no.** Reached only when `ENG_MIXED_HEAD_KIND=prog`; the serve config
  leaves it unset, so `KIND == "graph"` and H2 is never constructed. Built anyway now.
- `kernel_capture`, `triton_replay` — imported unconditionally by `mixed_cxx_attn`, so unless
  those imports are tried/ignored they are needed on the served path. Both now build.

## 2. The two obsolete targets

```
c1d:      FileNotFoundError: [Errno 2] ... '/srv/ds41h/ds41h/fpr/kernels/c1mega/c1mega.cu'
c1d_base: FileNotFoundError: [Errno 2] ... '/srv/ds41h/ds41h/fpr/kernels/hsdtail/c1d_base.cu'
```

`fpr/kernels/hsdtail/c1d.py` still points `C1M_SRC` at `kernels/c1mega/c1mega.cu`; R7 moved
that file to `kernels/c1mega/srv8m/c1mega.cu` and deleted `c1d_base.cu`. Nothing in R12 reaches
these targets: the served drafter kinds come from `ENG_HSDT`'s `c1d=` and `HSDT_LANE_C1D`, and
both resolve through `c1d3.KINDS3` (`s8m_r11_k3`, `s8m_r11_k7`), not through `c1d.KINDS`.

They stay on the wrapper's allowlist as the only two entries, because the failure is "the file
is gone upstream", not "the build is broken". Their absence is not silent: `prebuild-served.sh`
builds and verifies the drafter kinds the configuration actually selects.

## 3. Correction to the earlier classification

The earlier report called `kernel_capture` / `triton_replay` / `mixed_head` /
`mixed_cxx_head2` "GPU-at-build-time requirements". That was wrong — they build in 12-16 s on
a CPU-only host once the arch list is set. The mistake mattered: it would have justified a
GPU initialization phase that is not needed, and it left `fpr_mixed_head.so` out of the image.

## 4. Two further artifacts the same audit found missing

Neither appears in the six-target list because neither target failed — they simply were not
built into a retained location.

| Artifact | Why it was missing | Fix |
|---|---|---|
| `ds41h_fp8_linear.so` (dense FP8/W8A16 linears) | `ds41h.cuext.load()` passes no `build_directory`; `prebuild_native.py` did not pin `TORCH_EXTENSIONS_DIR`, so it wrote to the build host's `$HOME/.cache` and was dropped. `find / -name '*fp8_linear*'` in the image returns only `.cu` sources. | fork `07878ab` pins `TORCH_EXTENSIONS_DIR` to `<repo>/fpr/build/torch_extensions`, the same value `startup.sh` exports. Verified: 399,432 B artifact lands there. |
| wide C1 verifier, `c1d_s8m3_r11_k3.so`, `c1d_s8m3_r11_k7.so` | `prebuild_native`'s `c1mega` target builds only `C1M_SRC`; the wide verifier is constructed inside `C1Mega.__init__`. Its `c1d3` target builds only `s8m_nox2`, not the kinds `ENG_HSDT` names. | wrapper `prebuild-served.sh`, switch-derived, with `fpr/build/c1_artifacts.json` as the manifest. |

See `BUILD_ARTIFACT_VERIFICATION.md` for the C1 evidence and `GPU_INITIALIZATION_REPORT.md` for
what each absence cost at runtime.

## 5. Allowlist after this work

```
KNOWN_UNBUILDABLE_NATIVE="c1d c1d_base"
```

Six entries removed, each with a reproduced reason: `agrs_pmws`/`agrs_pmws_c` are serving
inputs (`ENG_AGRS_WS=2`); the other four build once the arch list is pinned. A target that
fails and is not in this list now fails the image, which is the property we wanted and did
not have.
