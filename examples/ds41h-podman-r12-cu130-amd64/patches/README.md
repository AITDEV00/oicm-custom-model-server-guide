# Patches

## moe-source/ -- the restored `moe_route.cu`

Upstream R12 deleted `fpr/kernels/moe_route.cu` without removing its loader. buildctl's
`apply_overlays()` copies this exact file into every worktree before compiling; the seed
gate and `verify-moe-sources.py` both refuse a tree without it. The in-image path is
`/srv/ds41h/ds41h/fpr/kernels/moe_route.cu`.

The retired `Dockerfile.overlay` / `overlay_patch.py` workflow and its `recipes/`,
`patch-site/` and `fpr/` contexts were removed with the monolithic build; Git history
retains them.
