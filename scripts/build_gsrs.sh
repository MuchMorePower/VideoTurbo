#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/cuda_env.sh"
: "${VIDEOTURBO_GSRS_BSA_ROOT:?Set VIDEOTURBO_GSRS_BSA_ROOT to a Block-Sparse-Attention checkout with submodules}"
export VIDEOTURBO_GSRS_BSA_ROOT
VIDEOTURBO_GSRS_BSA_ROOT="$(cd "$VIDEOTURBO_GSRS_BSA_ROOT" && pwd)"
for path in csrc/cutlass/include/cutlass/cutlass.h csrc/block_sparse_attn/src/flash.h; do
    if [[ ! -f "$VIDEOTURBO_GSRS_BSA_ROOT/$path" ]]; then
        echo "Missing $path in $VIDEOTURBO_GSRS_BSA_ROOT. Check the checkout and its submodules." >&2
        exit 1
    fi
done
export MAX_JOBS="${MAX_JOBS:-2}"
cd "$root/videoturbo/attn_kernel/cuda_kernel/gsrs_fused_search_cuda"
"${PYTHON:-python}" setup.py build_ext --inplace
"${PYTHON:-python}" setup_lse_free_v2.py build_ext --inplace --build-temp build/lse_free_v2
cd "$root"
"${PYTHON:-python}" -m scripts.check_kernels gsrs
