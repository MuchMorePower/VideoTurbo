"""GSRS architecture policy, independent of loading any SM80 binary."""

import torch


def select_gsrs_search_backend(
    capability, dtype, head_dim, block_m=128, block_n=128, requested="auto"
):
    if requested not in {"auto", "tilelang", "cuda", "cuda_lse_free"}:
        raise ValueError(
            "GSRS search_backend must be auto, tilelang, cuda or cuda_lse_free"
        )
    major, minor = capability
    # SM89 is Ada, not Ampere; retain TileLang there. SM80/86/87 are Ampere.
    ampere = major == 8 and minor in {0, 6, 7}
    cuda_supported = (
        ampere
        and dtype == torch.bfloat16
        and head_dim == 128
        and block_m == block_n == 128
    )
    if requested == "cuda_lse_free":
        if (major, minor) != (8, 0) or not cuda_supported:
            raise ValueError(
                "GSRS LSE-free CUDA v2 requires SM80, BF16, D=128 and 128x128 blocks"
            )
        return "cuda_lse_free"
    if requested == "cuda":
        if not cuda_supported:
            raise ValueError(
                "GSRS CUDA search requires Ampere, BF16, D=128 and 128x128 blocks"
            )
        return "cuda_ampere"
    if requested == "auto" and cuda_supported:
        return "cuda_ampere"
    if major == 9:
        return "tilelang_hopper"
    if major == 8:
        return "tilelang_ampere"
    raise NotImplementedError(
        f"GSRS search does not support compute capability {major}.{minor}"
    )


def get_gsrs_cuda_search_out(softmax_mode):
    if softmax_mode not in {"online", "fast"}:
        raise ValueError("GSRS CUDA softmax mode must be online or fast")
    # Lazy: Hopper must not need an installed/compiled Ampere extension.
    try:
        from .gsrs_fused_search_cuda.videoturbo_gsrs_fused_search_cuda import (
            sparse_varlen_flashattn_fused_search_out,
            sparse_varlen_flashattn_fused_search_online_out,
        )
    except ImportError as exc:
        raise ImportError(
            "Project-local GSRS CUDA extension could not load. Build with the current Python environment: "
            "cd videoturbo/attn_kernel/cuda_kernel/gsrs_fused_search_cuda && "
            "MAX_JOBS=2 python setup.py build_ext --inplace"
        ) from exc
    return (
        sparse_varlen_flashattn_fused_search_online_out
        if softmax_mode == "online"
        else sparse_varlen_flashattn_fused_search_out
    )


def get_gsrs_cuda_lse_free_search_out():
    """Load the project-local v2 extension only when explicitly selected."""
    try:
        from .gsrs_fused_search_cuda.videoturbo_gsrs_lse_free_v2_cuda import (
            sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned_out,
        )
    except ImportError as exc:
        raise ImportError(
            "GSRS LSE-free CUDA v2 could not load. Build in "
            "videoturbo/attn_kernel/cuda_kernel/gsrs_fused_search_cuda with: "
            "MAX_JOBS=2 python setup_lse_free_v2.py build_ext --inplace"
        ) from exc
    return sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned_out
