"""Process-local Wan attention kernels, specialized lazily from [B, H, L, D]."""

import os
from threading import Lock

import torch


_KERNEL_CACHE = {}
_CACHE_LOCK = Lock()


def _create_kernel(
    kind, batch_size, heads, dim, softmax_mode, search_backend, logsum_dtype
):
    # Importing this cache should not initialize or compile any attention kernel.
    if kind == "dense":
        from .dense_attention_wrapper import WanDenseFlashAttention

        return WanDenseFlashAttention(batch_size, heads, dim, is_casual=False)
    from .block_sparse_attention_wrapper import SparseVarlenFlashAttn

    return SparseVarlenFlashAttn(
        batch_size,
        heads,
        dim,
        is_casual=False,
        cuda_softmax_mode=softmax_mode,
        search_backend=search_backend,
        logsum_dtype=logsum_dtype,
    )


def _get_kernel(query, kind):
    if query.ndim != 4:
        raise ValueError("Wan attention expects query shaped [B, H, L, D]")
    if query.device.type != "cuda":
        raise ValueError("Wan dense/sparse kernels require a CUDA query")
    batch_size, heads, _, dim = query.shape
    softmax_mode = (
        os.getenv("GSRS_CUDA_SOFTMAX_MODE", "online") if kind == "sparse" else None
    )
    search_backend = (
        os.getenv("GSRS_SEARCH_BACKEND", "tilelang") if kind == "sparse" else None
    )
    logsum_dtype = (
        os.getenv("GSRS_CUDA_LOGSUM_DTYPE", "fp16") if kind == "sparse" else None
    )
    # Sequence length is a runtime parameter, NOT a specialization dimension.
    # Separate devices/dtypes prevent accidental cross-device kernel reuse.
    cache_key = (
        kind,
        query.device.index,
        query.dtype,
        batch_size,
        heads,
        dim,
        softmax_mode,
        search_backend,
        logsum_dtype,
    )
    with _CACHE_LOCK:
        kernel = _KERNEL_CACHE.get(cache_key)
        if kernel is None:
            # TileLang factories use the current CUDA device when specializing.
            with torch.cuda.device(query.device):
                kernel = _create_kernel(
                    kind,
                    batch_size,
                    heads,
                    dim,
                    softmax_mode,
                    search_backend,
                    logsum_dtype,
                )
            _KERNEL_CACHE[cache_key] = kernel
    return kernel


def get_wan_dense_kernel(query):
    """Reuse one dense instance per device/dtype/B/H/D configuration."""
    return _get_kernel(query, "dense")


def get_wan_sparse_kernel(query):
    """Reuse one sparse instance per shape/device/backend/precision configuration.

    Only kernel instances are cached; Q/K/V, masks and LSE remain caller-owned.
    """
    return _get_kernel(query, "sparse")


def get_gsrs_sparse_kernel(query):
    """Shared shape/backend cache for Wan and single-forward Hunyuan GSRS."""
    return _get_kernel(query, "sparse")
