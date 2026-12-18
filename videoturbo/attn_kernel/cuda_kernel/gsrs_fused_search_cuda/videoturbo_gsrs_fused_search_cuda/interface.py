from __future__ import annotations

import torch

from . import _fused_search_cuda


def _run_out(
    cuda_forward,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    text_block_start: int,
    text_amp: float,
    output: torch.Tensor,
    lse: torch.Tensor,
    block_weight_out: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cuda_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        text_block_start,
        text_amp,
        output,
        lse,
        block_weight_out,
        is_causal,
    )
    return output, lse, block_weight_out


def sparse_varlen_flashattn_fused_search_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    text_block_start: int,
    text_amp: float,
    output: torch.Tensor,
    lse: torch.Tensor,
    block_weight_out: torch.Tensor,
    *,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the CUDA kernel into caller-owned buffers.

    lse is both the old LSE input and the new sparse-attention LSE output.
    block_weight_out must be zero initialized because unselected entries are
    intentionally not touched. Indices in every row must be increasing,
    followed by -1 padding.
    """
    return _run_out(
        _fused_search_cuda.fwd_fast,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        text_block_start,
        text_amp,
        output,
        lse,
        block_weight_out,
        is_causal,
    )


def sparse_varlen_flashattn_fused_search_online_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    text_block_start: int,
    text_amp: float,
    output: torch.Tensor,
    lse: torch.Tensor,
    block_weight_out: torch.Tensor,
    *,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-softmax variant using caller-owned output buffers.

    This path maintains the conventional running maximum and rescales its
    output accumulator for numerical stability. ``lse`` still supplies the old
    LSE used by block weights and is overwritten with the new sparse LSE.
    """
    return _run_out(
        _fused_search_cuda.fwd_online,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        text_block_start,
        text_amp,
        output,
        lse,
        block_weight_out,
        is_causal,
    )


def _functional(
    out_function,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    old_lse: torch.Tensor | None,
    text_block_start: int,
    text_amp: float,
    is_causal: bool,
    weight_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if old_lse is None:
        old_lse = torch.zeros(
            (q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32
        )
    output = torch.empty_like(q)
    new_lse = old_lse.clone()
    block_weight = torch.zeros(
        (
            cu_seqlens_q.numel() - 1,
            q.shape[1],
            block_indices.shape[2],
            num_k_blocks,
            128,
        ),
        device=q.device,
        dtype=weight_dtype,
    )
    return out_function(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        text_block_start,
        text_amp,
        output,
        new_lse,
        block_weight,
        is_causal=is_causal,
    )


def sparse_varlen_flashattn_fused_search(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    *,
    old_lse: torch.Tensor | None = None,
    text_block_start: int = 2**30,
    text_amp: float = 0.0,
    is_causal: bool = False,
    weight_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional wrapper returning output, new LSE, and per-row block mass."""
    return _functional(
        sparse_varlen_flashattn_fused_search_out,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        old_lse,
        text_block_start,
        text_amp,
        is_causal,
        weight_dtype,
    )


def sparse_varlen_flashattn_fused_search_online(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_indices: torch.Tensor,
    num_k_blocks: int,
    *,
    old_lse: torch.Tensor | None = None,
    text_block_start: int = 2**30,
    text_amp: float = 0.0,
    is_causal: bool = False,
    weight_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable online-softmax functional wrapper."""
    return _functional(
        sparse_varlen_flashattn_fused_search_online_out,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        block_indices,
        num_k_blocks,
        old_lse,
        text_block_start,
        text_amp,
        is_causal,
        weight_dtype,
    )
