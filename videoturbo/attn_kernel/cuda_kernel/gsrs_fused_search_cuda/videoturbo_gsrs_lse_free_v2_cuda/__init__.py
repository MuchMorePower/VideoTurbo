"""V2: register-resident Q and direct scale exponents; old package unchanged."""

import torch
from . import _lse_free_cuda


def sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned_out(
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
    block_logsum_out,
    *,
    is_causal=False,
    tile_m=64,
):
    """Write caller buffers. LSE is output-only; initialize logsum to -inf.

    BF16 contiguous Q/K/V [U,H,128]; logical Q/K blocks are always 128.
    block_logsum_out: [B,H,Qblocks,Kblocks,128], FP32/FP16/BF16.
    Unique indices may be in arbitrary order with -1 holes. CU lengths must
    be valid cumulative offsets, max_seqlen_q must cover all Q sequences,
    and num_k_blocks must cover K. Buffer aliasing is not supported.
    No backward/autograd implementation is provided.
    """
    _lse_free_cuda.fwd(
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
        block_logsum_out,
        is_causal,
        tile_m,
    )
    return output, lse, block_logsum_out


def sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    block_indices,
    num_k_blocks,
    *,
    text_block_start=2**30,
    text_amp=0.0,
    is_causal=False,
    logsum_dtype="fp16",
    tile_m=64,
):
    """Return (BF16 attention, current FP32 LSE, natural-log block sums).

    logsum_dtype accepts 'fp32', 'fp16', 'bf16' or the corresponding torch dtype.
    No old LSE is read. Functional allocation/initialization is outside kernel
    time; use the _out interface to reuse buffers and benchmark the kernel.
    """
    types = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = types.get(logsum_dtype, logsum_dtype)
    if dtype not in types.values():
        raise ValueError("logsum_dtype must be fp32, fp16 or bf16")
    out = torch.empty_like(q)
    lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
    logs = torch.full(
        (
            cu_seqlens_q.numel() - 1,
            q.shape[1],
            block_indices.shape[2],
            num_k_blocks,
            128,
        ),
        -torch.inf,
        device=q.device,
        dtype=dtype,
    )
    return sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned_out(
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
        out,
        lse,
        logs,
        is_causal=is_causal,
        tile_m=tile_m,
    )


__all__ = [
    "sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned",
    "sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned_out",
]
