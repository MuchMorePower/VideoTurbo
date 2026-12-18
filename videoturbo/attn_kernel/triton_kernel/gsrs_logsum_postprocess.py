"""One-pass GSRS CUDA logsum -> block importance, without packing row LSE.

Logs: contiguous [B,H,Qblocks,Kblocks,128], FP32/FP16/BF16 natural logarithms.
Current LSE: [H,total_q], FP32 (strided tensors are accepted).
CU lengths: [B+1], CUDA int32/int64, packed query offsets.
Output: contiguous FP32 [B,H,Qblocks,Kblocks]. Inference only.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gsrs_logsum_mean_kernel(
    logs,
    lse,
    cuq,
    output,
    H: tl.constexpr,
    QB: tl.constexpr,
    KB: tl.constexpr,
    UQ: tl.constexpr,
    LSE_H: tl.constexpr,
    LSE_Q: tl.constexpr,
    VALID_MEAN: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    kt = tl.program_id(0)
    qb = tl.program_id(1)
    bh = tl.program_id(2)
    h = bh % H
    b = bh // H
    group = (bh * QB + qb).to(tl.int64)
    keys = kt * BLOCK_K + tl.arange(0, BLOCK_K)
    # All 128 physical slots exist even in a partial/empty query block.
    # Loading them unconditionally allows vectorized contiguous transactions;
    # padded values (including NaN) are discarded before the reduction.
    x = tl.load(
        logs + group * KB * 128 + keys[:, None] * 128 + tl.arange(0, 128)[None, :],
        mask=keys[:, None] < KB,
        other=-float("inf"),
    ).to(tl.float32)
    start = tl.load(cuq + b).to(tl.int64)
    end = tl.load(cuq + b + 1).to(tl.int64)
    rows = qb * 128 + tl.arange(0, 128)
    packed = start + rows
    row_valid = (rows < end - start) & (packed >= 0) & (packed < UQ)
    # Keep the large logsum load independent of the LSE load/result predicate.
    current = tl.load(
        lse + h * LSE_H + packed * LSE_Q, mask=row_valid, other=float("inf")
    )
    row_valid = row_valid & (current > -float("inf")) & (current < float("inf"))
    finite = (x > -float("inf")) & (x < float("inf")) & row_valid[None, :]
    # Guard the exponent input itself, including -inf - -inf empty rows.
    delta = tl.where(finite, x - current[None, :], -float("inf"))
    mass = tl.exp2(delta * 1.4426950408889634)
    if VALID_MEAN:
        # Empty-attention rows are real queries: contribute zero, remain in denominator.
        denom = tl.maximum(tl.minimum(end - start - qb * 128, 128), 1).to(tl.float32)
    else:
        denom = 128.0
    value = tl.sum(mass, axis=1) / denom
    tl.store(output + group * KB + keys, value, mask=keys < KB)


def _validate(logs, lse, cuq, out, mean_mode, block_k, num_warps):
    if logs.ndim != 5 or logs.shape[-1] != 128:
        raise ValueError("block_logsum must be [B,H,Qblocks,Kblocks,128]")
    b, h, qb, kb, _ = logs.shape
    if b < 1 or h < 1:
        raise ValueError("B and H must be positive")
    if logs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("block_logsum must be fp16, bf16 or fp32")
    if lse.ndim != 2 or lse.shape[0] != h or lse.dtype != torch.float32:
        raise ValueError("current_lse must be FP32 [H,total_q]")
    if cuq.shape != (b + 1,) or cuq.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens_q must be int32/int64 [B+1]")
    if not logs.is_contiguous() or not cuq.is_contiguous():
        raise ValueError("block_logsum and cu_seqlens_q must be contiguous")
    if mean_mode not in ("block", "valid"):
        raise ValueError("mean_mode must be 'block' or 'valid'")
    if block_k not in (8, 16, 32, 64, 128) or num_warps not in (4, 8):
        raise ValueError("block_k must be 8/16/32/64/128; num_warps must be 4 or 8")
    tensors = [logs, lse, cuq]
    if out is not None:
        if (
            out.shape != (b, h, qb, kb)
            or out.dtype != torch.float32
            or not out.is_contiguous()
        ):
            raise ValueError("output must be contiguous FP32 [B,H,Qblocks,Kblocks]")
        tensors.append(out)
    if any(not t.is_cuda or t.device != logs.device for t in tensors):
        raise ValueError("all tensors must be on the same CUDA device")


def gsrs_logsum_postprocess_out(
    block_logsum,
    current_lse,
    cu_seqlens_q,
    output,
    *,
    mean_mode="block",
    block_k=128,
    num_warps=4,
):
    """Normalize with current LSE and average Q rows into caller-owned output.

    mean_mode='block': sum/128, compatible with old GSRS calibration+mean.
    mean_mode='valid': divide by sequence-valid query count in each block.
    Empty attention rows contribute zero in BOTH modes and remain in the
    valid-row denominator. Entirely padded query blocks output zero.
    Unvisited logsum entries MUST be -inf (zero is a valid logsum).
    CU offsets must be nondecreasing and within LSE storage, and Qblocks must
    cover the maximum sequence length. No CPU readback validates CU contents.
    Input/output aliasing is unsupported. No LSE packing or row-mass buffer.
    """
    _validate(
        block_logsum, current_lse, cu_seqlens_q, output, mean_mode, block_k, num_warps
    )
    b, h, qb, kb, _ = block_logsum.shape
    if qb and kb:
        with torch.cuda.device(block_logsum.device):
            _gsrs_logsum_mean_kernel[(triton.cdiv(kb, block_k), qb, b * h)](
                block_logsum,
                current_lse,
                cu_seqlens_q,
                output,
                h,
                qb,
                kb,
                current_lse.shape[1],
                current_lse.stride(0),
                current_lse.stride(1),
                mean_mode == "valid",
                block_k,
                num_warps=num_warps,
            )
    return output


def gsrs_logsum_postprocess(
    block_logsum,
    current_lse,
    cu_seqlens_q,
    *,
    mean_mode="block",
    block_k=128,
    num_warps=4,
):
    """Return FP32 block importance; same semantics as the _out interface."""
    _validate(
        block_logsum, current_lse, cu_seqlens_q, None, mean_mode, block_k, num_warps
    )
    output = torch.empty(
        block_logsum.shape[:-1], device=block_logsum.device, dtype=torch.float32
    )
    return gsrs_logsum_postprocess_out(
        block_logsum,
        current_lse,
        cu_seqlens_q,
        output,
        mean_mode=mean_mode,
        block_k=block_k,
        num_warps=num_warps,
    )
