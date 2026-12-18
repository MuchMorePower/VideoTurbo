"""Fused FP32 subtraction and output casting for batched tensor features."""

import torch
import triton
import triton.language as tl


@triton.jit
def _center_kernel(
    Key,
    Mean,
    Output,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N * D
    values = tl.load(
        Key + head * N * D + offsets,
        mask=valid,
        other=0,
    ).to(tl.float32)
    means = tl.load(
        Mean + head * D + offsets % D,
        mask=valid,
        other=0,
    )
    centered = values - means
    tl.store(
        Output + head * N * D + offsets,
        centered,
        mask=valid,
    )


def center_and_cast(key, mean):
    """Subtract FP32 means in registers and store directly in key dtype."""
    if not key.is_cuda or not key.is_contiguous():
        raise ValueError("Expected contiguous CUDA key [H, N, D].")
    if key.ndim != 3 or mean.shape != (key.shape[0], key.shape[2]):
        raise ValueError("Mean must have shape [H, D].")
    if mean.dtype != torch.float32 or not mean.is_contiguous():
        raise ValueError("Expected contiguous FP32 mean.")
    if key.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Unsupported key dtype.")
    if key.device != mean.device:
        raise ValueError("Key and mean must share a CUDA device.")
    heads, tokens, dim = key.shape
    output = torch.empty_like(key)
    with torch.cuda.device(key.device):
        _center_kernel[(triton.cdiv(tokens * dim, 2048), heads)](
            key,
            mean,
            output,
            tokens,
            dim,
            BLOCK=2048,
            num_warps=4,
        )
    return output
