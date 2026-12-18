"""Triton RMSNorm for Wan cross-attention queries in token-major layout."""

import torch
import triton
import triton.language as tl

from ..wan_cross_q_rmsnorm import prepare_inputs


@triton.jit
def _rmsnorm(
    X,
    Weight,
    Out,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK_WIDTH)
    valid = col < WIDTH
    offset = row * WIDTH + col

    values = tl.load(X + offset, mask=valid, other=0.0).to(tl.float32)
    weight = tl.load(Weight + col, mask=valid, other=0.0).to(tl.float32)

    mean_square = tl.sum(values * values, axis=0) / WIDTH
    normalized = values * tl.rsqrt(mean_square + EPS)
    result = normalized * weight

    tl.store(Out + offset, result.to(Out.type.element_ty), mask=valid)


def rmsnorm(x, weight, *, eps=1e-6):
    rows, block_width = prepare_inputs(x, weight, eps)
    out = torch.empty_like(x)
    _rmsnorm[(rows.shape[0],)](
        rows,
        weight,
        out,
        rows.shape[-1],
        block_width,
        eps,
        num_warps=8 if block_width >= 4096 else 4,
    )
    return out
