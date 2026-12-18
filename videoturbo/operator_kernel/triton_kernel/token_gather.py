"""Gather image tokens in a specified order at DiT boundaries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    X,
    OUT,
    ORDER,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1).to(tl.int64)
    t, c = x // C, x % C

    source = tl.load(
        ORDER + t,
        t < N,
        0,
    ).to(tl.int64)
    value = tl.load(
        X + b * S0 + source * S1 + c * S2,
        x < N * C,
        0,
    )
    tl.store(
        OUT + b * N * C + x,
        value,
        x < N * C,
    )


def gather_image_tokens(x, order):
    if x.ndim != 3 or order.ndim != 1 or x.shape[1] != order.numel():
        raise ValueError("Expected [B,image_tokens,C] and a full image order")
    order = order.to(device=x.device)
    if not x.is_cuda:
        return x.index_select(1, order)

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _gather[(triton.cdiv(x.shape[1] * x.shape[2], 1024), x.shape[0])](
        x,
        out,
        order,
        *x.stride(),
        x.shape[1],
        x.shape[2],
        1024,
    )
    return out
