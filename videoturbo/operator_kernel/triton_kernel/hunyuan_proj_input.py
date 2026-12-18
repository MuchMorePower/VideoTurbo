"""Write Hunyuan attention and GELU outputs into a shared buffer in Triton."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..hunyuan_proj_input import allocate_proj_input


@triton.jit
def _write_attention(
    Attention,
    Out,
    STRIDE_B: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_L: tl.constexpr,
    STRIDE_D: tl.constexpr,
    LENGTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ATTN_WIDTH: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sample = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index // ATTN_WIDTH
    channel = index % ATTN_WIDTH
    head = channel // HEAD_DIM
    feature = channel % HEAD_DIM
    valid = token < LENGTH

    offset = sample * STRIDE_B + head * STRIDE_H + token * STRIDE_L + feature * STRIDE_D
    values = tl.load(Attention + offset, mask=valid, other=0)
    tl.store(
        Out + (sample * LENGTH + token) * PACKED_WIDTH + channel,
        values,
        mask=valid,
    )


@triton.jit
def _write_gelu(
    Mlp,
    Out,
    LENGTH: tl.constexpr,
    ATTN_WIDTH: tl.constexpr,
    MLP_WIDTH: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sample = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index // MLP_WIDTH
    channel = index % MLP_WIDTH
    valid = token < LENGTH

    x = tl.load(
        Mlp + sample * (LENGTH * MLP_WIDTH) + index,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    cube = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * cube)
    result = (0.5 * x) * (1.0 + libdevice.tanh(inner))

    tl.store(
        Out + (sample * LENGTH + token) * PACKED_WIDTH + ATTN_WIDTH + channel,
        result.to(Out.type.element_ty),
        mask=valid,
    )


def pack_proj_input(attention: torch.Tensor, mlp_pre: torch.Tensor) -> torch.Tensor:
    """Pack attention heads and GELU(tanh) of the MLP preactivation for proj_out."""
    out = allocate_proj_input(attention, mlp_pre)
    batch, heads, length, head_dim = attention.shape
    attn_width = heads * head_dim
    mlp_width = mlp_pre.shape[-1]
    block = 2048

    _write_attention[(triton.cdiv(length * attn_width, block), batch)](
        attention,
        out,
        *attention.stride(),
        length,
        head_dim,
        attn_width,
        out.shape[-1],
        block,
        num_warps=4,
    )
    _write_gelu[(triton.cdiv(length * mlp_width, block), batch)](
        mlp_pre,
        out,
        length,
        attn_width,
        mlp_width,
        out.shape[-1],
        block,
        num_warps=4,
    )
    return out
