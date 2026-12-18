# pyright: reportInvalidTypeForm=false
"""Write Hunyuan attention and GELU outputs into a shared buffer in TileLang."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..hunyuan_proj_input import allocate_proj_input


@lru_cache(maxsize=64)
@tilelang.jit
def _compile_attention(heads, head_dim, mlp_width, attention_strides, dtype):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    attn_width = heads * head_dim
    packed_width = attn_width + mlp_width
    block = 2048

    @T.prim_func
    def main(
        Attention: T.StridedTensor(
            (batch, heads, length, head_dim), attention_strides, dtype
        ),
        Out: T.Tensor((batch, length, packed_width), dtype),
    ):
        with T.Kernel(T.ceildiv(length * attn_width, block), batch, threads=128) as (
            bx,
            sample,
        ):
            for lane in T.Parallel(block):
                index = bx * block + lane
                token = index // attn_width
                channel = index % attn_width
                head = channel // head_dim
                feature = channel % head_dim

                if token < length:
                    Out[T.cast(sample, T.int64), token, channel] = Attention[
                        T.cast(sample, T.int64), head, token, feature
                    ]

    return main


@lru_cache(maxsize=64)
@tilelang.jit
def _compile_gelu(attn_width, mlp_width, dtype):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    packed_width = attn_width + mlp_width
    block = 2048

    @T.prim_func
    def main(
        Mlp: T.Tensor((batch, length, mlp_width), dtype),
        Out: T.Tensor((batch, length, packed_width), dtype),
    ):
        with T.Kernel(T.ceildiv(length * mlp_width, block), batch, threads=128) as (
            bx,
            sample,
        ):
            for lane in T.Parallel(block):
                index = bx * block + lane
                token = index // mlp_width
                channel = index % mlp_width

                if token < length:
                    x = T.cast(Mlp[T.cast(sample, T.int64), token, channel], T.float32)
                    cube = x * x * x
                    inner = 0.7978845608028654 * (x + 0.044715 * cube)
                    activated = (0.5 * x) * (1.0 + T.tanh(inner))

                    Out[T.cast(sample, T.int64), token, attn_width + channel] = T.cast(
                        activated, dtype
                    )

    return main


def pack_proj_input(attention: torch.Tensor, mlp_pre: torch.Tensor) -> torch.Tensor:
    """Pack attention heads and GELU(tanh) of the MLP preactivation for proj_out."""
    out = allocate_proj_input(attention, mlp_pre)
    _, heads, _, head_dim = attention.shape
    mlp_width = mlp_pre.shape[-1]
    dtype = str(attention.dtype).split(".")[-1]

    attention_writer = _compile_attention(
        heads, head_dim, mlp_width, attention.stride(), dtype
    )
    gelu_writer = _compile_gelu(heads * head_dim, mlp_width, dtype)
    attention_writer(attention, out)
    gelu_writer(mlp_pre, out)
    return out
