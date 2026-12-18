# pyright: reportInvalidTypeForm=false
"""TileLang RMSNorm for Wan cross-attention queries in token-major layout."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..wan_cross_q_rmsnorm import prepare_inputs


@lru_cache(maxsize=64)
@tilelang.jit
def _compile(width, block_width, dtype, eps):
    rows = T.dynamic("rows", "int32")
    shape = (rows, width)

    @T.prim_func
    def main(
        X: T.Tensor(shape, dtype),
        Weight: T.Tensor((width,), dtype),
        Out: T.Tensor(shape, dtype),
    ):
        with T.Kernel(rows, threads=128) as row:
            values = T.alloc_fragment((block_width,), T.float32)
            squares = T.alloc_fragment((block_width,), T.float32)
            square_sum = T.alloc_fragment((1,), T.float32)
            inverse_rms = T.alloc_fragment((1,), T.float32)

            for col in T.Parallel(block_width):
                values[col] = T.if_then_else(
                    col < width,
                    T.cast(X[T.cast(row, T.int64), col], T.float32),
                    T.float32(0),
                )
                squares[col] = values[col] * values[col]

            T.reduce_sum(squares, square_sum, dim=0)
            inverse_rms[0] = T.rsqrt(square_sum[0] / width + eps)

            for col in T.Parallel(block_width):
                if col < width:
                    normalized = values[col] * inverse_rms[0]
                    weight = T.cast(Weight[col], T.float32)
                    Out[T.cast(row, T.int64), col] = T.cast(normalized * weight, dtype)

    return main


def rmsnorm(x, weight, *, eps=1e-6):
    rows, block_width = prepare_inputs(x, weight, eps)
    out = torch.empty_like(x)
    dtype = str(x.dtype).split(".")[-1]
    kernel = _compile(rows.shape[-1], block_width, dtype, eps)
    kernel(rows, weight, out.view_as(rows))
    return out
