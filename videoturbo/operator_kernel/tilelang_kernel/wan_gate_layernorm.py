# pyright: reportInvalidTypeForm=false
"""Fuse Wan's post-self-attention residual and affine LayerNorm in TileLang."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from ..wan_gate_layernorm import prepare_inputs


@lru_cache(maxsize=64)
@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--fmad=false"]},
)
def _compile(
    width,
    block_width,
    residual_strides,
    update_strides,
    gate_strides,
    gate_batched,
    gate_per_token,
    residual_dtype,
    update_dtype,
    gate_dtype,
    weight_dtype,
    bias_dtype,
    eps,
):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    shape = (batch, length, width)
    gate_shape = (batch if gate_batched else 1, length if gate_per_token else 1, width)

    @T.prim_func
    def main(
        Residual: T.StridedTensor(shape, residual_strides, residual_dtype),
        Update: T.StridedTensor(shape, update_strides, update_dtype),
        Gate: T.StridedTensor(gate_shape, gate_strides, gate_dtype),
        Weight: T.Tensor((width,), weight_dtype),
        Bias: T.Tensor((width,), bias_dtype),
        ResidualOut: T.Tensor(shape, residual_dtype),
        NormOut: T.Tensor(shape, residual_dtype),
    ):
        with T.Kernel(length, batch, threads=128) as (token, sample):
            values = T.alloc_fragment((block_width,), T.float32)
            squares = T.alloc_fragment((block_width,), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            variance = T.alloc_fragment((1,), T.float32)
            inverse_std = T.alloc_fragment((1,), T.float32)

            gate_sample = sample if gate_batched else 0
            gate_token = token if gate_per_token else 0
            for col in T.Parallel(block_width):
                if col < width:
                    residual = T.cast(Residual[sample, token, col], T.float32)
                    update = T.cast(Update[sample, token, col], T.float32)
                    gate = T.cast(Gate[gate_sample, gate_token, col], T.float32)
                    updated = residual + update * gate
                    ResidualOut[sample, token, col] = T.cast(updated, residual_dtype)
                    values[col] = updated
                else:
                    values[col] = T.float32(0)

            T.reduce_sum(values, mean, dim=0)
            mean[0] = mean[0] / width
            for col in T.Parallel(block_width):
                values[col] = T.if_then_else(
                    col < width,
                    values[col] - mean[0],
                    T.float32(0),
                )
                squares[col] = values[col] * values[col]

            T.reduce_sum(squares, variance, dim=0)
            inverse_std[0] = T.rsqrt(variance[0] / width + eps)

            for col in T.Parallel(block_width):
                if col < width:
                    normalized = values[col] * inverse_std[0]
                    weight = T.cast(Weight[col], T.float32)
                    bias = T.cast(Bias[col], T.float32)
                    result = normalized * weight + bias
                    NormOut[sample, token, col] = T.cast(result, residual_dtype)

    return main


def gate_layernorm(residual, update, gate, weight, bias, *, eps=1e-6):
    """Return the updated residual and its affine LayerNorm in the residual dtype."""
    gate, block_width, residual_out, norm_out = prepare_inputs(
        residual, update, gate, weight, bias, eps
    )
    dtypes = tuple(
        str(tensor.dtype).split(".")[-1]
        for tensor in (residual, update, gate, weight, bias)
    )
    kernel = _compile(
        residual.shape[-1],
        block_width,
        residual.stride(),
        update.stride(),
        gate.stride(),
        gate.shape[0] > 1,
        gate.shape[1] > 1,
        *dtypes,
        eps,
    )
    kernel(residual, update, gate, weight, bias, residual_out, norm_out)
    return residual_out, norm_out
