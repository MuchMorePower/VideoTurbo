# pyright: reportInvalidTypeForm=false
"""Fused LayerNorm and scale/shift with HunyuanVideo's eager rounding boundaries."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..hunyuan_layernorm_modulate import prepare_gate_inputs, prepare_inputs


@lru_cache(maxsize=64)
@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--fmad=false"]},
)
def _compile(
    width,
    block_width,
    apply_gate,
    x_strides,
    update_strides,
    residual_out_strides,
    gate_rows,
    gate_stride,
    scale_rows,
    scale_stride,
    shift_rows,
    shift_stride,
    input_dtype,
    scale_dtype,
    shift_dtype,
    product_dtype,
    output_dtype,
    eps,
):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    input_shape = (batch, length, width)
    gate_shape = (batch if gate_rows else 1, width)
    scale_shape = (batch if scale_rows else 1, width)
    shift_shape = (batch if shift_rows else 1, width)

    @T.prim_func
    def main(
        X: T.StridedTensor(input_shape, x_strides, input_dtype),
        Update: T.StridedTensor(input_shape, update_strides, input_dtype),
        Gate: T.StridedTensor(gate_shape, (gate_stride, 1), input_dtype),
        ResidualOut: T.StridedTensor(input_shape, residual_out_strides, input_dtype),
        Scale: T.StridedTensor(scale_shape, (scale_stride, 1), scale_dtype),
        Shift: T.StridedTensor(shift_shape, (shift_stride, 1), shift_dtype),
        Out: T.Tensor((batch, length, width), output_dtype),
    ):
        with T.Kernel(length, batch, threads=128) as (row, sample):
            values = T.alloc_fragment((block_width,), T.float32)
            squares = T.alloc_fragment((block_width,), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            variance = T.alloc_fragment((1,), T.float32)
            inverse_std = T.alloc_fragment((1,), T.float32)

            gate_sample = sample if gate_rows else 0
            scale_sample = sample if scale_rows else 0
            shift_sample = sample if shift_rows else 0
            for col in T.Parallel(block_width):
                values[col] = T.if_then_else(
                    col < width,
                    T.cast(X[sample, row, col], T.float32),
                    T.float32(0),
                )
            if apply_gate:
                for col in T.Parallel(block_width):
                    if col < width:
                        update = T.cast(Update[sample, row, col], T.float32)
                        gate = T.cast(Gate[gate_sample, col], T.float32)
                        residual = T.cast(values[col] + update * gate, input_dtype)
                        values[col] = T.cast(residual, T.float32)
                        ResidualOut[sample, row, col] = residual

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
                    normalized = T.cast(values[col] * inverse_std[0], input_dtype)
                    scale = T.cast(Scale[scale_sample, col], T.float32)
                    shift = T.cast(Shift[shift_sample, col], T.float32)
                    factor = T.cast(1.0 + scale, scale_dtype)
                    product = T.cast(
                        T.cast(normalized, T.float32) * T.cast(factor, T.float32),
                        product_dtype,
                    )
                    result = T.cast(product, T.float32) + shift
                    Out[sample, row, col] = T.cast(result, output_dtype)

    return main


def _launch(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    update: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, scale, shift, product_dtype, out = prepare_inputs(x, scale, shift, eps)
    apply_gate = update is not None
    if apply_gate:
        update, gate, residual_out = prepare_gate_inputs(x, update, gate)
    else:
        update, gate, residual_out = x, x[:, 0, :], x
    width = x.shape[-1]
    block_width = 1 << (width - 1).bit_length()
    if block_width > 65536:
        raise ValueError("the TileLang kernel supports width up to 65536")

    dtypes = tuple(
        str(dtype).split(".")[-1]
        for dtype in (x.dtype, scale.dtype, shift.dtype, product_dtype, out.dtype)
    )
    kernel = _compile(
        width,
        block_width,
        apply_gate,
        x.stride(),
        update.stride(),
        residual_out.stride(),
        gate.shape[0] > 1,
        gate.stride(0),
        scale.shape[0] > 1,
        scale.stride(0),
        shift.shape[0] > 1,
        shift.stride(0),
        *dtypes,
        eps,
    )
    kernel(x, update, gate, residual_out, scale, shift, out)
    return residual_out, out


def layernorm_modulate(x, scale, shift, *, eps=1e-6):
    """Apply non-affine LayerNorm and batched modulation."""
    _, output = _launch(x, scale, shift, eps)
    return output


def gate_layernorm_modulate(residual, update, gate, scale, shift, *, eps=1e-6):
    """Return both the updated residual and its modulated LayerNorm."""
    return _launch(residual, scale, shift, eps, update, gate)
