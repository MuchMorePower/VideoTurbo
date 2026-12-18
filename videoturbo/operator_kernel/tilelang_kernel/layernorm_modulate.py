# pyright: reportInvalidTypeForm=false
"""Fused non-affine Wan LayerNorm, per-channel modulation, and output cast."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..layernorm_modulate import prepare_inputs, prepare_update


@lru_cache(maxsize=64)
@tilelang.jit
def _compile(
    width,
    block_width,
    scale_batched,
    scale_per_token,
    scale_strides,
    shift_batched,
    shift_per_token,
    shift_strides,
    input_dtype,
    update_dtype,
    scale_dtype,
    shift_dtype,
    output_dtype,
    eps,
    legacy_padding,
    add_residual,
):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    input_shape = (batch, length, width)
    scale_shape = (
        batch if scale_batched else 1,
        length if scale_per_token else 1,
        width,
    )
    shift_shape = (
        batch if shift_batched else 1,
        length if shift_per_token else 1,
        width,
    )

    @T.prim_func
    def main(
        X: T.Tensor(input_shape, input_dtype),
        Update: T.Tensor(input_shape, update_dtype),
        Scale: T.StridedTensor(scale_shape, scale_strides, scale_dtype),
        Shift: T.StridedTensor(shift_shape, shift_strides, shift_dtype),
        ResidualOut: T.Tensor(input_shape, input_dtype),
        Out: T.Tensor(input_shape, output_dtype),
    ):
        with T.Kernel(length, batch, threads=128) as (row, sample):
            values = T.alloc_fragment((block_width,), T.float32)
            squares = T.alloc_fragment((block_width,), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            variance = T.alloc_fragment((1,), T.float32)
            inverse_std = T.alloc_fragment((1,), T.float32)

            scale_sample = sample if scale_batched else 0
            scale_row = row if scale_per_token else 0
            shift_sample = sample if shift_batched else 0
            shift_row = row if shift_per_token else 0

            for col in T.Parallel(block_width):
                if add_residual:
                    if col < width:
                        residual = T.cast(X[sample, row, col], T.float32)
                        update = T.cast(Update[sample, row, col], T.float32)
                        updated = residual + update
                        ResidualOut[sample, row, col] = T.cast(updated, input_dtype)
                        values[col] = updated
                    else:
                        values[col] = T.float32(0)
                else:
                    values[col] = T.if_then_else(
                        col < width,
                        T.cast(X[sample, row, col], T.float32),
                        T.float32(0),
                    )

            T.reduce_sum(values, mean, dim=0)
            mean[0] = mean[0] / width

            for col in T.Parallel(block_width):
                values[col] = T.if_then_else(
                    legacy_padding or col < width,
                    values[col] - mean[0],
                    T.float32(0),
                )
                squares[col] = values[col] * values[col]
            T.reduce_sum(squares, variance, dim=0)
            inverse_std[0] = 1.0 / T.sqrt(variance[0] / width + eps)

            for col in T.Parallel(block_width):
                if col < width:
                    normalized = values[col] * inverse_std[0]
                    scale = T.cast(Scale[scale_sample, scale_row, col], T.float32)
                    shift = T.cast(Shift[shift_sample, shift_row, col], T.float32)
                    if legacy_padding:
                        result = normalized * (1.0 + scale) + shift
                        Out[sample, row, col] = T.cast(result, output_dtype)
                    else:
                        factor = (
                            1.0 + scale
                            if add_residual
                            else T.cast(T.cast(1.0 + scale, scale_dtype), T.float32)
                        )
                        product = T.call_extern(
                            "float32",
                            "__fmul_rn",
                            normalized,
                            factor,
                        )
                        Out[sample, row, col] = T.cast(product + shift, output_dtype)

    return main


def _launch(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    output_dtype: torch.dtype | None,
    legacy_padding: bool,
    update: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = x.shape
    x, scale, shift, out = prepare_inputs(x, scale, shift, eps, output_dtype)
    add_residual = update is not None
    if add_residual:
        update, residual_out = prepare_update(x, update, shape)
    else:
        update = residual_out = x

    width = x.shape[-1]
    block_width = 1 << (width - 1).bit_length()
    if block_width > 65536:
        raise ValueError("the TileLang kernel supports width up to 65536")

    dtypes = tuple(
        str(tensor.dtype).split(".")[-1] for tensor in (x, update, scale, shift, out)
    )
    kernel = _compile(
        width,
        block_width,
        scale.shape[0] > 1,
        scale.shape[1] > 1,
        scale.stride(),
        shift.shape[0] > 1,
        shift.shape[1] > 1,
        shift.stride(),
        *dtypes,
        eps,
        legacy_padding,
        add_residual,
    )
    kernel(x, update, scale, shift, residual_out, out)
    return residual_out.view(shape), out.view(shape)


def layernorm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
    legacy_padding: bool = True,
) -> torch.Tensor:
    """Keep legacy padding for standalone comparisons, or use standard LayerNorm."""
    _, output = _launch(x, scale, shift, eps, output_dtype, legacy_padding)
    return output


def residual_layernorm_modulate(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the residual sum and modulated LayerNorm of the FP32 sum."""
    return _launch(residual, scale, shift, eps, None, False, update)
