# pyright: reportInvalidTypeForm=false
"""TileLang gated residual update with FP32 arithmetic."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..gate_residual import prepare_inputs


@lru_cache(maxsize=64)
@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--fmad=false"]},
)
def _compile(
    width,
    residual_strides,
    update_strides,
    gate_strides,
    gate_batched,
    gate_per_token,
    residual_dtype,
    update_dtype,
    gate_dtype,
    output_dtype,
):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    shape = (batch, length, width)
    gate_shape = (batch if gate_batched else 1, length if gate_per_token else 1, width)
    block = 1024

    @T.prim_func
    def main(
        Residual: T.StridedTensor(shape, residual_strides, residual_dtype),
        Update: T.StridedTensor(shape, update_strides, update_dtype),
        Gate: T.StridedTensor(gate_shape, gate_strides, gate_dtype),
        Output: T.Tensor(shape, output_dtype),
    ):
        with T.Kernel(T.ceildiv(length * width, block), batch, threads=128) as (
            bx,
            sample,
        ):
            gate_sample = sample if gate_batched else 0

            for lane in T.Parallel(block):
                index = bx * block + lane
                token = index // width
                channel = index % width
                gate_token = token if gate_per_token else 0
                if token < length:
                    residual = T.cast(Residual[sample, token, channel], T.float32)
                    update = T.cast(Update[sample, token, channel], T.float32)
                    gate = T.cast(Gate[gate_sample, gate_token, channel], T.float32)
                    result = residual + update * gate
                    Output[sample, token, channel] = T.cast(result, output_dtype)

    return main


def gate_residual(residual, update, gate, *, wan=False, output_dtype=None):
    gate, output_dtype = prepare_inputs(
        residual, update, gate, wan=wan, output_dtype=output_dtype
    )
    output = torch.empty(residual.shape, device=residual.device, dtype=output_dtype)
    dtypes = tuple(
        str(dtype).split(".")[-1]
        for dtype in (
            residual.dtype,
            update.dtype,
            gate.dtype,
            output_dtype,
        )
    )
    kernel = _compile(
        residual.shape[-1],
        residual.stride(),
        update.stride(),
        gate.stride(),
        gate.shape[0] > 1,
        gate.shape[1] > 1,
        *dtypes,
    )
    kernel(residual, update, gate, output)
    return output
