"""Triton gated residual update with FP32 arithmetic."""

import torch
import triton
import triton.language as tl

from ..gate_residual import prepare_inputs


@triton.jit
def _gate_residual_kernel(
    Residual,
    Update,
    Gate,
    Output,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    U0: tl.constexpr,
    U1: tl.constexpr,
    U2: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index // WIDTH
    channel = index % WIDTH
    valid = token < LENGTH

    residual = tl.load(
        Residual + batch * R0 + token * R1 + channel * R2,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    update = tl.load(
        Update + batch * U0 + token * U1 + channel * U2,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    gate = tl.load(
        Gate + batch * G0 + token * G1 + channel,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    result = residual + update * gate

    tl.store(
        Output + batch * (LENGTH * WIDTH) + index,
        result.to(Output.type.element_ty),
        mask=valid,
    )


def gate_residual(residual, update, gate, *, wan=False, output_dtype=None):
    gate, output_dtype = prepare_inputs(
        residual, update, gate, wan=wan, output_dtype=output_dtype
    )
    batch, length, width = residual.shape
    output = torch.empty(residual.shape, device=residual.device, dtype=output_dtype)
    block = 1024

    _gate_residual_kernel[(triton.cdiv(length * width, block), batch)](
        residual,
        update,
        gate,
        output,
        *residual.stride(),
        *update.stride(),
        gate.stride(0) if gate.shape[0] > 1 else 0,
        gate.stride(1) if gate.shape[1] > 1 else 0,
        length,
        width,
        block,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return output
