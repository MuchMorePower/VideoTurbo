"""Fuse Wan's post-self-attention residual and affine LayerNorm in Triton."""

import triton
import triton.language as tl

from ..wan_gate_layernorm import prepare_inputs


@triton.jit
def _gate_layernorm_kernel(
    Residual,
    Update,
    Gate,
    Weight,
    Bias,
    ResidualOut,
    NormOut,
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
    BLOCK_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK_WIDTH)
    valid = col < WIDTH
    offset = (batch * LENGTH + token) * WIDTH + col

    residual = tl.load(
        Residual + batch * R0 + token * R1 + col * R2,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    update = tl.load(
        Update + batch * U0 + token * U1 + col * U2,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    gate = tl.load(
        Gate + batch * G0 + token * G1 + col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    updated = residual + update * gate
    mean = tl.sum(updated, axis=0) / WIDTH
    centered = tl.where(valid, updated - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / WIDTH
    normalized = centered * tl.rsqrt(variance + EPS)

    weight = tl.load(Weight + col, mask=valid, other=0.0).to(tl.float32)
    bias = tl.load(Bias + col, mask=valid, other=0.0).to(tl.float32)
    result = normalized * weight + bias

    tl.store(
        ResidualOut + offset,
        updated.to(ResidualOut.type.element_ty),
        mask=valid,
    )
    tl.store(NormOut + offset, result.to(NormOut.type.element_ty), mask=valid)


def gate_layernorm(residual, update, gate, weight, bias, *, eps=1e-6):
    """Return the updated residual and its affine LayerNorm in the residual dtype."""
    gate, block_width, residual_out, norm_out = prepare_inputs(
        residual, update, gate, weight, bias, eps
    )
    batch, length, width = residual.shape
    _gate_layernorm_kernel[(length, batch)](
        residual,
        update,
        gate,
        weight,
        bias,
        residual_out,
        norm_out,
        *residual.stride(),
        *update.stride(),
        gate.stride(0) if gate.shape[0] > 1 else 0,
        gate.stride(1) if gate.shape[1] > 1 else 0,
        length,
        width,
        block_width,
        eps,
        enable_fp_fusion=False,
        num_warps=8 if block_width >= 4096 else 4,
    )
    return residual_out, norm_out
