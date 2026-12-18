"""Fused LayerNorm and scale/shift with HunyuanVideo's eager rounding boundaries."""

import torch
import triton
import triton.language as tl

from ..hunyuan_layernorm_modulate import prepare_gate_inputs, prepare_inputs

_TRITON_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


@triton.jit
def _layernorm_modulate_kernel(
    X,
    Update,
    Gate,
    ResidualOut,
    Scale,
    Shift,
    Out,
    gate_stride,
    scale_stride,
    shift_stride,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    U0: tl.constexpr,
    U1: tl.constexpr,
    U2: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    PRODUCT_DTYPE: tl.constexpr,
    APPLY_GATE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_WIDTH)
    valid = col < WIDTH
    offset = row.to(tl.int64) * WIDTH + col
    batch = (row // LENGTH).to(tl.int64)
    token = row % LENGTH

    values = tl.load(
        X + batch * X0 + token * X1 + col * X2,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    if APPLY_GATE:
        update = tl.load(
            Update + batch * U0 + token * U1 + col * U2,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        gate = tl.load(
            Gate + batch * gate_stride + col,
            mask=valid,
            other=0.0,
        ).to(tl.float32)

        residual = (values + update * gate).to(X.type.element_ty)
        tl.store(ResidualOut + offset, residual, mask=valid)
        values = residual.to(tl.float32)

    mean = tl.sum(values, axis=0) / WIDTH
    centered = tl.where(valid, values - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / WIDTH
    normalized = (centered * tl.rsqrt(variance + EPS)).to(X.type.element_ty)

    scale = tl.load(
        Scale + batch * scale_stride + col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    shift = tl.load(
        Shift + batch * shift_stride + col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    # Eager writes LayerNorm, 1 + scale, and the product in their own dtypes.
    factor = (1.0 + scale).to(Scale.type.element_ty).to(tl.float32)
    product = (normalized.to(tl.float32) * factor).to(PRODUCT_DTYPE)
    result = product.to(tl.float32) + shift
    tl.store(
        Out + offset,
        result.to(Out.type.element_ty),
        mask=valid,
    )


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
    batch, length, width = x.shape
    block_width = triton.next_power_of_2(width)
    if block_width > 65536:
        raise ValueError("the Triton kernel supports width up to 65536")

    _layernorm_modulate_kernel[(batch * length,)](
        x,
        update,
        gate,
        residual_out,
        scale,
        shift,
        out,
        gate.stride(0) if gate.shape[0] > 1 else 0,
        scale.stride(0) if scale.shape[0] > 1 else 0,
        shift.stride(0) if shift.shape[0] > 1 else 0,
        *x.stride(),
        *update.stride(),
        length,
        width,
        block_width,
        eps,
        _TRITON_DTYPES[product_dtype],
        apply_gate,
        enable_fp_fusion=False,
        num_warps=8 if block_width >= 4096 else 4,
    )
    return residual_out, out


def layernorm_modulate(x, scale, shift, *, eps=1e-6):
    """Apply non-affine LayerNorm and batched modulation."""
    _, output = _launch(x, scale, shift, eps)
    return output


def gate_layernorm_modulate(residual, update, gate, scale, shift, *, eps=1e-6):
    """Return both the updated residual and its modulated LayerNorm."""
    return _launch(residual, scale, shift, eps, update, gate)
