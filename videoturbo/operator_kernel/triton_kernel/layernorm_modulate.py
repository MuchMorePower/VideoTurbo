"""Fused non-affine Wan LayerNorm, per-channel modulation, and output cast."""

import torch
import triton
import triton.language as tl

from ..layernorm_modulate import prepare_inputs, prepare_update


@triton.jit
def _layernorm_modulate_kernel(
    X,
    Update,
    Scale,
    Shift,
    ResidualOut,
    Out,
    scale_batch_stride,
    scale_token_stride,
    shift_batch_stride,
    shift_token_stride,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    LEGACY_PADDING: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_WIDTH)
    valid = col < WIDTH
    offset = row.to(tl.int64) * WIDTH + col
    batch = row // LENGTH
    token = row % LENGTH

    values = tl.load(
        X + offset,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    if ADD_RESIDUAL:
        update = tl.load(
            Update + offset,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        values = values + update
        tl.store(
            ResidualOut + offset,
            values.to(ResidualOut.type.element_ty),
            mask=valid,
        )

    mean = tl.sum(values, axis=0) / WIDTH
    centered = values - mean
    if not LEGACY_PADDING:
        centered = tl.where(valid, centered, 0.0)
    variance = tl.sum(centered * centered, axis=0) / WIDTH
    normalized = centered * (1.0 / tl.sqrt(variance + EPS))

    scale = tl.load(
        Scale + batch * scale_batch_stride + token * scale_token_stride + col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    shift = tl.load(
        Shift + batch * shift_batch_stride + token * shift_token_stride + col,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    factor = 1.0 + scale
    if not LEGACY_PADDING and not ADD_RESIDUAL:
        factor = factor.to(Scale.type.element_ty).to(tl.float32)
    result = normalized * factor + shift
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

    batch, length, width = x.shape
    block_width = triton.next_power_of_2(width)
    if block_width > 65536:
        raise ValueError("the Triton kernel supports width up to 65536")

    _layernorm_modulate_kernel[(batch * length,)](
        x,
        update,
        scale,
        shift,
        residual_out,
        out,
        scale.stride(0) if scale.shape[0] > 1 else 0,
        scale.stride(1) if scale.shape[1] > 1 else 0,
        shift.stride(0) if shift.shape[0] > 1 else 0,
        shift.stride(1) if shift.shape[1] > 1 else 0,
        length,
        width,
        block_width,
        eps,
        legacy_padding,
        add_residual,
        enable_fp_fusion=legacy_padding,
        num_warps=8 if block_width >= 4096 else 4,
    )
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
