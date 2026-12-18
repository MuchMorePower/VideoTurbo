"""Input contract for Wan's gated residual and affine LayerNorm."""

import math

import torch

from .gate_residual import prepare_inputs as prepare_residual_inputs


def prepare_inputs(residual, update, gate, weight, bias, eps):
    gate, output_dtype = prepare_residual_inputs(residual, update, gate, wan=True)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    width = residual.shape[-1]
    block_width = 1 << (width - 1).bit_length()
    if block_width > 65536:
        raise ValueError("the fused LayerNorm supports width up to 65536")

    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    for name, parameter in (("weight", weight), ("bias", bias)):
        if (
            parameter.shape != (width,)
            or parameter.stride(0) != 1
            or parameter.device != residual.device
            or parameter.dtype not in supported_dtypes
        ):
            raise ValueError(
                f"{name} must be a contiguous FP16/BF16/FP32 vector of length "
                f"{width} on the residual device"
            )

    residual_out = torch.empty(
        residual.shape, device=residual.device, dtype=output_dtype
    )
    norm_out = torch.empty_like(residual_out)
    return gate, block_width, residual_out, norm_out
