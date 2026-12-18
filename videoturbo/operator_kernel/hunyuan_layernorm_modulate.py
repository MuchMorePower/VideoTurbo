"""Input contract for HunyuanVideo's non-affine LayerNorm and modulation."""

import math

import torch

from .gate_residual import prepare_inputs as prepare_residual_inputs


def prepare_inputs(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype, torch.Tensor]:
    """Prepare batched modulation vectors without copying AdaLN chunk views."""
    if x.ndim != 3 or not x.is_cuda or x.numel() == 0:
        raise ValueError("x must be a nonempty CUDA tensor [B,L,D]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    batch, _, width = x.shape
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if x.dtype not in supported:
        raise ValueError("x must use FP16, BF16, or FP32")

    parameters = []
    for name, value in (("scale", scale), ("shift", shift)):
        if value.ndim == 3 and value.shape[1] == 1:
            value = value.squeeze(1)
        elif value.ndim == 1:
            value = value.unsqueeze(0)
        if (
            value.ndim != 2
            or value.shape[0] not in (1, batch)
            or value.shape[1] != width
            or value.stride(-1) != 1
            or value.device != x.device
            or value.dtype not in supported
        ):
            raise ValueError(
                f"{name} must have shape [B,D], [B,1,D], or [D] on x.device "
                "with contiguous channels, and use FP16, BF16, or FP32"
            )
        parameters.append(value)

    scale, shift = parameters
    product_dtype = torch.promote_types(x.dtype, scale.dtype)
    output_dtype = torch.promote_types(product_dtype, shift.dtype)
    out = torch.empty(x.shape, dtype=output_dtype, device=x.device)
    return x, scale, shift, product_dtype, out


def prepare_gate_inputs(x, update, gate):
    """Prepare the optional same-dtype gated residual before LayerNorm."""
    gate, output_dtype = prepare_residual_inputs(x, update, gate, wan=False)
    if (
        update.dtype != x.dtype
        or gate.dtype != x.dtype
        or output_dtype != x.dtype
        or gate.shape[1] != 1
    ):
        raise ValueError("expected same-dtype inputs and a per-sample gate")

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    return update, gate.squeeze(1), out
