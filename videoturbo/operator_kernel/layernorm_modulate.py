"""Shared input contract for the Wan LayerNorm and modulation kernels."""

import math

import torch

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def prepare_inputs(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    output_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and represent modulation tensors as broadcastable [B,L,D] views."""
    if x.ndim not in (2, 3) or not x.is_cuda or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("x must be a nonempty contiguous CUDA tensor [L,D] or [B,L,D]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    dtype = x.dtype if output_dtype is None else output_dtype
    if x.dtype not in _SUPPORTED_DTYPES or dtype not in _SUPPORTED_DTYPES:
        raise ValueError("x and output must use FP16, BF16, or FP32")

    length, width = x.shape[-2:]
    batch = x.numel() // (length * width)
    parameters = []
    for name, parameter in (("scale", scale), ("shift", shift)):
        if parameter.ndim == 1:
            parameter = parameter[None, None, :]
        elif parameter.ndim == 2:
            parameter = parameter[None, :, :]
        if (
            parameter.ndim != 3
            or parameter.shape[0] not in (1, batch)
            or parameter.shape[1] not in (1, length)
            or parameter.shape[2] != width
            or parameter.stride(-1) != 1
            or parameter.device != x.device
            or parameter.dtype not in _SUPPORTED_DTYPES
        ):
            raise ValueError(
                f"{name} must broadcast to [B,L,{width}] with contiguous channels "
                "and use FP16, BF16, or FP32 on x.device"
            )
        parameters.append(parameter)

    x = x.view(batch * length, width).view(batch, length, width)
    scale, shift = parameters
    return x, scale, shift, torch.empty_like(x, dtype=dtype)


def prepare_update(
    x: torch.Tensor,
    update: torch.Tensor,
    shape: torch.Size,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the attention output and allocate the residual writeback."""
    if (
        update.shape != shape
        or not update.is_contiguous()
        or update.device != x.device
        or update.dtype not in _SUPPORTED_DTYPES
    ):
        raise ValueError(
            "update must match the residual shape and device and use contiguous "
            "FP16, BF16, or FP32 storage"
        )
    return update.view_as(x), torch.empty_like(x)
