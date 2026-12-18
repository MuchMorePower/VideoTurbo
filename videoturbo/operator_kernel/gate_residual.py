"""Shared shapes and dtype rules for gated residual updates."""

import torch

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def gate_output_dtype(residual, update, gate, *, wan):
    if wan:
        return residual.dtype
    return torch.promote_types(
        residual.dtype, torch.promote_types(update.dtype, gate.dtype)
    )


def prepare_inputs(residual, update, gate, *, wan, output_dtype=None):
    if (
        residual.ndim != 3
        or residual.shape != update.shape
        or not residual.is_cuda
        or residual.numel() == 0
    ):
        raise ValueError("expected nonempty CUDA residual and update [B,L,D]")

    batch, length, width = residual.shape
    if gate.ndim == 1:
        gate = gate[None, None, :]
    elif gate.ndim == 2:
        gate = gate[None, :, :] if wan else gate[:, None, :]
    if (
        gate.ndim != 3
        or gate.shape[0] not in (1, batch)
        or gate.shape[1] not in (1, length)
        or gate.shape[2] != width
        or gate.stride(-1) != 1
        or any(
            tensor.device != residual.device or tensor.dtype not in _DTYPES
            for tensor in (residual, update, gate)
        )
    ):
        raise ValueError("expected broadcastable CUDA gate and FP16/BF16/FP32 inputs")

    if output_dtype is None:
        output_dtype = gate_output_dtype(residual, update, gate, wan=wan)
    elif output_dtype not in _DTYPES:
        raise ValueError("output dtype must be FP16, BF16, or FP32")
    return gate, output_dtype
