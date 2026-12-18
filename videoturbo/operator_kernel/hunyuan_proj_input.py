"""Shared input contract for Hunyuan's single-stream output projection."""

import torch

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def allocate_proj_input(attention: torch.Tensor, mlp_pre: torch.Tensor) -> torch.Tensor:
    """Allocate [B,L,H*Dh+Dff] storage for the two projection-input writers."""
    if attention.ndim != 4 or mlp_pre.ndim != 3:
        raise ValueError(
            "expected attention [B,H,L,Dh] and MLP preactivation [B,L,Dff]"
        )
    batch, heads, length, head_dim = attention.shape
    if (
        mlp_pre.shape[:2] != (batch, length)
        or not attention.numel()
        or not mlp_pre.numel()
        or not attention.is_cuda
        or attention.device != mlp_pre.device
        or attention.dtype not in _DTYPES
        or attention.dtype != mlp_pre.dtype
        or not mlp_pre.is_contiguous()
    ):
        raise ValueError(
            "expected matching nonempty CUDA inputs with contiguous MLP preactivation "
            "and FP16, BF16, or FP32 dtype"
        )
    width = heads * head_dim + mlp_pre.shape[-1]
    return torch.empty(
        (batch, length, width), device=attention.device, dtype=attention.dtype
    )
