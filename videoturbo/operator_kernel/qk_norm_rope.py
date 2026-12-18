"""Shared input validation for fused Q/K RMSNorm and RoPE."""

import math

import torch


def _frequency_view(
    rotary: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    length: int,
    head_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(rotary, (tuple, list)) and len(rotary) == 2:
        cos, sin = rotary
    elif isinstance(rotary, torch.Tensor) and rotary.is_complex():
        cos, sin = rotary.real, rotary.imag
    else:
        raise ValueError("expected a complex RoPE tensor or a cosine/sine pair")

    if (
        not isinstance(cos, torch.Tensor)
        or not isinstance(sin, torch.Tensor)
        or cos.ndim < 2
        or cos.shape != sin.shape
        or cos.shape[-1] not in (head_dim, head_dim // 2)
        or cos.numel() != length * cos.shape[-1]
        or cos.device != device
        or sin.device != device
        or not cos.is_floating_point()
        or not sin.is_floating_point()
    ):
        raise ValueError(
            "expected shared RoPE frequencies with one row per video token"
        )
    return cos.reshape(length, -1), sin.reshape(length, -1)


def prepare_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    rotary: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    heads: int,
    query_eps: float,
    key_eps: float,
    across_heads: bool,
    text_length: int = 0,
    round_before_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Validate projected Q/K and expose the shared RoPE tables as 2D views."""
    if (
        query.ndim != 3
        or query.shape != key.shape
        or query.device != key.device
        or query.dtype != key.dtype
        or not query.is_cuda
        or not query.is_contiguous()
        or not key.is_contiguous()
        or query.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("expected matching contiguous CUDA Q/K with shape [B,L,H*D]")

    batch, length, width = query.shape
    if heads <= 0 or width % heads or not 0 <= text_length < length or not batch:
        raise ValueError("invalid head count or text length")
    head_dim = width // heads
    if head_dim == 0 or head_dim % 2 or head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a positive even power of two")

    norm_width = width if across_heads else head_dim
    for weight, eps in ((query_weight, query_eps), (key_weight, key_eps)):
        if (
            weight.shape != (norm_width,)
            or not weight.is_contiguous()
            or weight.device != query.device
            or weight.dtype not in (query.dtype, torch.float32)
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("invalid RMSNorm weight or epsilon")
    if query_weight.dtype != key_weight.dtype:
        raise ValueError("Q/K RMSNorm weights must share a dtype")
    if round_before_weight and (
        query_weight.dtype != query.dtype or key_weight.dtype != query.dtype
    ):
        raise ValueError("eager rounding expects weights in the input dtype")

    valid_tokens = length - text_length
    cos, sin = _frequency_view(rotary, valid_tokens, head_dim, query.device)
    return cos, sin, head_dim, norm_width
