"""Dispatch projected Q/K RMSNorm and RoPE to fusion or the PyTorch reference."""

import torch
import torch.nn.functional as F
from diffusers.models.normalization import RMSNorm

from .backend import get_backend, load_kernel
from .qk_norm_rope import _frequency_view


def _head_major(tensor, heads):
    return tensor.unflatten(2, (heads, -1)).transpose(1, 2).contiguous()


def _wan_norm(norm, x):
    if norm is None:
        return x
    if (
        type(norm) in (RMSNorm, torch.nn.RMSNorm)
        and getattr(norm, "bias", None) is None
    ):
        weight = None if norm.weight is None else norm.weight.float()
        return F.rms_norm(x.float(), (x.shape[-1],), weight, norm.eps).to(x.dtype)
    return norm(x)


def _reference_rotary(x, rotary, text_length, across_heads):
    if rotary is None or x.shape[2] == text_length:
        return x
    video_length = x.shape[2] - text_length
    head_dim = x.shape[-1]
    real_pair = (
        isinstance(rotary, (tuple, list))
        and len(rotary) == 2
        and all(isinstance(part, torch.Tensor) for part in rotary)
    )
    if real_pair:
        rotary = tuple(part.to(x.device) for part in rotary)
    try:
        cos, sin = _frequency_view(rotary, video_length, head_dim, x.device)
    except ValueError:
        if isinstance(rotary, torch.Tensor) and rotary.is_complex() and across_heads:
            complex_x = torch.view_as_complex(
                x.double().unflatten(-1, (-1, 2)).contiguous()
            )
            return torch.view_as_real(complex_x * rotary).flatten(-2).to(x.dtype)
        if (
            not across_heads
            or not real_pair
            or rotary[0].ndim != 4
            or rotary[0].shape != rotary[1].shape
        ):
            raise
        cos, sin = rotary
        # Older Wan processors also accepted batch-specific frequency tables.
        if cos.shape[1:3] == (video_length, 1):
            cos, sin = cos.transpose(1, 2), sin.transpose(1, 2)

    video = x[:, :, :video_length]
    even, odd = video.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos.float(), sin.float()
    if cos.shape[-1] == head_dim // 2:
        cos_even = cos_odd = cos
        sin_even = sin_odd = sin
    else:
        cos_even = cos[..., 0::2]
        sin_odd = sin[..., 1::2]
        cos_odd = cos_even if across_heads else cos[..., 1::2]
        sin_even = sin_odd if across_heads else sin[..., 0::2]
    rotated = (
        torch.stack(
            (even * cos_even - odd * sin_even, odd * cos_odd + even * sin_odd),
            dim=-1,
        )
        .flatten(-2)
        .to(x.dtype)
    )
    if text_length:
        return torch.cat((rotated, x[:, :, video_length:]), dim=2)
    return rotated


def _pytorch_qk(attn, query, key, rotary, *, across_heads, text_length):
    outputs = []
    for tensor, norm in ((query, attn.norm_q), (key, attn.norm_k)):
        if across_heads:
            tensor = _head_major(_wan_norm(norm, tensor), attn.heads)
        else:
            tensor = _head_major(tensor, attn.heads)
            if norm is not None:
                tensor = norm(tensor)
        outputs.append(_reference_rotary(tensor, rotary, text_length, across_heads))
    return tuple(outputs)


def _can_fuse(query, key, rotary, norm_q, norm_k):
    if (
        rotary is None
        or not query.is_cuda
        or type(norm_q) not in (RMSNorm, torch.nn.RMSNorm)
        or type(norm_q) is not type(norm_k)
        or norm_q.weight is None
        or norm_k.weight is None
        or getattr(norm_q, "bias", None) is not None
        or getattr(norm_k, "bias", None) is not None
        or norm_q.eps is None
        or norm_k.eps is None
    ):
        return False
    return not (
        torch.is_grad_enabled()
        and any(
            tensor.requires_grad
            for tensor in (query, key, norm_q.weight, norm_k.weight)
        )
    )


def prepare_qkv(
    attn,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rotary,
    *,
    across_heads: bool,
    text_length: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare projected Q/K/V for Wan or HunyuanVideo attention."""
    backend = get_backend()
    norm_q, norm_k = attn.norm_q, attn.norm_k
    result = None
    if backend != "pytorch" and _can_fuse(query, key, rotary, norm_q, norm_k):
        fused = load_kernel(backend, "qk_norm_rope", "qk_norm_rope")
        try:
            result = fused(
                query,
                key,
                norm_q.weight,
                norm_k.weight,
                rotary,
                heads=attn.heads,
                query_eps=norm_q.eps,
                key_eps=norm_k.eps,
                across_heads=across_heads,
                text_length=text_length,
                round_before_weight=not across_heads and type(norm_q) is RMSNorm,
            )
        except ValueError:
            # Layouts that the fusion cannot represent use the same eager reference.
            pass
    if result is None:
        result = _pytorch_qk(
            attn, query, key, rotary, across_heads=across_heads, text_length=text_length
        )
    query, key = result
    return query, key, _head_major(value, attn.heads)
