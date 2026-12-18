"""Dispatch the Q normalization inside native Wan cross-attention."""

import math

import torch

from .backend import get_backend, load_kernel

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def prepare_inputs(x, weight, eps):
    if (
        not x.is_cuda
        or x.ndim not in (2, 3)
        or not x.numel()
        or not x.is_contiguous()
        or x.dtype not in _DTYPES
    ):
        raise ValueError(
            "expected a contiguous, nonempty CUDA Q tensor with FP16/BF16/FP32"
        )
    width = x.shape[-1]
    if (
        weight.device != x.device
        or weight.dtype != x.dtype
        or weight.shape != (width,)
        or not weight.is_contiguous()
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("invalid Q RMSNorm weight or epsilon")
    block_width = 1 << (width - 1).bit_length()
    if block_width > 65536:
        raise ValueError("the Q RMSNorm kernel supports width up to 65536")
    return x.view(-1, width), block_width


class WanCrossQueryRMSNorm(torch.nn.RMSNorm):
    """Run the existing RMSNorm module with the selected inference backend."""

    def forward(self, x):
        backend = get_backend()
        if (
            backend != "pytorch"
            and x.is_cuda
            and self.weight is not None
            and self.eps is not None
            and self.normalized_shape == x.shape[-1:]
            and not (
                torch.is_grad_enabled()
                and (x.requires_grad or self.weight.requires_grad)
            )
        ):
            kernel = load_kernel(backend, "wan_cross_q_rmsnorm", "rmsnorm")
            try:
                return kernel(x, self.weight, eps=self.eps)
            except ValueError:
                pass
        return super().forward(x)


def set_wan_cross_query_rmsnorm(attention, *, enabled=True):
    """Swap the stock norm at setup, preserving its parameter and state-dict name."""
    norm = attention.norm_q
    source_type, target_type = (
        (torch.nn.RMSNorm, WanCrossQueryRMSNorm)
        if enabled
        else (WanCrossQueryRMSNorm, torch.nn.RMSNorm)
    )
    if (
        type(norm) is not source_type
        or getattr(norm.forward, "__func__", None) is not source_type.forward
        or norm._forward_hooks
        or norm._forward_pre_hooks
        or norm._backward_hooks
        or norm._backward_pre_hooks
    ):
        return

    replacement = target_type(
        norm.normalized_shape,
        eps=norm.eps,
        elementwise_affine=norm.elementwise_affine,
        device="meta",
    )
    replacement.weight = norm.weight
    replacement.train(norm.training)
    attention.norm_q = replacement
