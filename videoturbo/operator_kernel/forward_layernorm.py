"""Dispatch model LayerNorm and modulation to fusion or the PyTorch reference."""

import torch

from .backend import get_backend, load_kernel
from .forward_gate_residual import gate_residual


def _can_fuse(norm, x, scale, shift):
    return (
        x.is_cuda
        and x.numel() > 0
        and isinstance(norm, torch.nn.LayerNorm)
        and not norm.elementwise_affine
        and norm.normalized_shape == (x.shape[-1],)
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or scale.requires_grad or shift.requires_grad)
        )
    )


def wan_layernorm_modulate(norm, x, scale, shift):
    backend = get_backend()
    if backend != "pytorch" and _can_fuse(norm, x, scale, shift):
        kernel = load_kernel(backend, "layernorm_modulate", "layernorm_modulate")
        return kernel(x.contiguous(), scale, shift, eps=norm.eps, legacy_padding=False)
    return (norm(x.float()) * (1 + scale) + shift).type_as(x)


def wan_residual_layernorm_modulate(norm, residual, update, scale, shift):
    """Add the cross-attention residual and prepare the FFN input in FP32."""
    backend = get_backend()
    if (
        backend != "pytorch"
        and _can_fuse(norm, residual, scale, shift)
        and not (torch.is_grad_enabled() and update.requires_grad)
    ):
        kernel = load_kernel(
            backend, "layernorm_modulate", "residual_layernorm_modulate"
        )
        try:
            return kernel(residual, update, scale, shift, eps=norm.eps)
        except ValueError:
            pass

    updated_fp32 = residual.float() + update.float()
    ffn_input = norm(updated_fp32) * (1.0 + scale.float()) + shift.float()
    return updated_fp32.type_as(residual), ffn_input.type_as(residual)


def wan_gate_layernorm(norm, residual, update, gate):
    """Normalize the FP32 gated residual and cast both outputs on writeback."""
    backend = get_backend()
    if (
        backend != "pytorch"
        and residual.is_cuda
        and gate.ndim == 3
        and gate.shape[1] == 1
        and isinstance(norm, torch.nn.LayerNorm)
        and norm.normalized_shape == (residual.shape[-1],)
        and norm.weight is not None
        and norm.bias is not None
        and not (
            torch.is_grad_enabled()
            and any(
                tensor.requires_grad
                for tensor in (residual, update, gate, norm.weight, norm.bias)
            )
        )
    ):
        kernel = load_kernel(backend, "wan_gate_layernorm", "gate_layernorm")
        try:
            return kernel(residual, update, gate, norm.weight, norm.bias, eps=norm.eps)
        except ValueError:
            pass

    if isinstance(norm, torch.nn.Identity):
        updated = gate_residual(residual, update, gate, wan=True)
        return updated, updated

    updated_fp32 = gate_residual(
        residual, update, gate, wan=True, output_dtype=torch.float32
    )
    return updated_fp32.type_as(residual), norm(updated_fp32).type_as(residual)


def hunyuan_layernorm_modulate(norm, x, scale, shift):
    backend = get_backend()
    if backend != "pytorch" and _can_fuse(norm, x, scale, shift):
        kernel = load_kernel(
            backend, "hunyuan_layernorm_modulate", "layernorm_modulate"
        )
        return kernel(x.contiguous(), scale, shift, eps=norm.eps)
    return norm(x) * (1 + scale[:, None]) + shift[:, None]


def hunyuan_gate_layernorm_modulate(norm, residual, update, gate, scale, shift):
    backend = get_backend()
    if (
        backend != "pytorch"
        and _can_fuse(norm, residual, scale, shift)
        and not (
            torch.is_grad_enabled() and (update.requires_grad or gate.requires_grad)
        )
    ):
        kernel = load_kernel(
            backend, "hunyuan_layernorm_modulate", "gate_layernorm_modulate"
        )
        try:
            return kernel(residual, update, gate, scale, shift, eps=norm.eps)
        except ValueError:
            pass

    residual = gate_residual(residual, update, gate)
    return residual, hunyuan_layernorm_modulate(norm, residual, scale, shift)
