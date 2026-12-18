"""Opt-in whole-DiT image layout. Ordinary processors take an identity path."""

from functools import lru_cache, wraps

import torch

from .gsrs_hilbert_curve import gilbert_xyz2d


@lru_cache(maxsize=16)
def _cpu_orders(frames, height, width):
    if min(frames, height, width) <= 0:
        raise ValueError("Hilbert grid dimensions must be positive")
    n = frames * height * width
    inverse = [
        gilbert_xyz2d(x, y, z, width, height, frames)
        for z in range(frames)
        for y in range(height)
        for x in range(width)
    ]
    if sorted(inverse) != list(range(n)):
        raise ValueError("Jenga hilbert_3d is not a bijection for this token grid")
    order = [0] * n
    for original, curve in enumerate(inverse):
        order[curve] = original
    return tuple(order), tuple(inverse)


@lru_cache(maxsize=32)
def _device_orders(grid, device):
    order, inverse = _cpu_orders(*grid)
    return (
        torch.tensor(order, dtype=torch.long, device=device),
        torch.tensor(inverse, dtype=torch.long, device=device),
    )


def image_orders(grid, device):
    return _device_orders(tuple(int(x) for x in grid), torch.device(device))


def _processors(model):
    if hasattr(model, "blocks"):
        return [block.attn1.processor for block in model.blocks]
    return [
        block.attn.processor
        for block in list(model.transformer_blocks)
        + list(model.single_transformer_blocks)
    ]


def configure_hilbert(model, enabled, grid=None):
    model._gsrs_hilbert_enabled = bool(enabled)
    model._gsrs_hilbert_grid = tuple(grid) if enabled else None
    if enabled:
        for proc in _processors(model):
            proc._gsrs_hilbert_active = False


def hilbert_forward_scope(function):
    @wraps(function)
    def forward(model, *args, **kwargs):
        if not getattr(model, "_gsrs_hilbert_enabled", False):
            return function(model, *args, **kwargs)
        processors = _processors(model)
        if not processors or any(
            not any("GSRS" in cls.__name__ for cls in type(proc).__mro__)
            or getattr(proc, "reorder_mode", None) != "hilbert_3d"
            for proc in processors
        ):
            raise ValueError(
                "Whole-DiT Hilbert requires every self-attention processor to be GSRS hilbert_3d"
            )
        if torch.is_grad_enabled():
            raise ValueError(
                "Whole-DiT Hilbert is inference-only; use no_grad/inference_mode (no training/checkpointing)"
            )
        try:
            return function(model, *args, **kwargs)
        finally:
            for proc in processors:
                proc._gsrs_hilbert_active = False

    return forward


def _reorder_rotary(rotary, order):
    if isinstance(rotary, (tuple, list)):
        return tuple(_reorder_rotary(part, order) for part in rotary)
    n = order.numel()
    # Hunyuan/fast Wan [L,D]; Diffusers Wan [1,L,1,D] or [1,1,L,D].
    if rotary.ndim == 2 and rotary.shape[0] == n:
        axis = 0
    elif rotary.ndim == 4 and rotary.shape[1] == n:
        axis = 1
    elif rotary.ndim == 4 and rotary.shape[2] == n:
        axis = 2
    else:
        raise ValueError(f"Unsupported Hilbert rotary shape: {tuple(rotary.shape)}")
    return rotary.index_select(axis, order.to(rotary.device))


def enter_hilbert(model, hidden_states, rotary, grid):
    if not getattr(model, "_gsrs_hilbert_enabled", False):
        return hidden_states, rotary, None
    if tuple(grid) != model._gsrs_hilbert_grid:
        raise ValueError("Hilbert runtime token grid differs from configured GSRS grid")
    from ..operator_kernel.triton_kernel.token_gather import gather_image_tokens

    order, inverse = image_orders(grid, hidden_states.device)
    hidden_states = gather_image_tokens(hidden_states, order)
    rotary = _reorder_rotary(rotary, order)
    for proc in _processors(model):
        proc._gsrs_hilbert_active = True
    return hidden_states, rotary, inverse


def leave_hilbert(hidden_states, inverse):
    if inverse is None:
        return hidden_states
    from ..operator_kernel.triton_kernel.token_gather import gather_image_tokens

    return gather_image_tokens(hidden_states, inverse)
