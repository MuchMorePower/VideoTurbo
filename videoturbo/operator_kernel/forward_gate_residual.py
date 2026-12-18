"""Select the model gated-residual kernel or its PyTorch reference."""

import torch

from .backend import get_backend, load_kernel
from .gate_residual import gate_output_dtype


def pytorch_gate_residual(residual, update, gate, *, wan=False, output_dtype=None):
    if output_dtype is None:
        output_dtype = gate_output_dtype(residual, update, gate, wan=wan)
    if not wan and gate.ndim == 2:
        gate = gate[:, None]
    return (residual.float() + update.float() * gate.float()).to(output_dtype)


def gate_residual(residual, update, gate, *, wan=False, output_dtype=None):
    backend = get_backend()
    if (
        backend != "pytorch"
        and residual.is_cuda
        and not (
            torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in (residual, update, gate))
        )
    ):
        kernel = load_kernel(backend, "gate_residual", "gate_residual")
        try:
            return kernel(residual, update, gate, wan=wan, output_dtype=output_dtype)
        except ValueError:
            pass
    return pytorch_gate_residual(
        residual, update, gate, wan=wan, output_dtype=output_dtype
    )
