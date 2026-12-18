"""Local compact CSR preparation for the Triton/TileLang kernels."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class FixedQueryVariableKVCsrPlan:
    indices: torch.Tensor
    indptr: torch.Tensor
    lengths: torch.Tensor
    shape: tuple
    q_tile: int


@triton.jit
def _expand_selected_kv_clusters_to_csr_indices(
    Starts,
    Ends,
    RowPtr,
    Indices,
    R: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cluster = tl.program_id(1)
    end = tl.load(Ends + row * C + cluster)
    previous = tl.load(
        Ends + row * C + cluster - 1,
        mask=cluster > 0,
        other=0,
    )
    start = tl.load(Starts + (row // R) * C + cluster)
    dest = tl.load(RowPtr + row) + previous
    for step in range(tl.cdiv(end - previous, BLOCK)):
        pos = step * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            Indices + dest + pos,
            start + pos,
            mask=pos < end - previous,
        )


def prepare_fixed_q_variable_kv_csr(
    block_mask_map,
    block_col_sz,
    sequence_length,
    q_tile=128,
    device=None,
):
    """Input metadata matches prepare_fixed_q_variable_kv_gather; Q/K/V are already reordered."""
    if q_tile not in (32, 64, 128) or sequence_length <= 0:
        raise ValueError("Invalid Q tile or sequence length")
    if sequence_length >= 2**31:
        raise ValueError("Token IDs require S < 2**31")
    if block_col_sz.ndim != 3 or block_col_sz.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Expected integer cluster sizes [B, H, C]")
    b, h, c = block_col_sz.shape
    rows = triton.cdiv(sequence_length, q_tile)
    if min(b, h, c) <= 0:
        raise ValueError("B, H, C must be positive")
    if block_mask_map.shape != (b, h, rows, c):
        raise ValueError("Mask shape must be [B, H, ceil(S/q_tile), C]")
    if block_mask_map.dtype != torch.bool:
        raise ValueError("Mask must be boolean")
    device = torch.device(device if device is not None else block_mask_map.device)
    if device.type != "cuda":
        raise ValueError("Specify a CUDA device")
    sizes = block_col_sz.to(device=device, dtype=torch.int64)
    if bool((sizes < 0).any()) or not bool((sizes.sum(-1) == sequence_length).all()):
        raise ValueError("K sizes must be nonnegative and sum to S")
    sizes = sizes.reshape(b * h, c).int()
    starts = (sizes.cumsum(-1) - sizes).int()
    mask = block_mask_map.to(device=device).reshape(b * h, rows, c)
    ends = (mask * sizes[:, None, :]).cumsum(-1).int()
    lengths = ends[:, :, -1].contiguous()
    indptr = torch.cat(
        (
            torch.zeros(1, device=device, dtype=torch.int64),
            lengths.flatten().cumsum(0),
        )
    )
    indices = torch.empty(
        int(indptr[-1].item()),
        device=device,
        dtype=torch.int32,
    )
    _expand_selected_kv_clusters_to_csr_indices[(b * h * rows, c)](
        starts,
        ends,
        indptr,
        indices,
        rows,
        c,
        256,
    )
    return FixedQueryVariableKVCsrPlan(
        indices,
        indptr,
        lengths,
        (b, h, sequence_length, 128),
        q_tile,
    )
