"""PARK centroid reductions for labeled tokens."""

from __future__ import annotations

import argparse

import math

import statistics

import time

from typing import Callable, Dict, Iterable, List

import torch

import triton

import triton.language as tl


@triton.jit
def _sorted_segment_centroid_kernel(
    tokens_ptr,
    sorted_indices_ptr,
    cluster_offsets_ptr,
    fallback_ptr,
    out_ptr,
    seq_len,
    n_clusters: tl.constexpr,
    dim: tl.constexpr,
    stride_tb,
    stride_tn,
    stride_td,
    stride_ib,
    stride_in,
    stride_off_b,
    stride_off_k,
    stride_fb,
    stride_fd,
    stride_ob,
    stride_ok,
    stride_od,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Reduce one sorted label segment per program without atomics."""
    pid_d = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_b = tl.program_id(2)

    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < dim
    start = tl.load(
        cluster_offsets_ptr + pid_b * stride_off_b + pid_k * stride_off_k
    ).to(tl.int64)
    end = tl.load(
        cluster_offsets_ptr + pid_b * stride_off_b + (pid_k + 1) * stride_off_k
    ).to(tl.int64)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    pos = start
    while pos < end:
        positions = pos + tl.arange(0, BLOCK_N)
        pos_mask = positions < end
        source_indices = tl.load(
            sorted_indices_ptr + pid_b * stride_ib + positions * stride_in,
            mask=pos_mask,
            other=0,
        ).to(tl.int64)
        token_ptrs = (
            tokens_ptr
            + pid_b * stride_tb
            + source_indices[:, None] * stride_tn
            + d[None, :] * stride_td
        )
        values = tl.load(
            token_ptrs, mask=pos_mask[:, None] & d_mask[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.sum(values, axis=0)
        pos += BLOCK_N

    count = (end - start).to(tl.float32)
    fallback = tl.load(
        fallback_ptr + pid_b * stride_fb + d * stride_fd, mask=d_mask, other=0.0
    ).to(tl.float32)
    centroid = tl.where(count > 0.0, acc / tl.maximum(count, 1.0), fallback)
    tl.store(
        out_ptr + pid_b * stride_ob + pid_k * stride_ok + d * stride_od,
        centroid,
        mask=d_mask,
    )


def sorted_label_metadata(labels: torch.Tensor, n_clusters: int):
    """Build reusable permutation indices, sizes, and segment offsets."""
    if labels.ndim != 2 or not labels.is_cuda:
        raise ValueError("labels must be a CUDA tensor [B,N]")
    labels = labels.to(torch.int64).contiguous()
    batch, seq_len = labels.shape
    sorted_indices = torch.argsort(labels, dim=-1).to(torch.int32).contiguous()
    cluster_sizes = torch.zeros(
        batch, n_clusters, device=labels.device, dtype=torch.int64
    )
    cluster_sizes.scatter_add_(
        1, labels, torch.ones(batch, seq_len, device=labels.device, dtype=torch.int64)
    )
    cluster_offsets = torch.zeros(
        batch, n_clusters + 1, device=labels.device, dtype=torch.int64
    )
    cluster_offsets[:, 1:] = torch.cumsum(cluster_sizes, dim=-1)
    return sorted_indices, cluster_sizes, cluster_offsets


def triton_sorted_labeled_centroids(
    tokens: torch.Tensor,
    labels: torch.Tensor | None,
    n_clusters: int,
    *,
    sorted_indices: torch.Tensor | None = None,
    cluster_sizes: torch.Tensor | None = None,
    cluster_offsets: torch.Tensor | None = None,
    max_cluster_size: int | None = None,
    block_n: int = 1,
    block_d: int = 128,
    num_warps: int = 4,
):
    """Compute centroids with sorted-label, non-atomic segmented reductions.

    Supplying cached sorted_indices, cluster_sizes, and cluster_offsets models
    the diffusion cache-hit path and skips sorting/count construction.
    """
    if not tokens.is_cuda or tokens.ndim != 3:
        raise ValueError("tokens must be a CUDA tensor [B,N,D]")
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError("block_n must be a positive power of two")
    if block_d <= 0 or block_d & (block_d - 1):
        raise ValueError("block_d must be a positive power of two")

    tokens = tokens.contiguous()
    batch, seq_len, dim = tokens.shape
    if sorted_indices is None or cluster_sizes is None or cluster_offsets is None:
        if labels is None or labels.shape != (batch, seq_len):
            raise ValueError(
                "labels [B,N] are required when sorted metadata is not fully supplied"
            )
        sorted_indices, cluster_sizes, cluster_offsets = sorted_label_metadata(
            labels, n_clusters
        )
    else:
        sorted_indices = sorted_indices.to(
            device=tokens.device, dtype=torch.int32
        ).contiguous()
        cluster_sizes = cluster_sizes.to(
            device=tokens.device, dtype=torch.int64
        ).contiguous()
        cluster_offsets = cluster_offsets.to(
            device=tokens.device, dtype=torch.int64
        ).contiguous()

    fallback = tokens.mean(dim=1, dtype=torch.float32)
    out = torch.empty(batch, n_clusters, dim, device=tokens.device, dtype=tokens.dtype)
    grid = (triton.cdiv(dim, block_d), n_clusters, batch)
    _sorted_segment_centroid_kernel[grid](
        tokens,
        sorted_indices,
        cluster_offsets,
        fallback,
        out,
        seq_len,
        n_clusters,
        dim,
        tokens.stride(0),
        tokens.stride(1),
        tokens.stride(2),
        sorted_indices.stride(0),
        sorted_indices.stride(1),
        cluster_offsets.stride(0),
        cluster_offsets.stride(1),
        fallback.stride(0),
        fallback.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out, cluster_sizes
