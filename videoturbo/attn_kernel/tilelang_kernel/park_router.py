# pyright: reportInvalidTypeForm=false
"""Independent PARK fused first-order routing."""

from functools import lru_cache

import torch

import tilelang

import tilelang.language as T

_FAST_MATH = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}

_LOG2E = 1.4426950408889634


def _offsets_from_sizes(sizes: torch.Tensor) -> torch.Tensor:
    sizes = sizes.to(dtype=torch.int32).contiguous()
    offsets = torch.zeros(
        *sizes.shape[:-1],
        sizes.shape[-1] + 1,
        device=sizes.device,
        dtype=torch.int32,
    )
    offsets[..., 1:] = torch.cumsum(sizes, dim=-1)
    return offsets


def _validate_inputs(
    query: torch.Tensor,
    query_cluster_sizes: torch.Tensor,
    centroids: torch.Tensor,
    key_cluster_sizes: torch.Tensor,
) -> tuple[int, int, int, int, int, int]:
    if query.ndim != 4 or not query.is_cuda or query.dtype != torch.bfloat16:
        raise ValueError("query must be CUDA BF16 [B,H,N,D]")
    if (
        centroids.ndim != 4
        or not centroids.is_cuda
        or centroids.dtype != torch.bfloat16
    ):
        raise ValueError("centroids must be CUDA BF16 [B,H,Kc,D]")
    batch, heads, seq_len, dim = query.shape
    if centroids.shape[:2] != (batch, heads) or centroids.shape[3] != dim:
        raise ValueError("centroids must have shape [B,H,Kc,D]")
    key_clusters = centroids.shape[2]
    if key_clusters <= 0:
        raise ValueError("Kc must be positive")
    if query_cluster_sizes.ndim != 3 or query_cluster_sizes.shape[:2] != (batch, heads):
        raise ValueError("query_cluster_sizes must have shape [B,H,Qc]")
    query_clusters = query_cluster_sizes.shape[2]
    if key_cluster_sizes.shape != (batch, heads, key_clusters):
        raise ValueError("key_cluster_sizes must have shape [B,H,Kc]")
    return batch, heads, seq_len, query_clusters, key_clusters, dim


@tilelang.jit(pass_configs=_FAST_MATH)
def park_two_pass_fused_kernel(
    batch_size: int,
    heads: int,
    seq_len: int,
    query_clusters: int,
    key_clusters: int,
    dim: int,
    block_m: int = 32,
    block_n: int = 64,
    num_stages: int = 2,
    threads: int = 128,
):
    """Compile tiled two-pass GEMM/LSE/softmax/Query aggregation."""
    dtype = T.bfloat16
    accum_dtype = T.float32
    key_blocks = (key_clusters + block_n - 1) // block_n
    score_scale = (1.0 / dim) ** 0.5 * _LOG2E
    log_scale = _LOG2E

    @T.prim_func
    def main(
        Query: T.Tensor([batch_size, heads, seq_len, dim], dtype),
        Centroids: T.Tensor([batch_size, heads, key_clusters, dim], dtype),
        QueryOffsets: T.Tensor([batch_size, heads, query_clusters + 1], T.int32),
        KeyLogSizes: T.Tensor([batch_size, heads, key_clusters], accum_dtype),
        BlockMass: T.Tensor(
            [batch_size, heads, query_clusters, key_clusters], accum_dtype
        ),
    ):
        with T.Kernel(query_clusters, heads, batch_size, threads=threads) as (qc, h, b):
            q_shared = T.alloc_shared([block_m, dim], dtype)
            k_shared = T.alloc_shared([block_n, dim], dtype)
            scores = T.alloc_fragment([block_m, block_n], accum_dtype)
            row_max = T.alloc_fragment([block_m], accum_dtype)
            row_max_old = T.alloc_fragment([block_m], accum_dtype)
            tile_max = T.alloc_fragment([block_m], accum_dtype)
            row_sum = T.alloc_fragment([block_m], accum_dtype)
            tile_sum = T.alloc_fragment([block_m], accum_dtype)
            rescale = T.alloc_fragment([block_m], accum_dtype)
            col_sum = T.alloc_fragment([block_n], accum_dtype)
            start = QueryOffsets[b, h, qc]
            end = QueryOffsets[b, h, qc + 1]
            count = end - start

            for rb in T.serial(T.ceildiv(count, block_m)):
                row_base = start + rb * block_m
                for i, d in T.Parallel(block_m, dim):
                    row = row_base + i
                    q_shared[i, d] = T.if_then_else(
                        row < end, Query[b, h, row, d], T.cast(0, dtype)
                    )
                T.fill(row_max, -T.infinity(accum_dtype))
                T.clear(row_sum)

                for kb in T.Pipelined(key_blocks, num_stages=num_stages):
                    key_base = kb * block_n
                    for j, d in T.Parallel(block_n, dim):
                        key = key_base + j
                        k_shared[j, d] = T.if_then_else(
                            key < key_clusters,
                            Centroids[b, h, key, d],
                            T.cast(0, dtype),
                        )
                    T.clear(scores)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        row = row_base + i
                        key = key_base + j
                        valid_row = row < end
                        valid_key = (key < key_clusters) and (
                            KeyLogSizes[b, h, key] > -1e20
                        )
                        scores[i, j] = T.if_then_else(
                            valid_row,
                            T.if_then_else(
                                valid_key,
                                scores[i, j] * score_scale
                                + KeyLogSizes[b, h, key] * log_scale,
                                -T.infinity(accum_dtype),
                            ),
                            0.0,
                        )
                    T.copy(row_max, row_max_old)
                    T.fill(tile_max, -T.infinity(accum_dtype))
                    T.reduce_max(scores, tile_max, dim=1, clear=False)
                    for i in T.Parallel(block_m):
                        row_max[i] = T.max(row_max_old[i], tile_max[i])
                        rescale[i] = T.exp2(row_max_old[i] - row_max[i])
                    for i, j in T.Parallel(block_m, block_n):
                        scores[i, j] = T.exp2(scores[i, j] - row_max[i])
                    T.clear(tile_sum)
                    T.reduce_sum(scores, tile_sum, dim=1)
                    for i in T.Parallel(block_m):
                        row_sum[i] = row_sum[i] * rescale[i] + tile_sum[i]

                for kb in T.Pipelined(key_blocks, num_stages=num_stages):
                    key_base = kb * block_n
                    for j, d in T.Parallel(block_n, dim):
                        key = key_base + j
                        k_shared[j, d] = T.if_then_else(
                            key < key_clusters,
                            Centroids[b, h, key, d],
                            T.cast(0, dtype),
                        )
                    T.clear(scores)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        row = row_base + i
                        key = key_base + j
                        valid_row = row < end
                        valid_key = (key < key_clusters) and (
                            KeyLogSizes[b, h, key] > -1e20
                        )
                        scores[i, j] = T.if_then_else(
                            valid_row and valid_key,
                            T.exp2(
                                scores[i, j] * score_scale
                                + KeyLogSizes[b, h, key] * log_scale
                                - row_max[i]
                            )
                            / row_sum[i],
                            0.0,
                        )
                    T.clear(col_sum)
                    T.reduce_sum(scores, col_sum, dim=0)
                    for j in T.Parallel(block_n):
                        key = key_base + j
                        if (key < key_clusters) and (count > 0):
                            BlockMass[b, h, qc, key] += col_sum[j] / T.cast(
                                count, accum_dtype
                            )

    return main


@lru_cache(maxsize=None)
def _two_pass_kernel(*args):
    return park_two_pass_fused_kernel(*args)


def tilelang_two_pass_row_mass(
    query: torch.Tensor,
    query_cluster_sizes: torch.Tensor,
    centroids: torch.Tensor,
    key_cluster_sizes: torch.Tensor,
    *,
    block_m: int = 32,
    block_n: int = 64,
    num_stages: int = 2,
    threads: int = 128,
) -> torch.Tensor:
    """TileLang two-pass fused path without materialized logits/LSE."""
    b, h, n, qc, kc, d = _validate_inputs(
        query, query_cluster_sizes, centroids, key_cluster_sizes
    )
    offsets = _offsets_from_sizes(query_cluster_sizes)
    key_logs = torch.log(key_cluster_sizes.to(torch.int32))
    output = torch.zeros((b, h, qc, kc), device=query.device, dtype=torch.float32)
    _two_pass_kernel(b, h, n, qc, kc, d, block_m, block_n, num_stages, threads)(
        query.contiguous(), centroids.contiguous(), offsets, key_logs, output
    )
    return output


@tilelang.jit(pass_configs=_FAST_MATH)
def park_full_k_fused_sum_kernel(
    batch_size: int,
    heads: int,
    seq_len: int,
    query_clusters: int,
    key_clusters: int,
    dim: int,
    block_m: int = 16,
    block_d: int = 32,
    num_stages: int = 2,
    threads: int = 256,
):
    """Compile one-pass full-K register GEMM/softmax/cluster-sum kernel."""
    dtype = T.bfloat16
    accum_dtype = T.float32
    block_k = max(64, 1 << (key_clusters - 1).bit_length())
    score_scale = (1.0 / dim) ** 0.5 * _LOG2E
    log_scale = _LOG2E
    dim_blocks = (dim + block_d - 1) // block_d

    @T.prim_func
    def main(
        Query: T.Tensor([batch_size, heads, seq_len, dim], dtype),
        Centroids: T.Tensor([batch_size, heads, key_clusters, dim], dtype),
        QueryOffsets: T.Tensor([batch_size, heads, query_clusters + 1], T.int32),
        KeyLogSizes: T.Tensor([batch_size, heads, key_clusters], accum_dtype),
        ClusterSum: T.Tensor(
            [batch_size, heads, query_clusters, key_clusters], accum_dtype
        ),
    ):
        with T.Kernel(query_clusters, heads, batch_size, threads=threads) as (qc, h, b):
            q_shared = T.alloc_shared([block_m, block_d], dtype)
            k_shared = T.alloc_shared([block_k, block_d], dtype)
            scores = T.alloc_fragment([block_m, block_k], accum_dtype)
            row_max = T.alloc_fragment([block_m], accum_dtype)
            row_sum = T.alloc_fragment([block_m], accum_dtype)
            col_sum = T.alloc_fragment([block_k], accum_dtype)
            cluster_sum = T.alloc_fragment([block_k], accum_dtype)
            start = QueryOffsets[b, h, qc]
            end = QueryOffsets[b, h, qc + 1]
            count = end - start
            T.clear(cluster_sum)

            for rb in T.serial(T.ceildiv(count, block_m)):
                row_base = start + rb * block_m
                T.clear(scores)
                for db in T.Pipelined(dim_blocks, num_stages=num_stages):
                    dim_base = db * block_d
                    for i, d in T.Parallel(block_m, block_d):
                        row = row_base + i
                        feature = dim_base + d
                        q_shared[i, d] = T.if_then_else(
                            (row < end) and (feature < dim),
                            Query[b, h, row, feature],
                            T.cast(0, dtype),
                        )
                    for j, d in T.Parallel(block_k, block_d):
                        feature = dim_base + d
                        k_shared[j, d] = T.if_then_else(
                            (j < key_clusters) and (feature < dim),
                            Centroids[b, h, j, feature],
                            T.cast(0, dtype),
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for i, j in T.Parallel(block_m, block_k):
                    row = row_base + i
                    valid_row = row < end
                    valid_key = (j < key_clusters) and (KeyLogSizes[b, h, j] > -1e20)
                    scores[i, j] = T.if_then_else(
                        valid_row,
                        T.if_then_else(
                            valid_key,
                            scores[i, j] * score_scale
                            + KeyLogSizes[b, h, j] * log_scale,
                            -T.infinity(accum_dtype),
                        ),
                        0.0,
                    )
                T.fill(row_max, -T.infinity(accum_dtype))
                T.reduce_max(scores, row_max, dim=1, clear=False)
                for i, j in T.Parallel(block_m, block_k):
                    row = row_base + i
                    valid_row = row < end
                    valid_key = (j < key_clusters) and (KeyLogSizes[b, h, j] > -1e20)
                    scores[i, j] = T.if_then_else(
                        valid_row and valid_key,
                        T.exp2(scores[i, j] - row_max[i]),
                        T.if_then_else((not valid_row) and (j == 0), 1.0, 0.0),
                    )
                T.clear(row_sum)
                T.reduce_sum(scores, row_sum, dim=1)
                for i, j in T.Parallel(block_m, block_k):
                    row = row_base + i
                    valid_row = row < end
                    valid_key = (j < key_clusters) and (KeyLogSizes[b, h, j] > -1e20)
                    scores[i, j] = T.if_then_else(
                        valid_row and valid_key, scores[i, j] / row_sum[i], 0.0
                    )
                T.clear(col_sum)
                T.reduce_sum(scores, col_sum, dim=0)
                for j in T.Parallel(block_k):
                    cluster_sum[j] += col_sum[j]

            for j in T.Parallel(block_k):
                if (j < key_clusters) and (count > 0):
                    ClusterSum[b, h, qc, j] = cluster_sum[j]

    return main


@lru_cache(maxsize=None)
def _full_k_kernel(*args):
    return park_full_k_fused_sum_kernel(*args)


def tilelang_full_k_row_mass(
    query: torch.Tensor,
    query_cluster_sizes: torch.Tensor,
    centroids: torch.Tensor,
    key_cluster_sizes: torch.Tensor,
    *,
    block_m: int = 16,
    block_d: int = 32,
    num_stages: int = 2,
    threads: int = 256,
    normalize: bool = True,
) -> torch.Tensor:
    """TileLang one-pass full-K register path."""
    b, h, n, qc, kc, d = _validate_inputs(
        query, query_cluster_sizes, centroids, key_cluster_sizes
    )
    if kc > 1024:
        raise ValueError("PARK TileLang full-K requires KC<=1024")
    offsets = _offsets_from_sizes(query_cluster_sizes)
    key_logs = torch.log(key_cluster_sizes.to(torch.int32))
    output = torch.zeros((b, h, qc, kc), device=query.device, dtype=torch.float32)
    _full_k_kernel(b, h, n, qc, kc, d, block_m, block_d, num_stages, threads)(
        query.contiguous(), centroids.contiguous(), offsets, key_logs, output
    )
    if normalize:
        output.div_(query_cluster_sizes.clamp_min(1).float().unsqueeze(-1))
    return output
