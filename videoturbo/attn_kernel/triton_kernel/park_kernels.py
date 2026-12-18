"""Independent PARK fused first-order routing."""

from __future__ import annotations

import torch

import triton

import triton.language as tl


def cluster_offsets_from_sizes(cluster_sizes: torch.Tensor) -> torch.Tensor:
    """Build contiguous cluster offsets.

    Args:
        cluster_sizes: ``[BH, C]`` integer tensor.

    Returns:
        cluster_offsets: ``[BH, C + 1]``, int32.
    """
    if cluster_sizes.ndim != 2:
        raise ValueError(
            f"cluster_sizes must have shape [BH,C], got {cluster_sizes.shape}"
        )
    sizes_i32 = cluster_sizes.to(dtype=torch.int32).contiguous()
    offsets = torch.zeros(
        sizes_i32.shape[0],
        sizes_i32.shape[1] + 1,
        device=sizes_i32.device,
        dtype=torch.int32,
    )
    offsets[:, 1:] = torch.cumsum(sizes_i32, dim=-1)
    return offsets


@triton.jit
def _park_fused_first_order_full_k_sum_kernel(
    query_ptr,
    centroid_ptr,
    query_offsets_ptr,
    key_log_sizes_ptr,
    out_ptr,
    n_key_clusters,
    dim: tl.constexpr,
    stride_qb,
    stride_qn,
    stride_qd,
    stride_cb,
    stride_ck,
    stride_cd,
    stride_ob,
    stride_oq,
    stride_ok,
    stride_off_b,
    stride_off_q,
    stride_sb,
    stride_sk,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Keep all Kc logits in registers and emit unnormalized cluster sums.

    One program owns one ``(BH, query_cluster)``. A logical GEMM spans every
    Key centroid at once; D is tiled only to keep each Tensor-Core operand
    within shared-memory limits. Softmax and Query reduction consume the full
    logits accumulator directly, and only one final ``[Kc]`` sum is stored.
    """
    pid_query_cluster = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    start = tl.load(
        query_offsets_ptr + pid_bh * stride_off_b + pid_query_cluster * stride_off_q
    ).to(tl.int64)
    end = tl.load(
        query_offsets_ptr
        + pid_bh * stride_off_b
        + (pid_query_cluster + 1) * stride_off_q
    ).to(tl.int64)
    count = end - start

    rows_inner = tl.arange(0, BLOCK_M).to(tl.int64)
    keys = tl.arange(0, BLOCK_K).to(tl.int64)
    features_inner = tl.arange(0, BLOCK_D).to(tl.int64)
    key_in_range = keys < n_key_clusters
    log_cardinality = tl.load(
        key_log_sizes_ptr + pid_bh * stride_sb + keys * stride_sk,
        mask=key_in_range,
        other=-float("inf"),
    ).to(tl.float32)
    valid_key = key_in_range & (log_cardinality > -float("inf"))
    cluster_sum = tl.zeros((BLOCK_K,), tl.float32)

    row_base = tl.full((), 0, tl.int64)
    while row_base < count:
        rows = start + row_base + rows_inner
        row_valid = rows < end
        logits = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)

        # BLOCK_K can be 1024, so loading [BLOCK_K,D] in one stage would use
        # too much shared memory. Tile only D while retaining the full logits
        # accumulator across all Key centroids in registers.
        for feature_base in range(0, dim, BLOCK_D):
            features = feature_base + features_inner
            feature_valid = features < dim
            query = tl.load(
                query_ptr
                + pid_bh * stride_qb
                + rows[:, None] * stride_qn
                + features[None, :] * stride_qd,
                mask=row_valid[:, None] & feature_valid[None, :],
                other=0.0,
            )
            centroids = tl.load(
                centroid_ptr
                + pid_bh * stride_cb
                + keys[:, None] * stride_ck
                + features[None, :] * stride_cd,
                mask=key_in_range[:, None] & feature_valid[None, :],
                other=0.0,
            )
            logits = tl.dot(
                query,
                tl.trans(centroids),
                acc=logits,
                out_dtype=tl.float32,
            )

        scores = logits * scale + log_cardinality[None, :]
        scores = tl.where(valid_key[None, :], scores, -float("inf"))
        scores = tl.where(row_valid[:, None], scores, 0.0)
        row_max = tl.max(scores, axis=1)
        numerator = tl.exp(scores - row_max[:, None])
        denominator = tl.sum(numerator, axis=1)
        probability = numerator / denominator[:, None]
        probability = tl.where(
            row_valid[:, None] & valid_key[None, :], probability, 0.0
        )
        cluster_sum += tl.sum(probability, axis=0)
        row_base += BLOCK_M

    out_offsets = pid_bh * stride_ob + pid_query_cluster * stride_oq + keys * stride_ok
    tl.store(
        out_ptr + out_offsets,
        cluster_sum,
        mask=key_in_range & (count > 0),
    )


def fused_first_order_row_mass_full_k(
    query: torch.Tensor,
    query_cluster_sizes: torch.Tensor,
    key_centroids: torch.Tensor,
    key_cluster_sizes: torch.Tensor,
    *,
    scale: float | None = None,
    block_m: int = 32,
    block_d: int = 32,
    num_warps: int | None = None,
    num_stages: int = 2,
    normalize: bool = True,
) -> torch.Tensor:
    """Run one-pass full-K PARK softmax and Query aggregation.

    The Triton kernel returns probability sums for each Query cluster. With
    ``normalize=True`` (default), Python performs an in-place division by the
    corresponding Query-cluster size and returns normalized FP32
    ``[BH,Qc,Kc]`` block mass.

    Unlike :func:`fused_first_order_row_mass`, this variant computes each
    logical GEMM once but keeps ``[BLOCK_M,next_power_of_2(Kc)]`` FP32 logits
    live in registers. Consequently non-power-of-two Kc pays padded compute.
    """
    if query.ndim != 3 or not query.is_cuda:
        raise ValueError("query must be a CUDA tensor [BH,N,D]")
    if query.dtype != torch.bfloat16:
        raise ValueError(f"query must be BF16, got {query.dtype}")
    if key_centroids.ndim != 3 or not key_centroids.is_cuda:
        raise ValueError("key_centroids must be a CUDA tensor [BH,Kc,D]")
    if key_centroids.dtype != torch.bfloat16:
        raise ValueError(f"key_centroids must be BF16, got {key_centroids.dtype}")
    batch_heads, _, dim = query.shape
    if key_centroids.shape[0] != batch_heads or key_centroids.shape[2] != dim:
        raise ValueError("key_centroids must have shape [BH,Kc,D]")
    n_key_clusters = key_centroids.shape[1]
    if n_key_clusters <= 0 or n_key_clusters > 1024:
        raise ValueError(f"Kc must be in [1,1024], got {n_key_clusters}")
    if query_cluster_sizes.ndim != 2 or query_cluster_sizes.shape[0] != batch_heads:
        raise ValueError("query_cluster_sizes must have shape [BH,Qc]")
    if key_cluster_sizes.shape != (batch_heads, n_key_clusters):
        raise ValueError(
            f"key_cluster_sizes must have shape {(batch_heads, n_key_clusters)}"
        )
    for name, value in {"block_m": block_m, "block_d": block_d}.items():
        if value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two >= 16")
    block_k = max(16, triton.next_power_of_2(n_key_clusters))
    if num_warps is None:
        num_warps = 8 if block_k == 1024 else 4
    if num_warps not in {1, 2, 4, 8}:
        raise ValueError("num_warps must be one of {1,2,4,8}")

    query = query.contiguous()
    key_centroids = key_centroids.contiguous()
    query_cluster_sizes = query_cluster_sizes.to(
        device=query.device, dtype=torch.int32
    ).contiguous()
    key_cluster_sizes = key_cluster_sizes.to(
        device=query.device, dtype=torch.int32
    ).contiguous()
    query_offsets = cluster_offsets_from_sizes(query_cluster_sizes)
    key_log_sizes = torch.log(key_cluster_sizes)
    n_query_clusters = query_cluster_sizes.shape[1]
    output = torch.zeros(
        batch_heads,
        n_query_clusters,
        n_key_clusters,
        device=query.device,
        dtype=torch.float32,
    )
    _park_fused_first_order_full_k_sum_kernel[(n_query_clusters, batch_heads)](
        query,
        key_centroids,
        query_offsets,
        key_log_sizes,
        output,
        n_key_clusters,
        dim,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_centroids.stride(0),
        key_centroids.stride(1),
        key_centroids.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        query_offsets.stride(0),
        query_offsets.stride(1),
        key_log_sizes.stride(0),
        key_log_sizes.stride(1),
        float(dim**-0.5 if scale is None else scale),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if normalize:
        output.div_(query_cluster_sizes.clamp_min(1).to(torch.float32).unsqueeze(-1))
    return output


@triton.jit
def _park_contiguous_segment_stats_kernel(
    tokens_ptr,
    cluster_offsets_ptr,
    fallback_ptr,
    centroids_ptr,
    variance_ptr,
    n_clusters: tl.constexpr,
    dim: tl.constexpr,
    stride_tb,
    stride_tn,
    stride_td,
    stride_off_b,
    stride_off_k,
    stride_fb,
    stride_fd,
    stride_cb,
    stride_ck,
    stride_cd,
    stride_vb,
    stride_vk,
    stride_vd,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute mean/diagonal variance from physically contiguous segments."""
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

    value_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    square_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    pos = start
    while pos < end:
        positions = pos + tl.arange(0, BLOCK_N)
        pos_mask = positions < end
        values = tl.load(
            tokens_ptr
            + pid_b * stride_tb
            + positions[:, None] * stride_tn
            + d[None, :] * stride_td,
            mask=pos_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value_sum += tl.sum(values, axis=0)
        square_sum += tl.sum(values * values, axis=0)
        pos += BLOCK_N

    count = (end - start).to(tl.float32)
    safe_count = tl.maximum(count, 1.0)
    mean = value_sum / safe_count
    variance = tl.maximum(square_sum / safe_count - mean * mean, 0.0)
    fallback = tl.load(
        fallback_ptr + pid_b * stride_fb + d * stride_fd,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    mean = tl.where(count > 0.0, mean, fallback)
    variance = tl.where(count > 0.0, variance, 0.0)
    tl.store(
        centroids_ptr + pid_b * stride_cb + pid_k * stride_ck + d * stride_cd,
        mean,
        mask=d_mask,
    )
    tl.store(
        variance_ptr + pid_b * stride_vb + pid_k * stride_vk + d * stride_vd,
        variance,
        mask=d_mask,
    )


def park_contiguous_segment_stats(
    permuted_tokens: torch.Tensor,
    n_clusters: int,
    *,
    cluster_sizes: torch.Tensor,
    cluster_offsets: torch.Tensor,
    variance_dtype: torch.dtype | None = None,
    block_n: int = 16,
    block_d: int = 128,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute statistics from raw tokens already grouped by cluster.

    Args:
        permuted_tokens: ``[BH,N,D]`` raw keys in contiguous cluster order.
        cluster_sizes: ``[BH,Kc]`` cluster cardinalities.
        cluster_offsets: ``[BH,Kc+1]`` segment boundaries.
        variance_dtype: Output dtype for diagonal variance. By default it
            matches ``permuted_tokens.dtype``; FP32 is used by the fused
            Triton second-order logits backend.
        block_n: Contiguous rows accumulated per dynamic-loop iteration.
        block_d: Feature columns handled by each Triton program.
        num_warps: Warps per program.
    Returns:
        centroids: ``[BH,Kc,D]`` in ``permuted_tokens.dtype``.
        variance_diag: ``[BH,Kc,D]`` in ``variance_dtype``.
        cluster_sizes: contiguous int64 ``[BH,Kc]``.
    """
    if not permuted_tokens.is_cuda or permuted_tokens.ndim != 3:
        raise ValueError("permuted_tokens must be a CUDA tensor [BH,N,D]")
    if permuted_tokens.dtype not in {
        torch.bfloat16,
        torch.float16,
        torch.float32,
    }:
        raise ValueError(f"unsupported token dtype: {permuted_tokens.dtype}")
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError("block_n must be a positive power of two")
    if block_d <= 0 or block_d & (block_d - 1):
        raise ValueError("block_d must be a positive power of two")

    permuted_tokens = permuted_tokens.contiguous()
    if variance_dtype is None:
        variance_dtype = permuted_tokens.dtype
    if variance_dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ValueError(f"unsupported variance dtype: {variance_dtype}")
    batch_heads, _, dim = permuted_tokens.shape
    if cluster_sizes.shape != (batch_heads, n_clusters):
        raise ValueError("cluster_sizes must have shape [BH,Kc]")
    if cluster_offsets.shape != (batch_heads, n_clusters + 1):
        raise ValueError("cluster_offsets must have shape [BH,Kc+1]")

    cluster_sizes = cluster_sizes.to(
        device=permuted_tokens.device, dtype=torch.int64
    ).contiguous()
    cluster_offsets = cluster_offsets.to(
        device=permuted_tokens.device, dtype=torch.int64
    ).contiguous()
    fallback = permuted_tokens.mean(dim=1, dtype=torch.float32)
    centroids = torch.empty(
        batch_heads,
        n_clusters,
        dim,
        device=permuted_tokens.device,
        dtype=permuted_tokens.dtype,
    )
    variance_diag = torch.empty(
        batch_heads,
        n_clusters,
        dim,
        device=permuted_tokens.device,
        dtype=variance_dtype,
    )

    grid = (triton.cdiv(dim, block_d), n_clusters, batch_heads)
    _park_contiguous_segment_stats_kernel[grid](
        permuted_tokens,
        cluster_offsets,
        fallback,
        centroids,
        variance_diag,
        n_clusters,
        dim,
        permuted_tokens.stride(0),
        permuted_tokens.stride(1),
        permuted_tokens.stride(2),
        cluster_offsets.stride(0),
        cluster_offsets.stride(1),
        fallback.stride(0),
        fallback.stride(1),
        centroids.stride(0),
        centroids.stride(1),
        centroids.stride(2),
        variance_diag.stride(0),
        variance_diag.stride(1),
        variance_diag.stride(2),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return centroids, variance_diag, cluster_sizes


@triton.jit
def _park_fused_first_order_row_mass_kernel(
    query_ptr,
    centroid_ptr,
    query_offsets_ptr,
    key_log_sizes_ptr,
    out_ptr,
    seq_len,
    n_key_clusters,
    dim: tl.constexpr,
    stride_qb,
    stride_qn,
    stride_qd,
    stride_cb,
    stride_ck,
    stride_cd,
    stride_ob,
    stride_oq,
    stride_ok,
    stride_off_b,
    stride_off_q,
    stride_sb,
    stride_sk,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fuse first-order GEMM, row softmax, and Query-cluster averaging.

    Each program owns one ``(BH, query_cluster)`` output row. For every Query
    tile it computes logits twice: the first pass obtains online row LSE and
    the second pass immediately converts recomputed logits to probabilities.
    Only the final ``[BH,Qc,Kc]`` output is touched in global memory; neither
    ``[BH,N,Kc]`` logits/probabilities nor ``[BH,N]`` row LSE is materialized.
    """
    pid_query_cluster = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)

    start = tl.load(
        query_offsets_ptr + pid_bh * stride_off_b + pid_query_cluster * stride_off_q
    ).to(tl.int64)
    end = tl.load(
        query_offsets_ptr
        + pid_bh * stride_off_b
        + (pid_query_cluster + 1) * stride_off_q
    ).to(tl.int64)
    count = end - start

    rows_inner = tl.arange(0, BLOCK_M).to(tl.int64)
    keys_inner = tl.arange(0, BLOCK_N).to(tl.int64)
    features = tl.arange(0, BLOCK_D).to(tl.int64)
    feature_mask = features < dim
    inverse_count = 1.0 / tl.maximum(count.to(tl.float32), 1.0)

    row_base = tl.full((), 0, tl.int64)
    while row_base < count:
        rows = start + row_base + rows_inner
        row_valid = rows < end
        query = tl.load(
            query_ptr
            + pid_bh * stride_qb
            + rows[:, None] * stride_qn
            + features[None, :] * stride_qd,
            mask=row_valid[:, None] & feature_mask[None, :],
            other=0.0,
        )

        # Pass 1: online LSE over Key-centroid tiles. Keeping only two FP32
        # scalars per Query row avoids retaining up to 1024 logits per row.
        row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        row_sum = tl.zeros((BLOCK_M,), tl.float32)
        key_base = tl.full((), 0, tl.int64)
        while key_base < n_key_clusters:
            keys = key_base + keys_inner
            key_valid = keys < n_key_clusters
            centroids = tl.load(
                centroid_ptr
                + pid_bh * stride_cb
                + keys[:, None] * stride_ck
                + features[None, :] * stride_cd,
                mask=key_valid[:, None] & feature_mask[None, :],
                other=0.0,
            )
            raw_logits = tl.dot(query, tl.trans(centroids), out_dtype=tl.float32)
            log_cardinality = tl.load(
                key_log_sizes_ptr + pid_bh * stride_sb + keys * stride_sk,
                mask=key_valid,
                other=-float("inf"),
            ).to(tl.float32)
            valid_key = key_valid & (log_cardinality > -float("inf"))
            scores = raw_logits * scale + log_cardinality[None, :]
            scores = tl.where(valid_key[None, :], scores, -float("inf"))
            # Padded Query rows must remain finite during online reductions;
            # their probabilities are masked in the second pass.
            scores = tl.where(row_valid[:, None], scores, 0.0)
            tile_max = tl.max(scores, axis=1)
            next_max = tl.maximum(row_max, tile_max)
            row_sum = row_sum * tl.exp(row_max - next_max) + tl.sum(
                tl.exp(scores - next_max[:, None]), axis=1
            )
            row_max = next_max
            key_base += BLOCK_N
        row_lse = row_max + tl.log(row_sum)

        # Pass 2: recompute one Key tile, normalize it in registers, reduce
        # the Query tile, and add directly to the final block-mass row.
        key_base = tl.full((), 0, tl.int64)
        while key_base < n_key_clusters:
            keys = key_base + keys_inner
            key_valid = keys < n_key_clusters
            centroids = tl.load(
                centroid_ptr
                + pid_bh * stride_cb
                + keys[:, None] * stride_ck
                + features[None, :] * stride_cd,
                mask=key_valid[:, None] & feature_mask[None, :],
                other=0.0,
            )
            raw_logits = tl.dot(query, tl.trans(centroids), out_dtype=tl.float32)
            log_cardinality = tl.load(
                key_log_sizes_ptr + pid_bh * stride_sb + keys * stride_sk,
                mask=key_valid,
                other=-float("inf"),
            ).to(tl.float32)
            valid_key = key_valid & (log_cardinality > -float("inf"))
            scores = raw_logits * scale + log_cardinality[None, :]
            probability = tl.exp(scores - row_lse[:, None])
            probability = tl.where(
                row_valid[:, None] & valid_key[None, :], probability, 0.0
            )
            partial_mass = tl.sum(probability, axis=0) * inverse_count
            out_offsets = (
                pid_bh * stride_ob + pid_query_cluster * stride_oq + keys * stride_ok
            )
            previous = tl.load(out_ptr + out_offsets, mask=key_valid, other=0.0)
            tl.store(
                out_ptr + out_offsets,
                previous + partial_mass,
                mask=key_valid & (count > 0),
            )
            key_base += BLOCK_N
        row_base += BLOCK_M


def fused_first_order_row_mass(
    query: torch.Tensor,
    query_cluster_sizes: torch.Tensor,
    key_centroids: torch.Tensor,
    key_cluster_sizes: torch.Tensor,
    *,
    scale: float | None = None,
    block_m: int = 32,
    block_n: int = 64,
    num_warps: int | None = None,
    num_stages: int = 2,
) -> torch.Tensor:
    """Return FP32 ``[BH,Qc,Kc]`` first-order PARK block mass.

    This experimental path does not materialize full logits, probabilities,
    or row LSE. Query rows must already be physically grouped by Query label,
    and ``query_cluster_sizes`` describes those contiguous segments.

    ``Kc`` may be non-power-of-two but must not exceed 1024. By default, Kc=1024
    uses 8 warps and smaller widths use 4. Tensor-Core accumulators stay FP32 through scaling and softmax.
    """
    if query.ndim != 3 or not query.is_cuda:
        raise ValueError("query must be a CUDA tensor [BH,N,D]")
    if query.dtype != torch.bfloat16:
        raise ValueError(f"query must be BF16, got {query.dtype}")
    if key_centroids.ndim != 3 or not key_centroids.is_cuda:
        raise ValueError("key_centroids must be a CUDA tensor [BH,Kc,D]")
    if key_centroids.dtype != torch.bfloat16:
        raise ValueError(f"key_centroids must be BF16, got {key_centroids.dtype}")
    batch_heads, seq_len, dim = query.shape
    if key_centroids.shape[0] != batch_heads or key_centroids.shape[2] != dim:
        raise ValueError("key_centroids must have shape [BH,Kc,D]")
    n_key_clusters = key_centroids.shape[1]
    if n_key_clusters <= 0 or n_key_clusters > 1024:
        raise ValueError(f"Kc must be in [1,1024], got {n_key_clusters}")
    if query_cluster_sizes.ndim != 2 or query_cluster_sizes.shape[0] != batch_heads:
        raise ValueError("query_cluster_sizes must have shape [BH,Qc]")
    if key_cluster_sizes.shape != (batch_heads, n_key_clusters):
        raise ValueError(
            f"key_cluster_sizes must have shape {(batch_heads, n_key_clusters)}"
        )
    for name, value in {"block_m": block_m, "block_n": block_n}.items():
        if value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two >= 16")
    if num_warps is None:
        num_warps = 8 if n_key_clusters == 1024 else 4
    if num_warps not in {1, 2, 4, 8}:
        raise ValueError("num_warps must be one of {1,2,4,8}")

    query = query.contiguous()
    key_centroids = key_centroids.contiguous()
    query_cluster_sizes = query_cluster_sizes.to(
        device=query.device, dtype=torch.int32
    ).contiguous()
    key_cluster_sizes = key_cluster_sizes.to(
        device=query.device, dtype=torch.int32
    ).contiguous()
    query_offsets = cluster_offsets_from_sizes(query_cluster_sizes)
    key_log_sizes = torch.log(key_cluster_sizes)
    n_query_clusters = query_cluster_sizes.shape[1]
    block_d = triton.next_power_of_2(dim)
    output = torch.zeros(
        batch_heads,
        n_query_clusters,
        n_key_clusters,
        device=query.device,
        dtype=torch.float32,
    )
    _park_fused_first_order_row_mass_kernel[(n_query_clusters, batch_heads)](
        query,
        key_centroids,
        query_offsets,
        key_log_sizes,
        output,
        seq_len,
        n_key_clusters,
        dim,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_centroids.stride(0),
        key_centroids.stride(1),
        key_centroids.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        query_offsets.stride(0),
        query_offsets.stride(1),
        key_log_sizes.stride(0),
        key_log_sizes.stride(1),
        float(dim**-0.5 if scale is None else scale),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output
