"""Fused row metadata and grouped cluster expansion for FlashInfer planning."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_prefix(
    Mask,
    Sizes,
    Ends,
    Lengths,
    ROWS: tl.constexpr,
    CLUSTERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    sizes = tl.load(
        Sizes + (row // ROWS) * CLUSTERS + cols,
        mask=cols < CLUSTERS,
        other=0,
    ).to(tl.int64)
    selected = tl.load(
        Mask + row * CLUSTERS + cols,
        mask=cols < CLUSTERS,
        other=False,
    )
    lengths = tl.where(selected, sizes, 0)
    ends = tl.cumsum(lengths)
    tl.store(Ends + row * CLUSTERS + cols, ends, mask=cols < CLUSTERS)
    tl.store(Lengths + row, tl.sum(lengths))


@triton.jit
def _expand_clusters(
    Starts,
    Ends,
    Ptr,
    Indices,
    ROWS: tl.constexpr,
    CLUSTERS: tl.constexpr,
    TOKENS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    clusters = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    valid = clusters < CLUSTERS
    end = tl.load(
        Ends + row * CLUSTERS + clusters,
        mask=valid,
        other=0,
    )
    previous = tl.load(
        Ends + row * CLUSTERS + clusters - 1,
        valid & (clusters > 0),
        0,
    )
    lengths = tl.where(valid, end - previous, 0)
    begin = tl.load(Ptr + row).to(tl.int64)
    head = row // ROWS
    starts = tl.load(
        Starts + head * CLUSTERS + clusters,
        mask=valid,
        other=0,
    )
    base = head.to(tl.int64) * TOKENS + starts
    for chunk in range(tl.cdiv(tl.max(lengths, 0), BLOCK)):
        positions = chunk * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            Indices + begin + previous[:, None] + positions[None, :],
            base[:, None] + positions[None, :],
            positions[None, :] < lengths[:, None],
        )


def plan_optimized(
    plan,
    mask,
    cluster_sizes,
    q_length,
    q_tile=None,
    *,
    query_cluster_sizes=None,
):
    if q_length <= 0:
        raise ValueError("Q length must be positive")
    if query_cluster_sizes is None and (q_tile is None or q_tile <= 0):
        raise ValueError("fixed Q tile must be positive")
    if mask.dtype != torch.bool or not mask.is_cuda or mask.ndim != 3:
        raise ValueError("mask must be CUDA bool [H,R,C]")
    if cluster_sizes.dtype not in (torch.int32, torch.int64):
        raise ValueError("cluster sizes must be integer")
    heads, rows, clusters = mask.shape
    if min(heads, rows, clusters) <= 0:
        raise ValueError("heads, rows, and clusters must be positive")
    if cluster_sizes.shape != (heads, clusters):
        raise ValueError("cluster sizes and mask shapes disagree")
    if cluster_sizes.device != mask.device:
        raise ValueError("metadata must be on the same device")
    if query_cluster_sizes is None and rows != triton.cdiv(q_length, q_tile):
        raise ValueError("mask row count does not match fixed Q partition")
    if heads * q_length >= 2**31:
        raise ValueError("flattened Q length must fit signed int32")

    sizes = cluster_sizes.contiguous()
    ends = torch.empty(
        (heads * rows, clusters),
        device=mask.device,
        dtype=torch.int64,
    )
    lengths = torch.empty(heads * rows, device=mask.device, dtype=torch.int64)
    _row_prefix[(heads * rows,)](
        mask.contiguous(),
        sizes,
        ends,
        lengths,
        rows,
        clusters,
        triton.next_power_of_2(clusters),
    )
    metadata = [sizes.flatten().long(), lengths]
    if query_cluster_sizes is not None:
        if (
            query_cluster_sizes.shape != (heads, rows)
            or query_cluster_sizes.device != mask.device
            or query_cluster_sizes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("invalid query cluster sizes")
        metadata.append(query_cluster_sizes.reshape(-1).long())
    metadata_host = torch.cat(metadata).cpu()
    kv_size_count = heads * clusters
    row_count = heads * rows
    sizes_host = metadata_host[:kv_size_count].view(heads, clusters)
    lengths_host = metadata_host[kv_size_count : kv_size_count + row_count]
    totals = sizes_host.sum(-1)
    kv_length = int(totals[0])
    if (sizes_host < 0).any():
        raise ValueError("negative cluster size")
    if kv_length <= 0 or not (totals == kv_length).all():
        raise ValueError("KV heads must have the same positive total length")
    if plan.index_dtype == torch.int32 and heads * kv_length > 2**31:
        raise OverflowError("global KV token id exceeds int32")
    max_length = int(lengths_host.max())
    if max_length >= 2**31:
        raise ValueError("individual request lengths must fit signed int32")
    kv_host = torch.cat((torch.zeros(1, dtype=torch.int64), lengths_host.cumsum(0)))
    total = int(kv_host[-1])
    if plan.mode == "int32" and total > 2**31 - 1:
        raise OverflowError("expanded CSR offset exceeds int32")
    if query_cluster_sizes is None:
        q_sizes = torch.full((heads, rows), q_tile, dtype=torch.int64)
        q_sizes[:, -1] = q_length - (rows - 1) * q_tile
    else:
        q_sizes = metadata_host[kv_size_count + row_count :].view(heads, rows)
        if (q_sizes < 0).any() or not (q_sizes.sum(-1) == q_length).all():
            raise ValueError("query cluster sizes must partition each head")
    q_host = torch.cat((torch.zeros(1, dtype=torch.int64), q_sizes.flatten().cumsum(0)))
    q_ptr = q_host.to(device=mask.device, dtype=plan.pointer_dtype)
    kv_ptr = kv_host.to(device=mask.device, dtype=plan.pointer_dtype)

    if plan.fixed_index_workspace:
        indices = plan._workspace_indices(total, heads * rows * kv_length, mask.device)
    else:
        # Round large allocations so nearby densities can reuse an allocator block.
        # The slice keeps the logical CSR length exact.
        entries_per_bucket = (128 * 1024**2) // (
            8 if plan.index_dtype == torch.int64 else 4
        )
        capacity = total
        if total >= entries_per_bucket:
            capacity = triton.cdiv(total, entries_per_bucket) * entries_per_bucket
        indices = torch.empty(capacity, device=mask.device, dtype=plan.index_dtype)[
            :total
        ]
    if total:
        starts = (sizes_host.cumsum(-1) - sizes_host).to(mask.device)
        _expand_clusters[(heads * rows, triton.cdiv(clusters, 4))](
            starts,
            ends,
            kv_ptr,
            indices,
            rows,
            clusters,
            kv_length,
            4,
            128,
        )
    return plan.plan_csr(
        q_ptr,
        kv_ptr,
        indices,
        heads,
        q_length,
        kv_length,
        _host_pointers=(q_host, kv_host),
    )
