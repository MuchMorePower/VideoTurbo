"""Independent fused Euclidean assignment and sorted centroid update in Triton."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_kernel(
    X,
    Out,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    PD: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * 32 + tl.arange(0, 32)
    ds = tl.arange(0, PD)
    v = tl.load(
        X + rows[:, None] * D + ds[None, :],
        (rows[:, None] < ROWS) & (ds[None, :] < D),
        0,
    ).to(tl.float32)
    tl.store(Out + rows, tl.sum(v * v, 1), rows < ROWS)


@triton.jit
def _assign_kernel(
    X,
    C,
    XS,
    CS,
    Labels,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    PD: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(1).to(tl.int64)
    ni = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    ds = tl.arange(0, PD)
    x = tl.load(
        X + (b * N + ni[:, None]) * D + ds[None, :],
        (ni[:, None] < N) & (ds[None, :] < D),
        0,
    )
    xs = tl.load(XS + b * N + ni, ni < N, 0)
    best = tl.full((BN,), float("inf"), tl.float32)
    ids = tl.zeros((BN,), tl.int32)
    for block in range(tl.cdiv(K, BK)):
        ki = block * BK + tl.arange(0, BK)
        c = tl.load(
            C + (b * K + ki[None, :]) * D + ds[:, None],
            (ki[None, :] < K) & (ds[:, None] < D),
            0,
        )
        cs = tl.load(CS + b * K + ki, ki < K, 0)
        dot = tl.dot(x, c, input_precision="ieee")
        dist = tl.maximum(xs[:, None] + cs[None, :] - 2.0 * dot, 0.0)
        dist = tl.where(ki[None, :] < K, dist, float("inf"))
        val = tl.min(dist, 1)
        # Lowest cluster id wins exact ties, including across centroid tiles.
        idx = tl.min(tl.where(dist == val[:, None], ki[None, :], 2147483647), 1)
        take = val < best
        ids = tl.where(take, idx, ids)
        best = tl.minimum(best, val)
    tl.store(Labels + b * N + ni, ids, ni < N)


@triton.jit
def _sorted_accumulate_kernel(
    X,
    SortedIds,
    Order,
    Sums,
    Counts,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    PD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    b = tl.program_id(1).to(tl.int64)
    start = tl.program_id(0).to(tl.int64) * CHUNK
    pos = start + tl.arange(0, CHUNK)
    ds = tl.arange(0, PD)
    labels = tl.load(SortedIds + b * N + pos, pos < N, -1)
    order = tl.load(Order + b * N + pos, pos < N, 0).to(tl.int64)
    first = tl.load(SortedIds + b * N + start)
    last = tl.load(SortedIds + b * N + tl.minimum(start + CHUNK, N) - 1)
    for cid in range(first, last + 1):
        members = (labels == cid) & (pos < N)
        count = tl.sum(members.to(tl.int32), 0)
        if count > 0:
            values = tl.load(
                X + (b * N + order[:, None]) * D + ds[None, :],
                members[:, None] & (ds[None, :] < D),
                0,
            ).to(tl.float32)
            sums = tl.sum(values, 0)
            tl.atomic_add(Sums + (b * K + cid) * D + ds, sums, ds < D, sem="relaxed")
            tl.atomic_add(Counts + b * K + cid, count, sem="relaxed")


@triton.jit
def _finish_kernel(
    Sums,
    Counts,
    Old,
    New,
    CS,
    K: tl.constexpr,
    D: tl.constexpr,
    PD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, PD)
    n = tl.load(Counts + row)
    sums = tl.load(Sums + row * D + ds, ds < D, 0)
    old = tl.load(Old + row * D + ds, ds < D, 0).to(tl.float32)
    value = tl.where(n > 0, sums / tl.maximum(n, 1), old)
    # Norm belongs to the rounded, stored centroid used by the next iteration.
    rounded = value.to(New.dtype.element_ty)
    tl.store(New + row * D + ds, rounded, ds < D)
    v = tl.where(ds < D, rounded.to(tl.float32), 0.0)
    tl.store(CS + row, tl.sum(v * v, 0))


def default_config(d):
    return dict(
        block_n=128 if d <= 256 else 64,
        block_k=32,
        num_warps=4,
        num_stages=2,
        update_chunk=256 if d <= 128 else (128 if d <= 256 else 64),
    )


def squared_norms(x):
    b, n, d = x.shape
    out = torch.empty((b, n), device=x.device, dtype=torch.float32)
    _norm_kernel[(triton.cdiv(b * n, 32),)](x, out, b * n, d, triton.next_power_of_2(d))
    return out


def assign(
    x,
    centers,
    x_sq,
    c_sq,
    *,
    out=None,
    config=None,
):
    b, n, d = x.shape
    k = centers.shape[1]
    cfg = default_config(d)
    cfg.update(config or {})
    if out is None:
        out = torch.empty((b, n), device=x.device, dtype=torch.int32)
    _assign_kernel[(triton.cdiv(n, cfg["block_n"]), b)](
        x,
        centers,
        x_sq,
        c_sq,
        out,
        n,
        k,
        d,
        max(16, triton.next_power_of_2(d)),
        cfg["block_n"],
        cfg["block_k"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


def update(
    x,
    labels,
    old_centers,
    *,
    config=None,
):
    b, n, d = x.shape
    k = old_centers.shape[1]
    cfg = default_config(d)
    cfg.update(config or {})
    sorted_ids, order = torch.sort(labels, dim=1)
    sums = torch.zeros((b, k, d), device=x.device, dtype=torch.float32)
    counts = torch.zeros((b, k), device=x.device, dtype=torch.int32)
    new = torch.empty_like(old_centers)
    csq = torch.empty((b, k), device=x.device, dtype=torch.float32)
    chunk = cfg["update_chunk"]
    _sorted_accumulate_kernel[(triton.cdiv(n, chunk), b)](
        x,
        sorted_ids,
        order,
        sums,
        counts,
        n,
        k,
        d,
        triton.next_power_of_2(d),
        chunk,
        num_warps=4,
    )
    _finish_kernel[(b * k,)](
        sums, counts, old_centers, new, csq, k, d, triton.next_power_of_2(d)
    )
    return new, counts, csq
