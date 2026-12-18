"""Native Triton PDDP stages, including stable segmented 16-bit radix sorting."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    X,
    P,
    Starts,
    Sizes,
    Y,
    Ids,
    SP,
    N: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    J: tl.constexpr,
    PARTS: tl.constexpr,
    PD: tl.constexpr,
    R: tl.constexpr,
):
    block = tl.program_id(0)
    m = tl.program_id(1)
    h = m // J
    node = m % J
    row = block * R + tl.arange(0, R)
    ds = tl.arange(0, PD)
    start = tl.load(Starts + node)
    size = tl.load(Sizes + node)
    ids = tl.load(P + h * N + start + row, row < size, N).to(tl.int32)
    vals = tl.load(
        X + (h * N + ids[:, None]) * D + ds[None, :],
        (row[:, None] < size) & (ds[None, :] < D),
        0,
    )
    tl.store(
        Y + (m * L + row[:, None]) * D + ds[None, :],
        vals,
        (row[:, None] < L) & (ds[None, :] < D),
    )
    tl.store(Ids + m * L + row, ids, row < L)
    sums = tl.sum(vals.to(tl.float32), axis=0)
    tl.store(SP + (m * PARTS + block) * D + ds, sums, ds < D)


@triton.jit
def _sum_parts(
    SP,
    Sum,
    D: tl.constexpr,
    P: tl.constexpr,
    PP: tl.constexpr,
    PD: tl.constexpr,
):
    m = tl.program_id(1)
    p = tl.arange(0, PP)
    d = tl.program_id(0) * PD + tl.arange(0, PD)
    v = tl.load(
        SP + (m * P + p[:, None]) * D + d[None, :],
        (p[:, None] < P) & (d[None, :] < D),
        0,
    )
    tl.store(Sum + m * D + d, tl.sum(v, axis=0), d < D)


@triton.jit
def _gram_parts(
    X,
    Sums,
    Sizes,
    Out,
    L: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    J: tl.constexpr,
    DT: tl.constexpr,
    CENTERED: tl.constexpr = False,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 32,
    BK: tl.constexpr = 64,
    CHUNK: tl.constexpr = 1024,
):
    # Enumerate only the lower triangle of square tiles.
    tile = tl.program_id(0)
    rb = ((tl.sqrt((8 * tile + 1).to(tl.float32)) - 1) * 0.5).to(tl.int32)
    cb = tile - rb * (rb + 1) // 2
    ri = rb * BM + tl.arange(0, BM)
    ci = cb * BN + tl.arange(0, BN)
    z = tl.program_id(1)
    m = z // P
    part = z % P
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(CHUNK, BK)):
        n = part * CHUNK + tile * BK + tl.arange(0, BK)
        a = tl.load(
            X + (m * L + n[None, :]) * D + ri[:, None],
            (n[None, :] < L) & (ri[:, None] < D),
            0,
        )
        b = tl.load(
            X + (m * L + n[:, None]) * D + ci[None, :],
            (n[:, None] < L) & (ci[None, :] < D),
            0,
        )
        acc += tl.dot(a, b)

    if CENTERED:
        # A single split needs no cross-part reduction or temporary raw Gram.
        sr = tl.load(Sums + m * D + ri, ri < D, 0)
        sc = tl.load(Sums + m * D + ci, ci < D, 0)
        size = tl.load(Sizes + m % J).to(tl.float32)
        acc = acc.to(DT).to(tl.float32) - sr[:, None] * sc[None, :] / size

    tl.store(
        Out + ((m * P + part) * D + ri[:, None]) * D + ci[None, :],
        acc,
        (ri[:, None] < D) & (ci[None, :] < D),
    )
    if rb != cb:
        # X.T @ X is symmetric; reuse the same accumulation for its transpose.
        tl.store(
            Out + ((m * P + part) * D + ci[None, :]) * D + ri[:, None],
            acc,
            (ri[:, None] < D) & (ci[None, :] < D),
        )


@triton.jit
def _center(
    GP,
    Sums,
    Sizes,
    G,
    D: tl.constexpr,
    P: tl.constexpr,
    J: tl.constexpr,
    PP: tl.constexpr,
    DT: tl.constexpr,
    F: tl.constexpr = 128,
):
    f = tl.program_id(0) * F + tl.arange(0, F)
    m = tl.program_id(1)
    p = tl.arange(0, PP)
    raw = tl.load(
        GP + (m * P + p[:, None]) * D * D + f[None, :],
        (p[:, None] < P) & (f[None, :] < D * D),
        0,
    )
    raw = tl.sum(raw, axis=0).to(DT).to(tl.float32)
    row = f // D
    col = f % D
    sr = tl.load(Sums + m * D + row, f < D * D, 0)
    sc = tl.load(Sums + m * D + col, f < D * D, 0)
    size = tl.load(Sizes + m % J).to(tl.float32)
    tl.store(G + m * D * D + f, raw - sr * sc / size, f < D * D)


@triton.jit
def _power(
    G,
    Init,
    V,
    D: tl.constexpr,
    PD: tl.constexpr,
    ITERS: tl.constexpr,
):
    m = tl.program_id(0)
    r = tl.arange(0, PD)
    c = tl.arange(0, PD)
    g = tl.load(
        G + (m * D + r[:, None]) * D + c[None, :],
        (r[:, None] < D) & (c[None, :] < D),
        0,
    )
    v = tl.load(Init + m * D + c, c < D, 0)
    v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=0)), 1.0e-12)
    for _ in range(ITERS):
        v = tl.sum(g * v[None, :], axis=1)
        v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=0)), 1.0e-12)
    tl.store(V + m * D + r, v, r < D)


@triton.jit
def _project(
    X,
    V,
    Sizes,
    Keys,
    L: tl.constexpr,
    D: tl.constexpr,
    J: tl.constexpr,
    PD: tl.constexpr,
    R: tl.constexpr = 128,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    m = tl.program_id(1)
    ds = tl.arange(0, PD)
    x = tl.load(
        X + (m * L + row[:, None]) * D + ds[None, :],
        (row[:, None] < L) & (ds[None, :] < D),
        0,
    )
    v = tl.load(V + m * D + ds, ds < D, 0).to(X.dtype.element_ty)
    a = tl.sum(x.to(tl.float32) * v[None, :].to(tl.float32), axis=1).to(
        X.dtype.element_ty
    )
    bits = a.to(tl.uint16, bitcast=True).to(tl.int32)
    key = tl.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits ^ 0x8000)
    size = tl.load(Sizes + m % J)
    key = tl.where(row < size, key, 0xFFFF)
    tl.store(Keys + m * L + row, key, row < L)


@triton.jit
def _hist(
    Keys,
    H,
    L: tl.constexpr,
    C: tl.constexpr,
    SHIFT: tl.constexpr,
    R: tl.constexpr = 256,
):
    block = tl.program_id(0)
    m = tl.program_id(1)
    i = block * R + tl.arange(0, R)
    b = tl.arange(0, 16)
    key = tl.load(Keys + m * L + i, i < L, 0)
    digit = (key >> SHIFT) & 15
    one = (digit[:, None] == b[None, :]) & (i[:, None] < L)
    counts = tl.sum(one.to(tl.int32), axis=0)
    tl.store(H + (m * C + block) * 16 + b, counts)


@triton.jit
def _prefix(
    H,
    Offsets,
    C: tl.constexpr,
    CP: tl.constexpr,
):
    m = tl.program_id(0)
    c = tl.arange(0, CP)
    b = tl.arange(0, 16)
    h = tl.load(H + (m * C + c[:, None]) * 16 + b[None, :], c[:, None] < C, 0)
    total = tl.sum(h, axis=0)
    base = tl.cumsum(total, axis=0) - total
    pref = tl.cumsum(h, axis=0) - h + base[None, :]
    tl.store(Offsets + (m * C + c[:, None]) * 16 + b[None, :], pref, c[:, None] < C)


@triton.jit
def _scatter(
    Keys,
    Ids,
    Offsets,
    KO,
    IO,
    L: tl.constexpr,
    C: tl.constexpr,
    SHIFT: tl.constexpr,
    R: tl.constexpr = 256,
):
    block = tl.program_id(0)
    m = tl.program_id(1)
    local = tl.arange(0, R)
    i = block * R + local
    b = tl.arange(0, 16)
    key = tl.load(Keys + m * L + i, i < L, 0)
    ids = tl.load(Ids + m * L + i, i < L, 0)
    digit = (key >> SHIFT) & 15
    one = ((digit[:, None] == b[None, :]) & (i[:, None] < L)).to(tl.int32)
    scan = tl.cumsum(one, axis=0)
    rank = tl.sum(tl.where(one != 0, scan, 0), axis=1) - 1
    offset = tl.load(Offsets + (m * C + block) * 16 + digit)
    dst = offset + rank
    tl.store(KO + m * L + dst, key, i < L)
    tl.store(IO + m * L + dst, ids, i < L)


@triton.jit
def _restore(
    Ids,
    Starts,
    Sizes,
    P,
    N: tl.constexpr,
    L: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr = 256,
):
    m = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    size = tl.load(Sizes + m % J)
    start = tl.load(Starts + m % J)
    ids = tl.load(Ids + m * L + row, row < size, 0).to(tl.int64)
    tl.store(P + (m // J) * N + start + row, ids, row < size)


def gather_nodes(
    x,
    perm,
    starts,
    sizes,
    length,
):
    bh, n, d = x.shape
    j = starts.numel()
    m = bh * j
    p = triton.cdiv(length, 128)
    y = torch.empty((m, length, d), device=x.device, dtype=x.dtype)
    ids = torch.empty((m, length), device=x.device, dtype=torch.int32)
    parts = torch.empty((m, p, d), device=x.device, dtype=torch.float32)
    sums = torch.empty((m, d), device=x.device, dtype=torch.float32)
    _gather[(p, m)](
        x,
        perm,
        starts,
        sizes,
        y,
        ids,
        parts,
        n,
        d,
        length,
        j,
        p,
        triton.next_power_of_2(d),
        128,
        num_warps=8,
    )
    _sum_parts[(triton.cdiv(d, 32), m)](
        parts, sums, d, p, triton.next_power_of_2(p), 32, num_warps=8
    )
    return y, ids, sums


def centered_gram(x, sums, sizes):
    m, length, d = x.shape
    chunk = min(1024, triton.next_power_of_2(length))
    parts = triton.cdiv(length, chunk)
    g = torch.empty((m, d, d), device=x.device, dtype=torch.float32)
    gp = (
        g.unsqueeze(1)
        if parts == 1
        else torch.empty((m, parts, d, d), device=x.device, dtype=torch.float32)
    )
    dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16
    # Larger tiles reduce repeated input loads and CTA scheduling on D=128.
    # Keep the token reduction order, split size and rounding unchanged.
    tile = (64 if length <= 2560 else 128) if d == 128 else 32
    tiles = triton.cdiv(d, tile)
    triangular_tiles = tiles * (tiles + 1) // 2

    _gram_parts[(triangular_tiles, m * parts)](
        x,
        sums,
        sizes,
        gp,
        length,
        d,
        parts,
        sizes.numel(),
        dtype,
        CENTERED=parts == 1,
        BM=tile,
        BN=tile,
        CHUNK=chunk,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if parts > 1:
        _center[(triton.cdiv(d * d, 128), m)](
            gp,
            sums,
            sizes,
            g,
            d,
            parts,
            sizes.numel(),
            triton.next_power_of_2(parts),
            dtype,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return g


def principal_directions(g, initial, iters):
    m, d, _ = g.shape
    v = torch.empty_like(initial)
    _power[(m,)](
        g,
        initial,
        v,
        d,
        triton.next_power_of_2(d),
        iters,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return v


def project_keys(x, v, sizes):
    m, l, d = x.shape
    keys = torch.empty((m, l), device=x.device, dtype=torch.int32)
    _project[(triton.cdiv(l, 128), m)](
        x,
        v,
        sizes,
        keys,
        l,
        d,
        sizes.numel(),
        triton.next_power_of_2(d),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return keys


def segmented_sort(keys, ids):
    m, l = keys.shape
    if l <= 4096:
        # One CTA replaces four histogram/prefix/scatter passes for short nodes.
        # Position tie-breaking preserves the previous stable radix ordering.
        sorted_keys = torch.empty_like(keys)
        sorted_ids = torch.empty_like(ids)
        padded = max(32, triton.next_power_of_2(l))
        _short_stable_sort[(m,)](
            keys,
            ids,
            sorted_keys,
            sorted_ids,
            l,
            padded,
            num_warps=8 if padded == 1024 else 4,
        )
        return sorted_keys, sorted_ids
    c = triton.cdiv(l, 256)
    cp = triton.next_power_of_2(c)
    h = torch.empty((m, c, 16), device=keys.device, dtype=torch.int32)
    offset = torch.empty_like(h)
    ka, kb = torch.empty_like(keys), torch.empty_like(keys)
    ia, ib = torch.empty_like(ids), torch.empty_like(ids)
    src, iv = keys, ids
    for pass_id in range(4):
        dst, ov = (ka, ia) if pass_id % 2 == 0 else (kb, ib)
        _hist[(c, m)](src, h, l, c, pass_id * 4, num_warps=4)
        _prefix[(m,)](h, offset, c, cp, num_warps=8)
        _scatter[(c, m)](src, iv, offset, dst, ov, l, c, pass_id * 4, num_warps=8)
        src, iv = dst, ov
    return src, iv


def restore_permutation(
    ids,
    starts,
    sizes,
    bh,
    n,
    out=None,
):
    m, l = ids.shape
    p = (
        torch.empty((bh, n), device=ids.device, dtype=torch.int64)
        if out is None
        else out
    )
    _restore[(triton.cdiv(l, 256), m)](
        ids, starts, sizes, p, n, l, starts.numel(), num_warps=4
    )
    return p


@triton.jit
def _implicit_power_project(
    X,
    Sums,
    Sizes,
    Init,
    V,
    Keys,
    L: tl.constexpr,
    D: tl.constexpr,
    J: tl.constexpr,
    PL: tl.constexpr,
    PD: tl.constexpr,
    ITERS: tl.constexpr,
):
    node = tl.program_id(0)
    rows = tl.arange(0, PL)
    dims = tl.arange(0, PD)
    size = tl.load(Sizes + node % J)
    valid = (rows[:, None] < size) & (dims[None, :] < D)

    sums = tl.load(Sums + node * D + dims, dims < D, 0)
    means = sums / size.to(tl.float32)
    centered = tl.where(
        valid,
        tl.load(
            X + (node * L + rows[:, None]) * D + dims[None, :],
            (rows[:, None] < L) & (dims[None, :] < D),
            0,
        ).to(tl.float32)
        - means[None, :],
        0.0,
    )
    direction = tl.load(Init + node * D + dims, dims < D, 0)
    direction /= tl.maximum(tl.sqrt(tl.sum(direction * direction, axis=0)), 1.0e-12)

    for _ in range(ITERS):
        projection = tl.sum(centered * direction[None, :], axis=1)
        direction = tl.sum(centered * projection[:, None], axis=0)
        direction /= tl.maximum(tl.sqrt(tl.sum(direction * direction, axis=0)), 1.0e-12)

    tl.store(V + node * D + dims, direction, dims < D)
    rounded_direction = direction.to(X.dtype.element_ty).to(tl.float32)
    # Reload only for the final projection. A volatile load prevents CSE from
    # keeping the raw input live alongside the centered matrix across iterations.
    values = tl.load(
        X + (node * L + rows[:, None]) * D + dims[None, :],
        (rows[:, None] < L) & (dims[None, :] < D),
        0,
        volatile=True,
    )
    projection = tl.sum(
        values.to(tl.float32) * rounded_direction[None, :],
        axis=1,
    ).to(X.dtype.element_ty)
    bits = projection.to(tl.uint16, bitcast=True).to(tl.int32)
    keys = tl.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits ^ 0x8000)
    keys = tl.where(rows < size, keys, 0xFFFF)
    tl.store(Keys + node * L + rows, keys, rows < L)


def implicit_directions_and_keys(
    x,
    sums,
    sizes,
    initial,
    iters,
):
    nodes, length, d = x.shape
    directions = torch.empty_like(initial)
    keys = torch.empty((nodes, length), device=x.device, dtype=torch.int32)
    _implicit_power_project[(nodes,)](
        x,
        sums,
        sizes,
        initial,
        directions,
        keys,
        length,
        d,
        sizes.numel(),
        triton.next_power_of_2(length),
        triton.next_power_of_2(d),
        iters,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return directions, keys


@triton.jit
def _short_stable_sort(
    Keys,
    Ids,
    SortedKeys,
    SortedIds,
    L: tl.constexpr,
    PL: tl.constexpr,
):
    node = tl.program_id(0)
    positions = tl.arange(0, PL)
    keys = tl.load(Keys + node * L + positions, positions < L, 65535)
    ids = tl.load(Ids + node * L + positions, positions < L, 0)

    # Original position breaks ties, matching the stable radix implementation.
    composite = (keys.to(tl.int64) << 32) | positions.to(tl.int64)
    ordered = tl.sort(composite, descending=False)
    order = (ordered & 0xFFFFFFFF).to(tl.int32)
    ordered_ids = tl.gather(ids, order, axis=0)

    tl.store(
        SortedKeys + node * L + positions,
        (ordered >> 32).to(tl.int32),
        positions < L,
    )
    tl.store(
        SortedIds + node * L + positions,
        ordered_ids,
        positions < L,
    )
