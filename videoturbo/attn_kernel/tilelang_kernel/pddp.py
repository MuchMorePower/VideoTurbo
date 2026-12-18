# pyright: reportInvalidTypeForm=false
"""Native TileLang PDDP stages; no PyTorch matrix products, solvers or sorting."""

from functools import lru_cache
import torch
import tilelang
import tilelang.language as T


def _pow2(n):
    return 1 << (n - 1).bit_length()


@tilelang.jit
def _sum_parts(D, PP, BD):
    M = T.dynamic("M")
    P = T.dynamic("P")

    @T.prim_func
    def kernel(
        Parts: T.Tensor([M, P, D], T.float32),
        Sums: T.Tensor([M, D], T.float32),
    ):
        with T.Kernel(
            T.ceildiv(D, BD),
            M,
            threads=256,
        ) as (db, m):
            v = T.alloc_fragment([PP, BD], T.float32)
            s = T.alloc_fragment([BD], T.float32)
            for p, d in T.Parallel(PP, BD):
                v[p, d] = T.if_then_else(
                    (p < P) and (db * BD + d < D), Parts[m, p, db * BD + d], 0.0
                )
            T.reduce_sum(v, s, dim=0)
            for d in T.Parallel(BD):
                if db * BD + d < D:
                    Sums[m, db * BD + d] = s[d]

    return kernel


@tilelang.jit
def _gram_parts(D, CHUNK, dtype, CENTERED):
    M = T.dynamic("M")
    L = T.dynamic("L")
    P = T.dynamic("P")
    J = T.dynamic("J")
    tiles = (D + 31) // 32
    triangular_tiles = tiles * (tiles + 1) // 2

    @T.prim_func
    def kernel(
        X: T.Tensor([M, L, D], dtype),
        Sums: T.Tensor([M, D], T.float32),
        Sizes: T.Tensor([J], T.int32),
        GP: T.Tensor([M, P, D, D], T.float32),
    ):
        with T.Kernel(
            triangular_tiles,
            M * P,
            threads=128,
        ) as (tile_id, z):
            # Store both operands in token-major order for contiguous loads.
            a = T.alloc_shared([64, 32], dtype)
            b = T.alloc_shared([64, 32], dtype)
            acc = T.alloc_fragment([32, 32], T.float32)

            rb = T.cast(
                (T.sqrt(T.cast(8 * tile_id + 1, T.float32)) - 1) * 0.5,
                T.int32,
            )
            cb = tile_id - rb * (rb + 1) // 2
            T.clear(acc)

            for tile in T.Pipelined(T.ceildiv(CHUNK, 64), num_stages=2):
                for t, i in T.Parallel(64, 32):
                    row = rb * 32 + i
                    n = (z % P) * CHUNK + tile * 64 + t
                    a[t, i] = T.if_then_else(
                        (row < D) and (n < L),
                        X[z // P, n, row],
                        T.cast(0, dtype),
                    )
                for t, j in T.Parallel(64, 32):
                    col = cb * 32 + j
                    n = (z % P) * CHUNK + tile * 64 + t
                    b[t, j] = T.if_then_else(
                        (col < D) and (n < L),
                        X[z // P, n, col],
                        T.cast(0, dtype),
                    )
                T.gemm(a, b, acc, transpose_A=True)

            for i, j in T.Parallel(32, 32):
                row = rb * 32 + i
                col = cb * 32 + j
                if (row < D) and (col < D):
                    if CENTERED:
                        # Preserve input-dtype rounding before centering.
                        rounded = T.cast(T.cast(acc[i, j], dtype), T.float32)
                        acc[i, j] = rounded - Sums[z // P, row] * Sums[
                            z // P, col
                        ] / T.cast(Sizes[(z // P) % J], T.float32)
                    GP[z // P, z % P, row, col] = acc[i, j]
                    if rb != cb:
                        GP[z // P, z % P, col, row] = acc[i, j]

    return kernel


@tilelang.jit
def _center(
    D,
    PP,
    dtype,
    F,
):
    M = T.dynamic("M")
    P = T.dynamic("P")
    J = T.dynamic("J")

    @T.prim_func
    def kernel(
        GP: T.Tensor([M, P, D, D], T.float32),
        Sums: T.Tensor([M, D], T.float32),
        Sizes: T.Tensor([J], T.int32),
        G: T.Tensor([M, D, D], T.float32),
    ):
        with T.Kernel(
            T.ceildiv(D * D, F),
            M,
            threads=128,
        ) as (block, m):
            v = T.alloc_fragment([PP, F], T.float32)
            s = T.alloc_fragment([F], T.float32)
            for p, i in T.Parallel(PP, F):
                f = block * F + i
                v[p, i] = T.if_then_else(
                    (p < P) and (f < D * D), GP[m, p, f // D, f % D], 0.0
                )
            T.reduce_sum(v, s, dim=0)
            for i in T.Parallel(F):
                f = block * F + i
                if f < D * D:
                    rounded = T.cast(T.cast(s[i], dtype), T.float32)
                    G[m, f // D, f % D] = rounded - Sums[m, f // D] * Sums[
                        m, f % D
                    ] / T.cast(Sizes[m % J], T.float32)

    return kernel


@tilelang.jit
def _power(D, PD, ITERS):
    M = T.dynamic("M")

    @T.prim_func
    def kernel(
        G: T.Tensor([M, D, D], T.float32),
        Init: T.Tensor([M, D], T.float32),
        V: T.Tensor([M, D], T.float32),
    ):
        with T.Kernel(M, threads=256 if PD <= 128 else 1024) as m:
            g = T.alloc_fragment([PD, PD], T.float32)
            v = T.alloc_fragment([PD], T.float32)
            nextv = T.alloc_fragment([PD], T.float32)
            prod = T.alloc_fragment([PD, PD], T.float32)
            square = T.alloc_fragment([PD], T.float32)
            norm = T.alloc_fragment([1], T.float32)
            for i, j in T.Parallel(PD, PD):
                g[i, j] = T.if_then_else((i < D) and (j < D), G[m, i, j], 0.0)
            for d in T.Parallel(PD):
                v[d] = T.if_then_else(d < D, Init[m, d], 0.0)
            for d in T.Parallel(PD):
                square[d] = v[d] * v[d]
            T.reduce_sum(square, norm, dim=0)
            for d in T.Parallel(PD):
                v[d] = v[d] / T.max(T.sqrt(norm[0]), 1.0e-12)
            for it in T.serial(ITERS):
                for i, j in T.Parallel(PD, PD):
                    prod[i, j] = g[i, j] * v[j]
                T.reduce_sum(prod, nextv, dim=1)
                for d in T.Parallel(PD):
                    square[d] = nextv[d] * nextv[d]
                T.reduce_sum(square, norm, dim=0)
                for d in T.Parallel(PD):
                    v[d] = nextv[d] / T.max(T.sqrt(norm[0]), 1.0e-12)
            for d in T.Parallel(PD):
                if d < D:
                    V[m, d] = v[d]

    return kernel


@tilelang.jit
def _project(
    D,
    PD,
    dtype,
    R,
):
    M = T.dynamic("M")
    L = T.dynamic("L")
    J = T.dynamic("J")

    @T.prim_func
    def kernel(
        X: T.Tensor([M, L, D], dtype),
        V: T.Tensor([M, D], T.float32),
        Sizes: T.Tensor([J], T.int32),
        Keys: T.Tensor([M, L], T.int32),
    ):
        with T.Kernel(
            T.ceildiv(L, R),
            M,
            threads=256,
        ) as (block, m):
            prod = T.alloc_fragment([R, PD], T.float32)
            s = T.alloc_fragment([R], T.float32)
            for i, d in T.Parallel(R, PD):
                row = block * R + i
                prod[i, d] = T.if_then_else(
                    (row < L) and (d < D),
                    T.cast(X[m, row, d], T.float32)
                    * T.cast(T.cast(V[m, d], dtype), T.float32),
                    0.0,
                )
            T.reduce_sum(prod, s, dim=1)
            for i in T.Parallel(R):
                row = block * R + i
                bits = T.cast(T.reinterpret(T.uint16, T.cast(s[i], dtype)), T.int32)
                key = T.if_then_else((bits & 32768) != 0, (~bits) & 65535, bits ^ 32768)
                if row < L:
                    Keys[m, row] = T.if_then_else(row < Sizes[m % J], key, 65535)

    return kernel


@tilelang.jit
def _hist(R, SHIFT):
    M = T.dynamic("M")
    L = T.dynamic("L")
    C = T.dynamic("C")

    @T.prim_func
    def kernel(
        Keys: T.Tensor([M, L], T.int32),
        H: T.Tensor([M, C, 16], T.int32),
    ):
        with T.Kernel(
            C,
            M,
            threads=256,
        ) as (block, m):
            one = T.alloc_fragment([R, 16], T.int32)
            count = T.alloc_fragment([16], T.int32)
            for i, b in T.Parallel(R, 16):
                pos = block * R + i
                key = T.if_then_else(pos < L, Keys[m, pos], 0)
                one[i, b] = T.if_then_else(
                    (pos < L) and (((key >> SHIFT) & 15) == b), 1, 0
                )
            T.reduce_sum(one, count, dim=0)
            for b in T.Parallel(16):
                H[m, block, b] = count[b]

    return kernel


@tilelang.jit
def _prefix(CP):
    M = T.dynamic("M")
    C = T.dynamic("C")

    @T.prim_func
    def kernel(
        H: T.Tensor([M, C, 16], T.int32),
        Offsets: T.Tensor([M, C, 16], T.int32),
    ):
        with T.Kernel(M, threads=256) as m:
            h = T.alloc_fragment([16, CP], T.int32)
            scan = T.alloc_fragment([16, CP], T.int32)
            total = T.alloc_fragment([16], T.int32)
            base = T.alloc_fragment([16], T.int32)
            for b, c in T.Parallel(16, CP):
                h[b, c] = T.if_then_else(c < C, H[m, c, b], 0)
            T.reduce_sum(h, total, dim=1)
            T.cumsum(h, scan, dim=1)
            T.cumsum(total, base, dim=0)
            for c, b in T.Parallel(CP, 16):
                if c < C:
                    Offsets[m, c, b] = scan[b, c] - h[b, c] + base[b] - total[b]

    return kernel


@tilelang.jit
def _scatter(R, SHIFT):
    M = T.dynamic("M")
    L = T.dynamic("L")
    C = T.dynamic("C")

    @T.prim_func
    def kernel(
        Keys: T.Tensor([M, L], T.int32),
        Ids: T.Tensor([M, L], T.int32),
        Offsets: T.Tensor([M, C, 16], T.int32),
        KO: T.Tensor([M, L], T.int32),
        IO: T.Tensor([M, L], T.int32),
    ):
        with T.Kernel(
            C,
            M,
            threads=256,
        ) as (block, m):
            one = T.alloc_fragment([16, R], T.int32)
            scan = T.alloc_fragment([16, R], T.int32)
            rank = T.alloc_fragment([R], T.int32)
            for b, i in T.Parallel(16, R):
                pos = block * R + i
                key = T.if_then_else(pos < L, Keys[m, pos], 0)
                one[b, i] = T.if_then_else(
                    (pos < L) and (((key >> SHIFT) & 15) == b), 1, 0
                )
            T.cumsum(one, scan, dim=1)
            for b, i in T.Parallel(16, R):
                scan[b, i] = T.if_then_else(one[b, i] != 0, scan[b, i], 0)
            T.reduce_sum(scan, rank, dim=0)
            for i in T.Parallel(R):
                pos = block * R + i
                if pos < L:
                    key = Keys[m, pos]
                    bucket = (key >> SHIFT) & 15
                    dst = Offsets[m, block, bucket] + rank[i] - 1
                    KO[m, dst] = key
                    IO[m, dst] = Ids[m, pos]

    return kernel


@tilelang.jit
def _restore(R):
    B = T.dynamic("B")
    N = T.dynamic("N")
    M = T.dynamic("M")
    L = T.dynamic("L")
    J = T.dynamic("J")

    @T.prim_func
    def kernel(
        Ids: T.Tensor([M, L], T.int32),
        Starts: T.Tensor([J], T.int32),
        Sizes: T.Tensor([J], T.int32),
        Perm: T.Tensor([B, N], T.int64),
    ):
        with T.Kernel(
            T.ceildiv(L, R),
            M,
            threads=256,
        ) as (block, m):
            for i in T.Parallel(R):
                row = block * R + i
                if row < Sizes[m % J]:
                    Perm[m // J, Starts[m % J] + row] = T.cast(Ids[m, row], T.int64)

    return kernel


@lru_cache(maxsize=512)
def _compile(name, *args):
    return globals()["_" + name](*args)


# Gather has separate dtype specializations generated from its PrimFunc factory.
@tilelang.jit
def _gather_typed(
    D,
    PD,
    R,
    dtype,
):
    B = T.dynamic("B")
    N = T.dynamic("N")
    J = T.dynamic("J")
    M = T.dynamic("M")
    L = T.dynamic("L")
    P = T.dynamic("P")

    @T.prim_func
    def kernel(
        X: T.Tensor([B, N, D], dtype),
        Perm: T.Tensor([B, N], T.int64),
        Starts: T.Tensor([J], T.int32),
        Sizes: T.Tensor([J], T.int32),
        Y: T.Tensor([M, L, D], dtype),
        Ids: T.Tensor([M, L], T.int32),
        Parts: T.Tensor([M, P, D], T.float32),
    ):
        with T.Kernel(
            T.ceildiv(L, R),
            M,
            threads=256,
        ) as (block, m):
            vals = T.alloc_fragment([R, PD], T.float32)
            sums = T.alloc_fragment([PD], T.float32)
            for i, d in T.Parallel(R, PD):
                row = block * R + i
                idx = T.if_then_else(
                    row < Sizes[m % J], Perm[m // J, Starts[m % J] + row], 0
                )
                vals[i, d] = T.if_then_else(
                    (row < Sizes[m % J]) and (d < D),
                    T.cast(X[m // J, idx, d], T.float32),
                    0.0,
                )
                if (row < L) and (d < D):
                    Y[m, row, d] = T.cast(vals[i, d], dtype)
            for i in T.Parallel(R):
                row = block * R + i
                if row < L:
                    Ids[m, row] = T.if_then_else(
                        row < Sizes[m % J],
                        T.cast(Perm[m // J, Starts[m % J] + row], T.int32),
                        T.cast(N, T.int32),
                    )
            T.reduce_sum(vals, sums, dim=0)
            for d in T.Parallel(PD):
                if d < D:
                    Parts[m, block, d] = sums[d]

    return kernel


def _dtype(x):
    return "bfloat16" if x.dtype == torch.bfloat16 else "float16"


def gather_nodes(
    x,
    perm,
    starts,
    sizes,
    length,
):
    bh, n, d = x.shape
    m = bh * starts.numel()
    p = (length + 127) // 128
    y = torch.empty((m, length, d), device=x.device, dtype=x.dtype)
    ids = torch.empty((m, length), device=x.device, dtype=torch.int32)
    parts = torch.empty((m, p, d), device=x.device, dtype=torch.float32)
    sums = torch.empty((m, d), device=x.device, dtype=torch.float32)
    _compile("gather_typed", d, _pow2(d), 128, _dtype(x))(
        x, perm, starts, sizes, y, ids, parts
    )
    _compile("sum_parts", d, _pow2(p), 32)(parts, sums)
    return y, ids, sums


def centered_gram(x, sums, sizes):
    m, length, d = x.shape
    chunk = min(1024, _pow2(length))
    parts = (length + chunk - 1) // chunk
    g = torch.empty((m, d, d), device=x.device, dtype=torch.float32)
    gp = (
        g.unsqueeze(1)
        if parts == 1
        else torch.empty((m, parts, d, d), device=x.device, dtype=torch.float32)
    )

    _compile("gram_parts", d, chunk, _dtype(x), parts == 1)(x, sums, sizes, gp)
    if parts > 1:
        _compile("center", d, _pow2(parts), _dtype(x), 128)(gp, sums, sizes, g)
    return g


def principal_directions(g, initial, iters):
    v = torch.empty_like(initial)
    d = g.shape[-1]
    _compile("power", d, max(32, _pow2(d)), iters)(g, initial, v)
    return v


def project_keys(x, v, sizes):
    m, l, d = x.shape
    keys = torch.empty((m, l), device=x.device, dtype=torch.int32)
    _compile("project", d, _pow2(d), _dtype(x), 128)(x, v, sizes, keys)
    return keys


def segmented_sort(keys, ids):
    m, l = keys.shape
    c = (l + 255) // 256
    h = torch.empty((m, c, 16), device=keys.device, dtype=torch.int32)
    offset = torch.empty_like(h)
    ka, kb = torch.empty_like(keys), torch.empty_like(keys)
    ia, ib = torch.empty_like(ids), torch.empty_like(ids)
    src, iv = keys, ids
    for pass_id in range(4):
        dst, ov = (ka, ia) if pass_id % 2 == 0 else (kb, ib)
        _compile("hist", 256, pass_id * 4)(src, h)
        _compile("prefix", _pow2(c))(h, offset)
        _compile("scatter", 256, pass_id * 4)(src, iv, offset, dst, ov)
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
    p = (
        torch.empty((bh, n), device=ids.device, dtype=torch.int64)
        if out is None
        else out
    )
    _compile("restore", 256)(ids, starts, sizes, p)
    return p


@tilelang.jit
def _implicit_power_project(
    D,
    PD,
    PL,
    ITERS,
    dtype,
):
    M = T.dynamic("M")
    L = T.dynamic("L")
    J = T.dynamic("J")

    @T.prim_func
    def kernel(
        X: T.Tensor([M, L, D], dtype),
        Sums: T.Tensor([M, D], T.float32),
        Sizes: T.Tensor([J], T.int32),
        Init: T.Tensor([M, D], T.float32),
        V: T.Tensor([M, D], T.float32),
        Keys: T.Tensor([M, L], T.int32),
    ):
        with T.Kernel(M, threads=512) as node:
            # Keep the node resident across power iterations.
            values = T.alloc_shared([PL, PD], dtype)
            product = T.alloc_fragment([PL, PD], T.float32)
            means = T.alloc_fragment([PD], T.float32)
            direction = T.alloc_fragment([PD], T.float32)
            next_direction = T.alloc_fragment([PD], T.float32)
            projection = T.alloc_fragment([PL], T.float32)
            square = T.alloc_fragment([PD], T.float32)
            norm = T.alloc_fragment([1], T.float32)

            for row, dim in T.Parallel(PL, PD):
                values[row, dim] = T.if_then_else(
                    (row < L) and (dim < D),
                    X[node, row, dim],
                    T.cast(0, dtype),
                )
            for dim in T.Parallel(PD):
                means[dim] = T.if_then_else(
                    dim < D,
                    Sums[node, dim] / T.cast(Sizes[node % J], T.float32),
                    0.0,
                )
                direction[dim] = T.if_then_else(dim < D, Init[node, dim], 0.0)
                square[dim] = direction[dim] * direction[dim]
            T.reduce_sum(square, norm, dim=0)
            for dim in T.Parallel(PD):
                direction[dim] /= T.max(T.sqrt(norm[0]), 1.0e-12)

            for _ in T.serial(ITERS):
                for row, dim in T.Parallel(PL, PD):
                    product[row, dim] = T.if_then_else(
                        (row < Sizes[node % J]) and (dim < D),
                        (T.cast(values[row, dim], T.float32) - means[dim])
                        * direction[dim],
                        0.0,
                    )
                T.reduce_sum(product, projection, dim=1)

                for row, dim in T.Parallel(PL, PD):
                    product[row, dim] = T.if_then_else(
                        (row < Sizes[node % J]) and (dim < D),
                        (T.cast(values[row, dim], T.float32) - means[dim])
                        * projection[row],
                        0.0,
                    )
                T.reduce_sum(product, next_direction, dim=0)
                for dim in T.Parallel(PD):
                    square[dim] = next_direction[dim] * next_direction[dim]
                T.reduce_sum(square, norm, dim=0)
                for dim in T.Parallel(PD):
                    direction[dim] = next_direction[dim] / T.max(
                        T.sqrt(norm[0]), 1.0e-12
                    )

            for dim in T.Parallel(PD):
                if dim < D:
                    V[node, dim] = direction[dim]
            for row, dim in T.Parallel(PL, PD):
                product[row, dim] = T.cast(values[row, dim], T.float32) * T.cast(
                    T.cast(direction[dim], dtype), T.float32
                )
            T.reduce_sum(product, projection, dim=1)
            for row in T.Parallel(PL):
                if row < L:
                    bits = T.cast(
                        T.reinterpret(T.uint16, T.cast(projection[row], dtype)),
                        T.int32,
                    )
                    key = T.if_then_else(
                        (bits & 32768) != 0,
                        (~bits) & 65535,
                        bits ^ 32768,
                    )
                    Keys[node, row] = T.if_then_else(row < Sizes[node % J], key, 65535)

    return kernel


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
    _compile(
        "implicit_power_project",
        d,
        max(32, _pow2(d)),
        max(32, _pow2(length)),
        iters,
        _dtype(x),
    )(x, sums, sizes, initial, directions, keys)
    return directions, keys
