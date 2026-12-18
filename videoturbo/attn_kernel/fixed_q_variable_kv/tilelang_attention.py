# pyright: reportInvalidTypeForm=false
"""TileLang fixed-query, variable-KV CSR attention with optional split-KV."""

import tilelang
import tilelang.language as T


@tilelang.jit
def build_fixed_q_variable_kv_csr_attention(
    H,
    N,
    D,
    R,
    TASKS,
    BM,
    BN,
    SPLIT,
    CHUNK,
    THREADS,
):
    NNZ = T.symbolic("nnz")

    @T.prim_func
    def fixed_q_variable_kv_csr_attention_kernel(
        Q: T.Tensor([H, N, D], T.bfloat16),
        K: T.Tensor([H, N, D], T.bfloat16),
        V: T.Tensor([H, N, D], T.bfloat16),
        RowPtr: T.Tensor([H * R + 1], T.int64),
        Indices: T.Tensor([NNZ], T.int32),
        TaskRows: T.Tensor([TASKS if SPLIT else 1], T.int32),
        TaskStarts: T.Tensor([TASKS if SPLIT else 1], T.int32),
        Partial: T.Tensor(
            [TASKS, BM, D] if SPLIT else [1, 1, 1],
            T.float32,
        ),
        Lse: T.Tensor([TASKS, BM], T.float32),
        O: T.Tensor([H, N, D], T.bfloat16),
    ):
        with T.Kernel(TASKS, threads=THREADS) as task:
            row = T.alloc_local([1], T.int32)
            begin = T.alloc_local([1], T.int64)
            end = T.alloc_local([1], T.int64)
            qs = T.alloc_shared([BM, D], T.bfloat16)
            ks = T.alloc_shared([BN, D], T.bfloat16)
            vs = T.alloc_shared([BN, D], T.bfloat16)
            ps = T.alloc_shared([BM, BN], T.bfloat16)
            ids = T.alloc_shared([BN], T.int32)
            scores = T.alloc_fragment([BM, BN], T.float32)
            acc = T.alloc_fragment([BM, D], T.float32)
            maximum = T.alloc_fragment([BM], T.float32)
            previous = T.alloc_fragment([BM], T.float32)
            alpha = T.alloc_fragment([BM], T.float32)
            denominator = T.alloc_fragment([BM], T.float32)
            total = T.alloc_fragment([BM], T.float32)

            if SPLIT:
                row[0] = TaskRows[task]
                begin[0] = RowPtr[row[0]] + TaskStarts[task]
                end[0] = T.min(RowPtr[row[0] + 1], begin[0] + CHUNK)
            else:
                row[0] = task
                begin[0] = RowPtr[row[0]]
                end[0] = RowPtr[row[0] + 1]
            T.copy(
                Q[row[0] // R, (row[0] % R) * BM : (row[0] % R + 1) * BM, :],
                qs,
            )
            T.clear(acc)
            T.clear(denominator)
            T.fill(maximum, -T.infinity(T.float32))

            for step in T.serial(T.ceildiv(end[0] - begin[0], BN)):
                # CSR rows have independent bounds. Gather only their selected
                # indices and zero-fill the last partial KV tile of each row.
                for j in T.Parallel(BN):
                    ids[j] = T.if_then_else(
                        begin[0] + step * BN + j < end[0],
                        Indices[begin[0] + step * BN + j],
                        0,
                    )
                for j, d in T.Parallel(BN, D):
                    ks[j, d] = T.if_then_else(
                        begin[0] + step * BN + j < end[0],
                        K[row[0] // R, ids[j], d],
                        0,
                    )
                    vs[j, d] = T.if_then_else(
                        begin[0] + step * BN + j < end[0],
                        V[row[0] // R, ids[j], d],
                        0,
                    )
                T.clear(scores)
                T.gemm(qs, ks, scores, transpose_B=True)
                for i, j in T.Parallel(BM, BN):
                    scores[i, j] = T.if_then_else(
                        begin[0] + step * BN + j < end[0],
                        scores[i, j] * (D**-0.5 * 1.4426950408889634),
                        -T.infinity(T.float32),
                    )
                T.copy(maximum, previous)
                T.reduce_max(scores, maximum, dim=1, clear=False)
                for i in T.Parallel(BM):
                    alpha[i] = T.exp2(
                        previous[i]
                        - T.if_then_else(
                            maximum[i] > -T.infinity(T.float32),
                            maximum[i],
                            0.0,
                        )
                    )
                for i, j in T.Parallel(BM, BN):
                    scores[i, j] = T.exp2(
                        scores[i, j]
                        - T.if_then_else(
                            maximum[i] > -T.infinity(T.float32),
                            maximum[i],
                            0.0,
                        )
                    )
                T.reduce_sum(scores, total, dim=1)
                for i in T.Parallel(BM):
                    denominator[i] = denominator[i] * alpha[i] + total[i]
                for i, d in T.Parallel(BM, D):
                    acc[i, d] *= alpha[i]
                T.copy(scores, ps)
                T.gemm(ps, vs, acc)

            if SPLIT:
                for i, d in T.Parallel(BM, D):
                    Partial[task, i, d] = acc[i, d] / T.max(denominator[i], 1e-20)
                for i in T.Parallel(BM):
                    Lse[task, i] = T.if_then_else(
                        denominator[i] > 0,
                        maximum[i] + T.log2(T.max(denominator[i], 1e-20)),
                        -T.infinity(T.float32),
                    )
            else:
                for i in T.Parallel(BM):
                    Lse[task, i] = T.if_then_else(
                        denominator[i] > 0,
                        maximum[i] + T.log2(T.max(denominator[i], 1e-20)),
                        -T.infinity(T.float32),
                    )
                for i, d in T.Parallel(BM, D):
                    if (row[0] % R) * BM + i < N:
                        O[row[0] // R, (row[0] % R) * BM + i, d] = acc[i, d] / T.max(
                            denominator[i], 1e-20
                        )

    return fixed_q_variable_kv_csr_attention_kernel
