# pyright: reportInvalidTypeForm=false
import torch
import tilelang
import torch.nn.functional as F
import tilelang.language as T
from typing import Union


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_varlen_flashattn_fused_search_wgmma(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
):
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    q_shape = [UQ, heads, dim]
    k_shape = [UKV, heads, dim]
    v_shape = [UKV, heads, dim]
    o_shape = [UQ, heads, dim]
    lse_shape = [heads, UQ]

    dtype = T.bfloat16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        Q_unpad: T.Tensor(q_shape, dtype),
        K_unpad: T.Tensor(k_shape, dtype),
        V_unpad: T.Tensor(v_shape, dtype),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        valid_block_counts: T.Tensor([batch_size, heads, num_m_blocks], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor(o_shape, dtype),
        LSE: T.Tensor(lse_shape, accum_dtype),
        Block_Weight_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], dtype
        ),
    ):
        # 并行网格：(Q块数, 头数, Batch数)
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            O_shared = T.alloc_shared([block_M, dim], dtype)

            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)

            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            lse_cached = T.alloc_fragment([block_M], accum_dtype)

            batch_idx = bz
            head_idx = by

            # Varlen 偏移量计算
            q_start_idx = cu_seqlens_q[batch_idx]
            kv_start_idx = cu_seqlens_k[batch_idx]
            q_end_idx = cu_seqlens_q[batch_idx + 1]
            kv_end_idx = cu_seqlens_k[batch_idx + 1]

            q_current_seqlen = q_end_idx - q_start_idx
            kv_current_seqlen = kv_end_idx - kv_start_idx

            # 提前退出：如果当前 bx 超出了当前 batch 的实际 Q 长度，直接退出
            if bx * block_M < q_current_seqlen:
                T.copy(
                    Q_unpad[
                        q_start_idx + bx * block_M : q_start_idx
                        + bx * block_M
                        + block_M,
                        head_idx,
                        :,
                    ],
                    Q_shared,
                )

                T.copy(
                    LSE[
                        head_idx,
                        q_start_idx + bx * block_M : q_start_idx
                        + bx * block_M
                        + block_M,
                    ],
                    lse_cached,
                )
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                offset = kv_current_seqlen - q_current_seqlen
                valid_steps = valid_block_counts[batch_idx, head_idx, bx]

                # 不再遍历所有 K，而是遍历 block_indices
                for step in T.Pipelined(valid_steps, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    T.copy(
                        K_unpad[
                            kv_start_idx + k * block_N : kv_start_idx
                            + k * block_N
                            + block_N,
                            head_idx,
                            :,
                        ],
                        K_shared,
                    )

                    # Causal 和边界 Mask 的计算
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i + offset < k * block_N + j)
                                or (
                                    bx * block_M + i >= q_current_seqlen
                                    or k * block_N + j >= kv_current_seqlen
                                ),
                                -1e9,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                            )
                    else:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (
                                    bx * block_M + i >= q_current_seqlen
                                    or k * block_N + j >= kv_current_seqlen
                                ),
                                -1e9,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                            )

                    T.gemm(
                        Q_shared,
                        K_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    # Softmax 及 Online 累加
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_M):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                        scores_scale[i] = T.exp2(
                            scores_max_prev[i] * scale - scores_max[i] * scale
                        )
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.exp2(
                            acc_s[i, j] * scale - scores_max[i] * scale
                        )  # qk点积结果进行exp
                    T.reduce_sum(acc_s, scores_sum, dim=1)

                    for i in T.Parallel(block_M):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                        scores_sum[i] = scores_sum[i] * T.exp2(
                            scores_max[i] * scale - lse_cached[i] * 1.44269504
                        )

                    T.copy(acc_s, acc_s_cast)

                    for i, j in T.Parallel(block_M, dim):
                        acc_o[i, j] *= scores_scale[i]

                    # 乘 V
                    T.copy(
                        V_unpad[
                            kv_start_idx + k * block_N : kv_start_idx
                            + k * block_N
                            + block_N,
                            head_idx,
                            :,
                        ],
                        V_shared,
                    )
                    T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                    T.copy(scores_sum, Block_Weight_Out[batch_idx, head_idx, bx, k, :])

                for i in T.Parallel(block_M):
                    if q_start_idx + bx * block_M + i < q_end_idx:
                        # LSE[head_idx, q_start_idx + bx * block_M + i] = scores_max[i] * scale + T.log(logsum[i]) / 1.44269504
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])

                for i, j in T.Parallel(block_M, dim):
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )

                T.copy(acc_o, O_shared)

                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_current_seqlen:
                        Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = (
                            O_shared[i, d]
                        )

    return main


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_varlen_flashattn_infer_wgmma(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
):
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    q_shape = [UQ, heads, dim]
    k_shape = [UKV, heads, dim]
    v_shape = [UKV, heads, dim]
    o_shape = [UQ, heads, dim]
    lse_shape = [heads, UQ]

    dtype = T.bfloat16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        Q_unpad: T.Tensor(q_shape, dtype),
        K_unpad: T.Tensor(k_shape, dtype),
        V_unpad: T.Tensor(v_shape, dtype),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        valid_block_counts: T.Tensor([batch_size, heads, num_m_blocks], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor(o_shape, dtype),
        LSE: T.Tensor(lse_shape, accum_dtype),
    ):
        # 并行网格：(Q块数, 头数, Batch数)
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            O_shared = T.alloc_shared([block_M, dim], dtype)

            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)

            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            lse_cached = T.alloc_fragment([block_M], accum_dtype)

            batch_idx = bz
            head_idx = by

            # Varlen 偏移量计算
            q_start_idx = cu_seqlens_q[batch_idx]
            kv_start_idx = cu_seqlens_k[batch_idx]
            q_end_idx = cu_seqlens_q[batch_idx + 1]
            kv_end_idx = cu_seqlens_k[batch_idx + 1]

            q_current_seqlen = q_end_idx - q_start_idx
            kv_current_seqlen = kv_end_idx - kv_start_idx

            # 提前退出：如果当前 bx 超出了当前 batch 的实际 Q 长度，直接退出
            if bx * block_M < q_current_seqlen:
                T.copy(
                    Q_unpad[
                        q_start_idx + bx * block_M : q_start_idx
                        + bx * block_M
                        + block_M,
                        head_idx,
                        :,
                    ],
                    Q_shared,
                )

                T.copy(
                    LSE[
                        head_idx,
                        q_start_idx + bx * block_M : q_start_idx
                        + bx * block_M
                        + block_M,
                    ],
                    lse_cached,
                )
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                offset = kv_current_seqlen - q_current_seqlen
                valid_steps = valid_block_counts[batch_idx, head_idx, bx]

                # 遍历 block_indices
                for step in T.Pipelined(valid_steps, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    T.copy(
                        K_unpad[
                            kv_start_idx + k * block_N : kv_start_idx
                            + k * block_N
                            + block_N,
                            head_idx,
                            :,
                        ],
                        K_shared,
                    )

                    # Causal 和边界 Mask 的计算
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i + offset < k * block_N + j)
                                or (
                                    bx * block_M + i >= q_current_seqlen
                                    or k * block_N + j >= kv_current_seqlen
                                ),
                                -1e9,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                            )
                    else:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (
                                    bx * block_M + i >= q_current_seqlen
                                    or k * block_N + j >= kv_current_seqlen
                                ),
                                -1e9,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                            )

                    T.gemm(
                        Q_shared,
                        K_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    # Softmax 及 Online 累加
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_M):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                        scores_scale[i] = T.exp2(
                            scores_max_prev[i] * scale - scores_max[i] * scale
                        )
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.exp2(
                            acc_s[i, j] * scale - scores_max[i] * scale
                        )  # qk点积结果进行exp
                    T.reduce_sum(acc_s, scores_sum, dim=1)

                    for i in T.Parallel(block_M):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

                    T.copy(acc_s, acc_s_cast)

                    for i, j in T.Parallel(block_M, dim):
                        acc_o[i, j] *= scores_scale[i]

                    # 乘 V
                    T.copy(
                        V_unpad[
                            kv_start_idx + k * block_N : kv_start_idx
                            + k * block_N
                            + block_N,
                            head_idx,
                            :,
                        ],
                        V_shared,
                    )
                    T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                for i in T.Parallel(block_M):
                    if q_start_idx + bx * block_M + i < q_end_idx:
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])

                for i, j in T.Parallel(block_M, dim):
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )

                T.copy(acc_o, O_shared)

                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_current_seqlen:
                        Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = (
                            O_shared[i, d]
                        )

    return main
