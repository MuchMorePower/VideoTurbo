# pyright: reportInvalidTypeForm=false
import numpy as np
import torch
import tilelang
import torch.nn.functional as F
import tilelang.language as T
from flash_attn import flash_attn_varlen_func


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def dense_varlen_flashattn_infer_wgmma(
    dim, is_causal, block_M=128, block_N=128, num_stages=2, threads=256
):
    scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)

    # 动态shape声明
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    batch_size = T.dynamic("batch_size", "int32")
    heads = T.dynamic("heads", "int32")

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
        Output_unpad: T.Tensor(o_shape, dtype),
        LSE: T.Tensor(lse_shape, accum_dtype),
    ):
        # 并行网格：(最大Q块数, 头数, Batch数)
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

                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                offset = kv_current_seqlen - q_current_seqlen

                # 计算当前 batch 的 K 循环范围
                loop_range = (
                    T.min(
                        T.ceildiv(kv_current_seqlen, block_N),
                        T.ceildiv((bx + 1) * block_M + offset, block_N),
                    )
                    if is_causal
                    else T.ceildiv(kv_current_seqlen, block_N)
                )
                # 引入 WGMMA 的 pipeline 调度策略
                for k in T.Pipelined(
                    loop_range,
                    num_stages=num_stages,
                    order=[-1, 0, 3, 1, -1, 2],
                    stage=[-1, 0, 0, 1, -1, 1],
                    group=[
                        [0],
                        [1, 2],
                        [3, 4, 5, 6, 7, 8, 9, 10, 11],
                        [12],
                        [13],
                        [14],
                    ],
                ):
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

                    # Causal 和 Varlen 边界 Mask 的计算
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i >= q_current_seqlen)
                                or (k * block_N + j >= kv_current_seqlen)
                                or (bx * block_M + i + offset < k * block_N + j),
                                -T.infinity(acc_s.dtype),
                                0.0,
                            )
                    else:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i >= q_current_seqlen)
                                or (k * block_N + j >= kv_current_seqlen),
                                -T.infinity(acc_s.dtype),
                                0.0,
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
                    for i in T.Parallel(block_M):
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
                # 记录 LSE
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_current_seqlen:
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])
                # 归一化并写入 Output
                for i, j in T.Parallel(block_M, dim):
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )
                T.copy(acc_o, O_shared)
                # Varlen 数据写回边界控制
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_current_seqlen:
                        Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = (
                            O_shared[i, d]
                        )

    return main


# @tilelang.jit(
#     pass_configs={
#         tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
#     },
# )
# def dense_varlen_flashattn_infer_wgmma_v1(dim, is_causal, block_M=128, block_N=128, num_stages=2, threads=256):
#     scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)

#     # 动态shape声明
#     UQ = T.dynamic("UQ", "int32")
#     UKV = T.dynamic("UKV", "int32")
#     batch_size = T.dynamic("batch_size", "int32")
#     heads = T.dynamic("heads", "int32")

#     q_shape = [UQ, heads, dim]
#     k_shape = [UKV, heads, dim]
#     v_shape = [UKV, heads, dim]
#     o_shape = [UQ, heads, dim]
#     lse_shape = [heads, UQ]

#     dtype = T.bfloat16
#     accum_dtype = T.float32

#     @T.prim_func
#     def main(
#         Q_unpad: T.Tensor(q_shape, dtype),
#         K_unpad: T.Tensor(k_shape, dtype),
#         V_unpad: T.Tensor(v_shape, dtype),
#         cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
#         cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
#         max_seqlen_q: T.int32,
#         Output_unpad: T.Tensor(o_shape, dtype),
#         LSE: T.Tensor(lse_shape, accum_dtype),
#     ):
#         # 并行网格：(最大Q块数, 头数, Batch数)
#         with T.Kernel(T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads) as (bx, by, bz):

#             Q_shared = T.alloc_shared([block_M, dim], dtype)
#             K_shared = T.alloc_shared([block_N, dim], dtype)
#             V_shared = T.alloc_shared([block_N, dim], dtype)
#             O_shared = T.alloc_shared([block_M, dim], dtype)

#             acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
#             acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
#             acc_o = T.alloc_fragment([block_M, dim], accum_dtype)

#             scores_max = T.alloc_fragment([block_M], accum_dtype)
#             scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
#             scores_scale = T.alloc_fragment([block_M], accum_dtype)
#             scores_sum = T.alloc_fragment([block_M], accum_dtype)
#             logsum = T.alloc_fragment([block_M], accum_dtype)
#             inv_logsum = T.alloc_fragment([block_M], accum_dtype)

#             batch_idx = bz
#             head_idx = by

#             # Varlen 偏移量计算
#             q_start_idx = cu_seqlens_q[batch_idx]
#             kv_start_idx = cu_seqlens_k[batch_idx]
#             q_end_idx = cu_seqlens_q[batch_idx + 1]
#             kv_end_idx = cu_seqlens_k[batch_idx + 1]

#             q_current_seqlen = q_end_idx - q_start_idx
#             kv_current_seqlen = kv_end_idx - kv_start_idx

#             # 提前退出：如果当前 bx 超出了当前 batch 的实际 Q 长度，直接退出
#             if bx * block_M < q_current_seqlen:

#                 T.copy(
#                     Q_unpad[q_start_idx + bx * block_M : q_start_idx + bx * block_M + block_M, head_idx, :], Q_shared
#                 )

#                 T.fill(acc_o, 0)
#                 T.fill(logsum, 0)
#                 T.fill(scores_max, -T.infinity(accum_dtype))

#                 offset = kv_current_seqlen - q_current_seqlen

#                 # 计算当前 batch 的 K 循环范围
#                 loop_range = (
#                     T.min(T.ceildiv(kv_current_seqlen, block_N), T.ceildiv((bx + 1) * block_M + offset, block_N))
#                     if is_causal
#                     else T.ceildiv(kv_current_seqlen, block_N)
#                 )
#                 # 引入 WGMMA 的 pipeline 调度策略
#                 for k in T.Pipelined(
#                     loop_range,
#                     num_stages=num_stages,
#                     order=[-1, 0, 3, 1, -1, 2],
#                     stage=[-1, 0, 0, 1, -1, 1],
#                     group=[[0], [1, 2], [3, 4, 5, 6, 7, 8, 9, 10, 11], [12], [13], [14]],
#                 ):

#                     T.copy(
#                         K_unpad[kv_start_idx + k * block_N : kv_start_idx + k * block_N + block_N, head_idx, :], K_shared
#                     )

#                     # Causal 和 Varlen 边界 Mask 的计算
#                     if is_causal:
#                         for i, j in T.Parallel(block_M, block_N):
#                             acc_s[i, j] = T.if_then_else(
#                                 (bx * block_M + i >= q_current_seqlen) or (k * block_N + j >= kv_current_seqlen) or (bx * block_M + i + offset < k * block_N + j),
#                                 -T.infinity(acc_s.dtype),
#                                 0.0
#                             )
#                     else:
#                         for i, j in T.Parallel(block_M, block_N):
#                             acc_s[i, j] = T.if_then_else(
#                                 (bx * block_M + i >= q_current_seqlen) or (k * block_N + j >= kv_current_seqlen),
#                                 -T.infinity(acc_s.dtype),
#                                 0.0
#                             )

#                     T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

#                     # Softmax 及 Online 累加
#                     T.copy(scores_max, scores_max_prev)
#                     T.fill(scores_max, -T.infinity(accum_dtype))
#                     T.reduce_max(acc_s, scores_max, dim=1, clear=False)
#                     for i in T.Parallel(block_M):
#                         scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
#                     for i in T.Parallel(block_M):
#                         scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
#                     for i, j in T.Parallel(block_M, block_N):
#                         acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale) # qk点积结果进行exp
#                     T.reduce_sum(acc_s, scores_sum, dim=1)
#                     for i in T.Parallel(block_M):
#                         logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
#                     T.copy(acc_s, acc_s_cast)
#                     for i, j in T.Parallel(block_M, dim):
#                         acc_o[i, j] *= scores_scale[i]
#                     # 乘 V
#                     T.copy(
#                         V_unpad[kv_start_idx + k * block_N : kv_start_idx + k * block_N + block_N, head_idx, :], V_shared
#                     )
#                     T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
#                 # 记录 LSE
#                 for i in T.Parallel(block_M):
#                     if bx * block_M + i < q_current_seqlen:
#                         LSE[head_idx, q_start_idx + bx * block_M + i] = (scores_max[i] * scale * 0.69314718) + T.log(logsum[i])
#                 # 归一化并写入 Output
#                 # 1. 仅在行维度上计算一次倒数 (仅执行 block_M 次除法)
#                 for i in T.Parallel(block_M):
#                     inv_logsum[i] = T.if_then_else(
#                         logsum[i] > 0,
#                         1.0 / logsum[i],
#                         0.0
#                     )

#                 # 2. 将输出归一化写回 Shared Memory (全部转换为高速的乘法)
#                 for i, j in T.Parallel(block_M, dim):
#                     is_empty = (is_causal and bx * block_M + i + offset < 0)
#                     acc_o[i, j] = T.if_then_else(
#                         is_empty,
#                         T.cast(0, accum_dtype),
#                         acc_o[i, j] * inv_logsum[i]  # <-- 变成乘法
#                     )
#                 T.copy(acc_o, O_shared)
#                 # Varlen 数据写回边界控制
#                 for i, d in T.Parallel(block_M, dim):
#                     if bx * block_M + i < q_current_seqlen:
#                         Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = O_shared[i, d]

#     return main


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def dense_varlen_flashattn_infer_wgmma_v1(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
):
    scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)

    # 动态shape声明
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    # batch_size = T.dynamic("batch_size", "int32")
    # heads = T.dynamic("heads", "int32")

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
        Output_unpad: T.Tensor(o_shape, dtype),
        LSE: T.Tensor(lse_shape, accum_dtype),
    ):
        # 并行网格：(最大Q块数, 头数, Batch数)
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

                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                offset = kv_current_seqlen - q_current_seqlen

                # 计算当前 batch 的 K 循环范围
                loop_range = (
                    T.min(
                        T.ceildiv(kv_current_seqlen, block_N),
                        T.ceildiv((bx + 1) * block_M + offset, block_N),
                    )
                    if is_causal
                    else T.ceildiv(kv_current_seqlen, block_N)
                )
                # 引入 WGMMA 的 pipeline 调度策略
                for k in T.Pipelined(
                    loop_range,
                    num_stages=num_stages,
                    order=[-1, 0, 3, 1, -1, 2],
                    stage=[-1, 0, 0, 1, -1, 1],
                    group=[
                        [0],
                        [1, 2],
                        [3, 4, 5, 6, 7, 8, 9, 10, 11],
                        [12],
                        [13],
                        [14],
                    ],
                ):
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

                    # Causal 和 Varlen 边界 Mask 的计算
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i >= q_current_seqlen)
                                or (k * block_N + j >= kv_current_seqlen)
                                or (bx * block_M + i + offset < k * block_N + j),
                                -T.infinity(acc_s.dtype),
                                0.0,
                            )
                    else:
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                (bx * block_M + i >= q_current_seqlen)
                                or (k * block_N + j >= kv_current_seqlen),
                                -T.infinity(acc_s.dtype),
                                0.0,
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
                    for i in T.Parallel(block_M):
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
                # 记录 LSE
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_current_seqlen:
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])
                # 归一化并写入 Output
                for i, j in T.Parallel(block_M, dim):
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )
                T.copy(acc_o, O_shared)
                # Varlen 数据写回边界控制
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_current_seqlen:
                        Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = (
                            O_shared[i, d]
                        )

    return main


def analyze_tensor_error(pred, ref, tensor_name="Output", threshold=0.01):
    """
    对自定义算子和官方基准进行高阶、全维度的数值误差诊断（已加入 MSE）
    """
    pred_f32 = pred.float()
    ref_f32 = ref.float()

    # 1. 绝对误差 & 均方误差 (MSE)
    abs_diff = (pred_f32 - ref_f32).abs()
    max_abs_err = abs_diff.max().item()
    mean_abs_err = abs_diff.mean().item()

    # 计算 MSE: 差值的平方求平均
    mse_err = ((pred_f32 - ref_f32) ** 2).mean().item()

    # 2. 相对误差 (引入 1e-5 规避除以 0 扰动)
    rel_diff = abs_diff / (ref_f32.abs() + 1e-5)
    max_rel_err = rel_diff.max().item()
    mean_rel_err = rel_diff.mean().item()

    # 3. 方向相似度 (Cosine Similarity)
    pred_flat = pred_f32.flatten()
    ref_flat = ref_f32.flatten()
    cosine_sim = F.cosine_similarity(pred_flat, ref_flat, dim=0).item()

    # 4. 离群点判定（超标元素占比）
    error_elements = (abs_diff > threshold).sum().item()
    total_elements = abs_diff.numel()
    error_ratio = (error_elements / total_elements) * 100

    print(f"\n====== 📊 {tensor_name} 深度数值误差分析 ======")
    print(f"最大绝对误差 (Max Abs Error):  {max_abs_err:.6f}")
    print(f"平均绝对误差 (Mean Abs Error): {mean_abs_err:.6f}")
    print(f"均方误差     (MSE Error):      {mse_err:.9f}")  # 新增 MSE 打印
    print(f"最大相对误差 (Max Rel Error):  {max_rel_err:.6f}")
    print(f"平均相对误差 (Mean Rel Error): {mean_rel_err:.6f}")
    print(f"余弦相似度   (Cosine Sim):     {cosine_sim:.8f}  (越接近 1.0 越完美)")
    print(
        f"超标元素占比 (>{threshold}):       {error_ratio:.4f}% ({error_elements}/{total_elements})"
    )

    # 错误局部追溯：若最大误差明显，捞出前 3 个异常坐标进行结构诊断
    if max_abs_err > 0.05:
        print("⚠️ 检测到局部显著误差！提取前3个严重误差偏离点进行追溯:")
        top_err_val, top_err_idx = torch.topk(
            abs_diff.flatten(), k=min(3, total_elements)
        )
        for val, idx in zip(top_err_val, top_err_idx):
            coord = np.unravel_index(idx.item(), abs_diff.shape)
            print(
                f"  坐标 {coord}: TileLang 算子 = {pred[coord].item():.4f}, 官方基准 = {ref[coord].item():.4f}, 净偏差 = {val.item():.4f}"
            )


# =====================================================================
# 3. 主测试与高精度压测流程
# =====================================================================
