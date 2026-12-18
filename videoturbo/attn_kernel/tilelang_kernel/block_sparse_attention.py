# pyright: reportInvalidTypeForm=false
import torch
import tilelang
import torch.nn.functional as F
import tilelang.language as T
from typing import Union


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def sparse_varlen_flashattn_fused_search_lse_free(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
    logsum_dtype="fp16",
):
    """Fuse sparse FlashAttention and stable tile-local block logsumexp.

    LSE is output-only; the last tensor is natural-log block logsumexp.
    Initialize unvisited output blocks to -inf. Block indices must be unique
    valid key-block IDs with -1 padding. Q/K/V and attention output are BF16;
    internal statistics are FP32; logsum_dtype defaults to FP16.
    Text bias is added before QK scaling. Attention uses normal online softmax.
    """
    if logsum_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("logsum_dtype must be fp32, fp16, or bf16")
    weight_dtype = {"fp32": T.float32, "fp16": T.float16, "bf16": T.bfloat16}[
        logsum_dtype
    ]
    scale = dim**-0.5 * 1.4426950408889634
    ln2 = 0.6931471805599453
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    @T.prim_func
    def main(
        Q_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        K_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        V_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        LSE: T.Tensor([heads, UQ], T.float32),
        Block_Logsum_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], weight_dtype
        ),
    ):
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            K_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            V_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            O_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            acc_s = T.alloc_fragment([block_M, block_N], T.float32)
            # Non-default shapes can require different warp layouts for QK
            # accumulators and PV operands; shared memory provides the bridge.
            if block_M == 128 and block_N == 128 and dim == 128:
                acc_p = T.alloc_fragment([block_M, block_N], T.bfloat16)
            else:
                acc_p = T.alloc_shared([block_M, block_N], T.bfloat16)
            acc_o = T.alloc_fragment([block_M, dim], T.float32)
            tile_max = T.alloc_fragment([block_M], T.float32)
            tile_sum = T.alloc_fragment([block_M], T.float32)
            running_max = T.alloc_fragment([block_M], T.float32)
            running_sum = T.alloc_fragment([block_M], T.float32)
            old_scale = T.alloc_fragment([block_M], T.float32)
            tile_scale = T.alloc_fragment([block_M], T.float32)
            q_start = cu_seqlens_q[bz]
            k_start = cu_seqlens_k[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            k_len = cu_seqlens_k[bz + 1] - k_start
            offset = k_len - q_len
            if bx * block_M < q_len:
                # Explicit per-sequence guards prevent a partial varlen tile
                # from reading tokens belonging to the next sequence.
                for i, d in T.Parallel(block_M, dim):
                    Q_shared[i, d] = T.if_then_else(
                        bx * block_M + i < q_len,
                        Q_unpad[q_start + bx * block_M + i, by, d],
                        0,
                    )
                T.clear(acc_o)
                T.clear(running_sum)
                T.fill(running_max, -T.infinity(T.float32))
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[bz, by, bx, step]
                    if k >= 0 and k < num_k_blocks and k * block_N < k_len:
                        for j, d in T.Parallel(block_N, dim):
                            K_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                K_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.fill(acc_s, 0)
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i, j in T.Parallel(block_M, block_N):
                            valid = (
                                bx * block_M + i < q_len
                                and k * block_N + j < k_len
                                and (
                                    (not is_causal)
                                    or k * block_N + j <= bx * block_M + i + offset
                                )
                            )
                            acc_s[i, j] = T.if_then_else(
                                valid,
                                acc_s[i, j]
                                + T.if_then_else(k >= text_block_start, text_amp, 0.0),
                                -T.infinity(T.float32),
                            )
                        T.reduce_max(acc_s, tile_max, dim=1)
                        # Each block's sum is computed at its own maximum, so
                        # its logsum remains accurate even if another tile has
                        # an arbitrarily larger maximum.
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.if_then_else(
                                acc_s[i, j] > -T.infinity(T.float32),
                                T.exp2(
                                    (
                                        acc_s[i, j]
                                        - T.if_then_else(
                                            tile_max[i] > -T.infinity(T.float32),
                                            tile_max[i],
                                            0.0,
                                        )
                                    )
                                    * scale
                                ),
                                0.0,
                            )
                        T.reduce_sum(acc_s, tile_sum, dim=1)
                        for i in T.Parallel(block_M):
                            Block_Logsum_Out[bz, by, bx, k, i] = T.if_then_else(
                                tile_sum[i] > 0,
                                tile_max[i] * scale * ln2
                                + T.log(T.max(tile_sum[i], 1e-30)),
                                -T.infinity(T.float32),
                            )
                            new_max = T.max(running_max[i], tile_max[i])
                            safe_max = T.if_then_else(
                                new_max > -T.infinity(T.float32), new_max, 0.0
                            )
                            old_scale[i] = T.if_then_else(
                                running_max[i] > -T.infinity(T.float32),
                                T.exp2((running_max[i] - safe_max) * scale),
                                0.0,
                            )
                            tile_scale[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32),
                                T.exp2((tile_max[i] - safe_max) * scale),
                                0.0,
                            )
                            running_sum[i] = (
                                running_sum[i] * old_scale[i]
                                + tile_sum[i] * tile_scale[i]
                            )
                            running_max[i] = new_max
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] *= tile_scale[i]
                        T.copy(acc_s, acc_p)
                        for i, d in T.Parallel(block_M, dim):
                            acc_o[i, d] *= old_scale[i]
                        for j, d in T.Parallel(block_N, dim):
                            V_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                V_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.gemm(acc_p, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_len:
                        LSE[by, q_start + bx * block_M + i] = T.if_then_else(
                            running_sum[i] > 0,
                            running_max[i] * scale * ln2
                            + T.log(T.max(running_sum[i], 1e-30)),
                            -T.infinity(T.float32),
                        )
                for i, d in T.Parallel(block_M, dim):
                    acc_o[i, d] = T.if_then_else(
                        running_sum[i] > 0,
                        acc_o[i, d] / T.max(running_sum[i], 1e-30),
                        0.0,
                    )
                T.copy(acc_o, O_shared)
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_len:
                        Output_unpad[q_start + bx * block_M + i, by, d] = O_shared[i, d]

    return main


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def sparse_varlen_flashattn_fused_search_lse_free_online(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
    logsum_dtype="fp16",
):
    """Experimental global online-softmax pipeline with stable block fallback.

    LSE is output-only; the last tensor is natural-log block logsumexp.
    Initialize unvisited output blocks to -inf. Block indices must be unique
    valid key-block IDs with -1 padding. Q/K/V and attention output are BF16;
    internal statistics are FP32; logsum_dtype defaults to FP16.
    Text bias is added before QK scaling. Attention uses normal online softmax.

    Reuse globally scaled probabilities unless any row's maximum gap exceeds
    48 log2 units (about 33.3 nats); then compute this tile with local anchors.
    The extra CTA-wide gap reduction is for stability, not a speed guarantee.
    """
    if logsum_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("logsum_dtype must be fp32, fp16, or bf16")
    weight_dtype = {"fp32": T.float32, "fp16": T.float16, "bf16": T.bfloat16}[
        logsum_dtype
    ]
    scale = dim**-0.5 * 1.4426950408889634
    ln2 = 0.6931471805599453
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    @T.prim_func
    def main(
        Q_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        K_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        V_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        LSE: T.Tensor([heads, UQ], T.float32),
        Block_Logsum_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], weight_dtype
        ),
    ):
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            K_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            V_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            O_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            acc_s = T.alloc_fragment([block_M, block_N], T.float32)
            # Non-default shapes can require different warp layouts for QK
            # accumulators and PV operands; shared memory provides the bridge.
            if block_M == 128 and block_N == 128 and dim == 128:
                acc_p = T.alloc_fragment([block_M, block_N], T.bfloat16)
            else:
                acc_p = T.alloc_shared([block_M, block_N], T.bfloat16)
            acc_o = T.alloc_fragment([block_M, dim], T.float32)
            tile_max = T.alloc_fragment([block_M], T.float32)
            tile_sum = T.alloc_fragment([block_M], T.float32)
            running_max = T.alloc_fragment([block_M], T.float32)
            running_sum = T.alloc_fragment([block_M], T.float32)
            old_scale = T.alloc_fragment([block_M], T.float32)
            tile_scale = T.alloc_fragment([block_M], T.float32)
            search_max = T.alloc_fragment([block_M], T.float32)
            fallback_max = T.alloc_fragment([1], T.float32)
            q_start = cu_seqlens_q[bz]
            k_start = cu_seqlens_k[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            k_len = cu_seqlens_k[bz + 1] - k_start
            offset = k_len - q_len
            if bx * block_M < q_len:
                # Explicit per-sequence guards prevent a partial varlen tile
                # from reading tokens belonging to the next sequence.
                for i, d in T.Parallel(block_M, dim):
                    Q_shared[i, d] = T.if_then_else(
                        bx * block_M + i < q_len,
                        Q_unpad[q_start + bx * block_M + i, by, d],
                        0,
                    )
                T.clear(acc_o)
                T.clear(running_sum)
                T.fill(running_max, -T.infinity(T.float32))
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[bz, by, bx, step]
                    if k >= 0 and k < num_k_blocks and k * block_N < k_len:
                        for j, d in T.Parallel(block_N, dim):
                            K_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                K_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.fill(acc_s, 0)
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i, j in T.Parallel(block_M, block_N):
                            valid = (
                                bx * block_M + i < q_len
                                and k * block_N + j < k_len
                                and (
                                    (not is_causal)
                                    or k * block_N + j <= bx * block_M + i + offset
                                )
                            )
                            acc_s[i, j] = T.if_then_else(
                                valid,
                                acc_s[i, j]
                                + T.if_then_else(k >= text_block_start, text_amp, 0.0),
                                -T.infinity(T.float32),
                            )
                        T.reduce_max(acc_s, tile_max, dim=1)
                        # Keep FlashAttention's original running-max anchor
                        # unless it would lose a small block's logsum.
                        # One CTA-wide decision avoids a repeated branch
                        # for every probability element on the common path.
                        for i in T.Parallel(block_M):
                            new_max = T.max(running_max[i], tile_max[i])
                            safe_max = T.if_then_else(
                                new_max > -T.infinity(T.float32), new_max, 0.0
                            )
                            old_scale[i] = T.if_then_else(
                                running_max[i] > -T.infinity(T.float32),
                                T.exp2((running_max[i] - safe_max) * scale),
                                0.0,
                            )
                            search_max[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32),
                                (safe_max - tile_max[i]) * scale,
                                0.0,
                            )
                            running_max[i] = new_max
                        T.reduce_max(search_max, fallback_max, dim=0)
                        for i in T.Parallel(block_M):
                            safe_max = T.if_then_else(
                                running_max[i] > -T.infinity(T.float32),
                                running_max[i],
                                0.0,
                            )
                            search_max[i] = T.if_then_else(
                                fallback_max[0] > 48.0
                                and tile_max[i] > -T.infinity(T.float32),
                                tile_max[i],
                                safe_max,
                            )
                            tile_scale[i] = T.if_then_else(
                                fallback_max[0] > 48.0,
                                T.exp2((search_max[i] - safe_max) * scale),
                                1.0,
                            )
                        # The global anchor is safe on the common path;
                        # local anchors protect logsum on the fallback path.
                        for i, j in T.Parallel(block_M, block_N):
                            # search_max is finite, so exp2(-inf) is already 0.
                            acc_s[i, j] = T.exp2((acc_s[i, j] - search_max[i]) * scale)
                        T.reduce_sum(acc_s, tile_sum, dim=1)
                        for i in T.Parallel(block_M):
                            Block_Logsum_Out[bz, by, bx, k, i] = T.if_then_else(
                                tile_sum[i] > 0,
                                search_max[i] * scale * ln2
                                + T.log(T.max(tile_sum[i], 1e-30)),
                                -T.infinity(T.float32),
                            )
                            running_sum[i] = (
                                running_sum[i] * old_scale[i]
                                + tile_sum[i] * tile_scale[i]
                            )
                        if fallback_max[0] > 48.0:
                            for i, j in T.Parallel(block_M, block_N):
                                acc_p[i, j] = acc_s[i, j] * tile_scale[i]
                        else:
                            T.copy(acc_s, acc_p)
                        for i, d in T.Parallel(block_M, dim):
                            acc_o[i, d] *= old_scale[i]
                        for j, d in T.Parallel(block_N, dim):
                            V_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                V_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.gemm(acc_p, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_len:
                        LSE[by, q_start + bx * block_M + i] = T.if_then_else(
                            running_sum[i] > 0,
                            running_max[i] * scale * ln2
                            + T.log(T.max(running_sum[i], 1e-30)),
                            -T.infinity(T.float32),
                        )
                for i, d in T.Parallel(block_M, dim):
                    acc_o[i, d] = T.if_then_else(
                        running_sum[i] > 0,
                        acc_o[i, d] / T.max(running_sum[i], 1e-30),
                        0.0,
                    )
                T.copy(acc_o, O_shared)
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_len:
                        Output_unpad[q_start + bx * block_M + i, by, d] = O_shared[i, d]

    return main


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def sparse_varlen_flashattn_fused_search_lse_free_cast_fused(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
    logsum_dtype="fp16",
):
    """Fuse local-to-global probability scaling into the BF16 PV operand cast.

    LSE is output-only; the last tensor is natural-log block logsumexp.
    Initialize unvisited output blocks to -inf. Block indices must be unique
    valid key-block IDs with -1 padding. Q/K/V and attention output are BF16;
    internal statistics are FP32; logsum_dtype defaults to FP16.
    Text bias is added before QK scaling. Attention uses normal online softmax.

    Independent implementation of the tile-local algorithm, with no separate
    FP32 probability scaling pass or per-score -inf branch. The original
    interface remains unchanged.
    """
    if logsum_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("logsum_dtype must be fp32, fp16, or bf16")
    weight_dtype = {"fp32": T.float32, "fp16": T.float16, "bf16": T.bfloat16}[
        logsum_dtype
    ]
    scale = dim**-0.5 * 1.4426950408889634
    ln2 = 0.6931471805599453
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    @T.prim_func
    def main(
        Q_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        K_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        V_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        LSE: T.Tensor([heads, UQ], T.float32),
        Block_Logsum_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], weight_dtype
        ),
    ):
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            K_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            V_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            O_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            acc_s = T.alloc_fragment([block_M, block_N], T.float32)
            # Non-default shapes can require different warp layouts for QK
            # accumulators and PV operands; shared memory provides the bridge.
            if block_M == 128 and block_N == 128 and dim == 128:
                acc_p = T.alloc_fragment([block_M, block_N], T.bfloat16)
            else:
                acc_p = T.alloc_shared([block_M, block_N], T.bfloat16)
            acc_o = T.alloc_fragment([block_M, dim], T.float32)
            tile_max = T.alloc_fragment([block_M], T.float32)
            tile_sum = T.alloc_fragment([block_M], T.float32)
            running_max = T.alloc_fragment([block_M], T.float32)
            running_sum = T.alloc_fragment([block_M], T.float32)
            old_scale = T.alloc_fragment([block_M], T.float32)
            tile_scale = T.alloc_fragment([block_M], T.float32)
            q_start = cu_seqlens_q[bz]
            k_start = cu_seqlens_k[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            k_len = cu_seqlens_k[bz + 1] - k_start
            offset = k_len - q_len
            if bx * block_M < q_len:
                # Explicit per-sequence guards prevent a partial varlen tile
                # from reading tokens belonging to the next sequence.
                for i, d in T.Parallel(block_M, dim):
                    Q_shared[i, d] = T.if_then_else(
                        bx * block_M + i < q_len,
                        Q_unpad[q_start + bx * block_M + i, by, d],
                        0,
                    )
                T.clear(acc_o)
                T.clear(running_sum)
                T.fill(running_max, -T.infinity(T.float32))
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[bz, by, bx, step]
                    if k >= 0 and k < num_k_blocks and k * block_N < k_len:
                        for j, d in T.Parallel(block_N, dim):
                            K_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                K_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.fill(acc_s, 0)
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i, j in T.Parallel(block_M, block_N):
                            valid = (
                                bx * block_M + i < q_len
                                and k * block_N + j < k_len
                                and (
                                    (not is_causal)
                                    or k * block_N + j <= bx * block_M + i + offset
                                )
                            )
                            acc_s[i, j] = T.if_then_else(
                                valid,
                                acc_s[i, j]
                                + T.if_then_else(k >= text_block_start, text_amp, 0.0),
                                -T.infinity(T.float32),
                            )
                        T.reduce_max(acc_s, tile_max, dim=1)
                        # Reuse tile_scale as a temporary finite local anchor.
                        # exp2(-inf) handles masked elements without a branch.
                        for i in T.Parallel(block_M):
                            tile_scale[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32), tile_max[i], 0.0
                            )
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.exp2((acc_s[i, j] - tile_scale[i]) * scale)
                        T.reduce_sum(acc_s, tile_sum, dim=1)
                        for i in T.Parallel(block_M):
                            Block_Logsum_Out[bz, by, bx, k, i] = T.if_then_else(
                                tile_sum[i] > 0,
                                tile_max[i] * scale * ln2
                                + T.log(T.max(tile_sum[i], 1e-30)),
                                -T.infinity(T.float32),
                            )
                            new_max = T.max(running_max[i], tile_max[i])
                            safe_max = T.if_then_else(
                                new_max > -T.infinity(T.float32), new_max, 0.0
                            )
                            old_scale[i] = T.if_then_else(
                                running_max[i] > -T.infinity(T.float32),
                                T.exp2((running_max[i] - safe_max) * scale),
                                0.0,
                            )
                            tile_scale[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32),
                                T.exp2((tile_max[i] - safe_max) * scale),
                                0.0,
                            )
                            running_sum[i] = (
                                running_sum[i] * old_scale[i]
                                + tile_sum[i] * tile_scale[i]
                            )
                            running_max[i] = new_max
                        for i, j in T.Parallel(block_M, block_N):
                            acc_p[i, j] = acc_s[i, j] * tile_scale[i]
                        for i, d in T.Parallel(block_M, dim):
                            acc_o[i, d] *= old_scale[i]
                        for j, d in T.Parallel(block_N, dim):
                            V_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                V_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.gemm(acc_p, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_len:
                        LSE[by, q_start + bx * block_M + i] = T.if_then_else(
                            running_sum[i] > 0,
                            running_max[i] * scale * ln2
                            + T.log(T.max(running_sum[i], 1e-30)),
                            -T.infinity(T.float32),
                        )
                for i, d in T.Parallel(block_M, dim):
                    acc_o[i, d] = T.if_then_else(
                        running_sum[i] > 0,
                        acc_o[i, d] / T.max(running_sum[i], 1e-30),
                        0.0,
                    )
                T.copy(acc_o, O_shared)
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_len:
                        Output_unpad[q_start + bx * block_M + i, by, d] = O_shared[i, d]

    return main


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def sparse_varlen_flashattn_fused_search_lse_free_simple(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=2,
    threads=256,
    logsum_dtype="fp16",
):
    """Original online-softmax pipeline with running_max + log(tile_rowsum).

    LSE is output-only. The last output is natural-log block logsumexp, with
    FP16 storage by default. Initialize unvisited blocks to -inf; use unique
    valid key-block IDs with -1 padding. Q/K/V and attention output are BF16.

    This deliberately has no local-max fallback: a block whose globally
    scaled rowsum underflows is written as -inf, even if its true logsum is
    finite. Such search results can depend on block traversal order. Attention
    still uses normal online softmax and never consumes the quantized logsum.
    Use the existing tile-local kernels for extreme inter-block score gaps.
    """
    if logsum_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("logsum_dtype must be fp32, fp16, or bf16")
    weight_dtype = {"fp32": T.float32, "fp16": T.float16, "bf16": T.bfloat16}[
        logsum_dtype
    ]
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    ln2 = 0.6931471805599453
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    @T.prim_func
    def main(
        Q_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        K_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        V_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        LSE: T.Tensor([heads, UQ], T.float32),
        Block_Logsum_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], weight_dtype
        ),
    ):
        with T.Kernel(
            T.ceildiv(max_seqlen_q, block_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            K_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            V_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            O_shared = T.alloc_shared([block_M, dim], T.bfloat16)
            acc_s = T.alloc_fragment([block_M, block_N], T.float32)
            if block_M == 128 and block_N == 128 and dim == 128:
                acc_p = T.alloc_fragment([block_M, block_N], T.bfloat16)
            else:
                acc_p = T.alloc_shared([block_M, block_N], T.bfloat16)
            acc_o = T.alloc_fragment([block_M, dim], T.float32)
            scores_max = T.alloc_fragment([block_M], T.float32)
            scores_max_prev = T.alloc_fragment([block_M], T.float32)
            scores_scale = T.alloc_fragment([block_M], T.float32)
            scores_sum = T.alloc_fragment([block_M], T.float32)
            logsum = T.alloc_fragment([block_M], T.float32)
            q_start = cu_seqlens_q[bz]
            k_start = cu_seqlens_k[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            k_len = cu_seqlens_k[bz + 1] - k_start
            offset = k_len - q_len
            if bx * block_M < q_len:
                for i, d in T.Parallel(block_M, dim):
                    Q_shared[i, d] = T.if_then_else(
                        bx * block_M + i < q_len,
                        Q_unpad[q_start + bx * block_M + i, by, d],
                        0,
                    )
                T.clear(acc_o)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity(T.float32))
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[bz, by, bx, step]
                    if k >= 0 and k < num_k_blocks and k * block_N < k_len:
                        for j, d in T.Parallel(block_N, dim):
                            K_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                K_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        # Initialize bias/mask before QK, as in the original
                        # fused kernel. -inf preserves fully masked rows.
                        for i, j in T.Parallel(block_M, block_N):
                            valid = (
                                bx * block_M + i < q_len
                                and k * block_N + j < k_len
                                and (
                                    (not is_causal)
                                    or k * block_N + j <= bx * block_M + i + offset
                                )
                            )
                            acc_s[i, j] = T.if_then_else(
                                valid,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                                -T.infinity(T.float32),
                            )
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.copy(scores_max, scores_max_prev)
                        T.fill(scores_max, -T.infinity(T.float32))
                        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                        for i in T.Parallel(block_M):
                            scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                            safe_max = T.if_then_else(
                                scores_max[i] > -T.infinity(T.float32),
                                scores_max[i],
                                0.0,
                            )
                            scores_scale[i] = T.exp2(
                                scores_max_prev[i] * scale - safe_max * scale
                            )
                            # The old maximum is dead here; reuse its register
                            # as the finite exponent anchor for empty rows.
                            scores_max_prev[i] = safe_max * scale
                        for i, j in T.Parallel(block_M, block_N):
                            acc_s[i, j] = T.exp2(
                                acc_s[i, j] * scale - scores_max_prev[i]
                            )
                        T.reduce_sum(acc_s, scores_sum, dim=1)
                        for i in T.Parallel(block_M):
                            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                            scores_sum[i] = scores_max[i] * scale * ln2 + T.log(
                                scores_sum[i]
                            )
                        T.copy(acc_s, acc_p)
                        for i, d in T.Parallel(block_M, dim):
                            acc_o[i, d] *= scores_scale[i]
                        for j, d in T.Parallel(block_N, dim):
                            V_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                V_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.gemm(acc_p, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                        T.copy(scores_sum, Block_Logsum_Out[bz, by, bx, k, :])
                for i in T.Parallel(block_M):
                    if bx * block_M + i < q_len:
                        LSE[by, q_start + bx * block_M + i] = scores_max[
                            i
                        ] * scale * ln2 + T.log(logsum[i])
                for i, d in T.Parallel(block_M, dim):
                    acc_o[i, d] = T.if_then_else(
                        logsum[i] > 0, acc_o[i, d] / logsum[i], 0.0
                    )
                T.copy(acc_o, O_shared)
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_len:
                        Output_unpad[q_start + bx * block_M + i, by, d] = O_shared[i, d]

    return main


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def sparse_varlen_flashattn_fused_search_lse_free_cast_fused_tuned(
    batch_size,
    heads,
    dim,
    is_causal,
    block_M=128,
    block_N=128,
    num_stages=1,
    threads=128,
    logsum_dtype="fp16",
):
    """A800-tuned stable tile-local search, with 64-row CTAs and register P.

    Keeps the original logical block_M indexing/output layout (default 128).
    Each logical 128-row block is computed by two independent 64-row CTAs.
    No local/global scale fallback is used: every search row uses its own
    key-block maximum, including extreme inter-block score differences.
    BF16 Q/K/V, FP32 statistics, FP16 logsum output by default. Initialize
    unvisited logsum entries to -inf. LSE is output-only.

    Supports dim=block_N=128, logical block_M in {64,128}, 128 threads,
    and one or two stages. Defaults are the measured A800 configuration.
    Combines pre-GEMM mask/bias, early one-exp scale factors, and post-PV
    block-logsum output. Existing safe kernels remain separate implementations.
    """
    if dim != 128 or block_N != 128 or block_M not in (64, 128):
        raise ValueError("tuned kernel requires dim=block_N=128 and block_M=64 or 128")
    if threads != 128 or num_stages not in (1, 2):
        raise ValueError("tuned kernel requires 128 threads and num_stages=1 or 2")
    tile_M = 64
    splits = block_M // tile_M
    if logsum_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("logsum_dtype must be fp32, fp16, or bf16")
    weight_dtype = {"fp32": T.float32, "fp16": T.float16, "bf16": T.bfloat16}[
        logsum_dtype
    ]
    scale = dim**-0.5 * 1.4426950408889634
    ln2 = 0.6931471805599453
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

    @T.prim_func
    def main(
        Q_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        K_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        V_unpad: T.Tensor([UKV, heads, dim], T.bfloat16),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor([UQ, heads, dim], T.bfloat16),
        LSE: T.Tensor([heads, UQ], T.float32),
        Block_Logsum_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], weight_dtype
        ),
    ):
        with T.Kernel(
            T.ceildiv(max_seqlen_q, tile_M), heads, batch_size, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([tile_M, dim], T.bfloat16)
            K_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            V_shared = T.alloc_shared([block_N, dim], T.bfloat16)
            O_shared = T.alloc_shared([tile_M, dim], T.bfloat16)
            acc_s = T.alloc_fragment([tile_M, block_N], T.float32)
            # A full-row warp partition keeps QK and PV operand layouts compatible.
            acc_p = T.alloc_fragment([tile_M, block_N], T.bfloat16)
            acc_o = T.alloc_fragment([tile_M, dim], T.float32)
            tile_max = T.alloc_fragment([tile_M], T.float32)
            tile_sum = T.alloc_fragment([tile_M], T.float32)
            running_max = T.alloc_fragment([tile_M], T.float32)
            running_sum = T.alloc_fragment([tile_M], T.float32)
            old_scale = T.alloc_fragment([tile_M], T.float32)
            tile_scale = T.alloc_fragment([tile_M], T.float32)
            logical_bx = bx // splits
            row_offset = (bx % splits) * tile_M
            q_start = cu_seqlens_q[bz]
            k_start = cu_seqlens_k[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            k_len = cu_seqlens_k[bz + 1] - k_start
            offset = k_len - q_len
            if bx * tile_M < q_len:
                # Explicit per-sequence guards prevent a partial varlen tile
                # from reading tokens belonging to the next sequence.
                for i, d in T.Parallel(tile_M, dim):
                    Q_shared[i, d] = T.if_then_else(
                        bx * tile_M + i < q_len,
                        Q_unpad[q_start + bx * tile_M + i, by, d],
                        0,
                    )
                T.clear(acc_o)
                T.clear(running_sum)
                T.fill(running_max, -T.infinity(T.float32))
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[bz, by, logical_bx, step]
                    if k >= 0 and k < num_k_blocks and k * block_N < k_len:
                        for j, d in T.Parallel(block_N, dim):
                            K_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                K_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        for i, j in T.Parallel(tile_M, block_N):
                            valid = (
                                bx * tile_M + i < q_len
                                and k * block_N + j < k_len
                                and (
                                    (not is_causal)
                                    or k * block_N + j <= bx * tile_M + i + offset
                                )
                            )
                            acc_s[i, j] = T.if_then_else(
                                valid,
                                T.if_then_else(k >= text_block_start, text_amp, 0.0),
                                -T.infinity(T.float32),
                            )
                        T.gemm(
                            Q_shared,
                            K_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.reduce_max(acc_s, tile_max, dim=1)
                        # Scale factors depend only on the two maxima.
                        for i in T.Parallel(tile_M):
                            new_max = T.max(running_max[i], tile_max[i])
                            delta = (
                                T.if_then_else(
                                    running_max[i] > -T.infinity(T.float32)
                                    and tile_max[i] > -T.infinity(T.float32),
                                    running_max[i] - tile_max[i],
                                    0.0,
                                )
                                * scale
                            )
                            ratio = T.exp2(-T.abs(delta))
                            old_scale[i] = T.if_then_else(
                                running_max[i] > -T.infinity(T.float32),
                                T.if_then_else(
                                    running_max[i] >= tile_max[i], 1.0, ratio
                                ),
                                0.0,
                            )
                            tile_scale[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32),
                                T.if_then_else(
                                    tile_max[i] >= running_max[i], 1.0, ratio
                                ),
                                0.0,
                            )
                            running_max[i] = new_max
                        # Reuse tile_sum as the local anchor before its sum reduction.
                        # exp2(-inf) handles masked elements without a branch.
                        for i in T.Parallel(tile_M):
                            tile_sum[i] = T.if_then_else(
                                tile_max[i] > -T.infinity(T.float32), tile_max[i], 0.0
                            )
                        for i, j in T.Parallel(tile_M, block_N):
                            acc_s[i, j] = T.exp2((acc_s[i, j] - tile_sum[i]) * scale)
                        T.reduce_sum(acc_s, tile_sum, dim=1)
                        for i in T.Parallel(tile_M):
                            running_sum[i] = (
                                running_sum[i] * old_scale[i]
                                + tile_sum[i] * tile_scale[i]
                            )
                        for i, j in T.Parallel(tile_M, block_N):
                            acc_p[i, j] = acc_s[i, j] * tile_scale[i]
                        for i, d in T.Parallel(tile_M, dim):
                            acc_o[i, d] *= old_scale[i]
                        for j, d in T.Parallel(block_N, dim):
                            V_shared[j, d] = T.if_then_else(
                                k * block_N + j < k_len,
                                V_unpad[k_start + k * block_N + j, by, d],
                                0,
                            )
                        T.gemm(acc_p, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                        # Search log/store does not feed the PV operands.
                        for i in T.Parallel(tile_M):
                            Block_Logsum_Out[bz, by, logical_bx, k, row_offset + i] = (
                                T.if_then_else(
                                    tile_sum[i] > 0,
                                    tile_max[i] * scale * ln2
                                    + T.log(T.max(tile_sum[i], 1e-30)),
                                    -T.infinity(T.float32),
                                )
                            )
                for i in T.Parallel(tile_M):
                    if bx * tile_M + i < q_len:
                        LSE[by, q_start + bx * tile_M + i] = T.if_then_else(
                            running_sum[i] > 0,
                            running_max[i] * scale * ln2
                            + T.log(T.max(running_sum[i], 1e-30)),
                            -T.infinity(T.float32),
                        )
                for i, d in T.Parallel(tile_M, dim):
                    acc_o[i, d] = T.if_then_else(
                        running_sum[i] > 0,
                        acc_o[i, d] / T.max(running_sum[i], 1e-30),
                        0.0,
                    )
                T.copy(acc_o, O_shared)
                for i, d in T.Parallel(tile_M, dim):
                    if bx * tile_M + i < q_len:
                        Output_unpad[q_start + bx * tile_M + i, by, d] = O_shared[i, d]

    return main


def fused_search_logsum_to_mass(block_logsum, row_lse, cu_seqlens_q):
    """Normalize log blocks with the returned sparse row LSE, in FP32.

    Returns [B,H,Qblocks,Kblocks,block_M]. Absent blocks, padded query rows,
    and fully masked rows have zero mass. ``row_lse`` may alternatively be a
    supplied old/dense LSE when those normalization semantics are desired.
    """
    batch, heads, qblocks, _, block_m = block_logsum.shape
    rows = torch.arange(qblocks * block_m, device=block_logsum.device).reshape(
        qblocks, block_m
    )
    starts = cu_seqlens_q[:-1].long()
    lengths = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).long()
    valid = rows[None] < lengths[:, None, None]
    packed = (starts[:, None, None] + rows[None]).clamp(max=row_lse.shape[-1] - 1)
    lse = row_lse[:, packed].permute(1, 0, 2, 3).unsqueeze(3)
    valid = valid[:, None, :, None, :] & torch.isfinite(lse)
    return torch.where(valid, torch.exp(block_logsum.float() - lse), 0.0)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_varlen_flashattn_fused_search(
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

            # attn_weights_shared = T.alloc_shared([max_k_dyn], accum_dtype)  # 用于存储当前块的注意力权重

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
                # text_bias_unscaled = text_amp / scale

                # 不再遍历所有 K，而是遍历 block_indices
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    if k >= 0:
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
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
                                )
                        else:
                            for i, j in T.Parallel(block_M, block_N):
                                acc_s[i, j] = T.if_then_else(
                                    (
                                        bx * block_M + i >= q_current_seqlen
                                        or k * block_N + j >= kv_current_seqlen
                                    ),
                                    -1e9,
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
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
                        T.gemm(
                            acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow
                        )

                        T.copy(
                            scores_sum, Block_Weight_Out[batch_idx, head_idx, bx, k, :]
                        )

                for i in T.Parallel(block_M):
                    if q_start_idx + bx * block_M + i < q_end_idx:
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])

                for i, j in T.Parallel(block_M, dim):
                    # 逻辑 1: 处理 Causal 导致的完全不可见
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )

                T.copy(acc_o, O_shared)

                # 写回 Global Memory，同样用 q_current_seqlen 保护边界
                for i, d in T.Parallel(block_M, dim):
                    if bx * block_M + i < q_current_seqlen:
                        Output_unpad[q_start_idx + bx * block_M + i, head_idx, d] = (
                            O_shared[i, d]
                        )

    return main


# since block importance typically less than 65536, we have better modified block importance map(Block_Weight_Out)'s dtype from bf16 to fp16
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_varlen_flashattn_fused_search_w_fp16(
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
    importance_dtype = T.float16

    @T.prim_func
    def main(
        Q_unpad: T.Tensor(q_shape, dtype),
        K_unpad: T.Tensor(k_shape, dtype),
        V_unpad: T.Tensor(v_shape, dtype),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_k: T.Tensor([batch_size + 1], T.int32),
        max_seqlen_q: T.int32,
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
        num_k_blocks: T.int32,
        text_block_start: T.int32,
        text_amp: T.float32,
        Output_unpad: T.Tensor(o_shape, dtype),
        LSE: T.Tensor(lse_shape, accum_dtype),
        Block_Weight_Out: T.Tensor(
            [batch_size, heads, num_m_blocks, num_k_blocks, block_M], importance_dtype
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
                # text_bias_unscaled = text_amp / scale

                # 不再遍历所有 K，而是遍历 block_indices
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    if k >= 0:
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
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
                                )
                        else:
                            for i, j in T.Parallel(block_M, block_N):
                                acc_s[i, j] = T.if_then_else(
                                    (
                                        bx * block_M + i >= q_current_seqlen
                                        or k * block_N + j >= kv_current_seqlen
                                    ),
                                    -1e9,
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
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
                        T.gemm(
                            acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow
                        )

                        T.copy(
                            scores_sum, Block_Weight_Out[batch_idx, head_idx, bx, k, :]
                        )

                for i in T.Parallel(block_M):
                    if q_start_idx + bx * block_M + i < q_end_idx:
                        LSE[head_idx, q_start_idx + bx * block_M + i] = (
                            scores_max[i] * scale * 0.69314718
                        ) + T.log(logsum[i])

                for i, j in T.Parallel(block_M, dim):
                    # 逻辑 1: 处理 Causal 导致的完全不可见
                    is_empty = (is_causal and bx * block_M + i + offset < 0) or (
                        logsum[i] <= 0
                    )
                    acc_o[i, j] = T.if_then_else(
                        is_empty, T.cast(0, accum_dtype), acc_o[i, j] / logsum[i]
                    )

                T.copy(acc_o, O_shared)

                # 写回 Global Memory，同样用 q_current_seqlen 保护边界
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
def sparse_varlen_flashattn_infer(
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

                # 遍历 block_indices
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    if k >= 0:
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
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
                                )
                        else:
                            for i, j in T.Parallel(block_M, block_N):
                                acc_s[i, j] = T.if_then_else(
                                    (
                                        bx * block_M + i >= q_current_seqlen
                                        or k * block_N + j >= kv_current_seqlen
                                    ),
                                    -1e9,
                                    T.if_then_else(
                                        k >= text_block_start, text_amp, 0.0
                                    ),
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
                        T.gemm(
                            acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow
                        )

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


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_varlen_flashattn_infer_v1(
    dim, is_causal, block_M=128, block_N=128, num_stages=2, threads=256
):
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    UQ = T.dynamic("UQ", "int32")
    UKV = T.dynamic("UKV", "int32")
    num_m_blocks = T.dynamic("num_m_blocks", "int32")
    num_k_blocks = T.dynamic("num_k_blocks", "int32")
    max_k_dyn = T.dynamic("max_k_dyn", "int32")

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
        block_indices: T.Tensor([batch_size, heads, num_m_blocks, max_k_dyn], T.int32),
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

                # 遍历 block_indices
                for step in T.Pipelined(max_k_dyn, num_stages=num_stages):
                    k = block_indices[batch_idx, head_idx, bx, step]

                    if k >= 0:
                        if k * block_N < kv_current_seqlen:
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
                                        T.if_then_else(
                                            k >= text_block_start, text_amp, 0.0
                                        ),
                                    )
                            else:
                                for i, j in T.Parallel(block_M, block_N):
                                    acc_s[i, j] = T.if_then_else(
                                        (
                                            bx * block_M + i >= q_current_seqlen
                                            or k * block_N + j >= kv_current_seqlen
                                        ),
                                        -1e9,
                                        T.if_then_else(
                                            k >= text_block_start, text_amp, 0.0
                                        ),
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
                            T.gemm(
                                acc_s_cast,
                                V_shared,
                                acc_o,
                                policy=T.GemmWarpPolicy.FullRow,
                            )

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
