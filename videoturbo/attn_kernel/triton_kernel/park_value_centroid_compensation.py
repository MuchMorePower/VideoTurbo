"""Independent value-centroid compensation kernels.

The baseline kernel is copied from EAR's _fused_qc_kernel_opt. Changes and
optimizations in this module do not alter EAR's original implementation.
Sparse LSE input uses log2, as returned by the installed FlashInfer backend.
"""

import flashinfer
import torch
import triton
import triton.language as tl

from ...flashinfer_patch import flashinfer_patch_enabled
from ...timer import time_logging_decorator


@triton.jit
def _fused_qc_kernel_opt(
    Q,
    K_centroids,
    V_centroids,
    block_mask_map,
    block_col_sz,
    O_flash,
    LSE_flash,
    QC_INDPTR,
    LSE_final,
    Out,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_ch,
    stride_cn,
    stride_cd,
    stride_mb,
    stride_mh,
    stride_mq,
    stride_mk,
    stride_szb,
    stride_szh,
    stride_szn,
    stride_ipb,
    stride_iph,
    stride_ipn,
    sm_scale,
    B,
    H,
    S,
    D: tl.constexpr,
    KC_NUM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one query cluster for one (batch, head) pair.
    qc_idx = tl.program_id(0)
    bh_idx = tl.program_id(1)
    batch_idx = bh_idx // H
    head_idx = bh_idx % H

    # Query cluster boundaries are stored as an indptr array.
    qc_indptr_ptr = (
        QC_INDPTR + batch_idx * stride_ipb + head_idx * stride_iph + qc_idx * stride_ipn
    )
    start_s = tl.load(qc_indptr_ptr)
    end_s = tl.load(qc_indptr_ptr + 1)

    LN2 = 0.69314718056
    offs_d = tl.arange(0, D)

    # These bases point to the metadata and inputs for the current query cluster.
    mask_base = (
        block_mask_map
        + batch_idx * stride_mb
        + head_idx * stride_mh
        + qc_idx * stride_mq
    )
    size_base = block_col_sz + batch_idx * stride_szb + head_idx * stride_szh

    q_base = Q + bh_idx * stride_qh
    o_flash_base = O_flash + bh_idx * stride_qh
    lse_flash_base = LSE_flash + bh_idx * S
    k_centroids_base = K_centroids + bh_idx * stride_ch
    v_centroids_base = V_centroids + bh_idx * stride_ch

    for m_start in range(start_s, end_s, BLOCK_M):
        # Process the current query cluster in BLOCK_M-sized chunks.
        m_offsets = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offsets < end_s

        # FlashInfer returns logsumexp in log2 space, so convert it back to natural log space.
        lse_f = tl.load(lse_flash_base + m_offsets, mask=m_mask, other=-float("inf"))
        m_i = lse_f * LN2
        l_i = tl.where(m_mask, 1.0, 0.0)

        q_ptrs = q_base + m_offsets[:, None] * stride_qs + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        # Initialize the accumulator from the token-level FlashInfer output.
        acc_ptrs = o_flash_base + m_offsets[:, None] * stride_qs + offs_d[None, :]
        acc = tl.load(acc_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        for n_start in range(0, KC_NUM, BLOCK_N):
            # Iterate over centroid blocks and only keep entries with mask == 0.
            n_offsets = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offsets < KC_NUM

            k_ptrs = k_centroids_base + n_offsets[:, None] * stride_cn + offs_d[None, :]
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)

            scores = tl.dot(q, tl.trans(k)) * sm_scale

            # Cluster sizes act as log-priors for centroid attention.
            weights = tl.load(
                size_base + n_offsets * stride_szn, mask=n_mask, other=0.0
            )
            scores += tl.math.log(weights[None, :] + 1e-6)

            masks = tl.load(mask_base + n_offsets * stride_mk, mask=n_mask, other=1)
            scores = tl.where(
                (masks == 0)[None, :] & n_mask[None, :], scores, -float("inf")
            )

            # Merge centroid attention with the existing FlashInfer statistics using stable softmax updates.
            m_ij = tl.max(scores, axis=1)
            m_next = tl.maximum(m_i, m_ij)

            alpha = tl.math.exp(m_i - m_next)
            p = tl.math.exp(scores - m_next[:, None])

            l_tile = tl.sum(p, axis=1)
            l_i_next = l_i * alpha + l_tile

            v_ptrs = v_centroids_base + n_offsets[:, None] * stride_cn + offs_d[None, :]
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

            m_i = m_next
            l_i = l_i_next

        # Normalize the merged accumulator back to the final attention output.
        out_final = acc / l_i[:, None]

        tl.store(
            LSE_final + bh_idx * S + m_offsets, m_i + tl.math.log(l_i), mask=m_mask
        )
        tl.store(
            Out + bh_idx * stride_qh + m_offsets[:, None] * stride_qs + offs_d[None, :],
            out_final.to(Out.dtype.element_ty),
            mask=m_mask[:, None],
        )


@time_logging_decorator("Level 3 - dynamic block sparse fwd flashinfer on GPU")
def sparse_attention_with_park_value_centroid_compensation(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_centroids: torch.Tensor,
    v_centroids: torch.Tensor,
    block_mask_map: torch.Tensor,
    block_row_sz: torch.Tensor,
    block_col_sz: torch.Tensor,
    is_cpu: bool = True,
    centroid_mask: torch.Tensor = None,
    tile_plan=None,
    sparse_result=None,
):
    """Run exact sparse attention and merge skipped centroid contributions.

    A supplied QueryTilePlan selects tiled 64x64 execution. Without a plan,
    retain the independent cluster-scheduled launcher for reference callers.
    """
    B, H, S, D = q.shape
    qc_num, kc_num = block_mask_map.shape[-2:]
    scale = D**-0.5

    assert block_mask_map.shape == (B, H, qc_num, kc_num)
    assert (
        all(
            t.device == torch.device("cpu")
            for t in [block_mask_map, block_row_sz, block_col_sz]
        )
        if is_cpu
        else True
    )

    if sparse_result is None:
        # --- Part 1: FlashInfer for Tokens (Mask == 1) ---
        with time_logging_decorator("Level 4 - Planning"):
            float_workspace_buffer = torch.empty(
                128 * 1024 * 1024,
                dtype=torch.uint8,
                device=q.device,
            )

            wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
                float_workspace_buffer, backend="auto"
            )

            wrapper.reset_workspace_buffer(
                float_workspace_buffer=wrapper._float_workspace_buffer,
                int_workspace_buffer=wrapper._int_workspace_buffer,
            )

            with flashinfer_patch_enabled():
                wrapper.plan(
                    block_mask_map=block_mask_map.reshape(B * H, qc_num, kc_num),
                    block_row_sz=block_row_sz.reshape(B * H, qc_num),
                    block_col_sz=block_col_sz.reshape(B * H, kc_num),
                    num_qo_heads=B * H,
                    num_kv_heads=B * H,
                    head_dim=D,
                    q_data_type=q.dtype,
                    kv_data_type=k.dtype,
                )

        with time_logging_decorator("Level 4 - Running"):
            o_flash, lse_flash = wrapper.run(
                q.view(B * H, S, D),
                k.view(B * H, S, D),
                v.view(B * H, S, D),
                return_lse=True,
            )

    else:
        # Supplied LSE is base-2, matching FlashInfer's native convention.
        # Keep the original exact-attention path for existing PARK callers.
        o_flash, lse_flash = sparse_result
        if o_flash.shape != (B * H, S, D) or lse_flash.shape != (B * H, S):
            raise ValueError("Invalid precomputed sparse output/LSE shapes")
        if o_flash.device != q.device or lse_flash.device != q.device:
            raise ValueError("Sparse output/LSE must be on the query device")
        o_flash = o_flash.contiguous()
        lse_flash = lse_flash.contiguous()

    # Exclude text/padding from approximation without altering the exact mask.
    centroid_mask = block_mask_map if centroid_mask is None else centroid_mask
    if centroid_mask.shape != block_mask_map.shape:
        raise ValueError("centroid_mask must match the exact sparse mask shape")

    # --- Part 2: Triton for Centroids (Mask == 0) ---
    num_heads = B * H
    qc_indptr = torch.zeros((B, H, qc_num + 1), device=q.device, dtype=torch.int32)
    qc_indptr[..., 1:] = torch.cumsum(block_row_sz.to(q.device), dim=-1)

    q_flat = q.view(num_heads, S, D)
    k_centroids_flat = k_centroids.view(num_heads, kc_num, D)
    v_centroids_flat = v_centroids.view(num_heads, kc_num, D)

    o_final = torch.empty((num_heads, S, D), device=q.device, dtype=q.dtype)
    lse_final = torch.empty((num_heads, S), device=q.device, dtype=torch.float32)
    grid = (qc_num, num_heads)

    merge_arguments = dict(
        Q=q_flat,
        K_centroids=k_centroids_flat,
        V_centroids=v_centroids_flat,
        block_mask_map=centroid_mask,
        block_col_sz=block_col_sz,
        O_flash=o_flash,
        LSE_flash=lse_flash,
        QC_INDPTR=qc_indptr,
        LSE_final=lse_final,
        Out=o_final,
        stride_qh=q_flat.stride(0),
        stride_qs=q_flat.stride(1),
        stride_qd=q_flat.stride(2),
        stride_ch=k_centroids_flat.stride(0),
        stride_cn=k_centroids_flat.stride(1),
        stride_cd=k_centroids_flat.stride(2),
        stride_mb=centroid_mask.stride(0),
        stride_mh=centroid_mask.stride(1),
        stride_mq=centroid_mask.stride(2),
        stride_mk=centroid_mask.stride(3),
        stride_szb=block_col_sz.stride(0),
        stride_szh=block_col_sz.stride(1),
        stride_szn=block_col_sz.stride(2),
        stride_ipb=qc_indptr.stride(0),
        stride_iph=qc_indptr.stride(1),
        stride_ipn=qc_indptr.stride(2),
        sm_scale=scale,
        B=B,
        H=H,
        S=S,
        D=D,
        KC_NUM=kc_num,
        BLOCK_M=64,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )

    if tile_plan is None:
        _fused_qc_kernel_opt[grid](**merge_arguments)
    else:
        # Local import avoids a cycle: experimental launchers also import the
        # unchanged reference kernel from this module.
        from .park_value_centroid_compensation_variants import (
            MergeConfig,
            launch_value_centroid_merge,
        )

        launch_value_centroid_merge(
            merge_arguments,
            config=MergeConfig("tile", 64, 64, 4, 2),
            tile_plan=tile_plan,
        )

    return o_final.view(B, H, S, D)
