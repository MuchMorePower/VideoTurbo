# pyright: reportInvalidTypeForm=false
import torch
import triton
import triton.language as tl


@triton.jit
def _lse_correction_mean_kernel(
    weight_in_ptr,
    lse_old_ptr,
    lse_new_ptr,
    cu_seqlens_q_ptr,
    weight_out_ptr,
    stride_in_b,
    stride_in_h,
    stride_in_m,
    stride_in_k,
    stride_in_i,
    stride_lse_h,
    stride_lse_q,
    stride_out_b,
    stride_out_h,
    stride_out_m,
    stride_out_k,
    total_q_tokens,
    num_m_blocks,
    num_k_blocks,
    H,
    BLOCK_M: tl.constexpr,
):
    # 1. 核心修复点：先把 pid 强制转为 64 位
    pid = tl.program_id(0).to(tl.int64)

    # 2. 索引解码 (此时 k_idx, m_idx, h_idx, b_idx 已经是 64 位了)
    n_k = num_k_blocks
    n_m = num_m_blocks
    n_h = H

    k_idx = pid % n_k
    tmp = pid // n_k
    m_idx = tmp % n_m
    tmp = tmp // n_m
    h_idx = tmp % n_h
    b_idx = tmp // n_h

    # 3. 加载 Varlen 偏移
    q_start = tl.load(cu_seqlens_q_ptr + b_idx).to(tl.int64)
    q_end = tl.load(cu_seqlens_q_ptr + b_idx + 1).to(tl.int64)
    q_len = q_end - q_start

    # 4. 边界检查
    if m_idx * BLOCK_M >= q_len:
        # 直接利用 stride 计算偏移，Python int (stride) 会被提升为 64 位
        out_off = (
            b_idx * stride_out_b
            + h_idx * stride_out_h
            + m_idx * stride_out_m
            + k_idx * stride_out_k
        )
        tl.store(weight_out_ptr + out_off, 0.0)
        return

    # 5. 计算 Block 内偏移
    offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    valid_mask = (m_idx * BLOCK_M + offsets) < q_len
    global_q_offsets = q_start + m_idx * BLOCK_M + offsets
    lse_mask = valid_mask & (global_q_offsets < total_q_tokens)

    # 6. 指针寻址
    off_in = (
        b_idx * stride_in_b
        + h_idx * stride_in_h
        + m_idx * stride_in_m
        + k_idx * stride_in_k
        + offsets * stride_in_i
    )

    weights = tl.load(weight_in_ptr + off_in, mask=valid_mask, other=0.0)

    off_lse = h_idx * stride_lse_h + global_q_offsets * stride_lse_q
    lse_old = tl.load(lse_old_ptr + off_lse, mask=lse_mask, other=0.0)
    lse_new = tl.load(lse_new_ptr + off_lse, mask=lse_mask, other=0.0)

    # 7. 数学逻辑
    lse_diff = lse_old - lse_new
    lse_diff = tl.where(lse_new == float("-inf"), float("-inf"), lse_diff)
    correction = tl.exp2(lse_diff * 1.44269504)
    corrected_weights = weights * correction
    corrected_weights = tl.where(valid_mask, corrected_weights, 0.0)

    # 8. 归约写回
    out_val = tl.sum(corrected_weights) / BLOCK_M
    off_out = (
        b_idx * stride_out_b
        + h_idx * stride_out_h
        + m_idx * stride_out_m
        + k_idx * stride_out_k
    )
    tl.store(weight_out_ptr + off_out, out_val)


def fused_lse_calibration_and_mean(block_weight_5d, lse_old, lse_new, cu_seqlens_q):
    """
    Python 封装函数
    """
    B, H, M_blocks, K_blocks, BLOCK_M = block_weight_5d.shape
    total_q_tokens = lse_old.shape[1]

    # out_4d = torch.empty((B, H, M_blocks, K_blocks), device=block_weight_5d.device, dtype=block_weight_5d.dtype)
    out_4d = torch.empty(
        (B, H, M_blocks, K_blocks), device=block_weight_5d.device, dtype=torch.float32
    )

    # 启动 1D Grid
    grid = (B * H * M_blocks * K_blocks,)

    _lse_correction_mean_kernel[grid](
        block_weight_5d,
        lse_old,
        lse_new,
        cu_seqlens_q,
        out_4d,
        block_weight_5d.stride(0),
        block_weight_5d.stride(1),
        block_weight_5d.stride(2),
        block_weight_5d.stride(3),
        block_weight_5d.stride(4),
        lse_old.stride(0),
        lse_old.stride(1),
        out_4d.stride(0),
        out_4d.stride(1),
        out_4d.stride(2),
        out_4d.stride(3),
        total_q_tokens=total_q_tokens,
        num_m_blocks=M_blocks,
        num_k_blocks=K_blocks,
        H=H,
        BLOCK_M=BLOCK_M,
    )

    return out_4d


@triton.jit
def _lse_correction_mean_kernel_bk(
    weight_in_ptr,
    lse_old_ptr,
    lse_new_ptr,
    cu_seqlens_q_ptr,
    weight_out_ptr,
    stride_in_b,
    stride_in_h,
    stride_in_m,
    stride_in_k,
    stride_in_i,
    stride_lse_h,
    stride_lse_q,
    stride_out_b,
    stride_out_h,
    stride_out_m,
    stride_out_k,
    total_q_tokens,
    num_m_blocks,
    num_k_blocks,
    H,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)

    k_tile = pid % tl.cdiv(num_k_blocks, BLOCK_K)
    tmp = pid // tl.cdiv(num_k_blocks, BLOCK_K)
    m_idx = tmp % num_m_blocks
    tmp = tmp // num_m_blocks
    h_idx = tmp % H
    b_idx = tmp // H

    k_offsets = k_tile * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    m_offsets = tl.arange(0, BLOCK_M).to(tl.int64)

    q_start = tl.load(cu_seqlens_q_ptr + b_idx).to(tl.int64)
    q_end = tl.load(cu_seqlens_q_ptr + b_idx + 1).to(tl.int64)
    q_len = q_end - q_start

    valid_m = (m_idx * BLOCK_M + m_offsets) < q_len
    global_q = q_start + m_idx * BLOCK_M + m_offsets
    lse_mask = valid_m & (global_q < total_q_tokens)

    off_lse = h_idx * stride_lse_h + global_q * stride_lse_q

    lse_old = tl.load(lse_old_ptr + off_lse, mask=lse_mask, other=0.0).to(tl.float32)
    lse_new = tl.load(lse_new_ptr + off_lse, mask=lse_mask, other=0.0).to(tl.float32)

    lse_diff = lse_old - lse_new
    lse_diff = tl.where(lse_new == float("-inf"), float("-inf"), lse_diff)
    correction = tl.exp2(lse_diff * 1.44269504)
    correction = tl.where(valid_m, correction, 0.0)  # [BLOCK_M]

    off_in = (
        b_idx * stride_in_b
        + h_idx * stride_in_h
        + m_idx * stride_in_m
        + k_offsets[:, None] * stride_in_k
        + m_offsets[None, :] * stride_in_i
    )

    valid_k = k_offsets < num_k_blocks
    valid = valid_k[:, None] & valid_m[None, :]

    weights = tl.load(weight_in_ptr + off_in, mask=valid, other=0.0).to(tl.float32)

    corrected = weights * correction[None, :]
    out_vals = tl.sum(corrected, axis=1) / BLOCK_M  # [BLOCK_K]

    off_out = (
        b_idx * stride_out_b
        + h_idx * stride_out_h
        + m_idx * stride_out_m
        + k_offsets * stride_out_k
    )

    tl.store(weight_out_ptr + off_out, out_vals, mask=valid_k)


def fused_lse_calibration_and_mean_bk(
    block_weight_5d,
    lse_old,
    lse_new,
    cu_seqlens_q,
    BLOCK_K: int = 64,
):
    B, H, M_blocks, K_blocks, BLOCK_M = block_weight_5d.shape
    total_q_tokens = lse_old.shape[1]

    out_4d = torch.empty(
        (B, H, M_blocks, K_blocks),
        device=block_weight_5d.device,
        dtype=torch.float32,
    )

    grid = (B * H * M_blocks * triton.cdiv(K_blocks, BLOCK_K),)

    _lse_correction_mean_kernel_bk[grid](
        block_weight_5d,
        lse_old,
        lse_new,
        cu_seqlens_q,
        out_4d,
        block_weight_5d.stride(0),
        block_weight_5d.stride(1),
        block_weight_5d.stride(2),
        block_weight_5d.stride(3),
        block_weight_5d.stride(4),
        lse_old.stride(0),
        lse_old.stride(1),
        out_4d.stride(0),
        out_4d.stride(1),
        out_4d.stride(2),
        out_4d.stride(3),
        total_q_tokens,
        M_blocks,
        K_blocks,
        H,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )

    return out_4d


def convert_one_hot_to_block_idx_prefill(one_hot_mask):
    """
    输入: one_hot_mask: [B, H, Q_B, K_B] (torch.bool)
    输出: block_indices: [B, H, Q_B, max_active_k_blocks] (torch.int32)
    """
    B, H, Q_B, K_B = one_hot_mask.shape
    device = one_hot_mask.device

    # 1. 展平前三维，简化为 [N, K_B]，其中 N = B * H * Q_B
    flat_mask = one_hot_mask.view(-1, K_B)

    # 2. 统计每个 (b, h, q) 组合下有效的 K block 数量
    valid_counts = flat_mask.sum(dim=-1)  # [N]
    max_active_k_blocks = valid_counts.max().item()

    if max_active_k_blocks == 0:
        return torch.full((B, H, Q_B, 0), -1, dtype=torch.int32, device=device), 0

    # 3. 计算每个 True 在其所在行中的“本地索引” (Local Rank)
    local_pos = torch.cumsum(flat_mask, dim=-1)  # [N, K_B]

    # 4. 准备全局 K 索引：[0, 1, 2, ..., K_B-1]
    k_indices = torch.arange(K_B, device=device, dtype=torch.int32).expand(
        B * H * Q_B, K_B
    )

    # 5. 构造输出张量
    row_idx = torch.arange(B * H * Q_B, device=device).unsqueeze(-1).expand(-1, K_B)

    # 只提取为 True 的部分
    active_rows = row_idx[flat_mask]  # 哪些行有值
    active_k_vals = k_indices[flat_mask]  # 具体的 K 索引值是多少
    active_local_pos = local_pos[flat_mask] - 1  # 应该放在该行的第几个位置 (0-indexed)

    # 6. 初始化 block_indices 并使用索引填充
    res_flat = torch.full(
        (B * H * Q_B, max_active_k_blocks), -1, dtype=torch.int32, device=device
    )
    res_flat[active_rows, active_local_pos] = active_k_vals

    # 7. Reshape 回原始维度
    block_indices = res_flat.view(B, H, Q_B, max_active_k_blocks)
    valid_block_counts = valid_counts.view(B, H, Q_B).to(torch.int32)

    return block_indices, max_active_k_blocks, valid_block_counts


# =========================================================================
# 精度与性能评测代码
# =========================================================================
def pytorch_naive_lse_calibration_and_mean(block_weight_5d, lse_old, lse_new):
    """
    用纯 PyTorch 语法严格复现手写算子内部的全部数学期望：
    LSE Diff 广播校准 -> 乘法修正 -> 沿最后一个维度求 mean 降维
    """
    B, H, M_blocks, K_blocks, BLOCK_M = block_weight_5d.shape
    seq_len = lse_old.shape[1]

    # 1. 计算 LSE 差值并阻断 -Inf 溢出
    lse_diff = lse_old - lse_new  # [H, seq_len]
    lse_diff = torch.where(lse_new == float("-inf"), float("-inf"), lse_diff)

    # 2. 计算校准系数 (等价于内核中的 tl.exp2(lse_diff * 1.44269504))
    correction = torch.exp2(lse_diff * 1.44269504)  # [H, seq_len]

    # 3. 将 2D 的校准系数精心 Reshape 为 5D 结构，以便与 block_weight_5d 完美安全广播
    # 原始寻址：global_q = m_idx * BLOCK_M + offsets
    # 我们将其切块重组为: [1, H, M_blocks, 1, BLOCK_M]
    correction_5d = correction.view(1, H, M_blocks, BLOCK_M).unsqueeze(
        3
    )  # [1, H, M_blocks, 1, BLOCK_M]

    # 4. 执行逐点向量乘法 (此时 PyTorch 会被迫在显存中开辟和临时搬运庞大的中间体)
    corrected_weights = block_weight_5d * correction_5d

    # 5. 沿最后一个维度求平均值完成求和降维归约 [B, H, M, K, BLOCK_M] -> [B, H, M, K]
    # 为了保证公平对撞，强制将其转为 FP32 格式输出
    out_4d = corrected_weights.mean(dim=-1).float()

    return out_4d


def analyze_tensor_error(pred, ref, tensor_name="Output", threshold=1e-4):
    """
    高阶数值误差诊断函数
    """
    pred_f32 = pred.float()
    ref_f32 = ref.float()

    abs_diff = (pred_f32 - ref_f32).abs()
    max_abs_err = abs_diff.max().item()
    mean_abs_err = abs_diff.mean().item()
    mse_err = ((pred_f32 - ref_f32) ** 2).mean().item()
    cosine_sim = torch.nn.functional.cosine_similarity(
        pred_f32.flatten(), ref_f32.flatten(), dim=0
    ).item()

    print(f"\n====== 🎯 {tensor_name} 精度对撞分析 ======")
    print(f"最大绝对误差 (Max Abs Error):  {max_abs_err:.8f}")
    print(f"均方误差     (MSE Error):      {mse_err:.10f}")
    print(f"余弦相似度   (Cosine Sim):     {cosine_sim:.8f} (1.0 为完美)")

    if max_abs_err < threshold:
        print(f"✅ 判定: 结果在数学上【完全等价】！")
    else:
        print(f"❌ 警告: 存在超过 {threshold} 的误差！")
