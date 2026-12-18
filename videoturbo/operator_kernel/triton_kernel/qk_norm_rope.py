"""Fused Q/K RMSNorm, adjacent-pair RoPE and head-major layout."""

import torch
import triton
import triton.language as tl

from ..qk_norm_rope import prepare_inputs


@triton.jit
def _qk_norm_rope_kernel(
    Q,
    K,
    QWeight,
    KWeight,
    Cos,
    Sin,
    QOut,
    KOut,
    VALID_TOKENS: tl.constexpr,
    LENGTH: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NORM_WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    COS_ROW: tl.constexpr,
    COS_COL: tl.constexpr,
    SIN_ROW: tl.constexpr,
    SIN_COL: tl.constexpr,
    COMPACT_FREQS: tl.constexpr,
    ACROSS_HEADS: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr,
    GROUPS_FIRST: tl.constexpr,
):
    if GROUPS_FIRST:
        sample_group = tl.program_id(0)
        token_block = tl.program_id(1)
    else:
        sample_group = tl.program_id(1)
        token_block = tl.program_id(0)
    if ACROSS_HEADS:
        sample = sample_group
        group_start = 0
    else:
        sample = sample_group // HEADS
        group_start = (sample_group % HEADS) * HEAD_DIM

    is_key = tl.program_id(2) == 1
    x_ptr = tl.where(is_key, K, Q)
    weight_ptr = tl.where(is_key, KWeight, QWeight)
    out_ptr = tl.where(is_key, KOut, QOut)
    eps = tl.where(is_key, K_EPS, Q_EPS)

    token = token_block * BLOCK_T + tl.arange(0, BLOCK_T)
    channel = tl.arange(0, BLOCK_D)
    flat_channel = group_start + channel
    valid = (token[:, None] < LENGTH) & (channel[None, :] < NORM_WIDTH)
    input_row = (sample.to(tl.int64) * LENGTH + token) * (HEADS * HEAD_DIM)
    values = tl.load(
        x_ptr + input_row[:, None] + flat_channel[None, :],
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    weight = tl.load(
        weight_ptr + channel,
        mask=channel < NORM_WIDTH,
        other=0.0,
    ).to(tl.float32)

    variance = tl.sum(values * values, axis=1) / NORM_WIDTH
    normalized = values * (1.0 / tl.sqrt(variance + eps))[:, None]
    if ROUND_BEFORE_WEIGHT:
        normalized = normalized.to(Q.type.element_ty).to(tl.float32)
    normalized = (normalized * weight[None, :]).to(Q.type.element_ty)
    even, odd = tl.split(tl.reshape(normalized, (BLOCK_T, BLOCK_D // 2, 2)))
    even = even.to(tl.float32)
    odd = odd.to(tl.float32)

    pair = tl.arange(0, BLOCK_D // 2) % (HEAD_DIM // 2)
    rotate = token < VALID_TOKENS
    freq_mask = rotate[:, None] & (
        tl.arange(0, BLOCK_D // 2)[None, :] < NORM_WIDTH // 2
    )
    if COMPACT_FREQS:
        cos_even = tl.load(
            Cos + token[:, None] * COS_ROW + pair[None, :] * COS_COL,
            mask=freq_mask,
            other=1.0,
        ).to(tl.float32)
        sin_even = tl.load(
            Sin + token[:, None] * SIN_ROW + pair[None, :] * SIN_COL,
            mask=freq_mask,
            other=0.0,
        ).to(tl.float32)
        cos_odd = cos_even
        sin_odd = sin_even
    else:
        cos_off = token[:, None] * COS_ROW + (2 * pair[None, :]) * COS_COL
        sin_off = token[:, None] * SIN_ROW + (2 * pair[None, :]) * SIN_COL
        cos_even = tl.load(Cos + cos_off, mask=freq_mask, other=1.0).to(tl.float32)
        sin_odd = tl.load(
            Sin + sin_off + SIN_COL,
            mask=freq_mask,
            other=0.0,
        ).to(tl.float32)
        if ACROSS_HEADS:
            # Wan also accepts Diffusers' expanded per-channel frequency table.
            cos_odd = cos_even
            sin_even = sin_odd
        else:
            cos_odd = tl.load(
                Cos + cos_off + COS_COL,
                mask=freq_mask,
                other=1.0,
            ).to(tl.float32)
            sin_even = tl.load(Sin + sin_off, mask=freq_mask, other=0.0).to(tl.float32)

    rotated_even = tl.where(rotate[:, None], even * cos_even - odd * sin_even, even)
    rotated_odd = tl.where(rotate[:, None], odd * cos_odd + even * sin_odd, odd)
    result = tl.reshape(tl.join(rotated_even, rotated_odd), (BLOCK_T, BLOCK_D))

    head = flat_channel // HEAD_DIM
    lane = flat_channel % HEAD_DIM
    output_base = (sample.to(tl.int64) * HEADS + head) * LENGTH * HEAD_DIM
    tl.store(
        out_ptr + output_base[None, :] + token[:, None] * HEAD_DIM + lane[None, :],
        result.to(Q.type.element_ty),
        mask=valid,
    )


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    rotary: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    heads: int,
    query_eps: float,
    key_eps: float,
    across_heads: bool,
    text_length: int = 0,
    round_before_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous [B,H,L,D] Q/K from contiguous projected [B,L,H*D]."""
    cos, sin, head_dim, norm_width = prepare_inputs(
        query,
        key,
        query_weight,
        key_weight,
        rotary,
        heads=heads,
        query_eps=query_eps,
        key_eps=key_eps,
        across_heads=across_heads,
        text_length=text_length,
        round_before_weight=round_before_weight,
    )
    batch, length, _ = query.shape
    valid_tokens = length - text_length
    out_shape = (batch, heads, length, head_dim)
    query_out = torch.empty(out_shape, device=query.device, dtype=query.dtype)
    key_out = torch.empty_like(query_out)

    block_t = 1 if across_heads else 8
    groups = 1 if across_heads else heads
    token_blocks = triton.cdiv(length, block_t)
    # Adjacent head groups reuse the same frequency rows and input cache lines.
    groups_first = not across_heads and token_blocks <= 65535
    grid = (
        (batch * groups, token_blocks, 2)
        if groups_first
        else (token_blocks, batch * groups, 2)
    )
    _qk_norm_rope_kernel[grid](
        query,
        key,
        query_weight,
        key_weight,
        cos,
        sin,
        query_out,
        key_out,
        valid_tokens,
        length,
        heads,
        head_dim,
        norm_width,
        triton.next_power_of_2(norm_width),
        block_t,
        query_eps,
        key_eps,
        *cos.stride(),
        *sin.stride(),
        cos.shape[1] == head_dim // 2,
        across_heads,
        round_before_weight,
        groups_first,
        num_warps=8 if across_heads else 4,
        enable_fp_fusion=False,
    )
    return query_out, key_out
