# pyright: reportInvalidTypeForm=false
"""TileLang fused Q/K RMSNorm, adjacent-pair RoPE, and head-major layout."""

from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from ..qk_norm_rope import prepare_inputs


@lru_cache(maxsize=64)
@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--fmad=false"]},
)
def _compile(
    heads,
    head_dim,
    norm_width,
    block_pairs,
    block_tokens,
    threads,
    groups_first,
    across_heads,
    round_before_weight,
    q_eps,
    k_eps,
    input_dtype,
    weight_dtype,
    cos_dtype,
    sin_dtype,
    freq_width,
    cos_strides,
    sin_strides,
):
    batch = T.dynamic("batch", "int32")
    length = T.dynamic("length", "int32")
    video_length = T.dynamic("video_length", "int32")
    input_shape = (batch, length, heads * head_dim)
    output_shape = (batch, heads, length, head_dim)
    freq_shape = (video_length, freq_width)
    compact_freq = freq_width == head_dim // 2
    groups = batch if across_heads else batch * heads
    token_blocks = T.ceildiv(length, block_tokens)
    grid_x = groups if groups_first else token_blocks
    grid_y = token_blocks if groups_first else groups
    fragment_shape = (block_tokens, block_pairs)

    @T.prim_func
    def main(
        Q: T.Tensor(input_shape, input_dtype),
        K: T.Tensor(input_shape, input_dtype),
        QWeight: T.Tensor((norm_width,), weight_dtype),
        KWeight: T.Tensor((norm_width,), weight_dtype),
        Cos: T.StridedTensor(freq_shape, cos_strides, cos_dtype),
        Sin: T.StridedTensor(freq_shape, sin_strides, sin_dtype),
        QOut: T.Tensor(output_shape, input_dtype),
        KOut: T.Tensor(output_shape, input_dtype),
    ):
        with T.Kernel(grid_x, grid_y, 2, threads=threads) as (bx, by, kind):
            even = T.alloc_fragment(fragment_shape, T.float32)
            odd = T.alloc_fragment(fragment_shape, T.float32)
            squares = T.alloc_fragment(fragment_shape, T.float32)
            inverse_std = T.alloc_fragment((block_tokens,), T.float32)
            rotated_even = T.alloc_fragment(fragment_shape, T.float32)
            rotated_odd = T.alloc_fragment(fragment_shape, T.float32)

            token_block = by if groups_first else bx
            group = bx if groups_first else by
            sample = group if across_heads else group // heads
            group_start = 0 if across_heads else (group % heads) * head_dim
            eps = T.if_then_else(kind == 0, q_eps, k_eps)

            for t, p in T.Parallel(block_tokens, block_pairs):
                row = token_block * block_tokens + t
                col = group_start + 2 * p
                valid = row < length and 2 * p < norm_width
                even[t, p] = T.if_then_else(
                    valid,
                    T.cast(
                        T.if_then_else(
                            kind == 0, Q[sample, row, col], K[sample, row, col]
                        ),
                        T.float32,
                    ),
                    T.float32(0),
                )
                odd[t, p] = T.if_then_else(
                    valid,
                    T.cast(
                        T.if_then_else(
                            kind == 0,
                            Q[sample, row, col + 1],
                            K[sample, row, col + 1],
                        ),
                        T.float32,
                    ),
                    T.float32(0),
                )
                squares[t, p] = even[t, p] * even[t, p] + odd[t, p] * odd[t, p]
            T.reduce_sum(squares, inverse_std, dim=1)
            for t in T.Parallel(block_tokens):
                inverse_std[t] = 1.0 / T.sqrt(inverse_std[t] / norm_width + eps)

            for t, p in T.Parallel(block_tokens, block_pairs):
                row = token_block * block_tokens + t
                if row < length and 2 * p < norm_width:
                    e_norm = even[t, p] * inverse_std[t]
                    o_norm = odd[t, p] * inverse_std[t]
                    e = (
                        T.cast(T.cast(e_norm, input_dtype), T.float32)
                        if round_before_weight
                        else e_norm
                    )
                    o = (
                        T.cast(T.cast(o_norm, input_dtype), T.float32)
                        if round_before_weight
                        else o_norm
                    )

                    w_even = T.cast(
                        T.if_then_else(kind == 0, QWeight[2 * p], KWeight[2 * p]),
                        T.float32,
                    )
                    w_odd = T.cast(
                        T.if_then_else(
                            kind == 0, QWeight[2 * p + 1], KWeight[2 * p + 1]
                        ),
                        T.float32,
                    )
                    e_model = T.cast(T.cast(e * w_even, input_dtype), T.float32)
                    o_model = T.cast(T.cast(o * w_odd, input_dtype), T.float32)
                    pair = p % (head_dim // 2)

                    if row < video_length:
                        if compact_freq:
                            cos_even = T.cast(Cos[row, pair], T.float32)
                            sin_even = T.cast(Sin[row, pair], T.float32)
                            cos_odd = cos_even
                            sin_odd = sin_even
                        else:
                            cos_even = T.cast(Cos[row, 2 * pair], T.float32)
                            sin_odd = T.cast(Sin[row, 2 * pair + 1], T.float32)
                            if across_heads:
                                cos_odd = cos_even
                                sin_even = sin_odd
                            else:
                                cos_odd = T.cast(Cos[row, 2 * pair + 1], T.float32)
                                sin_even = T.cast(Sin[row, 2 * pair], T.float32)
                        rotated_even[t, p] = e_model * cos_even - o_model * sin_even
                        rotated_odd[t, p] = o_model * cos_odd + e_model * sin_odd
                    else:
                        rotated_even[t, p] = e_model
                        rotated_odd[t, p] = o_model

            for t, p in T.Parallel(block_tokens, block_pairs):
                row = token_block * block_tokens + t
                col = group_start + 2 * p
                head = col // head_dim
                lane = col % head_dim
                if row < length and 2 * p < norm_width:
                    e = T.cast(rotated_even[t, p], input_dtype)
                    o = T.cast(rotated_odd[t, p], input_dtype)
                    if kind == 0:
                        QOut[sample, head, row, lane] = e
                        QOut[sample, head, row, lane + 1] = o
                    else:
                        KOut[sample, head, row, lane] = e
                        KOut[sample, head, row, lane + 1] = o

    return main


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
    query = query.view(batch * length, -1).view(query.shape)
    key = key.view(batch * length, -1).view(key.shape)
    query_out = torch.empty(
        (batch, heads, length, head_dim), device=query.device, dtype=query.dtype
    )
    key_out = torch.empty_like(query_out)

    block_tokens = 1 if across_heads else 8
    token_blocks = (length + block_tokens - 1) // block_tokens
    dtypes = tuple(
        str(tensor.dtype).split(".")[-1] for tensor in (query, query_weight, cos, sin)
    )
    block_pairs = 1 << (norm_width // 2 - 1).bit_length()
    kernel = _compile(
        heads,
        head_dim,
        norm_width,
        block_pairs,
        block_tokens,
        256 if across_heads else 128,
        not across_heads and token_blocks <= 65535,
        across_heads,
        round_before_weight,
        query_eps,
        key_eps,
        *dtypes,
        cos.shape[1],
        cos.stride(),
        sin.stride(),
    )
    kernel(query, key, query_weight, key_weight, cos, sin, query_out, key_out)
    return query_out, key_out
