"""Current-step value-centroid compensation for grouped sparse attention."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

from ..kmeans_utils import scatter_mean_fused
from .triton_kernel.value_centroid_compensation import (
    merge_value_centroid_attention,
    sparse_attention_with_value_centroid_compensation,
)
from .triton_kernel.value_centroid_compensation_variants import build_query_tile_plan


def value_centroid_compensated_attention(
    query,
    key,
    value,
    sparse_mask,
    query_sizes,
    key_sizes,
    *,
    video_length=None,
    tile_plan_cache=None,
    tile_plan_layout=(),
):
    """Use an existing sparse mask and the independent centroid merge kernel.

    Inputs are in contiguous cluster order. Hunyuan appends two text groups;
    these remain governed by the exact mask and are excluded from approximation.
    tile_plan_cache belongs to one immutable query-clustering layout; replace
    it when clustering changes. tile_plan_layout identifies text group lengths.
    Only the tile schedule is cached; K/V means remain current-call temporaries.
    Centroids are local temporaries for the current call/CFG branch, never
    read from or written into the caller's routing/clustering caches.
    """
    if video_length is None:
        centroid_key, centroid_value, sizes = key, value, key_sizes
    else:
        centroid_key = key[:, :, :video_length].contiguous()
        centroid_value = value[:, :, :video_length].contiguous()
        sizes = key_sizes[..., :-2]
    k_centroids = scatter_mean_fused(centroid_key, sizes).contiguous()
    v_centroids = scatter_mean_fused(centroid_value, sizes).contiguous()
    centroid_mask = sparse_mask | (key_sizes[..., None, :] <= 0)
    if video_length is not None:
        k_centroids = F.pad(k_centroids, (0, 0, 0, 2))
        v_centroids = F.pad(v_centroids, (0, 0, 0, 2))
        centroid_mask = centroid_mask.clone()
        centroid_mask[..., -2:] = True
        centroid_mask[..., -2:, :] = True
    plan_key = (
        str(query.device),
        tuple(query.shape),
        tuple(query_sizes.shape),
        video_length,
        tuple(tile_plan_layout),
        64,
    )
    tile_plan = None if tile_plan_cache is None else tile_plan_cache.get(plan_key)
    if tile_plan is None:
        tile_plan = build_query_tile_plan(query_sizes, block_m=64)
        if tile_plan_cache is not None:
            # Bound layouts retained if a caller varies text grouping.
            if len(tile_plan_cache) >= 4:
                tile_plan_cache.pop(next(iter(tile_plan_cache)))
            tile_plan_cache[plan_key] = tile_plan
    return sparse_attention_with_value_centroid_compensation(
        query,
        key,
        value,
        k_centroids,
        v_centroids,
        sparse_mask,
        query_sizes,
        key_sizes,
        is_cpu=False,
        centroid_mask=centroid_mask.contiguous(),
        tile_plan=tile_plan,
    )


@lru_cache(maxsize=8)
def _gsrs_fixed_block_layout(device, batch, heads, length, block_size):
    starts = torch.arange(0, length, block_size, device=device, dtype=torch.int32)
    sizes = (length - starts).clamp(max=block_size)
    sizes = sizes.expand(batch, heads, -1).contiguous()
    return sizes, build_query_tile_plan(sizes, block_m=64)


def gsrs_value_centroid_compensation(
    query,
    key,
    value,
    sparse_output,
    sparse_lse,
    compute_mask,
    *,
    block_size,
    valid_length=None,
    video_length=None,
):
    """Reuse GSRS's exact output/LSE and approximate only omitted fixed blocks."""
    batch, heads, length, dim = query.shape
    if batch != 1 or sparse_lse.shape != (heads, length):
        raise ValueError("GSRS centroid merge expects batch 1 and LSE [H, L]")
    if valid_length is None:
        valid_length = length
    if not 0 < valid_length <= length:
        raise ValueError("Invalid GSRS valid prefix length")

    sizes, tile_plan = _gsrs_fixed_block_layout(
        query.device, batch, heads, valid_length, block_size
    )
    blocks = sizes.shape[-1]
    centroid_mask = compute_mask[..., :blocks, :blocks].contiguous()
    if video_length is not None and video_length < valid_length:
        # Keep text and the block crossing the video/text boundary exact.
        text_start = video_length // block_size
        centroid_mask = centroid_mask.clone()
        centroid_mask[..., text_start:, :] = True
        centroid_mask[..., :, text_start:] = True

    query = query[:, :, :valid_length].contiguous()
    key = key[:, :, :valid_length]
    value = value[:, :, :valid_length]
    k_centroids = scatter_mean_fused(key, sizes)
    v_centroids = scatter_mean_fused(value, sizes)

    exact = sparse_output[:, :, :valid_length].reshape(heads, valid_length, dim)
    exact = exact.contiguous()
    # GSRS returns natural-log LSE; the shared merge expects FlashInfer's log2.
    lse_log2 = (sparse_lse[:, :valid_length] * math.log2(math.e)).contiguous()
    merged = merge_value_centroid_attention(
        query,
        exact,
        lse_log2,
        k_centroids,
        v_centroids,
        centroid_mask,
        sizes,
        sizes,
        tile_plan=tile_plan,
    )
    if valid_length == length:
        return merged

    restored = sparse_output.clone()
    restored[:, :, :valid_length] = merged
    return restored
