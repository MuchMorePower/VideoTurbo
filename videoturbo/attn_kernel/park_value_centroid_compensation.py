"""Current-step value-centroid compensation for grouped sparse attention."""

import torch
import torch.nn.functional as F

from ..park_kmeans_utils import scatter_mean_fused
from .triton_kernel.park_value_centroid_compensation import (
    sparse_attention_with_park_value_centroid_compensation,
)
from .triton_kernel.park_value_centroid_compensation_variants import (
    build_query_tile_plan,
)


def park_value_centroid_compensated_attention(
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
    sparse_result=None,
):
    """Use an existing sparse mask and the independent centroid merge kernel.

    sparse_result optionally supplies precomputed [BH,N,D] output and base-2
    [BH,N] LSE; this skips the internal exact attention call.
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
    return sparse_attention_with_park_value_centroid_compensation(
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
        sparse_result=sparse_result,
    )
