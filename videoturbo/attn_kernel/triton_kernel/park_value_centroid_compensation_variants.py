"""Experimental value-centroid execution variants; production baseline is unchanged.

Direction 1: one independent program per query tile, with the same softmax math.
Direction 2: configurable BLOCK_M/BLOCK_N/warps/stages on the baseline schedule.
The two controls are orthogonal; select a combination only after benchmarking.
"""

from dataclasses import dataclass
import time
import torch
import triton
import triton.language as tl
from .park_value_centroid_compensation import _fused_qc_kernel_opt as _reference_kernel


@triton.jit
def _value_centroid_tiled_kernel(
    Q,
    K_centroids,
    V_centroids,
    block_mask_map,
    block_col_sz,
    O_flash,
    LSE_flash,
    QC_INDPTR,
    TILE_INFO,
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
    tile_id = tl.program_id(0)
    bh_idx = tl.load(TILE_INFO + tile_id * 4)
    qc_idx = tl.load(TILE_INFO + tile_id * 4 + 1)
    m_start = tl.load(TILE_INFO + tile_id * 4 + 2)
    end_s = tl.load(TILE_INFO + tile_id * 4 + 3)
    batch_idx = bh_idx // H
    head_idx = bh_idx % H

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
        weights = tl.load(size_base + n_offsets * stride_szn, mask=n_mask, other=0.0)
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

    tl.store(LSE_final + bh_idx * S + m_offsets, m_i + tl.math.log(l_i), mask=m_mask)
    tl.store(
        Out + bh_idx * stride_qh + m_offsets[:, None] * stride_qs + offs_d[None, :],
        out_final.to(Out.dtype.element_ty),
        mask=m_mask[:, None],
    )


@dataclass(frozen=True)
class MergeConfig:
    schedule: str = "cluster"
    block_m: int = 128
    block_n: int = 64
    num_warps: int = 4
    num_stages: int = 2


# Shared tiled implementation, with explicit workload-specific block presets.
# "common" conservatively preserves the reference block dimensions.
COMBINED_CANDIDATES = {
    "common": MergeConfig(schedule="tile", block_m=128, block_n=64),
    "wan": MergeConfig(schedule="tile", block_m=128, block_n=32),
    "hyvideo": MergeConfig(schedule="tile", block_m=64, block_n=64),
}


def get_combined_candidate(name="common"):
    """Return an explicit candidate; no model detection or automatic tuning."""
    try:
        return COMBINED_CANDIDATES[name]
    except KeyError:
        raise ValueError(
            f"Unknown candidate {name!r}; choose {tuple(COMBINED_CANDIDATES)}"
        ) from None


@dataclass
class QueryTilePlan:
    tiles: torch.Tensor
    block_m: int
    query_shape: tuple
    metadata: dict


def build_query_tile_plan(query_sizes, block_m=128):
    """Build reusable cluster-aligned tile metadata with tensor operations.

    Rebuild when the query layout changes. A scalar size read is required for
    allocation; individual tiles are constructed in parallel on the input device.
    Planner timing excludes earlier queued GPU work and includes synchronization.
    """
    if block_m not in (32, 64, 128):
        raise ValueError("Unsupported block size")
    if query_sizes.is_cuda:
        torch.cuda.synchronize(query_sizes.device)
    t = time.perf_counter()
    sizes = query_sizes.detach().to(dtype=torch.int64)
    lengths = sizes.to("cpu").reshape(-1).tolist()
    if any(n < 0 for n in lengths):
        raise ValueError("Negative query cluster size")
    counts = ((sizes + block_m - 1) // block_m).reshape(-1)
    total = int(counts.sum().item())
    ids = torch.repeat_interleave(
        torch.arange(counts.numel(), device=sizes.device, dtype=torch.int64),
        counts,
        output_size=total,
    )
    offsets = (
        torch.arange(total, device=sizes.device) - (counts.cumsum(0) - counts)[ids]
    )
    ends = sizes.cumsum(-1)
    starts = ends - sizes
    groups = sizes.shape[-1]
    data = (
        torch.stack(
            [
                ids // groups,
                ids % groups,
                starts.reshape(-1)[ids] + offsets * block_m,
                ends.reshape(-1)[ids],
            ],
            dim=-1,
        )
        .to(torch.int32)
        .contiguous()
    )
    if query_sizes.is_cuda:
        torch.cuda.synchronize(query_sizes.device)
    count = sum(lengths)
    return QueryTilePlan(
        data,
        block_m,
        tuple(query_sizes.shape),
        {
            "build_wall_ms": (time.perf_counter() - t) * 1000,
            "programs": total,
            "metadata_bytes": data.numel() * data.element_size(),
            "max_cluster_size": max(lengths, default=0),
            "mean_cluster_size": count / max(len(lengths), 1),
            "padded_query_slots": total * block_m - count,
        },
    )


def launch_value_centroid_merge(arguments, config=MergeConfig(), tile_plan=None):
    """Launch a variant with the same arguments as the reference Triton kernel.

    Only execution scheduling and block parameters change. Caller owns output
    buffers and ensures that a reused tile plan matches the current query sizes.
    """
    if config.block_m not in (32, 64, 128) or config.block_n not in (32, 64, 128):
        raise ValueError("Unsupported block configuration")
    kw = dict(arguments)
    kw.update(
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    if config.schedule == "cluster":
        return _reference_kernel[
            (arguments["QC_INDPTR"].shape[-1] - 1, arguments["B"] * arguments["H"])
        ](**kw)
    if config.schedule != "tile":
        raise ValueError("schedule must be cluster or tile")
    if tile_plan is None or tile_plan.block_m != config.block_m:
        raise ValueError("Matching QueryTilePlan is required")
    if not tile_plan.tiles.is_cuda or tile_plan.tiles.device != arguments["Q"].device:
        raise ValueError("Tile plan device does not match Q")
    kw["TILE_INFO"] = tile_plan.tiles
    return _value_centroid_tiled_kernel[(tile_plan.tiles.shape[0],)](**kw)


def launch_combined_value_centroid_merge(arguments, tile_plan, candidate="common"):
    """Launch the shared tiled kernel with a saved block configuration.

    Build the plan with get_combined_candidate(candidate).block_m; rebuild on
    query cluster size/order changes. Mask True denotes exact sparse blocks
    excluded from centroid correction.
    """
    return launch_value_centroid_merge(
        arguments, config=get_combined_candidate(candidate), tile_plan=tile_plan
    )
