"""VideoTurbo KMeans assignment with precomputed FP32 centroid norms."""

import torch
import triton
import triton.language as tl
from .euclidean_kmeans import squared_norms


@triton.jit
def videoturbo_kernel_csq(
    x_ptr,
    c_ptr,
    x_sq_ptr,
    c_sq_ptr,
    out_ptr,
    B: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    stride_x_b: tl.constexpr,
    stride_x_n: tl.constexpr,
    stride_x_d: tl.constexpr,
    stride_c_b: tl.constexpr,
    stride_c_k: tl.constexpr,
    stride_c_d: tl.constexpr,
    stride_xsq_b: tl.constexpr,
    stride_xsq_n: tl.constexpr,
    stride_csq_b: tl.constexpr,
    stride_csq_k: tl.constexpr,
    stride_out_b: tl.constexpr,
    stride_out_n: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    n_start = pid_n * BLOCK_N
    n_offsets = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N
    offs_d = tl.arange(0, D)
    x_ptrs = (
        x_ptr
        + pid_b * stride_x_b
        + n_offsets[:, None] * stride_x_n
        + offs_d[None, :] * stride_x_d
    )
    x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0)
    xsq_ptrs = x_sq_ptr + pid_b * stride_xsq_b + n_offsets * stride_xsq_n
    x_sq_tile = tl.load(xsq_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    best_dist = tl.full((BLOCK_N,), 3.4e38, tl.float32)
    best_idx = tl.zeros((BLOCK_N,), tl.int32)
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        c_ptrs = (
            c_ptr
            + pid_b * stride_c_b
            + k_offsets[None, :] * stride_c_k
            + offs_d[:, None] * stride_c_d
        )
        c_tile = tl.load(c_ptrs, mask=k_mask[None, :], other=0.0)
        csq_ptrs = c_sq_ptr + pid_b * stride_csq_b + k_offsets * stride_csq_k
        cent_sq = tl.load(csq_ptrs, mask=k_mask, other=0.0).to(tl.float32)
        cross = tl.dot(x_tile, c_tile).to(tl.float32)
        dist = x_sq_tile[:, None] + cent_sq[None, :] - 2.0 * cross
        dist = tl.maximum(dist, 0.0)
        dist = tl.where(k_mask[None, :], dist, 3.4e38)
        curr_min = tl.min(dist, axis=1)
        curr_idx = tl.argmin(dist, axis=1)
        update = curr_min < best_dist
        best_dist = tl.where(update, curr_min, best_dist)
        best_idx = tl.where(update, k_start + curr_idx, best_idx)
    out_ptrs = out_ptr + pid_b * stride_out_b + n_offsets * stride_out_n
    tl.store(out_ptrs, best_idx, mask=n_mask)


def run_videoturbo_csq(x, c, x_sq, c_sq, out, cfg):
    (b, n, d) = x.shape
    grid = (triton.cdiv(n, cfg["BLOCK_N"]), b)
    videoturbo_kernel_csq[grid](
        x,
        c,
        x_sq,
        c_sq,
        out,
        b,
        n,
        c.shape[1],
        d,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        x_sq.stride(0),
        x_sq.stride(1),
        c_sq.stride(0),
        c_sq.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


def assign_precomputed(x, centroids, x_sq, c_sq, config):
    if x.ndim != 3 or centroids.ndim != 3:
        raise ValueError("expected [B,N,D] and [B,K,D]")
    if x.shape[0] != centroids.shape[0] or x.shape[2] != centroids.shape[2]:
        raise ValueError("incompatible centroid shape")
    d = x.shape[-1]
    if d != triton.next_power_of_2(d):
        raise ValueError("VideoTurbo KMeans requires a power-of-two feature dimension")
    if c_sq is None or c_sq.dtype != torch.float32:
        raise ValueError("pass precomputed FP32 centroid squared norms")
    out = torch.empty(x.shape[:2], device=x.device, dtype=torch.int64)
    return run_videoturbo_csq(x, centroids, x_sq, c_sq, out, config)


TUNED_CONFIGS = {
    "n115456_k1024_d128_bfloat16_b24": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n115456_k128_d128_bfloat16_b24": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n115456_k256_d128_bfloat16_b24": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n115456_k512_d128_bfloat16_b24": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n115456_k64_d128_bfloat16_b24": {
        "BLOCK_K": 64,
        "BLOCK_N": 256,
        "num_stages": 1,
        "num_warps": 4,
    },
    "n75600_k1024_d128_bfloat16_b12": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k1024_d128_bfloat16_b40": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k128_d128_bfloat16_b12": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k128_d128_bfloat16_b40": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k256_d128_bfloat16_b12": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k256_d128_bfloat16_b40": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k512_d128_bfloat16_b12": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k512_d128_bfloat16_b40": {
        "BLOCK_K": 32,
        "BLOCK_N": 128,
        "num_stages": 2,
        "num_warps": 4,
    },
    "n75600_k64_d128_bfloat16_b12": {
        "BLOCK_K": 64,
        "BLOCK_N": 256,
        "num_stages": 3,
        "num_warps": 4,
    },
    "n75600_k64_d128_bfloat16_b40": {
        "BLOCK_K": 64,
        "BLOCK_N": 256,
        "num_stages": 1,
        "num_warps": 4,
    },
}


def tuned_config(x, centers):
    """Use recorded A800 settings; unseen shapes use the common tile."""
    (b, n, d) = x.shape
    k = centers.shape[1]
    dtype = str(x.dtype).split(".")[-1]
    name = f"n{n}_k{k}_d{d}_{dtype}_b{b}"
    if name in TUNED_CONFIGS:
        return TUNED_CONFIGS[name]
    if n == 115200:
        name = f"n115456_k{k}_d{d}_{dtype}_b{b}"
        if name in TUNED_CONFIGS:
            return TUNED_CONFIGS[name]
    return {"BLOCK_N": 128, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2}


def assign_tuned(x, centers, x_sq, out=None):
    """Assign using cached tuning and precomputed FP32 centroid norms."""
    c_sq = squared_norms(centers.contiguous())
    if out is None:
        out = torch.empty(x.shape[:2], device=x.device, dtype=torch.int64)
    with torch.cuda.device(x.device):
        return run_videoturbo_csq(x, centers, x_sq, c_sq, out, tuned_config(x, centers))
