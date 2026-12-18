"""Independent PARK fused routing: BF16 inputs, FP32 logits/softmax."""

import torch
from .triton_kernel.park_kernels import (
    fused_first_order_row_mass_full_k,
    fused_first_order_row_mass,
)

PARK_ROUTER_BACKENDS = (
    "auto",
    "triton_full_k",
    "triton_two_stage",
    "tilelang_full_k",
    "tilelang_two_stage",
)


def resolve_park_router_backend(backend, key_clusters):
    if backend not in PARK_ROUTER_BACKENDS:
        raise ValueError(f"PARK router_backend must be one of {PARK_ROUTER_BACKENDS}")
    if backend == "auto":
        return "triton_full_k" if key_clusters <= 1024 else "tilelang_two_stage"
    if backend.endswith("full_k") and key_clusters > 1024:
        raise ValueError(
            "PARK full-K requires KC<=1024; use auto or tilelang_two_stage"
        )
    if backend == "triton_two_stage" and key_clusters > 1024:
        raise ValueError("PARK Triton two-stage currently requires KC<=1024")
    return backend


def fused_park_row_mass(query, query_sizes, centroids, key_sizes, *, backend="auto"):
    """BF16 [BH,N,D] inputs -> normalized FP32 [BH,Qc,Kc] mass."""
    if query.dtype != torch.bfloat16 or centroids.dtype != torch.bfloat16:
        raise ValueError("PARK fused routing requires BF16 Q and key centroids")
    bh, n, d = query.shape
    qc, kc = query_sizes.shape[-1], centroids.shape[-2]
    selected = resolve_park_router_backend(backend, kc)
    if selected == "triton_full_k":
        return fused_first_order_row_mass_full_k(
            query,
            query_sizes.reshape(bh, qc),
            centroids,
            key_sizes.reshape(bh, kc),
            block_m=32,
            block_d=32,
            num_stages=2,
        )
    if selected == "triton_two_stage":
        return fused_first_order_row_mass(
            query,
            query_sizes.reshape(bh, qc),
            centroids,
            key_sizes.reshape(bh, kc),
            block_m=32,
            block_n=64,
            num_stages=2,
        )
    from .tilelang_kernel.park_router import (
        tilelang_two_pass_row_mass,
        tilelang_full_k_row_mass,
    )

    args = (
        query.reshape(1, bh, n, d),
        query_sizes.reshape(1, bh, qc),
        centroids.reshape(1, bh, kc, d),
        key_sizes.reshape(1, bh, kc),
    )
    if selected == "tilelang_full_k":
        return tilelang_full_k_row_mass(
            *args, block_m=16, block_d=32, num_stages=2, threads=256
        ).reshape(bh, qc, kc)
    return tilelang_two_pass_row_mass(
        *args,
        block_m=32,
        block_n=64,
        num_stages=2,
        threads=128,
    ).reshape(bh, qc, kc)
