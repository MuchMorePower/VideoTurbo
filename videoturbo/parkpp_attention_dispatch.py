"""PARK++ exact sparse dispatch, text handling and value-centroid merge."""

from functools import lru_cache, partial, wraps
import math
from weakref import WeakSet

import torch
from flash_attn import flash_attn_func

from .attn_kernel.fixed_q_variable_kv import FixedQueryVariableKVAttentionPlan
from .attn_kernel.park_value_centroid_compensation import (
    park_value_centroid_compensated_attention,
)

_native_index_plans = WeakSet()


@lru_cache(maxsize=4)
def _shared_kernel_plan(device, dtype, dim, backend, plan_backend, stream):
    # A plan per CUDA stream bounds memory across all layers. No per-layer
    # expanded index buffers are retained; masks are rebuilt every invocation.
    plan = FixedQueryVariableKVAttentionPlan(
        backend=backend,
        dtype=dtype,
        head_dim=dim,
        plan_backend=plan_backend,
        fixed_index_workspace=True,
    )
    if plan.native is not None:
        _native_index_plans.add(plan.native)
    return plan


def release_parkpp_index_workspaces(device):
    """Return this device’s index buffers to the PyTorch allocator."""
    for plan in tuple(_native_index_plans):
        if plan.index_workspace is not None and plan.index_workspace.device == device:
            # The dispatch cache scopes allocation and kernel use to one
            # stream, so the allocator can recycle storage without a sync.
            plan.release_index_workspace()


def install_parkpp_vae_index_release(vae):
    """Release sparse indices at decode, preserving the VAE offload hook."""
    if getattr(vae, "_parkpp_index_release_installed", False):
        return
    original_decode = vae.decode

    @wraps(original_decode)
    def decode(z, *args, **kwargs):
        release_parkpp_index_workspaces(z.device)
        return original_decode(z, *args, **kwargs)

    vae.decode = decode
    vae._parkpp_index_release_installed = True


def install_parkpp_offload_cache_reuse(pipe):
    """Keep Wan model CPU offload while retaining the CUDA allocator cache."""
    from accelerate.hooks import CpuOffload
    from accelerate.utils import send_to_device

    user_hooks = tuple(pipe._all_hooks)
    if not user_hooks or any(
        not isinstance(hook.hook, CpuOffload) for hook in user_hooks
    ):
        raise RuntimeError("PARK++ requires Accelerate model CPU offload hooks")

    def pre_forward(hook, module, *args, **kwargs):
        # Match Accelerate's CpuOffload order without clearing freed CUDA blocks.
        if hook.prev_module_hook is not None:
            hook.prev_module_hook.offload()
        module.to(hook.execution_device)
        return (
            send_to_device(args, hook.execution_device),
            send_to_device(kwargs, hook.execution_device),
        )

    for user_hook in user_hooks:
        hook = user_hook.hook
        hook.pre_forward = partial(pre_forward, hook)

    def finish_video():
        # Diffusers normally rebuilds these same hooks and clears the cache.
        # Offloading through the original hooks preserves their device chain.
        for component in pipe.components.values():
            reset = getattr(component, "_reset_stateful_cache", None)
            if reset is not None:
                reset()
        for user_hook in user_hooks:
            user_hook.offload()

    pipe.maybe_free_model_hooks = finish_video


def _dense(q, k, v):
    out, lse, _ = flash_attn_func(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=0.0,
        causal=False,
        return_attn_probs=True,
    )
    return out.transpose(1, 2).contiguous(), lse / math.log(2.0)


def _merge_parts(o1, l1, o2, l2):
    maximum = torch.maximum(l1, l2)
    w1 = torch.exp2(l1 - maximum)
    w2 = torch.exp2(l2 - maximum)
    denominator = w1 + w2
    out = (o1.float() * w1[..., None] + o2.float() * w2[..., None]) / denominator[
        ..., None
    ]
    return out.to(o1.dtype), maximum + denominator.log2()


def _bsa(q, k, v, mask):
    from block_sparse_attn import block_sparse_attn_func

    _, h, n, d = q.shape
    cu = torch.tensor([0, n], device=q.device, dtype=torch.int32)
    head_mask = torch.ones(h, device=q.device, dtype=torch.int32)
    out, lse, _ = block_sparse_attn_func(
        q[0].transpose(0, 1).contiguous(),
        k[0].transpose(0, 1).contiguous(),
        v[0].transpose(0, 1).contiguous(),
        cu,
        cu,
        head_mask,
        None,
        mask.contiguous(),
        n,
        n,
        p_dropout=0.0,
        deterministic=True,
        return_attn_probs=True,
    )
    out = out.transpose(0, 1)[None].contiguous()
    lse = lse.reshape(1, h, -1)[..., :n].contiguous() / math.log(2.0)
    return out, lse


@torch.no_grad()
def parkpp_attention(
    q,
    k,
    v,
    mask,
    q_sizes,
    k_sizes,
    *,
    q_tile=128,
    backend="cuda",
    plan_backend="optimized",
    compensate=False,
    video_length=None,
    prompt_length=0,
    tile_plan_cache=None,
):
    if q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("PARK++ currently requires equal Q/K/V shapes, B=1")
    b, h, full_n, d = q.shape
    n = full_n if video_length is None else video_length
    qr = (n + q_tile - 1) // q_tile
    kr = k_sizes.shape[-1] if video_length is None else k_sizes.shape[-1] - 2
    qv, kv, vv = [x[:, :, :n].contiguous() for x in (q, k, v)]
    video_mask = mask[..., :qr, :kr].contiguous()
    video_ks = k_sizes[..., :kr].contiguous()
    need_lse = compensate or video_length is not None

    if backend in ("cuda", "flashinfer", "triton", "tilelang"):
        stream = torch.cuda.current_stream(q.device).cuda_stream
        plan = _shared_kernel_plan(q.device, q.dtype, d, backend, plan_backend, stream)
        try:
            plan.plan(video_mask[0], video_ks[0], n, q_tile)
            result = plan.run(qv[0], kv[0], vv[0], return_lse=need_lse)
        finally:
            if plan.native is not None:
                # Release the active prefix. The next layer on this stream
                # writes its indices directly into the shared workspace.
                plan.native.indices = None
        if need_lse:
            out, lse = result
            out, lse = out[None], lse[None]
        else:
            out, lse = result[None], None
    elif backend == "bsa":
        out, lse = _bsa(qv, kv, vv, video_mask)
    else:
        raise ValueError(f"Unknown PARK++ backend: {backend}")

    if video_length is not None:
        # Preserve PARK's two text groups exactly: valid prompt sees video and
        # prompt; padded text sees only padded text. Never approximate text.
        text_end = n + prompt_length
        if prompt_length:
            text_out, text_lse = _dense(
                qv,
                k[:, :, n:text_end],
                v[:, :, n:text_end],
            )
            out, lse = _merge_parts(out, lse, text_out, text_lse)
        parts, lse_parts = [out], [lse]
        if prompt_length:
            text_out, text_lse = _dense(
                q[:, :, n:text_end],
                k[:, :, :text_end],
                v[:, :, :text_end],
            )
            parts.append(text_out)
            lse_parts.append(text_lse)
        if text_end < full_n:
            text_out, text_lse = _dense(
                q[:, :, text_end:],
                k[:, :, text_end:],
                v[:, :, text_end:],
            )
            parts.append(text_out)
            lse_parts.append(text_lse)
        out = torch.cat(parts, dim=2).contiguous()
        lse = torch.cat(lse_parts, dim=2).contiguous()

    if not compensate:
        return out
    return park_value_centroid_compensated_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        mask,
        q_sizes,
        k_sizes,
        video_length=video_length,
        tile_plan_cache=tile_plan_cache,
        tile_plan_layout=(video_length, prompt_length, q_tile),
        sparse_result=(
            out.reshape(h, full_n, d).contiguous(),
            lse.reshape(h, full_n).contiguous(),
        ),
    )
