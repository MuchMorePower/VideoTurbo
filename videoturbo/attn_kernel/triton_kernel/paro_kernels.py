"""Head-wise FHW -> PARO QKV/LSE gather and output inverse scatter.

IDs: FHW=0, FWH=1, HWF=2, HFW=3, WHF=4, WFH=5. No index
matrix is materialized. The same head rules apply to every batch element.
All permutations happen AFTER RoPE. Optional trailing text/padding stays fixed.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _original_token(t, cls, F: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    if cls == 0:  # FHW
        f, h, w = t // (H * W), (t // W) % H, t % W
    elif cls == 1:  # FWH
        f, h, w = t // (W * H), t % H, (t // H) % W
    elif cls == 2:  # HWF
        f, h, w = t % F, t // (W * F), (t // F) % W
    elif cls == 3:  # HFW
        f, h, w = (t // W) % F, t // (F * W), t % W
    elif cls == 4:  # WHF
        f, h, w = t % F, (t // F) % H, t // (H * F)
    else:  # WFH
        f, h, w = (t // H) % F, t % H, t // (F * H)
    return f * H * W + h * W + w


@triton.jit
def _qkv_reorder(
    Q,
    K,
    V,
    QO,
    KO,
    VO,
    IDS,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    QS3: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    KS3: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    VS3: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1).to(tl.int64)
    b, head = bh // NH, bh % NH
    cls = tl.load(IDS + head)
    t, d = x // D, x % D
    src = _original_token(t, cls, F, H, W).to(tl.int64)
    if L != F * H * W:
        src = tl.where(t < F * H * W, src, t)
    valid = x < L * D
    qo = tl.load(Q + b * QS0 + head * QS1 + src * QS2 + d * QS3, valid, 0)
    ko = tl.load(K + b * KS0 + head * KS1 + src * KS2 + d * KS3, valid, 0)
    vo = tl.load(V + b * VS0 + head * VS1 + src * VS2 + d * VS3, valid, 0)
    out = bh * L * D + x
    tl.store(QO + out, qo, valid)
    tl.store(KO + out, ko, valid)
    tl.store(VO + out, vo, valid)


@triton.jit
def _output_inverse(
    X,
    OUT,
    IDS,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1).to(tl.int64)
    b, head = bh // NH, bh % NH
    cls = tl.load(IDS + head)
    t, d = x // D, x % D
    original = _original_token(t, cls, F, H, W).to(tl.int64)
    if L != F * H * W:
        original = tl.where(t < F * H * W, original, t)
    valid = x < L * D
    value = tl.load(X + b * S0 + head * S1 + t * S2 + d * S3, valid, 0)
    tl.store(OUT + bh * L * D + original * D + d, value, valid)


@triton.jit
def _lse_reorder(
    X,
    OUT,
    IDS,
    B: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    F: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1).to(tl.int64)
    b, head = bh // NH, bh % NH
    cls = tl.load(IDS + head)
    original = _original_token(t, cls, F, H, W).to(tl.int64)
    if L != F * H * W:
        original = tl.where(t < F * H * W, original, t)
    base = head * B * L + b * L
    value = tl.load(X + base + original, t < L, 0)
    tl.store(OUT + base + t, value, t < L)


def _validate(x, class_ids, frames, height, width, text_tokens=0):
    if x.ndim != 4 or not x.is_cuda:
        raise ValueError("Expected CUDA [B,heads,L,D] tensor")
    if (
        min(frames, height, width) <= 0
        or text_tokens < 0
        or x.shape[2] != frames * height * width + text_tokens
    ):
        raise ValueError(
            "PARO requires L == F*H*W + text_tokens with positive token-grid sizes"
        )
    if (
        class_ids.device != x.device
        or class_ids.numel() != x.shape[1]
        or not class_ids.is_contiguous()
        or class_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected contiguous integer CUDA class IDs, one per head")
    # IDs must be validated once when loading the profile; avoid a GPU sync per call.


def paro_reorder_qkv(
    query, key, value, class_ids, frames, height, width, text_tokens=0
):
    _validate(query, class_ids, frames, height, width, text_tokens)
    if any(
        x.shape != query.shape or x.device != query.device or x.dtype != query.dtype
        for x in (key, value)
    ):
        raise ValueError("Q/K/V shape, dtype and device must agree")
    shape = tuple(query.shape)
    outputs = [
        torch.empty(shape, device=query.device, dtype=query.dtype) for _ in range(3)
    ]
    b, heads, length, dim = shape
    _qkv_reorder[(triton.cdiv(length * dim, 1024), b * heads)](
        query,
        key,
        value,
        *outputs,
        class_ids,
        *query.stride(),
        *key.stride(),
        *value.stride(),
        heads,
        length,
        dim,
        frames,
        height,
        width,
        1024,
    )
    return tuple(outputs)


def paro_inverse_output(output, class_ids, frames, height, width, text_tokens=0):
    _validate(output, class_ids, frames, height, width, text_tokens)
    b, heads, length, dim = output.shape
    restored = torch.empty(
        tuple(output.shape), device=output.device, dtype=output.dtype
    )
    _output_inverse[(triton.cdiv(length * dim, 1024), b * heads)](
        output,
        restored,
        class_ids,
        *output.stride(),
        heads,
        length,
        dim,
        frames,
        height,
        width,
        1024,
    )
    return restored


def paro_reorder_lse(
    lse, class_ids, frames, height, width, batch_size=1, text_tokens=0
):
    """Reorder query-side cached LSE [heads, B*L], preserving its dtype."""
    length = frames * height * width + text_tokens
    if (
        min(frames, height, width, batch_size) <= 0
        or text_tokens < 0
        or lse.ndim != 2
        or not lse.is_cuda
        or lse.shape != (class_ids.numel(), batch_size * length)
        or class_ids.device != lse.device
        or not class_ids.is_contiguous()
        or class_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "Expected CUDA LSE [heads,B*F*H*W] and matching integer class IDs"
        )
    lse = lse.contiguous()
    out = torch.empty_like(lse)
    _lse_reorder[(triton.cdiv(length, 256), batch_size * lse.shape[0])](
        lse,
        out,
        class_ids,
        batch_size,
        lse.shape[0],
        length,
        frames,
        height,
        width,
        256,
    )
    return out
