"""Triton fixed-query, variable-KV CSR attention and split-KV merge."""

import triton
import triton.language as tl


@triton.jit
def _fixed_q_variable_kv_csr_attention_kernel(
    Q,
    K,
    V,
    RowPtr,
    Indices,
    TaskRows,
    TaskStarts,
    Partial,
    Lse,
    O,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    CHUNK: tl.constexpr,
    STAGES: tl.constexpr,
):
    task = tl.program_id(0)
    if SPLIT:
        row = tl.load(TaskRows + task)
        local_start = tl.load(TaskStarts + task)
    else:
        row = task
        local_start = 0
    head = row // R
    m = (row % R) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    t = tl.arange(0, BN)
    base = tl.load(RowPtr + row)
    end = tl.load(RowPtr + row + 1)
    begin = base + local_start
    if SPLIT:
        end = tl.minimum(end, begin + CHUNK)

    q = tl.load(
        Q + (head * N + m[:, None]) * D + d[None, :],
        mask=m[:, None] < N,
        other=0,
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, D), 0, tl.float32)
    scale: tl.constexpr = D**-0.5 * 1.4426950408889634

    for start in tl.range(begin, end, BN, num_stages=STAGES):
        pos = start + t
        ids = tl.load(
            Indices + pos,
            mask=pos < end,
            other=0,
        )
        k = tl.load(
            K + (head * N + ids[None, :]) * D + d[:, None],
            mask=pos[None, :] < end,
            other=0,
        )
        scores = tl.dot(q, k) * scale
        scores = tl.where(pos[None, :] < end, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.exp2(maximum - new_max)
        p = tl.exp2(scores - new_max[:, None])
        acc *= alpha[:, None]
        denominator = denominator * alpha + tl.sum(p, 1)

        v = tl.load(
            V + (head * N + ids[:, None]) * D + d[None, :],
            mask=pos[:, None] < end,
            other=0,
        )
        acc = tl.dot(p.to(q.dtype), v, acc)
        maximum = new_max

    result = acc / tl.maximum(denominator[:, None], 1e-20)
    if SPLIT:
        tl.store(
            Partial + (task * BM + tl.arange(0, BM)[:, None]) * D + d[None, :],
            result,
        )
        tl.store(
            Lse + task * BM + tl.arange(0, BM),
            tl.where(denominator > 0, maximum + tl.log2(denominator), -float("inf")),
        )
    else:
        tl.store(
            Lse + task * BM + tl.arange(0, BM),
            tl.where(denominator > 0, maximum + tl.log2(denominator), -float("inf")),
        )
        tl.store(
            O + (head * N + m[:, None]) * D + d[None, :],
            result,
            mask=m[:, None] < N,
        )
