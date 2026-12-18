"""Common fixed-Q/variable-KV kernel interface; CUDA is the default."""

import torch
import triton
import triton.language as tl

from .flashinfer import FixedQueryVariableKVFlashInferPlan
from .csr_plan import prepare_fixed_q_variable_kv_csr


@triton.jit
def _normalize_empty_lse(
    Ptr,
    Lse,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BM: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = (ids // N) * ROWS + (ids % N) // BM
    begin = tl.load(Ptr + row, mask=ids < TOTAL, other=0)
    end = tl.load(Ptr + row + 1, mask=ids < TOTAL, other=0)
    tl.store(Lse + ids, -float("inf"), mask=(ids < TOTAL) & (begin == end))


class FixedQueryVariableKVAttentionPlan:
    """Already-reordered contiguous [H,N,128] tensors; metadata [H,R,C]."""

    def __init__(
        self,
        backend="cuda",
        dtype=torch.bfloat16,
        head_dim=128,
        plan_backend="optimized",
        kv_tile=64,
        *,
        fixed_index_workspace=False,
    ):
        if backend not in ("cuda", "flashinfer", "triton", "tilelang"):
            raise ValueError(f"Unknown fixed-Q variable-KV backend: {backend}")
        if head_dim != 128:
            raise ValueError("Only head_dim=128 is supported")
        if backend in ("triton", "tilelang") and dtype != torch.bfloat16:
            raise ValueError(
                "The copied Triton/TileLang kernels currently require BF16"
            )
        if kv_tile not in (32, 64, 128):
            raise ValueError("KV compute tile must be 32, 64 or 128")
        self.backend = backend
        self.dtype = dtype
        self.kv_tile = kv_tile
        self.native = (
            FixedQueryVariableKVFlashInferPlan(
                dtype=dtype,
                head_dim=head_dim,
                plan_backend=plan_backend,
                fixed_index_workspace=fixed_index_workspace,
            )
            if backend in ("cuda", "flashinfer")
            else None
        )

    def plan(self, mask, cluster_sizes, q_length, q_tile=128):
        self.q_tile = q_tile
        self.rows = (q_length + q_tile - 1) // q_tile
        if self.native is not None:
            self.native.plan(mask, cluster_sizes, q_length, q_tile)
            return self
        self.csr = prepare_fixed_q_variable_kv_csr(
            mask[None],
            cluster_sizes[None],
            q_length,
            q_tile,
            mask.device,
        )
        heads = mask.shape[0]
        self.rows = (q_length + q_tile - 1) // q_tile
        self.tasks = heads * self.rows
        self.lse = torch.empty(
            (self.tasks, q_tile),
            dtype=torch.float32,
            device=mask.device,
        )
        self.dummy_int = torch.empty(1, dtype=torch.int32, device=mask.device)
        self.dummy_float = torch.empty(
            (1, 1, 1),
            dtype=torch.float32,
            device=mask.device,
        )
        return self

    def run(self, q, k, v, out=None, *, return_lse=False):
        if self.native is not None:
            result = self.native.run(q, k, v, out=out, return_lse=return_lse)
            if return_lse:
                output, lse = result
                # FlashInfer uses -50000 for empty requests. Expose a common
                # mathematical LSE contract for all three backends.
                _normalize_empty_lse[(triton.cdiv(lse.numel(), 256),)](
                    self.native.kv_ptr,
                    lse,
                    q.shape[1],
                    self.rows,
                    self.q_tile,
                    lse.numel(),
                    256,
                )
                return output, lse
            return result
        _, h, n, d = self.csr.shape
        for x in (q, k, v):
            if (
                tuple(x.shape) != (h, n, d)
                or x.dtype != self.dtype
                or not x.is_contiguous()
                or x.device != self.csr.indices.device
            ):
                raise ValueError("Q/K/V must match the planned contiguous BF16 shape")
        if out is None:
            out = torch.empty_like(q)
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError("Invalid output buffer")
        if any(
            out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            for x in (q, k, v)
        ):
            raise ValueError("Output must not alias inputs")
        bm = self.csr.q_tile
        if self.csr.indices.numel() == 0:
            out.zero_()
            self.lse.fill_(-float("inf"))
        elif self.backend == "triton":
            from .triton_attention import _fixed_q_variable_kv_csr_attention_kernel

            _fixed_q_variable_kv_csr_attention_kernel[(self.tasks,)](
                q,
                k,
                v,
                self.csr.indptr,
                self.csr.indices,
                self.dummy_int,
                self.dummy_int,
                self.dummy_float,
                self.lse,
                out,
                n,
                d,
                self.rows,
                bm,
                self.kv_tile,
                False,
                0,
                1,
                num_warps=8 if bm == 128 else 4,
            )
        else:
            from .tilelang_attention import build_fixed_q_variable_kv_csr_attention

            build_fixed_q_variable_kv_csr_attention(
                h,
                n,
                d,
                self.rows,
                self.tasks,
                bm,
                self.kv_tile,
                False,
                0,
                256,
            )(
                q,
                k,
                v,
                self.csr.indptr,
                self.csr.indices,
                self.dummy_int,
                self.dummy_int,
                self.dummy_float,
                self.lse,
                out,
            )
        if return_lse:
            lse = self.lse.view(h, self.rows * bm)[:, :n].clone()
            return out, lse
        return out
