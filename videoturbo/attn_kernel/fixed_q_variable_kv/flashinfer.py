"""Independent FlashInfer-derived FA2, fixed Q / variable KV, wide CSR offsets.

The installed FlashInfer package is never modified. Only BF16/FP16, equal-head,
noncausal, page_size=1 attention is exposed. Per-request lengths stay int32-sized.
"""

from functools import lru_cache
import hashlib
import os
import re
import shutil
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
MODES = ("int32", "int64", "mixed")


def resolve_host_compiler():
    """Honor explicit compiler choices and use the system toolchain by default."""
    for name in ("PARKPP_CUDA_HOST_COMPILER", "NVCC_CCBIN", "CC"):
        choice = os.environ.get(name)
        if choice:
            compiler = shutil.which(choice)
            if not compiler:
                raise RuntimeError(f"{name}={choice!r} is not an executable compiler")
            return os.path.abspath(compiler)

    compiler = shutil.which("gcc") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Install GCC or set PARKPP_CUDA_HOST_COMPILER")
    return os.path.abspath(compiler)


@lru_cache(maxsize=None)
def load_module(mode, dtype, head_dim, optimized_plan=False):
    if mode not in MODES:
        raise ValueError(f"Unknown index mode: {mode}")
    from flashinfer.jit.core import gen_jit_spec

    variant = f"{mode}_planopt" if optimized_plan else mode
    directory = (
        ROOT
        / "results/build/flashinfer_index64"
        / (f"{variant}_{str(dtype).split('.')[-1]}_d{head_dim}")
    )
    directory.mkdir(parents=True, exist_ok=True)
    include_paths = [VENDOR / "include", VENDOR / "csrc"]
    planner_text = ""
    if optimized_plan:
        # Preserve the vendored reference and attention code. Only specialize
        # host scheduling: merge pointers are unused when split_kv is false.
        scheduler = Path("fixedq_flashinfer/attention/scheduler.cuh")
        planner_text = (VENDOR / "include" / scheduler).read_text()
        old = """    for (uint32_t row = 0; row < qo_len; ++row) {
      merge_indptr.push_back(merge_indptr.back() + num_chunks_kv);
    }"""
        new = """    if (split_kv || fixed_split_size > 0) {
      for (uint32_t row = 0; row < qo_len; ++row) {
        merge_indptr.push_back(merge_indptr.back() + num_chunks_kv);
      }
    }"""
        if planner_text.count(old) != 1:
            raise RuntimeError("Unsupported reference scheduler layout")
        planner_text = planner_text.replace(old, new)
        planner_text = re.sub(
            r'#include "([^"]+)"',
            lambda match: (
                '#include "'
                + str(
                    (VENDOR / "include" / scheduler.parent / match.group(1)).resolve()
                )
                + '"'
            ),
            planner_text,
        )
        target = directory / "include" / scheduler
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text() != planner_text:
            target.write_text(planner_text)
        include_paths.insert(0, directory / "include")
    inputs = list((VENDOR / "csrc").glob("*.cu"))
    inputs.append(VENDOR / "csrc/batch_prefill_config.inc")
    outputs = []
    for source in inputs:
        source = Path(source)
        if "ragged_kernel" in source.name or (
            "paged_kernel_mask_" in source.name and "mask_0." not in source.name
        ):
            continue
        content = source.read_text()
        if source.suffix == ".inc":
            content = content.replace(
                "using IdType = int64_t;",
                (
                    "using IdType = int32_t;"
                    if mode == "int32"
                    else "using IdType = int64_t;"
                ),
            )
        if dtype == torch.float16:
            content = content.replace("nv_bfloat16", "half")
        output = directory / source.name
        if not output.exists() or output.read_text() != content:
            output.write_text(content)
        if output.suffix == ".cu":
            outputs.append(output)
    digest = hashlib.sha256(f"isolated_namespace_{variant}".encode())
    digest.update(planner_text.encode())
    for path in sorted((VENDOR / "csrc").glob("*.h")):
        digest.update(path.read_bytes())
    for path in sorted((VENDOR / "include").rglob("*.cuh")):
        digest.update(path.read_bytes())
    for path in sorted(directory.iterdir()):
        if path.suffix in (".cu", ".inc"):
            digest.update(path.read_bytes())
    host_compiler = resolve_host_compiler()
    # FlashInfer preserves existing ninja files: build flags need a new key.
    digest.update(f"host_compiler_v2:{host_compiler}".encode())
    name = f"parkpp_fi_{variant}_{digest.hexdigest()[:12]}"
    spec = gen_jit_spec(
        name,
        outputs,
        extra_cuda_cflags=[
            f"-ccbin={host_compiler}",
            f"-DFIXEDQ_MIXED_INDEX={int(mode == 'mixed')}",
            f"-Dfixedq_flashinfer=parkpp_fi_{variant}",
        ],
        extra_include_paths=include_paths,
    )
    return spec.build_and_load()


@triton.jit
def _expand_cluster_indices(
    ClusterStarts,
    SelectedLengths,
    SelectedOffsets,
    RowPtr,
    Indices,
    ROWS: tl.constexpr,
    CLUSTERS: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cluster = tl.program_id(1)
    length = tl.load(SelectedLengths + row * CLUSTERS + cluster)
    offset = tl.load(SelectedOffsets + row * CLUSTERS + cluster)
    head = row // ROWS
    start = tl.load(ClusterStarts + head * CLUSTERS + cluster)
    destination = tl.load(RowPtr + row).to(tl.int64) + offset
    token_base = head.to(tl.int64) * TOKENS + start
    for chunk in range(tl.cdiv(length, BLOCK)):
        position = chunk * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            Indices + destination + position,
            token_base + position,
            mask=position < length,
        )


class FixedQueryVariableKVFlashInferPlan:
    """Reusable plan. One instance must not run concurrently on several streams."""

    def __init__(
        self,
        mode="mixed",
        dtype=torch.bfloat16,
        head_dim=128,
        plan_backend="optimized",
        *,
        fixed_index_workspace=False,
    ):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        if dtype not in (torch.bfloat16, torch.float16) or head_dim != 128:
            raise ValueError("This experiment supports BF16/FP16 with head_dim=128")
        if plan_backend not in ("reference", "optimized"):
            raise ValueError("plan_backend must be reference or optimized")
        self.plan_backend = plan_backend
        self.fixed_index_workspace = fixed_index_workspace
        self.index_workspace = None
        self.mode = mode
        self.dtype = dtype
        self.head_dim = head_dim
        self.pointer_dtype = torch.int32 if mode == "int32" else torch.int64
        self.index_dtype = torch.int64 if mode == "int64" else torch.int32
        self.module = load_module(
            mode,
            dtype,
            head_dim,
            optimized_plan=plan_backend == "optimized",
        )

    def release_index_workspace(self):
        """Drop expanded indices while keeping the native plan workspaces."""
        self.indices = None
        self.index_workspace = None

    def _workspace_indices(self, total, capacity, device):
        if self.mode == "int32":
            capacity = min(capacity, 2**31 - 1)
        workspace = self.index_workspace
        if (
            workspace is None
            or workspace.device != device
            or workspace.numel() < capacity
        ):
            # A larger shape can change capacity. Density within a shape cannot.
            self.indices = None
            self.index_workspace = None
            del workspace
            workspace = torch.empty(capacity, dtype=self.index_dtype, device=device)
            self.index_workspace = workspace
        return workspace[:total]

    def plan(self, mask, cluster_sizes, q_length, q_tile=128):
        """mask [H,R,C], sizes [H,C]; inputs already reordered by KV cluster."""
        if self.plan_backend == "optimized":
            from .flashinfer_plan import plan_optimized

            return plan_optimized(self, mask, cluster_sizes, q_length, q_tile)
        if q_tile <= 0 or q_length <= 0:
            raise ValueError("Q length and tile must be positive")
        if mask.dtype != torch.bool or not mask.is_cuda:
            raise ValueError("mask must be CUDA bool")
        if cluster_sizes.dtype not in (torch.int32, torch.int64):
            raise ValueError("cluster sizes must be integer")
        heads, rows, clusters = mask.shape
        if cluster_sizes.shape != (heads, clusters):
            raise ValueError("cluster sizes and mask shapes disagree")
        if cluster_sizes.device != mask.device:
            raise ValueError("metadata must be on the same device")
        if rows != triton.cdiv(q_length, q_tile):
            raise ValueError("mask row count does not match fixed Q partition")
        if (cluster_sizes < 0).any():
            raise ValueError("negative cluster size")
        sizes = cluster_sizes.to(torch.int64)
        totals = sizes.sum(-1)
        kv_length = int(totals[0])
        if kv_length <= 0 or not (totals == kv_length).all():
            raise ValueError("KV heads must have the same positive total length")
        lengths = mask.to(torch.int64) * sizes[:, None, :]
        row_lengths = lengths.sum(-1).flatten()
        if int(row_lengths.max()) >= 2**31:
            raise ValueError("individual request lengths must fit signed int32")
        ptr = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64, device=mask.device),
                row_lengths.cumsum(0),
            )
        )
        total = int(ptr[-1])
        if self.mode == "int32" and total > 2**31 - 1:
            raise OverflowError("expanded CSR offset exceeds int32")
        if self.index_dtype == torch.int32 and heads * kv_length > 2**31:
            raise OverflowError("global KV token id exceeds int32")
        if heads * q_length >= 2**31:
            raise ValueError("flattened Q length must fit signed int32")
        offsets = lengths.cumsum(-1) - lengths
        starts = sizes.cumsum(-1) - sizes
        if self.fixed_index_workspace:
            indices = self._workspace_indices(
                total, heads * rows * kv_length, mask.device
            )
        else:
            indices = torch.empty(total, dtype=self.index_dtype, device=mask.device)
        if total:
            _expand_cluster_indices[(heads * rows, clusters)](
                starts.contiguous(),
                lengths.contiguous(),
                offsets.contiguous(),
                ptr,
                indices,
                rows,
                clusters,
                kv_length,
                256,
            )
        q_sizes = torch.full(
            (heads, rows),
            q_tile,
            dtype=torch.int64,
            device=mask.device,
        )
        q_sizes[:, -1] = q_length - (rows - 1) * q_tile
        q_ptr = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64, device=mask.device),
                q_sizes.flatten().cumsum(0),
            )
        )
        self.plan_csr(q_ptr, ptr, indices, heads, q_length, kv_length)
        return self

    def plan_csr(
        self,
        q_ptr,
        kv_ptr,
        indices,
        heads,
        q_length,
        kv_length,
        *,
        _host_pointers=None,
    ):
        """Low-level CSR entry; permits nonzero base for allocated-buffer tests."""
        if not indices.is_cuda or not indices.is_contiguous() or indices.ndim != 1:
            raise ValueError("indices must be a contiguous CUDA vector")
        if heads <= 0 or q_length <= 0 or kv_length <= 0:
            raise ValueError("input dimensions must be positive")
        if q_ptr.dtype not in (torch.int32, torch.int64) or (
            kv_ptr.dtype not in (torch.int32, torch.int64)
        ):
            raise TypeError("CSR pointers must be integer")
        if indices.dtype != self.index_dtype:
            raise TypeError("index dtype does not match compiled module")
        if _host_pointers is None:
            q_host = q_ptr.to(device="cpu", dtype=torch.int64)
            kv_host = kv_ptr.to(device="cpu", dtype=torch.int64)
        else:
            q_host, kv_host = _host_pointers
        if q_host.ndim != 1 or q_host.numel() < 2 or kv_host.shape != q_host.shape:
            raise ValueError("invalid CSR pointer shapes")
        if int(q_host[0]) != 0 or int(q_host[-1]) != heads * q_length:
            raise ValueError("Q pointer endpoints do not match input shape")
        if (q_host.diff() < 0).any() or (kv_host.diff() < 0).any():
            raise ValueError("CSR pointers must be monotonic")
        if int(kv_host[0]) < 0 or int(kv_host[-1]) > indices.numel():
            raise ValueError("KV offsets exceed allocated index storage")
        if self.mode == "int32" and int(kv_host[-1]) > 2**31 - 1:
            raise OverflowError("expanded CSR offset exceeds int32")
        if max(int(kv_host.diff().max()), heads * q_length) >= 2**31:
            raise ValueError("per-request KV and total Q lengths must fit int32")
        device = indices.device
        self.shape = (heads, q_length, self.head_dim)
        self.kv_shape = (heads, kv_length, self.head_dim)
        self.indices = indices
        if self.plan_backend == "optimized":
            self.q_ptr = q_ptr.to(device=device, dtype=self.pointer_dtype)
            self.kv_ptr = kv_ptr.to(device=device, dtype=self.pointer_dtype)
        else:
            self.q_ptr = q_host.to(device=device, dtype=self.pointer_dtype)
            self.kv_ptr = kv_host.to(device=device, dtype=self.pointer_dtype)
        self.last_page = (kv_host.diff() > 0).to(
            device=device,
            dtype=self.pointer_dtype,
        )
        reuse_workspace = (
            self.plan_backend == "optimized"
            and hasattr(self, "float_workspace")
            and self.float_workspace.device == device
        )
        if reuse_workspace:
            # The native planner uploads from this pinned buffer asynchronously.
            # Wait only for its preceding upload before overwriting host memory.
            self._plan_copy_done.synchronize()
        if not reuse_workspace:
            self.float_workspace = torch.empty(
                128 * 1024 * 1024,
                dtype=torch.uint8,
                device=device,
            )
            self.int_workspace = torch.empty(
                16 * 1024 * 1024,
                dtype=torch.uint8,
                device=device,
            )
            self.host_workspace = torch.empty(
                16 * 1024 * 1024,
                dtype=torch.uint8,
                pin_memory=True,
            )
        if self.plan_backend == "optimized" and not reuse_workspace:
            self._plan_copy_done = torch.cuda.Event()
        self.info = self.module.plan(
            self.float_workspace,
            self.int_workspace,
            self.host_workspace,
            q_host.to(self.pointer_dtype),
            kv_host.to(self.pointer_dtype),
            kv_host.diff().to(self.pointer_dtype),
            heads * q_length,
            len(q_host) - 1,
            1,
            1,
            1,
            False,
            self.head_dim,
            self.head_dim,
            False,
            -1,
            -1,
            False,
            0,
        )
        if self.plan_backend == "optimized":
            self._plan_copy_done.record(torch.cuda.current_stream(device))
        return self

    def run(self, q, k, v, out=None, *, return_lse=False):
        for value, shape in ((q, self.shape), (k, self.kv_shape), (v, self.kv_shape)):
            if (
                tuple(value.shape) != shape
                or value.dtype != self.dtype
                or value.device != self.indices.device
                or not value.is_contiguous()
            ):
                raise ValueError("Q/K/V shape, dtype, device or layout mismatch")
        if out is None:
            out = torch.empty_like(q)
        elif (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError("invalid output tensor")
        lse = (
            torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
            if return_lse
            else None
        )
        self.module.paged_run(
            self.float_workspace,
            self.int_workspace,
            self.info,
            q.view(-1, 1, self.head_dim),
            k.view(-1, 1, 1, self.head_dim),
            v.view(-1, 1, 1, self.head_dim),
            self.q_ptr,
            self.kv_ptr,
            self.indices,
            self.last_page,
            out.view(-1, 1, self.head_dim),
            lse.view(-1, 1) if lse is not None else None,
            0,
            0,
            -1,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
            self.head_dim**-0.5,
            1.0,
            1e-4,
            0,
        )
        return (out, lse) if return_lse else out
