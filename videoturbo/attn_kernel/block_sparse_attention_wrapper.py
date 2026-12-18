import os
import torch
from torch.cuda import get_device_capability
from .cuda_kernel.gsrs_search_backend import (
    select_gsrs_search_backend, get_gsrs_cuda_search_out, get_gsrs_cuda_lse_free_search_out,
)
from .tilelang_kernel.utils import (
    convert_one_hot_to_block_idx_prefill, 
    fused_lse_calibration_and_mean,
    fused_lse_calibration_and_mean_bk
)
from .tilelang_kernel.block_sparse_attention import (
    sparse_varlen_flashattn_fused_search, 
    sparse_varlen_flashattn_infer
)
from .tilelang_kernel.block_sparse_attention_wgmma import (
    sparse_varlen_flashattn_fused_search_wgmma,
    sparse_varlen_flashattn_infer_wgmma
)
from block_sparse_attn import block_sparse_attn_func

class SparseVarlenFlashAttn(torch.nn.Module):
    def __init__(self, batch_size, heads, dim, is_casual=False, block_M=128, block_N=128, num_stages=2, threads=256,
                 search_backend=None, cuda_softmax_mode=None, logsum_dtype=None):
        super().__init__()
        self.batch_size = batch_size
        self.heads = heads
        self.dim = dim
        self.is_casual = is_casual
        self.block_M = block_M
        self.block_N = block_N
        self.num_stages = num_stages
        self.threads = threads
        if search_backend is None:
            search_backend = os.getenv("GSRS_SEARCH_BACKEND", "tilelang")
        if search_backend not in {"auto", "tilelang", "cuda", "cuda_lse_free"}:
            raise ValueError("search_backend must be auto, tilelang, cuda or cuda_lse_free")
        self.search_backend = search_backend
        logsum_dtype = logsum_dtype if logsum_dtype is not None else os.getenv("GSRS_CUDA_LOGSUM_DTYPE", "fp16")
        logsum_types = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        self.logsum_dtype = logsum_types.get(logsum_dtype, logsum_dtype)
        if self.logsum_dtype not in logsum_types.values():
            raise ValueError("logsum_dtype / GSRS_CUDA_LOGSUM_DTYPE must be fp32, fp16 or bf16")
        self.cuda_softmax_mode = cuda_softmax_mode or os.getenv("GSRS_CUDA_SOFTMAX_MODE", "online")
        if self.cuda_softmax_mode not in {"online", "fast"}:
            raise ValueError("cuda_softmax_mode / GSRS_CUDA_SOFTMAX_MODE must be online or fast")
        self.last_search_backend = None
        self.last_cuda_softmax_mode = None
        self._cuda_search_ops = {}

        self.scale = (1.0 / dim) ** 0.5 * 1.44269504

        # Search backends are loaded/compiled only when selected. Hopper never
        # imports the SM80 extension; Ampere auto does not JIT TileLang search.
        self.fused_search_op = None
        self.fused_search_op_wgmma = None
        self.infer_op = sparse_varlen_flashattn_infer(
            self.batch_size,
            self.heads,
            self.dim,
            is_causal=self.is_casual,
            block_M=self.block_M,
            block_N=self.block_N,
            num_stages=self.num_stages,
            threads=self.threads
        )
        self.infer_op_wgmma = sparse_varlen_flashattn_infer_wgmma(
            self.batch_size,
            self.heads,
            self.dim,
            is_causal=self.is_casual,
            block_M=self.block_M,
            block_N=self.block_N,
            num_stages=self.num_stages,
            threads=self.threads
        )

    def _tilelang_search_op(self, backend, device=None):
        attribute = "fused_search_op_wgmma" if backend == "tilelang_hopper" else "fused_search_op"
        operator = getattr(self, attribute)
        if operator is None:
            factory = (sparse_varlen_flashattn_fused_search_wgmma if backend == "tilelang_hopper"
                       else sparse_varlen_flashattn_fused_search)
            with torch.cuda.device(device):
                operator = factory(self.batch_size, self.heads, self.dim, is_causal=self.is_casual,
                                   block_M=self.block_M, block_N=self.block_N,
                                   num_stages=self.num_stages, threads=self.threads)
            setattr(self, attribute, operator)
        return operator
    
    def forward(
        self,
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor, 
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: torch.Tensor,
        one_hot_mask: torch.Tensor,
        return_lse: bool = True,
        lse_cache: torch.Tensor = None,
        is_search: bool = False,
        text_block_start=9999999, 
        text_amp=0.0,    
    ):
        """
        Args:
            q, k, v: [B, Heads, L, Dim]  
            cu_seqlens_q, cu_seqlens_k: [Batch + 1]
            max_seqlen_q: int
            one_hot_mask: [Batch, Heads, Q_blocks, K_blocks]
            is_search: bool if is_search is True, we will record exact block weight sum
        Return: 
            if return_lse is True then return output [B, H, L, D] lse [H, B * L] block_weight_out [B, H, q_block_num, k_block_num]
        """
        B, H, L_q, D = q.shape
        _, _, L_k, D = k.shape

        q_block_num = one_hot_mask.shape[2]
        k_block_num = one_hot_mask.shape[3]

        capability = get_device_capability(q.device)
        backend = (select_gsrs_search_backend(capability, q.dtype, D, self.block_M,
                                             self.block_N, self.search_backend)
                   if is_search else None)
        lse_free = backend == "cuda_lse_free"
        head_mask_type = torch.tensor(
            [1 for _ in range(H)], device=q.device, dtype=torch.int32
        )
        # flatten qkv [B, H, L, D] -> [B * L, H, D]
        q = q.transpose(1, 2).reshape(-1, H, D).contiguous()
        k = k.transpose(1, 2).reshape(-1, H, D).contiguous()
        v = v.transpose(1, 2).reshape(-1, H, D).contiguous()

        block_idx, _, valid_block_counts = convert_one_hot_to_block_idx_prefill(one_hot_mask)

        # 2. 准备输出张量
        # output = torch.empty_like(q)
        output = torch.zeros_like(q)
        if lse_cache is None:
            lse_old = None
            lse = torch.zeros((H, B * L_q), dtype=torch.float32, device=q.device)
        else:
            if lse_cache.shape != (H, B * L_q) or lse_cache.dtype != torch.float32 or lse_cache.device != q.device:
                raise ValueError("lse_cache must be float32 [heads,B*L_q] on the Q device")
            lse_old = None if lse_free else lse_cache.clone()
            lse = lse_cache.contiguous()
        if lse_free:
            # Output-only LSE, including deterministic padding. Never read the cache.
            lse.fill_(-torch.inf)
        block_importance_map = None

        if is_search: # Search Step
            block_importance_map = torch.full(
                (B, H, q_block_num, k_block_num, self.block_M),
                -torch.inf if lse_free else 0.0,
                dtype=self.logsum_dtype if lse_free else torch.bfloat16, device=q.device)
            # block_importance_map = torch.zeros((B, H, q_block_num, k_block_num, self.block_M), dtype=torch.float16, device=q.device)
            self.last_search_backend = backend
            self.last_cuda_softmax_mode = None
            if lse_free:
                if backend not in self._cuda_search_ops:
                    self._cuda_search_ops[backend] = get_gsrs_cuda_lse_free_search_out()
                self.last_cuda_softmax_mode = "lse_free"
                self._cuda_search_ops[backend](
                    q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q),
                    block_idx, k_block_num, text_block_start, float(text_amp),
                    output, lse, block_importance_map, is_causal=self.is_casual)
            elif backend == "cuda_ampere":
                # A missing old LSE has no meaningful fixed exponential origin.
                mode = self.cuda_softmax_mode if lse_old is not None else "online"
                if mode not in self._cuda_search_ops:
                    self._cuda_search_ops[mode] = get_gsrs_cuda_search_out(mode)
                self.last_cuda_softmax_mode = mode
                self._cuda_search_ops[mode](
                    q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q),
                    block_idx, k_block_num, text_block_start, float(text_amp),
                    output, lse, block_importance_map, is_causal=self.is_casual)
            elif backend == "tilelang_ampere":
                self._tilelang_search_op(backend, q.device)(
                   q, k, v,
                   cu_seqlens_q, cu_seqlens_k,
                   max_seqlen_q,
                   block_idx, k_block_num, 
                   text_block_start, text_amp,
                   output, lse, block_importance_map
                )

            elif backend == "tilelang_hopper":
                self._tilelang_search_op(backend, q.device)(
                    q, k, v,
                    cu_seqlens_q, cu_seqlens_k,
                    max_seqlen_q,
                    block_idx, valid_block_counts, k_block_num,
                    text_block_start, text_amp,
                    output, lse, block_importance_map
                )
            # global_max = block_importance_map.max().item()
            # print(f"[Search Step] block_importance_map global max: {global_max}")
            if lse_free:
                from .triton_kernel.gsrs_logsum_postprocess import gsrs_logsum_postprocess
                block_importance_map = gsrs_logsum_postprocess(
                    block_importance_map, lse, cu_seqlens_q, mean_mode="block")
            elif lse_old is not None: # post-kernel rescale
                block_importance_map = fused_lse_calibration_and_mean_bk(
                    block_importance_map, 
                    lse_old, 
                    lse, 
                    cu_seqlens_q,
                    BLOCK_K=64,
                )
            else:
                block_importance_map = block_importance_map.mean(dim=-1)

        else: # Non-Search Step
            if capability[0] == 8:

                output, lse, _ = block_sparse_attn_func(
                    q, k, v,
                    cu_seqlens_q, cu_seqlens_k,
                    head_mask_type, None,
                    one_hot_mask.contiguous(),
                    q.shape[0], k.shape[0],
                    p_dropout=0.0, deterministic=True,
                    return_attn_probs=True
                )
                lse = lse.transpose(0, 1).reshape(H, -1) # [B, H, L] -> [H, B * L]

            elif capability[0] == 9:
                self.infer_op_wgmma(
                    q, k, v,
                    cu_seqlens_q, cu_seqlens_k,
                    max_seqlen_q,
                    block_idx, valid_block_counts, k_block_num,
                    text_block_start, 0.0,
                    output, lse
                )
            else:
                raise NotImplementedError(f"GSRS inference does not support compute capability {capability}")
        
        output = output.reshape(B, L_q, H, D).transpose(1, 2).contiguous() # [B * L, H, D] -> [B, H, L, D]
        # output = output.reshape(B, L_q, H, D).transpose(1, 2) # [B * L, H, D] -> [B, H, L, D]
        if return_lse:
            return output, lse, block_importance_map
        else:
            return output

