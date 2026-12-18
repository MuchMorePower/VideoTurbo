import torch
import torch.nn.functional as F
from block_sparse_attn import block_sparse_attn_func
from .tilelang_kernel.full_attention import dense_varlen_flashattn_infer_wgmma_v1
from flash_attn import flash_attn_varlen_func, flash_attn_func

class DenseFlashAttention(torch.nn.Module):
    def __init__(self, batch_size, heads, dim, is_casual=False, block_M=128, block_N=128, num_stages=2, threads=256):
        super().__init__()
        self.batch_size = batch_size
        self.heads = heads
        self.dim = dim
        self.is_casual = is_casual
        self.block_M = block_M
        self.block_N = block_N
        self.num_stages = num_stages
        self.threads = threads

        self.scale = (1.0 / dim) ** 0.5 * 1.44269504

        self.dense_tilelang_op = dense_varlen_flashattn_infer_wgmma_v1(
            batch_size=self.batch_size,
            heads=self.heads,
            dim=self.dim,
            is_causal=self.is_casual,
            block_M=self.block_M,
            block_N=self.block_N,
            num_stages=self.num_stages,
            threads=self.threads,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        return_lse: bool = True,
    ):
        """
        Args:
            q, k, v: [B, Heads, L, Dim] 
            cu_seqlens_q, cu_seqlens_k: [Batch + 1]
            max_seqlen_q, max_seqlen_k: int
            return_lse: bool
        """
        
        batch_size, num_heads, k_len, head_dim = k.shape
        _, _, q_len, _ = q.shape

        assert batch_size == 1
        q_block_num = (q_len + self.block_M - 1) // self.block_M
        k_block_num = (k_len + self.block_N - 1) // self.block_N
        head_mask_type = torch.tensor(
            [1 for _ in range(num_heads)], device=q.device, dtype=torch.int32
        )
        one_hot_mask = torch.ones([batch_size, num_heads, q_block_num, k_block_num], dtype=torch.bool, device=q.device)
        
        q = q.transpose(1, 2).reshape(batch_size * q_len, num_heads, head_dim).contiguous()
        k = k.transpose(1, 2).reshape(batch_size * k_len, num_heads, head_dim).contiguous()
        v = v.transpose(1, 2).reshape(batch_size * k_len, num_heads, head_dim).contiguous()

        device_name = torch.cuda.get_device_name(q.device)

        
        if "A100" in device_name or "A800" in device_name:
            output, lse, _ = block_sparse_attn_func(
                q, k, v,
                cu_seqlens_q, cu_seqlens_k,
                head_mask_type, None,
                one_hot_mask.contiguous(),
                q.shape[0], k.shape[0],
                p_dropout=0.0, deterministic=True,
                return_attn_probs=True
            )
            # print(lse.shape)
            lse = lse.transpose(0, 1).reshape(num_heads, -1)


        elif "H100" in device_name or "H800" in device_name:
            output = torch.empty_like(q)
            lse = torch.zeros((self.heads, q.shape[0]), dtype=torch.float32, device=q.device)
            self.dense_tilelang_op(
                q, k, v,
                cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q,
                output,
                lse
            )
        output = output.reshape(batch_size, q_len, num_heads, head_dim).transpose(1, 2)

        if return_lse:
            return output, lse
        else:
            return output

class WanDenseFlashAttention(torch.nn.Module):
    def __init__(self, batch_size=1, heads=40, dim=128, is_casual=False):
        super().__init__()
        assert batch_size == 1
        self.batch_size = batch_size
        self.heads = heads
        self.dim = dim
        self.is_casual = is_casual
    
        self.dense_kernel = DenseFlashAttention(
            batch_size=self.batch_size,
            heads=self.heads,
            dim=self.dim,
            is_casual=self.is_casual
        )
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        return_lse: bool = True,
        backend = None,
    ):
        """
        Args:
            q, k, v: [B, Heads, L, Dim] 
            cu_seqlens_q, cu_seqlens_k: [Batch + 1]
            max_seqlen_q, max_seqlen_k: int
            return_lse: bool
        Return:
            if return_lse == True: output [B, H, L, D] lse [H, B * L]
            else: output [B, H, L, D]
        """

        B, H, L_q, D = query.shape
        _, _, L_k, D = key.shape

        assert B == 1
        

        cu_seqlens_q = torch.tensor([0, L_q], dtype=torch.int32, device=query.device)
        cu_seqlens_k = torch.tensor([0, L_k], dtype=torch.int32, device=query.device)

        max_seqlen_q = L_q
        max_seqlen_kv = L_k

        if backend == 'SDPA':
            attn = F.scaled_dot_product_attention(query, key, value)
            lse = None
        elif backend == 'flash_attn':
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            attn, lse, _ = flash_attn_func(
                q, k, v, 
                dropout_p=0.0, 
                softmax_scale=None, 
                causal=False,
                return_attn_probs=True,
            )
            attn = attn.reshape(B, L_q, H, D).transpose(1, 2)
            print(lse.shape)
            lse = lse.transpose(0, 1).reshape(H, -1) # [B, H, L] -> [H, B * L]
            

        else:
            attn, lse = self.dense_kernel.forward(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_kv,
                return_lse=True,
            )
        
        if return_lse:
            return attn, lse

class HunyuanDenseFlashAttention(torch.nn.Module):

    def __init__(self, batch_size=1, heads=24, dim=128, is_casual=False, block_M=128, block_N=128, num_stages=2, threads=256):
        super().__init__()
        assert batch_size == 1
        self.batch_size = batch_size
        self.heads = heads
        self.dim = dim
        self.is_casual = is_casual
        self.block_M = block_M
        self.block_N = block_N
        self.num_stages = num_stages
        self.threads = threads

        self.scale = (1.0 / dim) ** 0.5 * 1.44269504

        self.dense_tilelang_op = dense_varlen_flashattn_infer_wgmma_v1(
            batch_size=self.batch_size,
            heads=self.heads,
            dim=self.dim,
            is_causal=self.is_casual,
            block_M=self.block_M,
            block_N=self.block_N,
            num_stages=self.num_stages,
            threads=self.threads,
        )
    
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        return_lse: bool = True,
    ):
        """
        Args:
            q, k, v: [B, Heads, L, Dim] 
            cu_seqlens_q, cu_seqlens_k: [2 * Batch + 1]
            max_seqlen_q, max_seqlen_k: int
            return_lse: bool
        """

        batch_size, num_heads, k_len, head_dim = k.shape
        _, _, q_len, _ = q.shape

        assert batch_size == 1

        q = q.transpose(1, 2).reshape(batch_size * q_len, num_heads, head_dim).contiguous()
        k = k.transpose(1, 2).reshape(batch_size * k_len, num_heads, head_dim).contiguous()
        v = v.transpose(1, 2).reshape(batch_size * k_len, num_heads, head_dim).contiguous()

        device_name = torch.cuda.get_device_name(q.device)

        if "A100" in device_name or "A800" in device_name:
            # print('using flash varlen attention for warmup')
            output, lse, _ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, return_attn_probs=True
        )
        
        elif "H100" in device_name or "H800" in device_name:
            output = torch.empty_like(q)
            lse = torch.zeros((self.heads, q.shape[0]), dtype=torch.float32, device=q.device)

            cu_seqlens_q_tilelang = torch.empty(2, dtype=torch.int32, device=q.device)
            cu_seqlens_q_tilelang[0] = 0
            cu_seqlens_q_tilelang[1] = cu_seqlens_q[1]

            cu_seqlens_k_tilelang = torch.empty(2, dtype=torch.int32, device=q.device)
            cu_seqlens_k_tilelang[0] = 0
            cu_seqlens_k_tilelang[1] = cu_seqlens_k[1]

            self.dense_tilelang_op(
                q, k, v,
                cu_seqlens_q_tilelang, cu_seqlens_k_tilelang,
                max_seqlen_q,
                output,
                lse
            )
        
        output = output.reshape(batch_size, q_len, num_heads, head_dim).transpose(1, 2)

        if return_lse:
            return output, lse
        else:
            return output










