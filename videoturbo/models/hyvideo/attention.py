from ...kmeans_utils import (
    dynamic_block_sparse_prune_fwd_flashinfer,
    identify_dynamic_map_estimated,
    scatter_mean_fused,
)
import json
from typing import Optional, Tuple

import flashinfer
import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention
from flash_attn.flash_attn_interface import flash_attn_varlen_func
from torch.nn.attention.flex_attention import flex_attention

from ...kernels.triton.permute import (
    apply_inverse_permutation_triton,
    permute_tensor_by_labels_triton,
)
from ...attn_kernel.value_centroid_compensation import (
    gsrs_value_centroid_compensation,
)
from ...kmeans_utils import (
    batch_kmeans_Euclid,
    density_calculation,
    dynamic_block_sparse_fwd_flashinfer,
    identify_dynamic_map,
)
from ...flashinfer_patch import flashinfer_patch_enabled
from ...operator_kernel.forward_qk_rope import prepare_qkv
from ...timer import time_logging_decorator
from .placement import (
    hunyuan_hidden_states_placement,
    hunyuan_sparse_head_placement,
    ref_hunyuan_hidden_states_placement,
    ref_hunyuan_sparse_head_placement,
    hunyuan_sparse_lse_placement,
)
from .utils import create_block_mask_cached, generate_temporal_head_mask_mod

from ...attn_kernel.dense_attention_wrapper import HunyuanDenseFlashAttention
from ...attn_kernel.block_sparse_attention_wrapper import SparseVarlenFlashAttn
from ...attn_kernel.wan_kernel_cache import get_gsrs_sparse_kernel
from ...attn_kernel.triton_kernel.paro_kernels import (
    paro_reorder_qkv,
    paro_inverse_output,
    paro_reorder_lse,
)
from .paro_config import load_hunyuan_paro_layer


hunyuan_dense_kernel = HunyuanDenseFlashAttention(
    batch_size=1, heads=24, dim=128, is_casual=False
)

hunyuan_sparse_varlen_kernl = SparseVarlenFlashAttn(
    batch_size=1, heads=24, dim=128, is_casual=False
)

flex_attention = torch.compile(flex_attention, dynamic=False)
torch._dynamo.config.cache_size_limit = 192 * 3
torch._dynamo.config.accumulated_cache_size_limit = 192 * 3


class Hunyuan_SVGAttn_Processor2_0:
    """
    Supports Sparse VideoGen.
    """

    supports_head_output = True
    num_sampled_rows = 32
    attention_masks = None

    prompt_length = 0
    context_length = 256
    num_frame = 33
    frame_size = 3600

    first_layers_fp = 0
    first_times_fp = 0

    sample_mse_max_row = 10000
    block_mask = None

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "Hunyuan_SparseAttn requires PyTorch 2.0, please upgrade PyTorch."
            )

    @time_logging_decorator("Level 2 - get_qkv")
    def get_qkv(self, attn, hidden_states):
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        return query, key, value

    @time_logging_decorator("Level 2 - get_encoder_condition_and_concat")
    def get_encoder_condition_and_concat(
        self, attn, query, key, value, encoder_hidden_states
    ):
        # 4. Encoder condition QKV projection and normalization
        if attn.add_q_proj is not None and encoder_hidden_states is not None:
            encoder_query = attn.add_q_proj(encoder_hidden_states)
            encoder_key = attn.add_k_proj(encoder_hidden_states)
            encoder_value = attn.add_v_proj(encoder_hidden_states)

            encoder_query = encoder_query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_key = encoder_key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_value = encoder_value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_query = attn.norm_added_q(encoder_query)
            if attn.norm_added_k is not None:
                encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([query, encoder_query], dim=2)
            key = torch.cat([key, encoder_key], dim=2)
            value = torch.cat([value, encoder_value], dim=2)

        return query, key, value

    @time_logging_decorator("Level 2 - get_cu_max_seqlen")
    def get_cu_max_seqlen(self, attention_mask, device):
        cu_seqlens_q = torch.tensor(
            [0, attention_mask.sum(), attention_mask.numel()],
            dtype=torch.int32,
            device=device,
        )
        cu_seqlens_kv = torch.tensor(
            [0, attention_mask.sum(), attention_mask.numel()],
            dtype=torch.int32,
            device=device,
        )
        max_seqlen_q = attention_mask.numel()
        max_seqlen_kv = attention_mask.numel()
        return cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv

    @time_logging_decorator("Level 2 - get_o")
    def get_o(self, attn, hidden_states, encoder_hidden_states):
        if encoder_hidden_states is not None:
            hidden_states, encoder_hidden_states = (
                hidden_states[:, : -encoder_hidden_states.shape[1]],
                hidden_states[:, -encoder_hidden_states.shape[1] :],
            )

            if getattr(attn, "to_out", None) is not None:
                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)

            if getattr(attn, "to_add_out", None) is not None:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        return hidden_states, encoder_hidden_states

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
        step_index: Optional[int] = None,
        return_head_output: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        # 1. QKV projections
        query, key, value = self.get_qkv(attn, hidden_states)

        text_length = 0
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            text_length = encoder_hidden_states.shape[1]
        query, key, value = prepare_qkv(
            attn,
            query,
            key,
            value,
            image_rotary_emb,
            across_heads=False,
            text_length=text_length,
        )

        # 4. Encoder condition QKV projection and normalization
        query, key, value = self.get_encoder_condition_and_concat(
            attn, query, key, value, encoder_hidden_states
        )

        # 5. Calculate the attention
        # ========================================================================
        cu_max_seqlens = self.get_cu_max_seqlen(attention_mask, query.device)
        hidden_states = self.attention_core_logic(
            query, key, value, timestep, self.layer_idx, cu_max_seqlens, step_index
        )
        # ========================================================================

        if return_head_output and attn.pre_only:
            return hidden_states.to(query.dtype), None

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # 6. Output projection
        hidden_states, encoder_hidden_states = self.get_o(
            attn, hidden_states, encoder_hidden_states
        )

        return hidden_states, encoder_hidden_states

    @time_logging_decorator("Level 3 - sample_mse")
    def sample_mse(self, query, key, value):
        assert len(self.attention_masks) == 2

        cfg, num_heads, seq_len, dim = query.size()
        num_sampled_rows = min(self.num_sampled_rows, seq_len)
        sampled_rows = torch.randint(
            low=0, high=self.sample_mse_max_row, size=(num_sampled_rows,)
        )
        sampled_q = query[:, :, sampled_rows, :]
        sampled_qk_scores = torch.matmul(sampled_q, key.transpose(-2, -1)) / (dim**0.5)

        sampled_attn_weights = F.softmax(sampled_qk_scores, dim=-1)
        sampled_golden_hidden_states = torch.matmul(
            sampled_attn_weights, value
        )  # (1, seq_len, dim)

        sampled_mses = torch.zeros(
            len(self.attention_masks),
            cfg,
            num_heads,
            device=query.device,
            dtype=query.dtype,
        )

        # Only have Tri-diagonal and Striped
        for mask_idx, attn_mask in enumerate(self.attention_masks):
            sampled_attention_mask = attn_mask[sampled_rows, :]
            sampled_attention_scores = sampled_qk_scores.masked_fill(
                sampled_attention_mask == 0, float("-inf")
            )
            sampled_attn_weights = F.softmax(sampled_attention_scores, dim=-1)
            sampled_hidden_states = torch.matmul(sampled_attn_weights, value)
            mse = torch.mean(
                (sampled_hidden_states - sampled_golden_hidden_states) ** 2, dim=(2, 3)
            )
            sampled_mses[mask_idx] = mse

        return sampled_mses

    @time_logging_decorator("Level 3 - sparse_flex_attention")
    def sparse_flex_attention(self, query, key, value, block_mask):
        return flex_attention(query, key, value, block_mask=block_mask)

    @time_logging_decorator("Level 3 - sparse_head_placement")
    def sparse_head_placement(
        self,
        query,
        key,
        value,
        query_out,
        key_out,
        value_out,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):

        query_out, key_out, value_out = ref_hunyuan_sparse_head_placement(
            query, key, value, best_mask_idx, context_length, num_frame, frame_size
        )

        return query_out, key_out, value_out

    @time_logging_decorator("Level 3 - fast_sparse_head_placement")
    def fast_sparse_head_placement(
        self,
        query,
        key,
        value,
        query_out,
        key_out,
        value_out,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):

        hunyuan_sparse_head_placement(
            query,
            key,
            value,
            query_out,
            key_out,
            value_out,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )

        return query_out, key_out, value_out

    @time_logging_decorator("Level 3 - hidden_states_placement")
    def hidden_states_placement(
        self,
        hidden_states,
        output_hidden_states,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):
        ref_hunyuan_hidden_states_placement(
            hidden_states,
            output_hidden_states,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )

    @time_logging_decorator("Level 3 - fast_hidden_states_placement")
    def fast_hidden_states_placement(
        self,
        hidden_states,
        output_hidden_states,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):
        hunyuan_hidden_states_placement(
            hidden_states,
            output_hidden_states,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )

    @time_logging_decorator("Level 3 - Dense FlashInfer Attention")
    def flashinfer_attention(self, query, key, value, cu_max_seqlens):
        """
        VarlenFlashInfer Attention. Input is (B, H, L, D).
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens
        out = flashinfer_varlen_func(
            query, key, value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
        )
        return out

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value, cu_max_seqlens):
        """
        Varlen FlashAttention. Input is (B, H, L, D). Need to be converted to (L, B * H, D) for FlashAttention.
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens
        # print(f'cu_seqlens_q:{cu_seqlens_q}, cu_seqlens_kv:{cu_seqlens_kv}, max_seqlen_q:{max_seqlen_q}, max_seqlen_kv:{max_seqlen_kv}')

        # query: (B * H, L, D)
        _query = query.permute(2, 0, 1, 3).flatten(1, 2)
        _key = key.permute(2, 0, 1, 3).flatten(1, 2)
        _value = value.permute(2, 0, 1, 3).flatten(1, 2)
        # _query: (L, B * H, D)
        # hidden_states = flash_attn_varlen_func(
        #     _query, _key, _value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
        # )
        hidden_states, _, _ = flash_attn_varlen_func(
            _query,
            _key,
            _value,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
            return_attn_probs=True,
        )
        hidden_states = hidden_states.permute(1, 0, 2).reshape(query.shape)

        # hidden_states: (B, H, L, D)
        return hidden_states

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep: torch.Tensor,
        layer_idx: int,
        cu_max_seqlens: Tuple[torch.Tensor, torch.Tensor, int, int],
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = (
            self.context_length,
            self.num_frame,
            self.frame_size,
        )

        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if timestep[0] >= int(self.first_times_fp):
            full_attention_flag = True

        # print(f"Full Attention Flag: {full_attention_flag}")
        # print(
        #     f"Layer Index: {self.layer_idx}, First Layers FP: {self.first_layers_fp}, First Times FP: {self.first_times_fp}, Timestep: {timestep[0]}"
        # )

        if full_attention_flag:
            output_hidden_states = self.flash_attention(
                query, key, value, cu_max_seqlens
            )
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            sampled_mses = self.sample_mse(query, key, value)
            best_mask_idx = torch.argmin(sampled_mses, dim=0)

            output_hidden_states = torch.zeros_like(query)

            query_out, key_out, value_out = (
                torch.zeros_like(query),
                torch.zeros_like(key),
                torch.zeros_like(value),
            )

            query_out, key_out, value_out = self.fast_sparse_head_placement(
                query,
                key,
                value,
                query_out,
                key_out,
                value_out,
                best_mask_idx,
                context_length,
                num_frame,
                frame_size,
            )

            hidden_states = self.sparse_flex_attention(
                query_out, key_out, value_out, block_mask=self.block_mask
            )

            self.fast_hidden_states_placement(
                hidden_states,
                output_hidden_states,
                best_mask_idx,
                context_length,
                num_frame,
                frame_size,
            )

            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)


def prepare_flexattention(
    cfg_size,
    num_head,
    head_dim,
    dtype,
    device,
    context_length,
    prompt_length,
    num_frame,
    frame_size,
    diag_width=1,
    multiplier=2,
):
    assert diag_width == multiplier
    seq_len = context_length + num_frame * frame_size
    query, key, value = [
        torch.zeros(
            (1, cfg_size * num_head, seq_len, head_dim), dtype=dtype, device=device
        )
        for _ in range(3)
    ]

    mask_mod = generate_temporal_head_mask_mod(
        context_length, prompt_length, num_frame, frame_size, mul=multiplier
    )
    block_mask = create_block_mask_cached(
        mask_mod, None, None, seq_len, seq_len, device=device, _compile=True
    )

    _ = flex_attention(query, key, value, block_mask=block_mask)

    return block_mask


class Hunyuan_GSRS_Processor2_0(Hunyuan_SVGAttn_Processor2_0):
    search_step = [10, 20, 30, 40]
    prob_threshold = [0.95, 0.9, 0.85, 0.8]
    min_topk_ratio = 0.1
    best_mask_idx = None
    block_size = 128
    attn_compensate = True
    logging_file = None
    reorder_mode = "svg"
    paro_profile_path = None
    paro_allow_grid_transfer = False
    token_height = None
    token_width = None

    def reset_cache_data(self):
        self.lse_cache = None  # rescale attention score in flash attention
        self.one_hot_mask = None  # reuse for non-search step
        self.first_cached_one_hot_mask = None  # restrict later search
        self.best_mask_idx = None  # reset head mask idx
        self._fixed_layout_signature = None
        self._mask_step = None
        self._step_mask = None
        self._last_step = None
        self._cfg_follower = False

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value, cu_max_seqlens):
        """
        Varlen FlashAttention. Input is (B, H, L, D). Need to be converted to (B * L, H, D) for FlashAttention.
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens

        B, H, L, D = query.shape
        # query: (B, H, L, D)
        _query = query.permute(0, 2, 1, 3).flatten(0, 1)
        _key = key.permute(0, 2, 1, 3).flatten(0, 1)
        _value = value.permute(0, 2, 1, 3).flatten(0, 1)
        # _query: (B * L, H, D)
        hidden_states, lse, _ = flash_attn_varlen_func(
            _query,
            _key,
            _value,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
            return_attn_probs=True,
        )
        # hidden_states = hidden_states.permute(1, 0, 2).reshape(query.shape)

        hidden_states = hidden_states.reshape(B, L, H, D).transpose(1, 2)
        if lse.shape == (B, H, L):
            lse = lse.transpose(0, 1).reshape(H, B * L)
        if lse.shape != (H, B * L):
            raise ValueError(f"Unexpected Hunyuan dense LSE shape: {tuple(lse.shape)}")
        self.lse_cache = lse.float().contiguous()
        # sequence. GSRS sparse attention excludes it: keep its cached LSE -inf.
        if B == 1:
            padding = torch.arange(L, device=query.device) >= cu_seqlens_q[1]
            self.lse_cache.masked_fill_(padding.unsqueeze(0), -torch.inf)
        # hidden_states: (B, H, L, D)
        return hidden_states

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def dense_flash_attention(self, query, key, value, cu_max_seqlens):
        """
        Varlen FlashAttention. Input is (B, H, L, D).
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens

        B, H, L, D = query.shape

        hidden_states, lse = hunyuan_dense_kernel.forward(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_kv,
            return_lse=True,
        )
        self.lse_cache = lse  # cache lse for later precise fused search

        # hidden_states: (B, H, L, D)
        return hidden_states

    @time_logging_decorator("Level 3 - prepare one hot mask for compute")
    def prepare_one_hot_mask(self, query, key, is_search_step, is_first_search):
        """
        Prepare one_hot_mask for compute, not for building one_hot_mask based on the block importance map
        """
        B, H, L_q, D = query.shape
        _, _, L_k, D = key.shape

        q_block_num = (L_q + self.block_size - 1) // self.block_size
        k_block_num = (L_k + self.block_size - 1) // self.block_size

        # return torch.ones([B, H, q_block_num, k_block_num], dtype=torch.bool, device=query.device)

        if is_search_step is True and is_first_search is True:
            # prepare full attention for first search
            sparse_one_hot_mask = torch.ones(
                [B, H, q_block_num, k_block_num], dtype=torch.bool, device=query.device
            )
            if self.layer_idx == 1:
                print(f"Layer {self.layer_idx}:using full attention for first search")
        elif is_search_step is True and is_first_search is False:
            # for later search, search space is restricted to the sparse mask build in the first search step
            assert self.first_cached_one_hot_mask is not None
            sparse_one_hot_mask = self.first_cached_one_hot_mask
            if self.layer_idx == 2:
                print(f"Layer {self.layer_idx}: using cached first step sparse mask")
        elif is_search_step is False and is_first_search is False:
            # for non-search step, we directly reused the sparse mask updated in the latest search step
            assert self.one_hot_mask is not None
            sparse_one_hot_mask = self.one_hot_mask
            if self.layer_idx == 3:
                print(f"Layer {self.layer_idx}: using cached sparse mask")

        return sparse_one_hot_mask

    @time_logging_decorator("Level 3 - fast_sparse_head_lse_placement")
    def fast_sparse_head_lse_placement(
        self, lse, lse_out, best_mask_idx, context_length, num_frame, frame_size
    ):

        hunyuan_sparse_lse_placement(
            lse=lse,
            lse_out=lse_out,
            best_mask_idx=best_mask_idx,
            context_length=context_length,
            num_frame=num_frame,
            frame_size=frame_size,
        )

        return lse_out

    @time_logging_decorator("Level 3 - Sparse Varlen Flash Attention")
    def sparse_varlen_flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_max_seqlens,
        one_hot_mask: torch.Tensor,
        lse_cache: torch.Tensor,
        is_search_step: bool,
    ):
        """
        Input: qkv [B, H, L, D]
        Return: hidden_states [B, H, L, D] block_importance_map [B, H, Q_Block, K_Block] if is_search_step else None
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens

        B, H, L, D = query.shape
        seqlens_q = cu_seqlens_q[1:2]
        seqlens_q = seqlens_q.to(torch.int32).to(query.device)
        seqlens_k = cu_seqlens_kv[1:2]
        seqlens_k = seqlens_k.to(torch.int32).to(query.device)

        cu_seqlens_q = torch.cat(
            [torch.tensor([0], device=seqlens_q.device, dtype=torch.int32), seqlens_q],
            dim=0,
        )
        cu_seqlens_k = torch.cat(
            [torch.tensor([0], device=seqlens_k.device, dtype=torch.int32), seqlens_k],
            dim=0,
        )

        # Ordinary BSA infer is evaluated on a compact valid prefix. Feeding
        # extra physical text padding with a shorter CU segment is not reliably
        # supported by that backend; restore deterministic zeros/-inf afterward.
        valid_length = (
            int(seqlens_q[0].item())
            if self._cfg_follower
            else self.num_frame * self.frame_size + int(self.prompt_length)
        )
        if not is_search_step and valid_length < L:
            if not 0 < valid_length <= L:
                raise ValueError("Invalid Hunyuan image+prompt length")
            valid_blocks = (valid_length + self.block_size - 1) // self.block_size
            output, valid_lse, _ = get_gsrs_sparse_kernel(query).forward(
                q=query[:, :, :valid_length],
                k=key[:, :, :valid_length],
                v=value[:, :, :valid_length],
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=valid_length,
                one_hot_mask=one_hot_mask[
                    :, :, :valid_blocks, :valid_blocks
                ].contiguous(),
                return_lse=True,
                lse_cache=None,
                is_search=False,
            )
            restored = torch.zeros_like(query)
            restored[:, :, :valid_length] = output
            self.lse_cache = torch.full(
                (H, B * L), -torch.inf, device=query.device, dtype=torch.float32
            )
            self.lse_cache[:, :valid_length] = valid_lse
            return restored, None

        hidden_states, lse, block_importance_map = get_gsrs_sparse_kernel(
            query
        ).forward(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            # Mask covers physical image+text storage; CU still excludes pads.
            max_seqlen_q=L,
            return_lse=True,
            lse_cache=lse_cache,
            is_search=is_search_step,
            one_hot_mask=one_hot_mask,
        )
        self.lse_cache = lse  # update lse cache

        return hidden_states, block_importance_map

    @time_logging_decorator("Level 3.5 - build one_hot_mask")
    def build_one_hot_mask(
        self,
        block_importance_map: torch.Tensor,
        prob_threshold: float,
        min_topk_ratio: float,
        is_search_step: bool,
        is_first_search_step: bool,
    ):
        """
        build sparse one_hot_mask based on block_importance_map and Top-p Strategy
        we set min_topk_ratio (Top-k) to avoid discarding too much blocks
        we may support head-wise Top-k (set min_topk_ratio as a tensor) in the future
        """
        if (
            is_search_step or is_first_search_step
        ) and block_importance_map is not None:
            # debug_block_importance_detailed(block_weight_sum=block_importance_map[:, :, :-2, :])
            block_importance_map = block_importance_map.float()
            batch_size, num_heads, q_block_num, k_block_num = block_importance_map.shape
            device = block_importance_map.device

            # 1. 概率排序与累加
            sorted_block_importance_map, indices = torch.sort(
                block_importance_map, dim=-1, descending=True
            )
            cumsum_probs = torch.cumsum(sorted_block_importance_map, dim=-1)

            # 2. 计算满足 Top-p 需要的 Block 数量 (+1 包含打破阈值的边界块)
            mask = cumsum_probs <= prob_threshold
            num_blocks_needed = mask.sum(dim=-1) + 1  # [batch, heads, queries]

            # 3. 双重保底策略 (Top-k 比例保底 & 10% 硬性下限)
            num_min_topk_blocks = int(k_block_num * min_topk_ratio) + 1
            num_blocks_needed = torch.maximum(
                num_blocks_needed,
                torch.tensor(num_min_topk_blocks, device=num_blocks_needed.device),
            )
            min_k_limit = int(k_block_num * 0.1)
            num_blocks_needed = torch.clamp(num_blocks_needed, min=min_k_limit)

            # 4. 构建稀疏掩码基底
            sparse_one_hot_mask = torch.zeros(
                (batch_size, num_heads, q_block_num, k_block_num),
                dtype=torch.bool,
                device=device,
            )

            max_k = indices.shape[-1]
            batch_idx = (
                torch.arange(batch_size, device=device)
                .view(-1, 1, 1, 1)
                .expand(-1, num_heads, q_block_num, max_k)
            )
            head_idx = (
                torch.arange(num_heads, device=device)
                .view(1, -1, 1, 1)
                .expand(batch_size, -1, q_block_num, max_k)
            )
            query_idx = (
                torch.arange(q_block_num, device=device)
                .view(1, 1, -1, 1)
                .expand(batch_size, num_heads, -1, max_k)
            )
            k_idx = (
                torch.arange(max_k, device=device)
                .view(1, 1, 1, -1)
                .expand(batch_size, num_heads, q_block_num, -1)
            )

            valid_mask = k_idx < num_blocks_needed.unsqueeze(-1)
            b_indices = batch_idx[valid_mask]
            h_indices = head_idx[valid_mask]
            q_indices = query_idx[valid_mask]
            flat_indices = indices[b_indices, h_indices, q_indices, k_idx[valid_mask]]

            sparse_one_hot_mask[b_indices, h_indices, q_indices, flat_indices] = True

            # set blocks indices in diag to be True
            min_blocks = min(q_block_num, k_block_num)
            diag_indices = torch.arange(min_blocks, device=device)
            sparse_one_hot_mask[:, :, diag_indices, diag_indices] = True
            # set first block to be computed
            sparse_one_hot_mask[:, :, :, 0] = True
            # Protect EVERY block overlapping the trailing text suffix, even
            # when image/text boundary is not aligned to a block boundary.
            text_start = (self.num_frame * self.frame_size) // self.block_size
            sparse_one_hot_mask[:, :, :, text_start:] = True
            sparse_one_hot_mask[:, :, text_start:, :] = True

            if is_search_step is True:
                self.one_hot_mask = sparse_one_hot_mask
                if self.layer_idx == 1:
                    print(f"Layer {self.layer_idx}: cached sparse mask")
                if is_first_search_step is True:
                    self.first_cached_one_hot_mask = sparse_one_hot_mask
                    if self.layer_idx == 1:
                        print(
                            f"Layer {self.layer_idx}: cached first step search sparse mask"
                        )

            return sparse_one_hot_mask

        return None

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self, query, key, value, timestep, layer_idx, cu_max_seqlens, step_index=None
    ):
        return self._gsrs_core(
            query,
            key,
            value,
            timestep,
            layer_idx,
            cu_max_seqlens,
            step_index,
            self.reorder_mode,
        )

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic_without_permutation(
        self, query, key, value, timestep, layer_idx, cu_max_seqlens, step_index=None
    ):
        return self._gsrs_core(
            query, key, value, timestep, layer_idx, cu_max_seqlens, step_index, "none"
        )

    def _gsrs_core(
        self, query, key, value, timestep, layer_idx, cu_max_seqlens, step_index, mode
    ):
        if step_index is None:
            raise ValueError("GSRS requires a step index")
        if self._last_step is not None and step_index < self._last_step:
            self.reset_cache_data()
        self._cfg_follower = step_index == self._last_step
        self._last_step = step_index
        # The next search needs the conditional LSE, even after negative CFG.
        saved_lse = self.lse_cache
        try:
            return self._run_gsrs(
                query, key, value, timestep, layer_idx, cu_max_seqlens, step_index, mode
            )
        finally:
            if self._cfg_follower:
                self.lse_cache = saved_lse

    def _run_gsrs(
        self, query, key, value, timestep, layer_idx, cu_max_seqlens, step_index, mode
    ):
        if mode not in {"none", "svg", "paro", "hilbert_3d"}:
            raise ValueError(f"Unknown Hunyuan GSRS reorder mode: {mode}")
        if mode == "hilbert_3d" and not getattr(self, "_gsrs_hilbert_active", False):
            raise RuntimeError(
                "hilbert_3d requires the enabled DiT boundary layout, not standalone attention"
            )
        batch, heads, length, _ = query.shape
        image_tokens = self.num_frame * self.frame_size
        if (
            batch != 1
            or length != image_tokens + self.context_length
            or step_index is None
        ):
            raise ValueError(
                "Hunyuan GSRS requires B=1, a step index and the configured image/text length"
            )
        signature = (
            mode,
            str(self.paro_profile_path),
            self.num_frame,
            self.frame_size,
            self.context_length,
            self.token_height,
            self.token_width,
            heads,
            self.block_size,
            self.paro_allow_grid_transfer,
        )
        if (
            self._fixed_layout_signature is not None
            and signature != self._fixed_layout_signature
        ):
            raise RuntimeError(
                "Hunyuan GSRS layout cannot change after first search; reset caches first"
            )
        if (
            not self.search_step
            or step_index < min(self.search_step)
            or self.layer_idx < self.first_layers_fp
        ):
            return self.flash_attention(query, key, value, cu_max_seqlens)

        is_search = step_index in self.search_step and not self._cfg_follower
        first = is_search and self.first_cached_one_hot_mask is None
        if self._cfg_follower:
            if self._mask_step != step_index or self._step_mask is None:
                raise RuntimeError("Missing same-step conditional GSRS mask")
            mask = self._step_mask
        else:
            mask = self.prepare_one_hot_mask(query, key, is_search, first)
            self._step_mask = mask
            self._mask_step = step_index
            self._step_is_first = first
        idx = max(0, sum(step_index >= s for s in self.search_step) - 1)

        def at_step(values):
            if isinstance(values, (list, tuple)):
                if not values:
                    raise ValueError("Empty GSRS threshold/ratio list")
                return values[min(idx, len(values) - 1)]
            return values

        prob, ratio = at_step(self.prob_threshold), at_step(self.min_topk_ratio)
        lse = None if self._cfg_follower else self.lse_cache
        if first:
            if mode == "svg":
                self.best_mask_idx = torch.argmin(
                    self.sample_mse(query, key, value), dim=0
                )
            elif mode == "paro":
                if (
                    not self.paro_profile_path
                    or self.token_height is None
                    or self.token_width is None
                ):
                    raise ValueError(
                        "PARO requires a profile and patchified token height/width"
                    )
                if self.token_height * self.token_width != self.frame_size:
                    raise ValueError(
                        "Hunyuan PARO token grid does not match frame_size"
                    )
                ids = load_hunyuan_paro_layer(
                    self.paro_profile_path,
                    layer_idx,
                    heads,
                    self.num_frame,
                    self.token_height,
                    self.token_width,
                    self.block_size,
                    allow_grid_transfer=self.paro_allow_grid_transfer,
                )
                self.best_mask_idx = torch.tensor(
                    ids, device=query.device, dtype=torch.int32
                ).reshape(1, heads)
            if (
                lse is None
                and get_gsrs_sparse_kernel(query).search_backend != "cuda_lse_free"
            ):
                raise RuntimeError("Missing dense LSE before first Hunyuan GSRS search")
            if lse is not None and mode == "paro":
                lse = paro_reorder_lse(
                    lse,
                    self.best_mask_idx,
                    self.num_frame,
                    self.token_height,
                    self.token_width,
                    batch_size=batch,
                    text_tokens=self.context_length,
                )
            elif lse is not None and mode == "svg":
                source = lse.reshape(heads, batch, length).transpose(0, 1).contiguous()
                reordered = self.fast_sparse_head_lse_placement(
                    source,
                    torch.empty_like(source),
                    self.best_mask_idx,
                    self.context_length,
                    self.num_frame,
                    self.frame_size,
                )
                lse = (
                    reordered.transpose(0, 1)
                    .reshape(heads, batch * length)
                    .contiguous()
                )
            self._fixed_layout_signature = signature

        if mode == "paro":
            qr, kr, vr = paro_reorder_qkv(
                query,
                key,
                value,
                self.best_mask_idx,
                self.num_frame,
                self.token_height,
                self.token_width,
                text_tokens=self.context_length,
            )
        elif mode == "svg":
            qr, kr, vr = self.fast_sparse_head_placement(
                query,
                key,
                value,
                torch.empty_like(query),
                torch.empty_like(key),
                torch.empty_like(value),
                self.best_mask_idx,
                self.context_length,
                self.num_frame,
                self.frame_size,
            )
        else:
            qr, kr, vr = query, key, value

        output, mass = self.sparse_varlen_flash_attention(
            qr, kr, vr, cu_max_seqlens, mask, lse, is_search
        )
        if self.attn_compensate and not self._step_is_first:
            cu_q, cu_kv, _, _ = cu_max_seqlens
            valid_length = int(cu_q[1].item())
            if valid_length != int(cu_kv[1].item()):
                raise ValueError("GSRS centroid merge requires equal Q and KV lengths")
            output = gsrs_value_centroid_compensation(
                qr,
                kr,
                vr,
                output,
                self.lse_cache,
                mask,
                block_size=self.block_size,
                valid_length=valid_length,
                video_length=image_tokens,
            )
        if is_search:
            self.build_one_hot_mask(mass, prob, ratio, True, first)

        if mode == "paro":
            output = paro_inverse_output(
                output,
                self.best_mask_idx,
                self.num_frame,
                self.token_height,
                self.token_width,
                text_tokens=self.context_length,
            )
        elif mode == "svg":
            restored = torch.empty_like(output)
            self.fast_hidden_states_placement(
                output,
                restored,
                self.best_mask_idx,
                self.context_length,
                self.num_frame,
                self.frame_size,
            )
            output = restored
        # LSE is intentionally NOT inverse-permuted: every later sparse call
        # uses the same fixed Q order, whether it is a search or reuse step.
        if self.logging_file is not None and self.one_hot_mask is not None:
            densities = self.one_hot_mask.float().mean(dim=(2, 3))
            item = {
                "timestep": timestep[0].item(),
                "step": step_index,
                "layer": layer_idx,
                "reorder_mode": mode,
                "prob_threshold": prob,
                "min_topk_ratio": ratio,
                "avg_density": densities.mean().item(),
                "density": densities[0].tolist(),
            }
            with open(self.logging_file, "a") as handle:
                handle.write(json.dumps(item) + "\n")
        return output

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
        step_index: Optional[int] = None,
        return_head_output: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        # 1. QKV projections
        query, key, value = self.get_qkv(attn, hidden_states)

        text_length = 0
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            text_length = encoder_hidden_states.shape[1]
        query, key, value = prepare_qkv(
            attn,
            query,
            key,
            value,
            image_rotary_emb,
            across_heads=False,
            text_length=text_length,
        )

        # 4. Encoder condition QKV projection and normalization
        query, key, value = self.get_encoder_condition_and_concat(
            attn, query, key, value, encoder_hidden_states
        )

        # 5. Calculate the attention
        # ========================================================================
        cu_max_seqlens = self.get_cu_max_seqlen(attention_mask, query.device)
        # hidden_states = self.attention_core_logic_without_permutation(query, key, value, timestep, self.layer_idx, cu_max_seqlens, step_index)
        hidden_states = self.attention_core_logic(
            query, key, value, timestep, self.layer_idx, cu_max_seqlens, step_index
        )
        # ========================================================================

        if return_head_output and attn.pre_only:
            return hidden_states.to(query.dtype), None

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # 6. Output projection
        hidden_states, encoder_hidden_states = self.get_o(
            attn, hidden_states, encoder_hidden_states
        )

        return hidden_states, encoder_hidden_states


# ---- Semantic Aware Permutation Processor ----
class Hunyuan_SAPAttn_Processor2_0(Hunyuan_SVGAttn_Processor2_0):
    """
    Semantic Aware Permutation Attention
    """

    # centroids
    num_q_centroids = 0
    num_k_centroids = 0
    top_p_kmeans = 0
    min_kc_ratio = 0

    centroids_init = {}
    q_centroids = {}
    k_centroids = {}

    kmeans_iter_init = 0
    kmeans_iter_step = 0
    zero_step_kmeans_init = False

    logging_file = None

    @time_logging_decorator("Level 3.7 - kmeans init")
    def kmeans_init(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            query.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_q_centroids,
            max_iters=self.kmeans_iter_init,
        )
        klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_k_centroids,
            max_iters=self.kmeans_iter_init,
        )

        self.q_centroids[layer_idx] = qcentroids
        self.k_centroids[layer_idx] = kcentroids

        return (
            qlabels,
            qcentroids,
            qcluster_sizes,
            qiter,
            klabels,
            kcentroids,
            kcluster_sizes,
            kiter,
        )

    @time_logging_decorator("Level 3.7 - kmeans step")
    def kmeans_step(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            query.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_q_centroids,
            max_iters=self.kmeans_iter_step,
            init_centroids=self.q_centroids[layer_idx],
        )
        klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_k_centroids,
            max_iters=self.kmeans_iter_step,
            init_centroids=self.k_centroids[layer_idx],
        )

        self.q_centroids[layer_idx] = qcentroids
        self.k_centroids[layer_idx] = kcentroids

        return (
            qlabels,
            qcentroids,
            qcluster_sizes,
            qiter,
            klabels,
            kcentroids,
            kcluster_sizes,
            kiter,
        )

    @time_logging_decorator("Level 3.5 - kmeans clustering")
    def kmeans_clustering(self, query, key, layer_idx):
        if layer_idx not in self.centroids_init.keys():
            (
                qlabels,
                qcentroids,
                qcluster_sizes,
                qiter,
                klabels,
                kcentroids,
                kcluster_sizes,
                kiter,
            ) = self.kmeans_init(query, key, layer_idx)
            self.centroids_init[layer_idx] = True
            print(
                f"Centroids initialized at layer {layer_idx}. Init step: {self.kmeans_iter_init}"
            )
        else:
            assert self.centroids_init[layer_idx], (
                f"Centroids not initialized at layer {layer_idx}"
            )
            (
                qlabels,
                qcentroids,
                qcluster_sizes,
                qiter,
                klabels,
                kcentroids,
                kcluster_sizes,
                kiter,
            ) = self.kmeans_step(query, key, layer_idx)

        return (
            qlabels,
            qcentroids,
            qcluster_sizes,
            qiter,
            klabels,
            kcentroids,
            kcluster_sizes,
            kiter,
        )

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value, timestep, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()

        # 1. Kmeans clustering
        (
            qlabels,
            qcentroids,
            qcluster_sizes,
            qiter,
            klabels,
            kcentroids,
            kcluster_sizes,
            kiter,
        ) = self.kmeans_clustering(query, key, layer_idx)

        # 2. Identify dynamic map
        q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, self.num_q_centroids)
        k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, self.num_k_centroids)

        dynamic_map = identify_dynamic_map(
            qcentroids.view(cfg, num_heads, self.num_q_centroids, dim),
            kcentroids.view(cfg, num_heads, self.num_k_centroids, dim),
            q_cluster_sizes,
            k_cluster_sizes,
            self.top_p_kmeans,
            self.min_kc_ratio,
        )

        # 3. Permute the query, key, value
        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(
            query, qlabels, dim=2
        )
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(
            key, klabels, dim=2
        )
        v_permuted, _ = permute_tensor_by_labels_triton(
            value, klabels, dim=2, sorted_indices=k_sorted_indices
        )

        return (
            q_permuted,
            k_permuted,
            v_permuted,
            dynamic_map,
            q_cluster_sizes,
            k_cluster_sizes,
            q_sorted_indices,
        )

    @time_logging_decorator("Level 3 - dynamic map post processing")
    def dynamic_map_post_processing(
        self,
        q_perm,
        k_perm,
        v_perm,
        query,
        key,
        value,
        dyn_map,
        qc_sz_s,
        kc_sz_s,
        q_sorted_indices,
        video_length,
        context_length,
        prompt_length,
        unprompt_length,
    ):
        # Update the query, key, value
        query[:, :, :-context_length, :] = q_perm
        key[:, :, :-context_length, :] = k_perm
        value[:, :, :-context_length, :] = v_perm

        # Update the dynamic map
        dyn_map = F.pad(dyn_map, (0, 2, 0, 2), value=0)
        dyn_map[:, :, -2, :-1] = True
        dyn_map[:, :, :-1, -2] = True
        dyn_map[:, :, -1, -1] = True

        # Update the cluster sizes
        qc_sz_s = F.pad(qc_sz_s, (0, 2), value=0)
        qc_sz_s[:, :, -2] = prompt_length
        qc_sz_s[:, :, -1] = unprompt_length
        kc_sz_s = F.pad(kc_sz_s, (0, 2), value=0)
        kc_sz_s[:, :, -2] = prompt_length
        kc_sz_s[:, :, -1] = unprompt_length

        # Update the sorted indices
        q_sorted_indices = F.pad(q_sorted_indices, (0, context_length), value=0)
        q_sorted_indices[:, video_length:] = torch.arange(
            video_length, video_length + context_length, device=q_sorted_indices.device
        )

        q_sorted_indices = q_sorted_indices.unsqueeze(0)

        return query, key, value, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices

    @time_logging_decorator("Level 3 - prepare video part")
    def prepare_video_part(self, query, key, value):
        video_length = self.num_frame * self.frame_size
        query_video = query[:, :, :video_length, :].contiguous()
        key_video = key[:, :, :video_length, :].contiguous()
        value_video = value[:, :, :video_length, :].contiguous()

        attn_output = torch.zeros_like(query)
        return query_video, key_video, value_video, attn_output

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep: torch.Tensor,
        layer_idx: int,
        cu_max_seqlens: Tuple[torch.Tensor, torch.Tensor, int, int],
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

        prompt_length, context_length, num_frame, frame_size = (
            self.prompt_length,
            self.context_length,
            self.num_frame,
            self.frame_size,
        )

        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if timestep[0] >= int(self.first_times_fp):
            full_attention_flag = True

        # if self.layer_idx == 1:
        #     print(f"timestep[0]:{timestep[0]}, first times fp: {self.first_times_fp}, step_index: {step_index}")

        if full_attention_flag:
            if self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, layer_idx)

            output_hidden_states = self.flashinfer_attention(
                query, key, value, cu_max_seqlens
            )
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            # Due to Hunyuan's design, we need to split the query, key, value into 1. video part, 2. prompt part, 3. Unused prompt part
            video_length = num_frame * frame_size
            unprompt_length = context_length - prompt_length

            # 1. Video part
            query_video, key_video, value_video, attn_output = self.prepare_video_part(
                query, key, value
            )

            # Core logic
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = (
                self.semantic_aware_permutation(
                    query_video, key_video, value_video, timestep, layer_idx
                )
            )

            # Post-processing to make sure Part 1 and Part 2 can attend each other, while Part 3 is only attended by itself
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = (
                self.dynamic_map_post_processing(
                    q_perm,
                    k_perm,
                    v_perm,
                    query,
                    key,
                    value,
                    dyn_map,
                    qc_sz_s,
                    kc_sz_s,
                    q_sorted_indices,
                    video_length,
                    context_length,
                    prompt_length,
                    unprompt_length,
                )
            )

            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, is_cpu=False
            )

            # attn_output = apply_inverse_permutation(output_permuted, q_sorted_indices, dim=2)
            attn_output = apply_inverse_permutation_triton(
                output_permuted, q_sorted_indices, dim=2
            )

            # Save time, layer, density information to logging file
            if self.logging_file is not None:
                # Create log entry
                densities = density_calculation(dyn_map, qc_sz_s, kc_sz_s)

                avg_density = densities.mean().item()
                log_entry = {
                    "timestep": timestep[0].item(),
                    "step": step_index,
                    "layer": layer_idx,
                    "avg_density": avg_density,
                    "density": densities.tolist(),
                }

                # print(f"Time Step: {timestep[0].item()} Layer: {layer_idx} Density: {avg_density}")

                # Append to log file
                with open(self.logging_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

            return attn_output.reshape(cfg, num_heads, seq_len, dim)


def flashinfer_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
):
    """
    Launcher for the Flashinfer varlen kernel for HunyuanVideo.

    Args:
        q (torch.Tensor): Query tensor, shape [B, H, S, D].
        k (torch.Tensor): Key tensor, shape [B, H, S, D].
        v (torch.Tensor): Value tensor, shape [B, H, S, D].
        block_mask_map (torch.Tensor): Boolean mask, shape [B, H, qc_num, kc_num]. Currently must on CPU.
        block_row_sz (torch.Tensor): Query block sizes, shape [B, H, qc_num]. Currently must on CPU.
        block_col_sz (torch.Tensor): Key block sizes, shape [B, H, kc_num]. Currently must on CPU.
    """

    # Create block mask map
    B, H, S, D = q.shape
    block_row_sz = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    block_col_sz = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
    block_mask_map = torch.tensor(
        [
            [
                True,
                False,
            ],
            [False, True],
        ],
        device=q.device,
        dtype=torch.bool,
    )

    # Expand dims
    block_row_sz = block_row_sz.repeat(B, H, 1)
    block_col_sz = block_col_sz.repeat(B, H, 1)
    block_mask_map = block_mask_map.repeat(B, H, 1, 1)

    # Input shape check
    qc_num = block_row_sz.shape[-1]
    kc_num = block_col_sz.shape[-1]
    assert block_mask_map.shape == (B, H, qc_num, kc_num)

    # Check if block_col_sz and block_row_sz are the same for each head
    assert torch.all(block_col_sz.sum(dim=2) == block_col_sz.sum(dim=2)[0, 0])
    assert torch.all(block_row_sz.sum(dim=2) == block_row_sz.sum(dim=2)[0, 0])

    # Prepare flashinfer wrapper
    float_workspace_buffer = torch.empty(128 * 1024 * 1024, device=q.device)
    wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
        float_workspace_buffer, backend="auto"
    )

    # Reshape inputs to (B * H, ...)
    q = q.reshape(B * H, S, D)
    k = k.reshape(B * H, S, D)
    v = v.reshape(B * H, S, D)
    block_mask_map = block_mask_map.reshape(B * H, qc_num, kc_num)
    block_row_sz = block_row_sz.reshape(B * H, qc_num)
    block_col_sz = block_col_sz.reshape(B * H, kc_num)

    with flashinfer_patch_enabled():
        wrapper.plan(
            block_mask_map=block_mask_map,
            block_row_sz=block_row_sz,
            block_col_sz=block_col_sz,
            num_qo_heads=B * H,
            num_kv_heads=B * H,
            head_dim=D,
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
        )

    o = wrapper.run(q, k, v)  # [num_qo_heads, qo_len, head_dim]
    o = o.reshape(B, H, S, D)
    return o


class Hunyuan_EARAttn_Processor(Hunyuan_SAPAttn_Processor2_0):
    value_aware_routing = True
    attn_compensate = True

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value, _timestep, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()

        (
            qlabels,
            qcentroids,
            qcluster_sizes,
            _,
            klabels,
            kcentroids,
            kcluster_sizes,
            _,
        ) = self.kmeans_clustering(query, key, layer_idx)

        q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, self.num_q_centroids)
        k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, self.num_k_centroids)

        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(
            query, qlabels, dim=2
        )
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(
            key, klabels, dim=2
        )
        v_permuted, _ = permute_tensor_by_labels_triton(
            value, klabels, dim=2, sorted_indices=k_sorted_indices
        )
        vcentroids = None
        if self.value_aware_routing or self.attn_compensate:
            vcentroids = scatter_mean_fused(
                v_permuted.view(cfg, num_heads, seq_len, dim),
                k_cluster_sizes.view(cfg, num_heads, self.num_k_centroids),
            )

        return (
            q_permuted,
            k_permuted,
            v_permuted,
            q_cluster_sizes,
            k_cluster_sizes,
            q_sorted_indices,
            qcentroids.view(cfg, num_heads, self.num_q_centroids, dim),
            kcentroids.view(cfg, num_heads, self.num_k_centroids, dim),
            vcentroids.view(cfg, num_heads, self.num_k_centroids, dim)
            if vcentroids is not None
            else None,
        )

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep: torch.Tensor,
        layer_idx: int,
        cu_max_seqlens: Tuple[torch.Tensor, torch.Tensor, int, int],
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

        prompt_length, context_length, num_frame, frame_size = (
            self.prompt_length,
            self.context_length,
            self.num_frame,
            self.frame_size,
        )

        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        full_attention_flag = False
        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if timestep[0] >= int(self.first_times_fp):
            full_attention_flag = True

        if full_attention_flag:
            if self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, layer_idx)

            output_hidden_states = self.flashinfer_attention(
                query, key, value, cu_max_seqlens
            )
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        video_length = num_frame * frame_size
        unprompt_length = context_length - prompt_length

        query_video, key_video, value_video, _ = self.prepare_video_part(
            query, key, value
        )

        (
            q_perm,
            k_perm,
            v_perm,
            qc_sz_s,
            kc_sz_s,
            q_sorted_indices,
            qcentroids,
            kcentroids,
            vcentroids,
        ) = self.semantic_aware_permutation(
            query_video, key_video, value_video, timestep, layer_idx
        )

        if self.value_aware_routing:
            estimate_map = identify_dynamic_map_estimated(
                q_perm,
                k_perm,
                v_perm,
                qc_sz_s,
                kc_sz_s,
                qcentroids,
                kcentroids,
                vcentroids,
                top_p=self.top_p_kmeans,
                gamma=1,
                min_kc_ratio=self.min_kc_ratio,
            ).contiguous()
        else:
            estimate_map = identify_dynamic_map(
                qcentroids,
                kcentroids,
                qc_sz_s,
                kc_sz_s,
                self.top_p_kmeans,
                self.min_kc_ratio,
            ).contiguous()

        q_perm, k_perm, v_perm, estimate_map, qc_sz_s, kc_sz_s, q_sorted_indices = (
            self.dynamic_map_post_processing(
                q_perm,
                k_perm,
                v_perm,
                query,
                key,
                value,
                estimate_map,
                qc_sz_s,
                kc_sz_s,
                q_sorted_indices,
                video_length,
                context_length,
                prompt_length,
                unprompt_length,
            )
        )
        if self.attn_compensate:
            kcentroids = F.pad(kcentroids, (0, 0, 0, 2), value=0)
            vcentroids = F.pad(vcentroids, (0, 0, 0, 2), value=0)
            output_permuted = dynamic_block_sparse_prune_fwd_flashinfer(
                q_perm,
                k_perm,
                v_perm,
                kcentroids,
                vcentroids,
                estimate_map,
                qc_sz_s,
                kc_sz_s,
                is_cpu=False,
            )
        else:
            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm, estimate_map, qc_sz_s, kc_sz_s, is_cpu=False
            )
        attn_output = apply_inverse_permutation_triton(
            output_permuted, q_sorted_indices, dim=2
        )

        if self.logging_file is not None:
            densities = density_calculation(estimate_map, qc_sz_s, kc_sz_s)
            log_entry = {
                "timestep": timestep[0].item(),
                "step": step_index,
                "layer": layer_idx,
                "avg_density": densities.mean().item(),
                "density": densities.tolist(),
                "ear_value_aware_routing": self.value_aware_routing,
                "ear_attn_compensate": self.attn_compensate,
            }

            with open(self.logging_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

        return attn_output.reshape(cfg, num_heads, seq_len, dim)


class DenseProcessor(Hunyuan_SVGAttn_Processor2_0):
    """Use the optimized projection path with full SDPA."""

    def get_cu_max_seqlen(self, attention_mask, device):
        # SDPA consumes the original boolean mask directly.
        return attention_mask

    def attention_core_logic(
        self,
        query,
        key,
        value,
        timestep,
        layer_idx,
        attention_mask,
        step_index=None,
    ):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask
        )
