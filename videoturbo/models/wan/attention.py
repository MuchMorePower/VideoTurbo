from ...kmeans_utils import (
    dynamic_block_sparse_prune_fwd_flashinfer,
    identify_dynamic_map_estimated,
    scatter_mean_fused,
)
import json
from typing import Optional

import flashinfer
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from torch.nn.attention.flex_attention import (
    flex_attention,
)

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
from ...operator_kernel.forward_qk_rope import prepare_qkv
from ...timer import time_logging_decorator
from .placement import (
    ref_wan_hidden_states_placement,
    ref_wan_sparse_head_placement,
    wan_hidden_states_placement,
    wan_sparse_lse_placement,
    wan_sparse_head_placement,
)
from .utils import (
    create_block_mask_cached,
    flashinfer_sparse_attn_forward,
    gen_temporal_mask,
    generate_temporal_head_mask_mod,
)

from flash_attn import flash_attn_func
from ...attn_kernel.wan_kernel_cache import get_wan_dense_kernel, get_wan_sparse_kernel
from ...attn_kernel.triton_kernel.paro_kernels import (
    paro_reorder_qkv,
    paro_inverse_output,
    paro_reorder_lse,
)
from .paro_config import load_paro_layer

flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs"
)
torch._dynamo.config.cache_size_limit = 192 * 3
torch._dynamo.config.accumulated_cache_size_limit = 192 * 3


class WanAttn_SVGAttn_Processor2_0:
    version = None
    context_length = 0
    num_frame = 0
    frame_size = 0

    first_layers_fp = 0
    first_times_fp = 0

    num_sampled_rows = 32
    attention_masks = None
    sparsity = 0

    block_mask = None
    temporal_mask_metadata = None

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0."
            )

    @time_logging_decorator("Level 2 - qkv")
    def get_qkv(self, attn, hidden_states, encoder_hidden_states):
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        return query, key, value

    @time_logging_decorator("Level 2 - output")
    def get_o(self, attn, query, hidden_states, hidden_states_img):
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
        step_index: Optional[int] = None,
    ) -> torch.Tensor:
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            encoder_hidden_states_img = encoder_hidden_states[:, :257]
            encoder_hidden_states = encoder_hidden_states[:, 257:]
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query, key, value = self.get_qkv(attn, hidden_states, encoder_hidden_states)

        query, key, value = prepare_qkv(
            attn,
            query,
            key,
            value,
            rotary_emb,
            across_heads=True,
        )

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img = attn.add_k_proj(encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            value_img = attn.add_v_proj(encoder_hidden_states_img)

            key_img = key_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            value_img = value_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            hidden_states_img = F.scaled_dot_product_attention(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
            hidden_states_img = hidden_states_img.transpose(1, 2).flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        # # ============================== Save QKV ==============================
        # save_flag = timestep[0] % 4 == 0 and self.layer_idx % 4 == 0
        # print(f"save_flag: {save_flag}, timestep: {timestep[0]}, layer_idx: {self.layer_idx}")
        # save_dir = f"assets/videoturbo_tensors"
        # if save_flag:
        #     save_qkvx(query, key, value, hidden_states, save_dir, self.layer_idx, timestep[0].item())

        # ========================================================================
        if timestep is None:  # Cross Attention in Wan
            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        else:  # The main attention
            hidden_states = self.attention_core_logic(
                query, key, value, timestep, step_index=step_index
            )
        # ========================================================================

        hidden_states = self.get_o(attn, query, hidden_states, hidden_states_img)

        return hidden_states

    @time_logging_decorator("Level 3 - sample mse")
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

    @time_logging_decorator("Level 3 - sparse flex attention")
    def sparse_flex_attention(self, query, key, value, block_mask):
        return flex_attention(query, key, value, block_mask=block_mask)

    @time_logging_decorator("Level 3 - sparse flashinfer attention")
    def sparse_flashinfer_attention(self, query, key, value, temporal_mask_metadata):
        return flashinfer_sparse_attn_forward(query, key, value, temporal_mask_metadata)

    @time_logging_decorator("Level 3 - sparse head placement")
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
        query_out, key_out, value_out = ref_wan_sparse_head_placement(
            query, key, value, best_mask_idx, context_length, num_frame, frame_size
        )
        return query_out, key_out, value_out

    @time_logging_decorator("Level 3 - fast sparse head placement")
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
        wan_sparse_head_placement(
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

    @time_logging_decorator("Level 3 - hidden states placement")
    def hidden_states_placement(
        self,
        hidden_states,
        output_hidden_states,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):
        ref_wan_hidden_states_placement(
            hidden_states,
            output_hidden_states,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )

    @time_logging_decorator("Level 3 - fast hidden states placement")
    def fast_hidden_states_placement(
        self,
        hidden_states,
        output_hidden_states,
        best_mask_idx,
        context_length,
        num_frame,
        frame_size,
    ):
        wan_hidden_states_placement(
            hidden_states,
            output_hidden_states,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention_sdpa(self, query, key, value):
        if self.layer_idx == 1:
            print("sdpa")
        output_hidden_states = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )
        return output_hidden_states

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value):
        if self.layer_idx == 1:
            print("Full Attention")
        B, H, L, D = query.shape
        # [B, L, H, D]
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        output_hidden_states = flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            return_attn_probs=False,
        )
        output_hidden_states = output_hidden_states.reshape(B, L, H, D).transpose(1, 2)
        return output_hidden_states

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep,
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = (
            self.context_length,
            self.num_frame,
            self.frame_size,
        )
        # print(f"Step index: {step_index}")
        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if timestep[0] > self.first_times_fp:
            full_attention_flag = True

        if full_attention_flag:
            # output_hidden_states = self.flash_attention_sdpa(query, key, value)
            output_hidden_states = self.flash_attention(query, key, value)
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
            # hidden_states = self.sparse_flashinfer_attention(query_out, key_out, value_out, temporal_mask_metadata=self.temporal_mask_metadata)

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
    assert diag_width == multiplier, f"{diag_width} is not equivalent to {multiplier}"

    seq_len = context_length + num_frame * frame_size
    query, key, value = [
        torch.zeros((cfg_size, num_head, seq_len, head_dim), dtype=dtype, device=device)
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


def prepare_flashinfer_attention(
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
    assert diag_width == multiplier, f"{diag_width} is not equivalent to {multiplier}"

    temporal_mask_metadata = gen_temporal_mask(num_frame, frame_size, multiplier)

    return temporal_mask_metadata


class WanAttn_GSRS_Processor(WanAttn_SVGAttn_Processor2_0):
    search_step = [10, 20, 30, 40]
    prob_threshold = [0.95, 0.9, 0.85, 0.8]
    min_topk_ratio = [0.2, 0.2, 0.1, 0.1]
    # min_topk_ratio = 0.1
    best_mask_idx = None
    block_size = 128
    attn_compensate = True
    logging_file = None
    # One layout and one consumed mask per step, with branch-local LSE.
    # Legacy behavior remains SVG. PARO uses a fixed offline per-head profile.
    reorder_mode = "svg"
    paro_profile_path = None
    paro_allow_grid_transfer = False
    token_height = None
    token_width = None

    def reset_cache_data(self):
        self.cond_lse_cache = None
        self.cond_one_hot_mask = None
        self.cond_first_one_hot_mask = None

        self.uncond_lse_cache = None

        self.best_mask_idx = None

        self._paro_head_ids = None
        self._fixed_reorder_signature = None

        # The mask actually consumed by the first CFG forward of a step. The
        # second forward must use this mask, not the newly-built next-step mask.
        self._shared_step_one_hot_mask = None
        self._shared_step_mask_step = None

        # cfg 状态区分, 区分目前是有条件还是无条件
        self._last_processed_step = None
        self.current_mode = "cond"

    def _branch_lse(self):
        return (
            self.cond_lse_cache
            if self.current_mode == "cond"
            else self.uncond_lse_cache
        )

    def _check_reorder_mode(self):
        if self.reorder_mode not in {"none", "svg", "paro", "hilbert_3d"}:
            raise ValueError(f"Unknown GSRS reorder mode: {self.reorder_mode}")
        signature = (
            self.reorder_mode,
            str(self.paro_profile_path),
            self.num_frame,
            self.frame_size,
            self.token_height,
            self.token_width,
            self.context_length,
            self.block_size,
            self.paro_allow_grid_transfer,
        )
        if (
            self._fixed_reorder_signature is not None
            and signature != self._fixed_reorder_signature
        ):
            raise RuntimeError(
                "GSRS layout/config cannot change after first search; reset caches first"
            )
        return signature

    def _first_search_layout(self, query, key, value):
        if self.reorder_mode == "svg":
            return torch.argmin(self.sample_mse(query, key, value), dim=0)
        if not self.paro_profile_path or self.context_length != 0:
            raise ValueError(
                "Wan PARO requires a profile path and image-only self-attention"
            )
        if self.token_height is None or self.token_width is None:
            raise ValueError(
                "PARO requires token_height/token_width from the patchified latent grid"
            )
        if self.frame_size != self.token_height * self.token_width:
            raise ValueError("PARO token grid does not match frame_size")
        if self._paro_head_ids is None:
            ids = load_paro_layer(
                self.paro_profile_path,
                self.layer_idx,
                query.shape[1],
                self.num_frame,
                self.token_height,
                self.token_width,
                self.block_size,
                allow_grid_transfer=self.paro_allow_grid_transfer,
            )
            self._paro_head_ids = torch.tensor(
                ids, device=query.device, dtype=torch.int32
            ).reshape(1, -1)
        return self._paro_head_ids

    @time_logging_decorator("Level 3 - sparse head LSE placement")
    def sparse_head_lse_placement(
        self, lse, best_mask_idx, context_length, num_frame, frame_size
    ):
        """Apply the Q/K/V head-wise token permutation to an [H, B * L] LSE tensor."""
        cfg, num_heads = best_mask_idx.shape
        seq_len = context_length + num_frame * frame_size
        assert lse.shape == (num_heads, cfg * seq_len)

        if self.reorder_mode == "paro":
            return paro_reorder_lse(
                lse,
                best_mask_idx,
                num_frame,
                self.token_height,
                self.token_width,
                batch_size=cfg,
            )

        lse_bhl = lse.reshape(num_heads, cfg, seq_len).transpose(0, 1).contiguous()
        lse_out_bhl = torch.empty_like(lse_bhl)
        wan_sparse_lse_placement(
            lse_bhl,
            lse_out_bhl,
            best_mask_idx,
            context_length,
            num_frame,
            frame_size,
        )
        return (
            lse_out_bhl.transpose(0, 1).reshape(num_heads, cfg * seq_len).contiguous()
        )

    def set_cfg_mode(self, step_index):
        assert step_index is not None
        if step_index == self._last_processed_step:
            self.current_mode = "uncond"
            self._last_processed_step = None
        else:
            self.current_mode = "cond"
            self._last_processed_step = step_index

    @time_logging_decorator("Level 3 - GSRS Dense Flash Attention with LSE")
    def flash_attention(self, query, key, value):
        """GSRS-only FlashAttention override; cache LSE in original Q order.

        The first search permutes this dense LSE once. Subsequent sparse
        forwards produce and cache LSE directly in the fixed reordered layout.
        """
        if self.layer_idx == 1:
            print("Full Attention")
        if self.current_mode not in {"cond", "uncond"}:
            raise RuntimeError(f"Unsupported CFG mode: {self.current_mode}")
        batch_size, num_heads, seq_len, _ = query.shape
        output, lse, _ = flash_attn_func(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            return_attn_probs=True,
        )
        if tuple(lse.shape) == (batch_size, num_heads, seq_len):
            lse = lse.transpose(0, 1).reshape(num_heads, batch_size * seq_len)
        elif tuple(lse.shape) != (num_heads, batch_size * seq_len):
            raise RuntimeError(
                f"Unexpected GSRS dense LSE shape {tuple(lse.shape)}; expected "
                f"[{batch_size}, {num_heads}, {seq_len}] or "
                f"[{num_heads}, {batch_size * seq_len}]"
            )
        lse = lse.to(dtype=torch.float32).contiguous()
        if self.current_mode == "cond":
            self.cond_lse_cache = lse
        else:
            self.uncond_lse_cache = lse
        return output.transpose(1, 2)

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def dense_flash_attention(self, query, key, value):
        B, H, L, D = query.shape

        output_hidden_states, lse = get_wan_dense_kernel(query).forward(
            query=query, key=key, value=value, return_lse=True
        )
        # lse shape [H, B * L]
        if self.current_mode == "cond":
            self.cond_lse_cache = lse
        elif self.current_mode == "uncond":
            self.uncond_lse_cache = lse

        return output_hidden_states.reshape(B, H, L, D)

    @time_logging_decorator("Level 3 - Sparse Varlen Flash Attention")
    def sparse_varlen_flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        one_hot_mask: torch.Tensor,
        lse_cache: torch.Tensor,
        is_search_step: bool,
    ):
        """
        Input qkv is [B, H, L, D]
        Return output_hidden_states which is [B, H, L, D], block_importance_map which is [B, H, Q_Block, K_Block]
        """
        B, H, L, D = query.shape

        seqlens_q = query.shape[2]
        seqlens_k = key.shape[2]

        cu_seqlens_q = torch.tensor(
            [0, seqlens_q], dtype=torch.int32, device=query.device
        )
        cu_seqlens_k = torch.tensor(
            [0, seqlens_k], dtype=torch.int32, device=query.device
        )

        output_hidden_states, lse, block_importance_map = get_wan_sparse_kernel(
            query
        ).forward(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=L,
            one_hot_mask=one_hot_mask,
            return_lse=True,
            lse_cache=lse_cache,
            is_search=is_search_step,
        )
        # lse shape [H, B * L]
        if self.current_mode == "cond":
            self.cond_lse_cache = lse
        elif self.current_mode == "uncond":
            self.uncond_lse_cache = lse

        return output_hidden_states.reshape(B, H, L, D), block_importance_map

    @time_logging_decorator("Level 3 - prepare one hot mask for compute")
    def prepare_one_hot_mask(self, query, key, is_search_step, is_first_search):
        """
        Prepare one_hot_mask for compute, not for building one_hot_mask based on the block importance map
        """
        B, H, L_q, D = query.shape
        _, _, L_k, D = key.shape

        q_block_num = (L_q + self.block_size - 1) // self.block_size
        k_block_num = (L_k + self.block_size - 1) // self.block_size

        if is_search_step is True and is_first_search is True:
            # prepare full attention for first search
            sparse_one_hot_mask = torch.ones(
                [B, H, q_block_num, k_block_num], dtype=torch.bool, device=query.device
            )
            if self.layer_idx == 1:
                print("using full attention for first search")

        elif is_search_step is True and is_first_search is False:
            sparse_one_hot_mask = self.cond_first_one_hot_mask
        else:
            sparse_one_hot_mask = self.cond_one_hot_mask
        if sparse_one_hot_mask is None:
            raise RuntimeError("Missing conditional GSRS mask")

        return sparse_one_hot_mask

    @time_logging_decorator("Level 3.5 - build one_hot_mask")
    def build_one_hot_mask(
        self,
        block_importance_map: torch.Tensor,
        prob_threshold: float,
        min_topk_ratio: float,
        frame_size: int,
        is_search_step: bool,
        is_first_search_step: bool,
    ):
        """
        build sparse one_hot_mask based on block_importance_map and Top-p Strategy
        we set min_topk_ratio (Top-k) to avoid discarding too much blocks
        we may support head-wise Top-k (set min_topk_ratio as a tensor) in the future
        we should add first-frame sink to protect the generation quality
        """
        if is_search_step or is_first_search_step:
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
                torch.tensor(
                    num_min_topk_blocks,
                    device=num_blocks_needed.device,
                    dtype=num_blocks_needed.dtype,
                ),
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
            # text sink
            sparse_one_hot_mask[:, :, :, -2:] = True
            sparse_one_hot_mask[:, :, -2:, :] = True

            self.cond_one_hot_mask = sparse_one_hot_mask
            if is_first_search_step:
                self.cond_first_one_hot_mask = sparse_one_hot_mask

            return sparse_one_hot_mask

        return None

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep,
        step_index: Optional[int] = None,
    ):
        signature = self._check_reorder_mode()
        if self.reorder_mode == "hilbert_3d" and not getattr(
            self, "_gsrs_hilbert_active", False
        ):
            raise RuntimeError(
                "hilbert_3d requires the enabled DiT boundary layout, not standalone attention"
            )
        if self.reorder_mode in {"none", "hilbert_3d"}:
            result = self.attention_core_logic_without_permutation(
                query, key, value, timestep, step_index=step_index
            )
            if self.cond_first_one_hot_mask is not None:
                self._fixed_reorder_signature = signature
            return result
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = (
            self.context_length,
            self.num_frame,
            self.frame_size,
        )
        assert cfg == 1, "Batch size must be 1 for block sparse attention"
        assert step_index is not None
        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        self.set_cfg_mode(step_index=step_index)

        if len(self.search_step) == 0:
            # return self.dense_flash_attention(query, key, value).reshape(cfg, num_heads, seq_len, dim)
            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        first_search_step = min(self.search_step)
        full_attention_flag = (
            step_index < first_search_step or self.layer_idx < self.first_layers_fp
        )
        if full_attention_flag:
            # return self.dense_flash_attention(query, key, value).reshape(cfg, num_heads, seq_len, dim)
            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        is_search_step = step_index in self.search_step
        shared_mask_follower = self.current_mode == "uncond"
        lse_cache = self._branch_lse()
        first_one_hot_mask = self.cond_first_one_hot_mask
        best_mask_idx = self.best_mask_idx
        is_first_search = (
            is_search_step
            and step_index == first_search_step
            and first_one_hot_mask is None
        )
        execute_mask_search = is_search_step and not shared_mask_follower

        if isinstance(self.prob_threshold, (list, tuple)):
            threshold_idx = (
                sum(step_index >= search_step for search_step in self.search_step) - 1
            )
            threshold_idx = max(0, min(threshold_idx, len(self.prob_threshold) - 1))
            current_prob = self.prob_threshold[threshold_idx]
        else:
            current_prob = self.prob_threshold

        if isinstance(self.min_topk_ratio, (list, tuple)):
            ratio_idx = (
                sum(step_index >= search_step for search_step in self.search_step) - 1
            )
            ratio_idx = max(0, min(ratio_idx, len(self.min_topk_ratio) - 1))
            current_min_topk_ratio = self.min_topk_ratio[ratio_idx]
        else:
            current_min_topk_ratio = self.min_topk_ratio

        if shared_mask_follower:
            assert self._shared_step_mask_step == step_index, (
                "Shared CFG mask mode expects the conditional forward to run "
                f"before the unconditional forward at step {step_index}"
            )
            assert self._shared_step_one_hot_mask is not None
            one_hot_mask = self._shared_step_one_hot_mask
        else:
            one_hot_mask = self.prepare_one_hot_mask(
                query=query,
                key=key,
                is_search_step=is_search_step,
                is_first_search=is_first_search,
            )
            self._shared_step_one_hot_mask = one_hot_mask
            self._shared_step_mask_step = step_index

        if is_first_search:
            best_mask_idx = self._first_search_layout(query, key, value)
            self.best_mask_idx = best_mask_idx
            self._fixed_reorder_signature = signature
            assert lse_cache is not None, (
                f"Missing {self.current_mode} dense LSE cache before first GSRS search at step {step_index}"
            )
            lse_cache = self.sparse_head_lse_placement(
                lse_cache, best_mask_idx, context_length, num_frame, frame_size
            )
        elif shared_mask_follower and step_index == first_search_step:
            # Conditional identified the shared SVG layout. Unconditional dense
            # LSE is still in original token order and must be permuted once.
            assert best_mask_idx is not None, "Conditional SVG head layout is missing"
            assert lse_cache is not None, "Unconditional dense LSE cache is missing"
            lse_cache = self.sparse_head_lse_placement(
                lse_cache, best_mask_idx, context_length, num_frame, frame_size
            )
        else:
            assert best_mask_idx is not None, (
                f"Missing {self.current_mode} SVG head layout before GSRS step {step_index}"
            )
            assert lse_cache is not None, (
                f"Missing {self.current_mode} LSE cache before GSRS step {step_index}"
            )
            self.best_mask_idx = best_mask_idx

        if self.reorder_mode == "paro":
            query_out, key_out, value_out = paro_reorder_qkv(
                query,
                key,
                value,
                best_mask_idx,
                num_frame,
                self.token_height,
                self.token_width,
            )
        else:
            query_out, key_out, value_out = (
                torch.empty_like(query),
                torch.empty_like(key),
                torch.empty_like(value),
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

        hidden_states, block_importance_map = self.sparse_varlen_flash_attention(
            query=query_out,
            key=key_out,
            value=value_out,
            one_hot_mask=one_hot_mask,
            lse_cache=lse_cache,
            is_search_step=execute_mask_search,
        )

        if self.attn_compensate and step_index > first_search_step:
            sparse_lse = self._branch_lse()
            hidden_states = gsrs_value_centroid_compensation(
                query_out,
                key_out,
                value_out,
                hidden_states,
                sparse_lse,
                one_hot_mask,
                block_size=self.block_size,
            )

        if execute_mask_search:
            self.build_one_hot_mask(
                block_importance_map=block_importance_map,
                prob_threshold=current_prob,
                min_topk_ratio=current_min_topk_ratio,
                frame_size=frame_size,
                is_search_step=True,
                is_first_search_step=is_first_search,
            )

        if self.reorder_mode == "paro":
            output_hidden_states = paro_inverse_output(
                hidden_states,
                best_mask_idx,
                num_frame,
                self.token_height,
                self.token_width,
            )
        else:
            output_hidden_states = torch.empty_like(hidden_states)
            self.fast_hidden_states_placement(
                hidden_states,
                output_hidden_states,
                best_mask_idx,
                context_length,
                num_frame,
                frame_size,
            )

        if self.logging_file is not None:
            current_mask = self.cond_one_hot_mask
            if current_mask is not None:
                total_blocks_per_head = current_mask.shape[2] * current_mask.shape[3]
                head_densities = (
                    current_mask.sum(dim=(2, 3)).float() / total_blocks_per_head
                )
                log_entry = {
                    "timestep": timestep[0].item(),
                    "step": step_index,
                    "prob_threshold": current_prob,
                    "min_topk_ratio": current_min_topk_ratio,
                    "mode": self.current_mode,
                    "layer": self.layer_idx,
                    "avg_density": head_densities.mean().item(),
                    "density": head_densities[0].tolist(),
                }
                with open(self.logging_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

        return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic_without_permutation(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep,
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = (
            self.context_length,
            self.num_frame,
            self.frame_size,
        )
        assert cfg == 1, "Batch size must be 1 for block sparse attention"
        assert step_index is not None
        assert seq_len == context_length + num_frame * frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        self.set_cfg_mode(step_index=step_index)

        if len(self.search_step) == 0:
            return self.dense_flash_attention(query, key, value).reshape(
                cfg, num_heads, seq_len, dim
            )

        first_search_step = min(self.search_step)

        full_attention_flag = False

        if step_index < first_search_step:
            full_attention_flag = True
        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True

        is_search_step = step_index in self.search_step
        shared_mask_follower = self.current_mode == "uncond"
        first_one_hot_mask = self.cond_first_one_hot_mask
        is_first_search = (
            is_search_step
            and step_index == first_search_step
            and first_one_hot_mask is None
        )
        execute_mask_search = is_search_step and not shared_mask_follower

        if isinstance(self.prob_threshold, (list, tuple)):
            threshold_idx = (
                sum(step_index >= search_step for search_step in self.search_step) - 1
            )
            threshold_idx = max(0, min(threshold_idx, len(self.prob_threshold) - 1))
            current_prob = self.prob_threshold[threshold_idx]
        else:
            current_prob = self.prob_threshold

        if isinstance(self.min_topk_ratio, (list, tuple)):
            ratio_idx = (
                sum(step_index >= search_step for search_step in self.search_step) - 1
            )
            ratio_idx = max(0, min(ratio_idx, len(self.min_topk_ratio) - 1))
            current_min_topk_ratio = self.min_topk_ratio[ratio_idx]
        else:
            current_min_topk_ratio = self.min_topk_ratio

        if full_attention_flag:
            output_hidden_states = self.dense_flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            if shared_mask_follower:
                assert self._shared_step_mask_step == step_index, (
                    "Shared CFG mask mode expects the conditional forward to run "
                    f"before the unconditional forward at step {step_index}"
                )
                assert self._shared_step_one_hot_mask is not None
                _one_hot_mask = self._shared_step_one_hot_mask
            else:
                _one_hot_mask = self.prepare_one_hot_mask(
                    query=query,
                    key=key,
                    is_search_step=is_search_step,
                    is_first_search=is_first_search,
                )
                self._shared_step_one_hot_mask = _one_hot_mask
                self._shared_step_mask_step = step_index
            lse_out = (
                self.cond_lse_cache
                if self.current_mode == "cond"
                else self.uncond_lse_cache
            )

            output_hidden_states, block_importance_map = (
                self.sparse_varlen_flash_attention(
                    query=query,
                    key=key,
                    value=value,
                    one_hot_mask=_one_hot_mask,
                    lse_cache=lse_out,
                    is_search_step=execute_mask_search,
                )
            )

            if self.attn_compensate and step_index > first_search_step:
                sparse_lse = self._branch_lse()
                output_hidden_states = gsrs_value_centroid_compensation(
                    query,
                    key,
                    value,
                    output_hidden_states,
                    sparse_lse,
                    _one_hot_mask,
                    block_size=self.block_size,
                )

            if execute_mask_search:
                self.build_one_hot_mask(
                    block_importance_map=block_importance_map,
                    prob_threshold=current_prob,
                    min_topk_ratio=current_min_topk_ratio,
                    frame_size=frame_size,
                    is_search_step=True,
                    is_first_search_step=is_first_search,
                )

            if self.logging_file is not None and self.cond_one_hot_mask is not None:
                one_hot_mask = self.cond_one_hot_mask
                q_blocks = one_hot_mask.shape[2]
                k_blocks = one_hot_mask.shape[3]
                total_blocks_per_head = q_blocks * k_blocks

                head_densities_tensor = (
                    one_hot_mask.sum(dim=(2, 3)).float() / total_blocks_per_head
                )
                densities_list = head_densities_tensor[
                    0
                ].tolist()  # 每个 Head 的稠密度列表
                avg_density = head_densities_tensor.mean().item()  # 全层的平均稠密度

                log_entry = {
                    "timestep": timestep[0].item(),
                    "step": step_index,
                    "prob_threshold": current_prob,
                    "min_topk_ratio": self.min_topk_ratio,
                    "mode": self.current_mode,
                    "layer": self.layer_idx,
                    "avg_density": avg_density,
                    "density": densities_list,
                }
                with open(self.logging_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)


# ---- Semantic Aware Permutation Processor ----
class WanAttn_SAPAttn_Processor(WanAttn_SVGAttn_Processor2_0):
    num_layers = 0
    num_q_centroids = 0
    num_k_centroids = 0
    top_p_kmeans = 0
    min_kc_ratio = 0

    centroids_init = False
    q_centroids = None
    k_centroids = None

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

        self.q_centroids = qcentroids
        self.k_centroids = kcentroids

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
            init_centroids=self.q_centroids,
        )
        klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key.view(cfg * num_heads, seq_len, dim),
            n_clusters=self.num_k_centroids,
            max_iters=self.kmeans_iter_step,
            init_centroids=self.k_centroids,
        )

        self.q_centroids = qcentroids
        self.k_centroids = kcentroids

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
        if not self.centroids_init:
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
            self.centroids_init = True
            print(
                f"Centroids initialized at layer {layer_idx}. Init step: {self.kmeans_iter_init}"
            )
        else:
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
    def semantic_aware_permutation(self, query, key, value):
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
        ) = self.kmeans_clustering(query, key, self.layer_idx)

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
        v_permuted, v_sorted_indices = permute_tensor_by_labels_triton(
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

    @time_logging_decorator("Level 3 - Dense Flashinfer Attention")
    def flashinfer_attention(self, query, key, value):

        cfg, num_heads, seq_len, dim = query.size()

        query = query.flatten(0, 1).permute(1, 0, 2)
        key = key.flatten(0, 1).permute(1, 0, 2)
        value = value.flatten(0, 1).permute(1, 0, 2)

        o, o_lse = flashinfer.single_prefill_with_kv_cache(
            query,
            key,
            value,
            causal=False,
            return_lse=True,
        )

        o = o.permute(1, 0, 2).reshape(cfg, num_heads, seq_len, dim)

        return o

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        timestep,
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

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
        if timestep[0] > self.first_times_fp:
            full_attention_flag = True

        if full_attention_flag:
            if self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, self.layer_idx)

            # output_hidden_states = self.flash_attention_sdpa(query, key, value)
            output_hidden_states = self.flash_attention(query, key, value)
            # output_hidden_states = self.flashinfer_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        else:
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = (
                self.semantic_aware_permutation(query, key, value)
            )

            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, is_cpu=False
            )

            attn_output = apply_inverse_permutation_triton(
                output_permuted, q_sorted_indices, dim=2
            )

            # Save time, layer, density information to logging file
            if self.logging_file is not None:
                with time_logging_decorator(
                    "Level 3 - density calculation and logging"
                ):
                    # 4. Calculate density
                    densities = density_calculation(dyn_map, qc_sz_s, kc_sz_s)

                    avg_density = densities.mean().item()
                    log_entry = {
                        "timestep": timestep[0].item(),
                        "layer": self.layer_idx,
                        "avg_density": avg_density,
                        "density": densities.tolist(),
                    }

                    # print(f"Time Step: {timestep[0].item()} Layer: {self.layer_idx} Density: {avg_density}")

                    with open(self.logging_file, "a") as f:
                        f.write(json.dumps(log_entry) + "\n")

            return attn_output.reshape(cfg, num_heads, seq_len, dim)


class WanAttn_EARAttn_Processor(WanAttn_SAPAttn_Processor):
    min_k_ratio = 1

    value_aware_routing = True
    attn_compensate = True

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value):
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
        ) = self.kmeans_clustering(query, key, self.layer_idx)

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
        timestep,
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for kmeans block sparse attention"

        context_length, num_frame, frame_size = (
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
        if timestep[0] > self.first_times_fp:
            full_attention_flag = True

        if full_attention_flag:
            if self.zero_step_kmeans_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.kmeans_clustering(query_video, key_video, self.layer_idx)

            # output_hidden_states = self.flash_attention_sdpa(query, key, value)
            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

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
        ) = self.semantic_aware_permutation(query, key, value)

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

        if self.attn_compensate:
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
            with time_logging_decorator("Level 3 - density calculation and logging"):
                densities = density_calculation(estimate_map, qc_sz_s, kc_sz_s)
                log_entry = {
                    "timestep": timestep[0].item(),
                    "step": step_index,
                    "layer": self.layer_idx,
                    "avg_density": densities.mean().item(),
                    "density": densities.tolist(),
                    "ear_value_aware_routing": self.value_aware_routing,
                    "ear_attn_compensate": self.attn_compensate,
                }

                with open(self.logging_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

        return attn_output.reshape(cfg, num_heads, seq_len, dim)


class DenseProcessor(WanAttn_SVGAttn_Processor2_0):
    """Use the optimized projection path with full SDPA."""

    def attention_core_logic(
        self,
        query,
        key,
        value,
        timestep,
        step_index=None,
    ):
        return F.scaled_dot_product_attention(query, key, value)
