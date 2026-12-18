"""PARK++ hyvideo: PDDP fixed-Q and selectable KV grouping."""

import json
from typing import Optional, Tuple

import torch
from .park_attention import Hunyuan_PARKAttn_Processor2_0
from ...parkpp import ParkPlusPlusMixin
from ...timer import time_logging_decorator
from ...park_kmeans_utils import density_calculation
from ...kernels.triton.park_permute import (
    apply_inverse_permutation_triton,
    permute_tensor_by_labels_triton,
)


class Hunyuan_PARKPlusPlus_Processor2_0(
    ParkPlusPlusMixin, Hunyuan_PARKAttn_Processor2_0
):
    @time_logging_decorator("Level 3.5 - PARK++ clustering")
    def refresh_clustering(self, query, key, layer_idx):
        k_init = self.k_centroids.get(layer_idx)
        q_centroids, cache = self._parkpp_cluster(
            query,
            key,
            k_init,
            k_init is not None,
        )
        self.q_centroids[layer_idx] = q_centroids
        self.cached_clustering_data = cache
        return cache

    @time_logging_decorator("Level 2 - PARK++ attention core logic")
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
        cfg, num_heads, seq_len, dim = query.shape
        assert cfg == 1, "Batch size must be 1 for PARK block sparse attention"
        if step_index is None:
            raise ValueError(
                "PARK requires step_index for search/clustering scheduling."
            )
        step_index = int(step_index)

        if self._last_step_index is not None and step_index < self._last_step_index:
            self.reset_cache_data()
        self._cfg_follower = self._last_step_index == step_index
        self._last_step_index = step_index

        prompt_length, context_length, num_frame, frame_size = (
            self.prompt_length,
            self.context_length,
            self.num_frame,
            self.frame_size,
        )
        expected_length = context_length + num_frame * frame_size
        assert seq_len == expected_length, (
            f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"
        )

        # Run dense before the first search, then reuse the
        # latest layout/mask between explicitly configured refresh steps.
        if self.layer_idx < self.first_layers_fp or step_index < min(self.search_step):
            # output = self.flashinfer_attention(query, key, value, cu_max_seqlens)
            output = self.flash_attention(query, key, value, cu_max_seqlens)
            return output.reshape(cfg, num_heads, seq_len, dim)

        video_length = num_frame * frame_size
        if self._cfg_follower:
            # Negative text can have a different valid length from positive text.
            prompt_length = int(cu_max_seqlens[0][1].item()) - video_length
        unprompt_length = context_length - prompt_length
        query_video, key_video, value_video, _ = self.prepare_video_part(
            query, key, value
        )
        q_order, k_order, qcluster_sizes, kcluster_sizes = self.get_clustering_layout(
            query_video, key_video, layer_idx, step_index
        )

        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(
            query_video, None, dim=2, sorted_indices=q_order
        )
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(
            key_video, None, dim=2, sorted_indices=k_order
        )
        v_permuted, _ = permute_tensor_by_labels_triton(
            value_video, None, dim=2, sorted_indices=k_sorted_indices
        )

        is_search_step = step_index in self.search_step
        current_probability = self._probability_for_step(
            self.prob_threshold, self.search_step, step_index
        )
        if self.sparse_mask is None or (is_search_step and not self._cfg_follower):
            kcluster_sizes = self.refresh_sparse_mask(
                q_permuted,
                key_video,
                k_permuted,
                k_sorted_indices,
                qcluster_sizes,
                kcluster_sizes,
                layer_idx,
                current_probability,
            )

        (
            q_permuted,
            k_permuted,
            v_permuted,
            dynamic_map,
            qcluster_sizes,
            kcluster_sizes,
            q_sorted_indices,
        ) = self.dynamic_map_post_processing(
            q_permuted,
            k_permuted,
            v_permuted,
            query,
            key,
            value,
            self.sparse_mask,
            qcluster_sizes,
            kcluster_sizes,
            q_sorted_indices,
            video_length,
            context_length,
            prompt_length,
            unprompt_length,
        )

        output_permuted = self.parkpp_attention(
            q_permuted,
            k_permuted,
            v_permuted,
            dynamic_map,
            qcluster_sizes,
            kcluster_sizes,
            video_length=video_length,
            prompt_length=prompt_length,
        )
        output = apply_inverse_permutation_triton(
            output_permuted, q_sorted_indices, dim=2
        )

        if self.logging_file is not None:
            densities = density_calculation(dynamic_map, qcluster_sizes, kcluster_sizes)
            log_entry = {
                "timestep": timestep[0].item(),
                "step": step_index,
                "layer": layer_idx,
                "prob_threshold": current_probability,
                "avg_density": densities.mean().item(),
                "density": densities.tolist(),
                "key_metric_mode": self.key_metric_mode,
                "query_clustering_mode": "key_aware",
                "key_clustering_mode": "query_aware",
                "router_query_mode": "per_query",
                "router_backend": self.router_backend,
                "router_backend_resolved": self._last_router_backend,
                "attn_compensate": bool(self.attn_compensate),
                **self.parkpp_log_config(),
            }
            with open(self.logging_file, "a") as file:
                file.write(json.dumps(log_entry) + "\n")

        return output.reshape(cfg, num_heads, seq_len, dim)
