"""PARK++ wan: PDDP fixed-Q and selectable KV grouping."""

import json
from typing import Optional

import torch
from .park_attention import WanAttn_PARKAttn_Processor
from ...parkpp import ParkPlusPlusMixin
from ...timer import time_logging_decorator
from ...park_kmeans_utils import density_calculation
from ...kernels.triton.park_permute import (
    apply_inverse_permutation_triton,
    permute_tensor_by_labels_triton,
)


class WanAttn_PARKPlusPlus_Processor(ParkPlusPlusMixin, WanAttn_PARKAttn_Processor):
    @time_logging_decorator("Level 3.5 - PARK++ clustering")
    def refresh_clustering(self, query, key):
        q_init, k_init = self.q_centroids, self.k_centroids
        q_centroids, cache = self._parkpp_cluster(
            query,
            key,
            k_init,
            q_init is not None and k_init is not None,
        )
        self.q_centroids = q_centroids
        self.clustering_cache = cache
        return cache

    @time_logging_decorator("Level 2 - PARK++ attention core logic")
    def attention_core_logic(
        self,
        query,
        key,
        value,
        timestep,
        step_index: Optional[int] = None,
    ):
        cfg, num_heads, seq_len, dim = query.shape
        assert cfg == 1, "Wan PARK currently expects batch size 1."
        assert self.context_length == 0, (
            "Wan PARK expects image self-attention without text context."
        )
        assert seq_len == self.num_frame * self.frame_size, (
            f"Query Shape: {seq_len} is not equivalent to {self.num_frame} * {self.frame_size}"
        )

        if step_index is None:
            return self.flash_attention(query, key, value).reshape(
                cfg, num_heads, seq_len, dim
            )
        step_index = int(step_index)
        if self._last_seen_step is not None and step_index < self._last_seen_step:
            self.reset_cache_data()
        self.set_cfg_mode(step_index)
        self._last_seen_step = step_index

        if self.layer_idx < self.first_layers_fp or step_index < min(self.search_step):
            return self.flash_attention(query, key, value).reshape(
                cfg, num_heads, seq_len, dim
            )

        (
            q_order,
            k_order,
            qcluster_sizes,
            kcluster_sizes,
        ) = self.get_clustering_layout(query, key, step_index)
        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(
            query, None, dim=2, sorted_indices=q_order
        )
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(
            key, None, dim=2, sorted_indices=k_order
        )
        v_permuted, _ = permute_tensor_by_labels_triton(
            value, None, dim=2, sorted_indices=k_sorted_indices
        )

        is_search_step = step_index in set(int(step) for step in self.search_step)
        current_probability = self._probability_for_step(
            self.prob_threshold, self.search_step, step_index
        )
        sparse_mask = self.sparse_mask
        if self.current_mode == "cond" and (is_search_step or sparse_mask is None):
            sparse_mask, kcluster_sizes = self.refresh_sparse_mask(
                q_permuted,
                key,
                k_permuted,
                k_sorted_indices,
                qcluster_sizes,
                kcluster_sizes,
                current_probability,
            )
            self.sparse_mask = sparse_mask
        if sparse_mask is None:
            raise RuntimeError("Missing conditional PARK mask")

        output_permuted = self.parkpp_attention(
            q_permuted,
            k_permuted,
            v_permuted,
            sparse_mask,
            qcluster_sizes,
            kcluster_sizes,
        )
        output = apply_inverse_permutation_triton(
            output_permuted, q_sorted_indices, dim=2
        )

        if self.logging_file is not None:
            densities = density_calculation(sparse_mask, qcluster_sizes, kcluster_sizes)
            log_entry = {
                "timestep": timestep[0].item()
                if torch.is_tensor(timestep)
                else timestep,
                "step": step_index,
                "layer": self.layer_idx,
                "mode": self.current_mode,
                "cfg_cache_mode": "shared_all",
                "prob_threshold": current_probability,
                "avg_density": densities.mean().item(),
                "query_clustering_mode": "key_aware",
                "key_clustering_mode": "query_aware",
                "density": densities.tolist(),
                "key_metric_mode": self.key_metric_mode,
                "router_query_mode": "per_query",
                "router_backend": self.router_backend,
                "router_backend_resolved": self._last_router_backend,
                "attn_compensate": bool(self.attn_compensate),
                **self.parkpp_log_config(),
            }
            with open(self.logging_file, "a") as file:
                file.write(json.dumps(log_entry) + "\n")

        return output.reshape(cfg, num_heads, seq_len, dim)
