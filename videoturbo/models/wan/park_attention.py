"""Standalone PARK processor."""

import json
from typing import Optional
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from ...kernels.triton.park_permute import (
    apply_inverse_permutation_triton,
    permute_tensor_by_labels_triton,
)
from ...attn_kernel.park_value_centroid_compensation import (
    park_value_centroid_compensated_attention,
)
from ...park_kmeans_utils import (
    batch_kmeans_Euclid,
    density_calculation,
    dynamic_block_sparse_fwd_flashinfer,
)
from ...timer import time_logging_decorator
from flash_attn import flash_attn_func
from ...attn_kernel.park_router import fused_park_row_mass, resolve_park_router_backend
from ...attn_kernel.triton_kernel.park_labeled_centroids import (
    triton_sorted_labeled_centroids,
)
from ...operator_kernel.triton_kernel.centering import center_and_cast
from ...operator_kernel.forward_qk_rope import prepare_qkv


class WanAttn_PARKAttn_Processor:
    """Share the conditional permutation and sparse mask across each CFG pair."""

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
    attn_compensate = True
    num_q_centroids = 256
    num_k_centroids = 512
    search_step = [10, 20, 30, 40]
    clustering_step = [10, 30]
    prob_threshold = [0.8]
    min_kc_ratio = 0.1
    kmeans_iter_init = 5
    kmeans_iter_step = 2
    key_metric_mode = "cholesky"
    key_metric_shrinkage = 0.05
    key_metric_eps = 1e-6
    router_backend = "auto"
    router_head_batch_size = 0
    logging_file = None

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

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0."
            )
        self._validate_park_config()
        self.reset_cache_data()

    def _validate_park_config(self):
        search_steps = set((int(step) for step in self.search_step))
        clustering_steps = set((int(step) for step in self.clustering_step))
        missing = sorted(clustering_steps - search_steps)
        if not search_steps:
            raise ValueError("Wan PARK requires at least one search_step.")
        if missing:
            raise ValueError(
                f"Wan PARK requires clustering_step to be a subset of search_step; missing={missing}, clustering_step={self.clustering_step}, search_step={self.search_step}."
            )
        if int(self.kmeans_iter_init) <= 0 or int(self.kmeans_iter_step) <= 0:
            raise ValueError("Wan PARK KMeans iteration counts must be positive.")
        if self.key_metric_mode not in {"cholesky", "eigh", "diag"}:
            raise ValueError(
                f"Unsupported Wan PARK key_metric_mode={self.key_metric_mode!r}."
            )
        resolve_park_router_backend(self.router_backend, int(self.num_k_centroids))

    def reset_cache_data(self):
        self.q_centroids = None
        self.k_centroids = None
        self.clustering_cache = None
        self.sparse_mask = None
        self._last_processed_step = None
        self._last_seen_step = None
        self.current_mode = "cond"

    def set_cfg_mode(self, step_index):
        """The first call for a Wan step is cond and the repeated call uncond."""
        if step_index is None:
            self.current_mode = "cond"
            self._last_processed_step = None
            return
        step_index = int(step_index)
        if step_index == self._last_processed_step:
            self.current_mode = "uncond"
            self._last_processed_step = None
        else:
            self.current_mode = "cond"
            self._last_processed_step = step_index

    @torch.no_grad()
    @time_logging_decorator("Level 3.7 - Wan PARK query-aware key features")
    def query_aware_key_features(self, query: torch.Tensor, key: torch.Tensor):
        """Return metric-space keys [BH,N,D] and factor [BH,D,D]/[BH,D]."""
        _, _, dim = query.shape
        if query.is_cuda and query.dtype in {torch.bfloat16, torch.float16}:
            metric = torch.bmm(query.transpose(1, 2), query, out_dtype=torch.float32)
        else:
            metric = torch.bmm(query.transpose(1, 2), query).float()
        metric /= float(query.shape[1])
        metric = 0.5 * (metric + metric.transpose(1, 2))
        scale = metric.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)

        shrinkage = float(self.key_metric_shrinkage)
        if self.key_metric_mode == "diag":
            diag = metric.diagonal(dim1=-2, dim2=-1)
            diag = (1.0 - shrinkage) * diag + shrinkage * scale[:, None]
            floor = float(self.key_metric_eps) * scale[:, None]
            transform = torch.maximum(diag, floor).sqrt().to(key.dtype)
            return key * transform[:, None, :], transform

        eye = torch.eye(dim, device=query.device, dtype=torch.float32).unsqueeze(0)
        metric = (1.0 - shrinkage) * metric + shrinkage * scale[:, None, None] * eye
        metric = metric + float(self.key_metric_eps) * scale[:, None, None] * eye
        if self.key_metric_mode == "cholesky":
            transform = torch.linalg.cholesky(metric)
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(metric)
            floor = float(self.key_metric_eps) * scale[:, None]
            eigenvalues = torch.maximum(eigenvalues, floor)
            transform = eigenvectors * eigenvalues.sqrt().unsqueeze(-2)
        transform = transform.to(key.dtype)
        return torch.bmm(key, transform), transform

    @torch.no_grad()
    @time_logging_decorator("Level 3.7 - PARK key-aware query features")
    def key_aware_query_features(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
    ):
        """Project Q under centered K covariance; optional token RMSNorm.

        Center K in FP32 registers and store in the model dtype before the
        Gram GEMM. This avoids subtracting two large second moments.
        Only clustering features change; raw Q/K and cached raw means remain
        in their original space.
        """
        _, count, dim = key.shape
        mean = key.mean(dim=1, dtype=torch.float32)
        if key.is_cuda:
            centered_key = center_and_cast(key.contiguous(), mean)
        else:
            centered_key = key.float() - mean[:, None, :]

        if key.is_cuda and key.dtype in {torch.bfloat16, torch.float16}:
            metric = torch.bmm(
                centered_key.transpose(1, 2),
                centered_key,
                out_dtype=torch.float32,
            )
        else:
            metric = torch.bmm(
                centered_key.transpose(1, 2),
                centered_key,
            )
        del centered_key
        metric /= float(count)

        metric = 0.5 * (metric + metric.transpose(1, 2))
        scale = metric.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        eye = torch.eye(dim, device=key.device, dtype=torch.float32).unsqueeze(0)
        shrinkage = float(self.key_metric_shrinkage)
        metric = (1.0 - shrinkage) * metric + (
            shrinkage + float(self.key_metric_eps)
        ) * scale[:, None, None] * eye
        transform = torch.linalg.cholesky(metric).to(query.dtype)
        features = torch.bmm(query, transform)
        return features, transform

    @staticmethod
    def _transform_centroids(centroids, transform, mode):
        transform = transform.to(centroids.dtype)
        if mode == "diag":
            return centroids * transform[:, None, :]
        return torch.bmm(centroids, transform)

    @torch.no_grad()
    @time_logging_decorator("Level 3.5 - Wan PARK clustering")
    def refresh_clustering(self, query, key):
        """Refresh labels/sizes for the shared CFG layout."""
        cfg, num_heads, seq_len, dim = query.shape
        flat_query = query.reshape(cfg * num_heads, seq_len, dim)
        flat_key = key.reshape(cfg * num_heads, seq_len, dim)
        q_init, raw_k_init = self.q_centroids, self.k_centroids
        initialized = q_init is not None and raw_k_init is not None
        max_iters = int(self.kmeans_iter_step if initialized else self.kmeans_iter_init)

        # Euclidean KMeans keeps both queries and warm starts in raw Q space.
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            flat_query.contiguous(),
            n_clusters=int(self.num_q_centroids),
            max_iters=max_iters,
            init_centroids=q_init,
        )

        key_features, transform = self.query_aware_key_features(flat_query, flat_key)
        k_init = None
        if raw_k_init is not None:
            k_init = self._transform_centroids(
                raw_k_init, transform, self.key_metric_mode
            )
        klabels, _, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key_features,
            n_clusters=int(self.num_k_centroids),
            max_iters=max_iters,
            init_centroids=k_init,
        )
        self.q_centroids = qcentroids.detach()
        cache = {
            "q_order": torch.argsort(qlabels, dim=-1).to(torch.int32).contiguous(),
            "qcluster_sizes": qcluster_sizes.detach(),
            "k_order": torch.argsort(klabels, dim=-1).to(torch.int32).contiguous(),
            "kcluster_sizes": kcluster_sizes.detach(),
            "qiter": qiter,
            "kiter": kiter,
        }
        self.clustering_cache = cache
        del key_features, transform
        return cache

    def get_clustering_data(self, query, key, step_index):
        if self.current_mode == "cond" and (
            self.clustering_cache is None or step_index in self.clustering_step
        ):
            self.refresh_clustering(query, key)
        if self.clustering_cache is None:
            raise RuntimeError("Missing conditional PARK layout")
        return self.clustering_cache

    def get_clustering_layout(self, query, key, step_index):
        cfg, num_heads = query.shape[:2]
        cache = self.get_clustering_data(query, key, step_index)
        return (
            cache["q_order"],
            cache["k_order"],
            cache["qcluster_sizes"].reshape(cfg, num_heads, int(self.num_q_centroids)),
            cache["kcluster_sizes"].reshape(cfg, num_heads, int(self.num_k_centroids)),
        )

    @torch.no_grad()
    @time_logging_decorator("Level 3.5 - PARK fused row mass router")
    def row_mass_router(
        self, query_permuted, qcluster_sizes, key_centroids, kcluster_sizes
    ):
        """First-order fused routing; no token-by-centroid global logits."""
        cfg, heads, n, d = query_permuted.shape
        bh = cfg * heads
        qc, kc = int(self.num_q_centroids), int(self.num_k_centroids)
        q = query_permuted.reshape(bh, n, d)
        qs = qcluster_sizes.reshape(bh, qc)
        block_mass = torch.empty(bh, qc, kc, device=q.device, dtype=torch.float32)
        head_batch = int(self.router_head_batch_size)
        head_batch = bh if head_batch <= 0 else min(head_batch, bh)
        self._last_router_backend = resolve_park_router_backend(self.router_backend, kc)
        for start in range(0, bh, head_batch):
            end = min(start + head_batch, bh)
            block_mass[start:end] = fused_park_row_mass(
                q[start:end],
                qs[start:end],
                key_centroids[start:end],
                kcluster_sizes.reshape(bh, kc)[start:end],
                backend=self.router_backend,
            )
        return block_mass.reshape(cfg, heads, qc, kc)

    @torch.no_grad()
    def build_dynamic_map(self, block_mass, probability_threshold):
        sorted_mass, sorted_indices = torch.sort(block_mass, dim=-1, descending=True)
        remove = torch.cumsum(sorted_mass, dim=-1) > float(probability_threshold)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        if float(self.min_kc_ratio) > 0:
            preserve = min(
                block_mass.shape[-1],
                max(1, int(block_mass.shape[-1] * float(self.min_kc_ratio))),
            )
            remove[..., :preserve] = False
        dynamic_map = torch.zeros_like(block_mass, dtype=torch.bool)
        dynamic_map.scatter_(-1, sorted_indices, ~remove)
        return dynamic_map

    @torch.no_grad()
    @time_logging_decorator("Level 3.5 - Wan PARK sparse mask refresh")
    def refresh_sparse_mask(
        self,
        query_permuted,
        key,
        key_permuted,
        k_sorted_indices,
        qcluster_sizes,
        kcluster_sizes,
        probability_threshold,
    ):
        (cfg, num_heads, key_length, dim) = key.shape
        flat_key = key.reshape(cfg * num_heads, key_length, dim)
        flat_key_permuted = key_permuted.reshape(cfg * num_heads, key_length, dim)
        flat_sorted = k_sorted_indices.reshape(cfg * num_heads, key_length)
        flat_sizes = kcluster_sizes.reshape(cfg * num_heads, -1)
        offsets = torch.zeros(
            flat_sizes.shape[0],
            flat_sizes.shape[1] + 1,
            device=key.device,
            dtype=torch.int64,
        )
        offsets[:, 1:] = torch.cumsum(flat_sizes, dim=-1)
        (key_centroids, flat_sizes) = triton_sorted_labeled_centroids(
            flat_key,
            None,
            int(self.num_k_centroids),
            sorted_indices=flat_sorted,
            cluster_sizes=flat_sizes,
            cluster_offsets=offsets,
        )
        self.k_centroids = key_centroids.detach()
        cache = self.clustering_cache
        if cache is None:
            raise RuntimeError(
                "Wan PARK clustering cache is missing during mask refresh."
            )
        cache["kcluster_sizes"] = flat_sizes.detach()
        block_mass = self.row_mass_router(
            query_permuted,
            qcluster_sizes.reshape(cfg * num_heads, -1),
            key_centroids,
            flat_sizes,
        )
        mask = self.build_dynamic_map(block_mass, probability_threshold)
        return (mask, flat_sizes.reshape(cfg, num_heads, int(self.num_k_centroids)))

    @staticmethod
    def _probability_for_step(probability, search_steps, step_index):
        if not isinstance(probability, (list, tuple)):
            return float(probability)
        index = sum(int(step_index) >= int(step) for step in search_steps) - 1
        index = max(0, min(index, len(probability) - 1))
        return float(probability[index])

    @time_logging_decorator("Level 2 - Wan PARK attention core logic")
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
            f"Query Shape: {seq_len} is not equivalent to "
            f"{self.num_frame} * {self.frame_size}"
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

        if self.attn_compensate:
            output_permuted = park_value_centroid_compensated_attention(
                q_permuted,
                k_permuted,
                v_permuted,
                sparse_mask,
                qcluster_sizes,
                kcluster_sizes,
                tile_plan_cache=self.clustering_cache.setdefault(
                    "value_centroid_tile_plans", {}
                ),
            )
        else:
            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_permuted,
                k_permuted,
                v_permuted,
                sparse_mask,
                qcluster_sizes,
                kcluster_sizes,
                is_cpu=False,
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
                "query_clustering_mode": "euclidean",
                "key_clustering_mode": "query_aware",
                "density": densities.tolist(),
                "key_metric_mode": self.key_metric_mode,
                "router_query_mode": "per_query",
                "router_backend": self.router_backend,
                "router_backend_resolved": self._last_router_backend,
                "attn_compensate": bool(self.attn_compensate),
            }
            with open(self.logging_file, "a") as file:
                file.write(json.dumps(log_entry) + "\n")

        return output.reshape(cfg, num_heads, seq_len, dim)
