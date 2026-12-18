"""Standalone PARK processor."""

import json
from typing import Optional, Tuple
import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention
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
from ...attn_kernel.park_router import fused_park_row_mass, resolve_park_router_backend
from ...attn_kernel.triton_kernel.park_labeled_centroids import (
    triton_sorted_labeled_centroids,
)
from ...operator_kernel.triton_kernel.centering import center_and_cast
from ...operator_kernel.forward_qk_rope import prepare_qkv
import flashinfer
from ...flashinfer_patch import flashinfer_patch_enabled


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


class Hunyuan_PARKAttn_Processor2_0:
    """Cluster raw Q by Euclidean distance and K with a query-aware metric.

    Compute routing probabilities per query in the original feature space,
    then average them within each query group.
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

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "Hunyuan_SparseAttn requires PyTorch 2.0, please upgrade PyTorch."
            )
        self._validate_park_config()
        self.q_centroids = {}
        self.k_centroids = {}
        self.cached_clustering_data = None
        self.sparse_mask = None
        self._last_step_index = None
        self._cfg_follower = False

    def reset_cache_data(self):
        """Drop all state tied to a previous denoising trajectory."""
        self.q_centroids.clear()
        self.k_centroids.clear()
        self.cached_clustering_data = None
        self.sparse_mask = None
        self._last_step_index = None
        self._cfg_follower = False

    def _validate_park_config(self):
        search_steps = set((int(step) for step in self.search_step))
        clustering_steps = set((int(step) for step in self.clustering_step))
        missing = sorted(clustering_steps - search_steps)
        if missing:
            raise ValueError(
                f"PARK requires clustering_step to be a subset of search_step, because a new permutation invalidates the cached sparse mask. Missing search steps: {missing}; clustering_step={self.clustering_step}, search_step={self.search_step}"
            )
        if not search_steps:
            raise ValueError("PARK requires at least one search_step.")
        if int(self.kmeans_iter_init) <= 0 or int(self.kmeans_iter_step) <= 0:
            raise ValueError(
                f"PARK kmeans_iter_init and kmeans_iter_step must both be positive; got {self.kmeans_iter_init} and {self.kmeans_iter_step}."
            )
        if self.key_metric_mode not in {"cholesky", "eigh", "diag"}:
            raise ValueError(
                f"PARK key_metric_mode must be one of {{'cholesky', 'eigh', 'diag'}}, got {self.key_metric_mode!r}."
            )
        resolve_park_router_backend(self.router_backend, int(self.num_k_centroids))

    @torch.no_grad()
    @time_logging_decorator("Level 3.7 - PARK query-aware key features")
    def query_aware_key_features(self, query: torch.Tensor, key: torch.Tensor):
        """Map raw keys to Euclidean features for the E[q q^T] metric.

        Args:
            query: [BH, Nq, D], normally BF16.
            key: [BH, Nk, D], normally BF16.
        Returns:
            key_metric: [BH, Nk, D], with the same dtype as key.
            transform: [BH, D, D] for cholesky/eigh or [BH, D] for
                diag, also with the same dtype as key.
        """
        _, _, dim = query.shape

        # Keep the large Q/K tensors in their model dtype. On CUDA, bmm can
        # accumulate BF16/FP16 inputs directly into the small FP32 metric,
        # avoiding full-size FP32 Q/K copies while retaining stable factorization.
        if query.is_cuda and query.dtype in {torch.bfloat16, torch.float16}:
            metric = torch.bmm(query.transpose(1, 2), query, out_dtype=torch.float32)
        else:
            metric = torch.bmm(query.transpose(1, 2), query).float()
        metric /= float(query.shape[1])
        metric = 0.5 * (metric + metric.transpose(1, 2))
        scale = metric.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)

        if self.key_metric_mode == "diag":
            diag = metric.diagonal(dim1=-2, dim2=-1)
            shrinkage = float(self.key_metric_shrinkage)
            diag = (1.0 - shrinkage) * diag + shrinkage * scale[:, None]
            floor = float(self.key_metric_eps) * scale[:, None]
            transform = torch.maximum(diag, floor).sqrt().to(key.dtype)
            return key * transform[:, None, :], transform

        eye = torch.eye(dim, device=query.device, dtype=torch.float32).unsqueeze(0)
        shrinkage = float(self.key_metric_shrinkage)
        metric = (1.0 - shrinkage) * metric + shrinkage * scale[:, None, None] * eye
        metric = metric + float(self.key_metric_eps) * scale[:, None, None] * eye

        if self.key_metric_mode == "cholesky":
            # factor @ factor.T == metric, hence ||(ka-kb) factor||^2 is the
            # desired Mahalanobis distance for row-vector keys.
            transform = torch.linalg.cholesky(metric)
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(metric)
            floor = float(self.key_metric_eps) * scale[:, None]
            eigenvalues = torch.maximum(eigenvalues, floor)
            transform = eigenvectors * eigenvalues.sqrt().unsqueeze(-2)

        # KMeans features and warm-start centroids must match the model key
        # dtype; only the small metric and its factorization stay in FP32.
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
    def _transform_centroids(
        centroids: torch.Tensor, transform: torch.Tensor, mode: str
    ):
        """Transform warm-start centroids from raw-key space to metric space.

        Args:
            centroids: [BH, C, D].
            transform: [BH, D, D] for cholesky/eigh or [BH, D] for diag.
        Returns:
            transformed_centroids: [BH, C, D], with centroids.dtype.
        """
        transform = transform.to(centroids.dtype)
        if mode == "diag":
            return centroids * transform[:, None, :]
        return torch.bmm(centroids, transform)

    @torch.no_grad()
    @time_logging_decorator("Level 3.5 - PARK clustering")
    def refresh_clustering(
        self, query: torch.Tensor, key: torch.Tensor, layer_idx: int
    ):
        """Refresh configured Query and Key labels.

        Args:
            query: [B, H, N, D].
            key: [B, H, N, D].
        Returns:
            A cache dictionary containing q_order/k_order [BH, N],
            qcluster_sizes [BH, Qc], kcluster_sizes [BH, Kc], and
            scalar qiter/kiter values.
        """
        cfg, num_heads, seq_len, dim = query.shape
        flat_query = query.reshape(cfg * num_heads, seq_len, dim)
        flat_key = key.reshape(cfg * num_heads, seq_len, dim)
        is_initial = (
            layer_idx not in self.q_centroids or layer_idx not in self.k_centroids
        )
        max_iters = int(self.kmeans_iter_init if is_initial else self.kmeans_iter_step)

        q_init = None if is_initial else self.q_centroids[layer_idx]
        # Euclidean KMeans keeps both queries and warm starts in raw Q space.
        qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
            flat_query.contiguous(),
            n_clusters=int(self.num_q_centroids),
            max_iters=max_iters,
            init_centroids=q_init,
        )

        key_features, transform = self.query_aware_key_features(flat_query, flat_key)
        k_init = None
        if not is_initial:
            # Transform the cached raw mean under the current metric.
            k_init = self._transform_centroids(
                self.k_centroids[layer_idx], transform, self.key_metric_mode
            )
        klabels, _kcentroids_metric, kcluster_sizes, kiter = batch_kmeans_Euclid(
            key_features,
            n_clusters=int(self.num_k_centroids),
            max_iters=max_iters,
            init_centroids=k_init,
        )

        # Compute raw-space key centroids after physical permutation so a
        # clustering+search step does not perform this reduction twice.
        self.q_centroids[layer_idx] = qcentroids.detach()
        self.cached_clustering_data = {
            "q_order": torch.argsort(qlabels, dim=-1).to(torch.int32).contiguous(),
            "qcluster_sizes": qcluster_sizes.detach(),
            "k_order": torch.argsort(klabels, dim=-1).to(torch.int32).contiguous(),
            "kcluster_sizes": kcluster_sizes.detach(),
            "qiter": qiter,
            "kiter": kiter,
        }
        del key_features
        return self.cached_clustering_data

    def get_clustering_data(self, query, key, layer_idx, step_index):
        should_refresh = self.cached_clustering_data is None or (
            not self._cfg_follower and step_index in self.clustering_step
        )
        if should_refresh:
            return self.refresh_clustering(query, key, layer_idx)
        return self.cached_clustering_data

    def get_clustering_layout(self, query, key, layer_idx, step_index):
        """Return cached/refreshed labels and sizes in attention layout.

        Args:
            query: [B, H, N, D].
            key: [B, H, N, D].
        Returns:
            q_order: [BH, N].
            k_order: [BH, N].
            qcluster_sizes: [B, H, Qc].
            kcluster_sizes: [B, H, Kc].
        """
        cfg, num_heads = query.shape[:2]
        clustering = self.get_clustering_data(query, key, layer_idx, step_index)
        q_order = clustering["q_order"]
        k_order = clustering["k_order"]
        qcluster_sizes = clustering["qcluster_sizes"].reshape(
            cfg, num_heads, int(self.num_q_centroids)
        )
        kcluster_sizes = clustering["kcluster_sizes"].reshape(
            cfg, num_heads, int(self.num_k_centroids)
        )
        return q_order, k_order, qcluster_sizes, kcluster_sizes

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
    def build_dynamic_map(self, block_mass: torch.Tensor, probability_threshold: float):
        """Apply Top-p selection to normalized block mass.

        Args:
            block_mass: [B, H, Qc, Kc], normalized over Kc.
        Returns:
            dynamic_map: [B, H, Qc, Kc], bool.
        """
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
    @time_logging_decorator("Level 3.5 - PARK sparse mask refresh")
    def refresh_sparse_mask(
        self,
        query_permuted: torch.Tensor,
        key: torch.Tensor,
        key_permuted: torch.Tensor,
        k_sorted_indices: torch.Tensor,
        qcluster_sizes: torch.Tensor,
        kcluster_sizes: torch.Tensor,
        layer_idx: int,
        probability_threshold: float,
    ):
        """Refresh raw-key summaries, row-mass scores, and the sparse mask.

        Args:
            query_permuted: [B, H, Nq, D], grouped by query cluster.
            key: [B, H, Nk, D] in its original token order.
            key_permuted: [B, H, Nk, D], raw keys grouped contiguously by
                key cluster.
            k_sorted_indices: [BH, Nk], sorting key rows by cluster label.
            qcluster_sizes: [B, H, Qc].
            kcluster_sizes: [B, H, Kc].
        Returns:
            kcluster_sizes: [B, H, Kc].
        Side effects:
            Updates the raw key-centroid warm start, cached key-cluster sizes,
            and self.sparse_mask [B, H, Qc, Kc].
        """
        (cfg, num_heads, key_length, dim) = key.shape
        flat_key = key.reshape(cfg * num_heads, key_length, dim)
        flat_key_permuted = key_permuted.reshape(cfg * num_heads, key_length, dim)
        flat_k_sorted_indices = k_sorted_indices.reshape(cfg * num_heads, key_length)
        flat_kcluster_sizes = kcluster_sizes.reshape(cfg * num_heads, -1)
        flat_kcluster_offsets = torch.zeros(
            flat_kcluster_sizes.shape[0],
            flat_kcluster_sizes.shape[1] + 1,
            device=key.device,
            dtype=torch.int64,
        )
        flat_kcluster_offsets[:, 1:] = torch.cumsum(flat_kcluster_sizes, dim=-1)
        (key_centroids, flat_kcluster_sizes) = triton_sorted_labeled_centroids(
            flat_key,
            None,
            int(self.num_k_centroids),
            sorted_indices=flat_k_sorted_indices,
            cluster_sizes=flat_kcluster_sizes,
            cluster_offsets=flat_kcluster_offsets,
        )
        self.k_centroids[layer_idx] = key_centroids.detach()
        if self.cached_clustering_data is None:
            raise RuntimeError(
                "PARK clustering data must exist before sparse-mask refresh."
            )
        self.cached_clustering_data["kcluster_sizes"] = flat_kcluster_sizes.detach()
        block_mass = self.row_mass_router(
            query_permuted,
            qcluster_sizes.reshape(cfg * num_heads, -1),
            key_centroids,
            flat_kcluster_sizes,
        )
        self.sparse_mask = self.build_dynamic_map(block_mass, probability_threshold)
        return flat_kcluster_sizes.reshape(cfg, num_heads, int(self.num_k_centroids))

    @staticmethod
    def _probability_for_step(probability, search_steps, step_index):
        if not isinstance(probability, (list, tuple)):
            return float(probability)
        index = sum(step_index >= int(step) for step in search_steps) - 1
        index = max(0, min(index, len(probability) - 1))
        return float(probability[index])

    @time_logging_decorator("Level 2 - PARK attention core logic")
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
            f"Query Shape: {seq_len} is not equivalent to {context_length} + "
            f"{num_frame} * {frame_size}"
        )

        # Run dense before the first search, then reuse the
        # latest layout/mask between explicitly configured refresh steps.
        if self.layer_idx < self.first_layers_fp or step_index < min(self.search_step):
            output = self.flashinfer_attention(query, key, value, cu_max_seqlens)
            # output = self.flash_attention(query, key, value, cu_max_seqlens)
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

        if self.attn_compensate:
            output_permuted = park_value_centroid_compensated_attention(
                q_permuted,
                k_permuted,
                v_permuted,
                dynamic_map,
                qcluster_sizes,
                kcluster_sizes,
                video_length=video_length,
                tile_plan_cache=self.cached_clustering_data.setdefault(
                    "value_centroid_tile_plans", {}
                ),
                tile_plan_layout=(context_length, prompt_length),
            )
        else:
            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_permuted,
                k_permuted,
                v_permuted,
                dynamic_map,
                qcluster_sizes,
                kcluster_sizes,
                is_cpu=False,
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
                "query_clustering_mode": "euclidean",
                "key_clustering_mode": "query_aware",
                "router_query_mode": "per_query",
                "router_backend": self.router_backend,
                "router_backend_resolved": self._last_router_backend,
                "attn_compensate": bool(self.attn_compensate),
            }
            with open(self.logging_file, "a") as file:
                file.write(json.dumps(log_entry) + "\n")

        return output.reshape(cfg, num_heads, seq_len, dim)
