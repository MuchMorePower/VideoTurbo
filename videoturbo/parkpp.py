"""PARK++ grouping extensions; PARK owns scheduling, metrics and routing."""

import torch

from .attn_kernel.pddp import pddp_group_perm
from .park_kmeans_utils import batch_kmeans_Euclid
from .attn_kernel.triton_kernel.park_labeled_centroids import (
    triton_sorted_labeled_centroids,
)


class ParkPlusPlusMixin:
    parkpp_q_tile = 128
    parkpp_k_tile = 128
    parkpp_max_topk_ratio = 1.0
    parkpp_key_algorithm = "kmeans"
    parkpp_attention_backend = "cuda"
    parkpp_plan_backend = "optimized"
    parkpp_pddp_backend = "triton"
    parkpp_pddp_iters = 4
    parkpp_pddp_seed = 0

    def _validate_park_config(self):
        super()._validate_park_config()
        ratio = self.parkpp_max_topk_ratio
        if not 0 < ratio <= 1 or ratio < self.min_kc_ratio:
            raise ValueError("PARK++ max_topk_ratio must be in (0, 1] and >= MinKC")
        self._max_k_blocks(self.num_k_centroids)
        if self.parkpp_q_tile not in (32, 64, 128):
            raise ValueError("PARK++ q_tile must be 32, 64 or 128")
        if self.parkpp_k_tile <= 0:
            raise ValueError("PARK++ k_tile must be positive")
        if self.parkpp_key_algorithm not in ("kmeans", "pddp"):
            raise ValueError("PARK++ key algorithm must be kmeans or pddp")
        if self.parkpp_attention_backend not in (
            "cuda",
            "flashinfer",
            "triton",
            "tilelang",
            "bsa",
        ):
            raise ValueError("Unknown PARK++ attention backend")
        if self.parkpp_attention_backend == "bsa":
            if (
                self.parkpp_key_algorithm != "pddp"
                or self.parkpp_q_tile != 128
                or self.parkpp_k_tile != 128
            ):
                raise ValueError("BSA require PDDP Q128 and K128 groups")
        if self.parkpp_plan_backend not in ("reference", "optimized"):
            raise ValueError("Unknown PARK++ plan backend")
        if self.parkpp_pddp_backend not in ("triton", "tilelang"):
            raise ValueError("PARK++ uses the in-tree GPU PDDP implementation")

    def _max_k_blocks(self, count):
        limit = int(count * self.parkpp_max_topk_ratio)
        if count > 0 and limit == 0:
            raise ValueError("PARK++ max_topk_ratio must allow at least one KV block")
        return limit

    @torch.no_grad()
    def build_dynamic_map(self, block_mass, probability_threshold):
        if self.parkpp_max_topk_ratio == 1:
            return super().build_dynamic_map(block_mass, probability_threshold)

        count = block_mass.shape[-1]
        limit = self._max_k_blocks(count)
        sorted_mass, sorted_indices = torch.sort(block_mass, dim=-1, descending=True)
        remove = torch.cumsum(sorted_mass, dim=-1) > float(probability_threshold)
        remove[..., 1:] = remove[..., :-1].clone()
        preserve = max(1, int(count * self.min_kc_ratio))
        remove[..., :preserve] = False
        mask = torch.zeros_like(block_mass, dtype=torch.bool)
        mask.scatter_(-1, sorted_indices[..., :limit], ~remove[..., :limit])
        return mask

    def _pddp_labels(self, features, tile):
        bh, n, _ = features.shape
        perm = pddp_group_perm(
            features.contiguous(),
            C=tile,
            pow_iters=int(self.parkpp_pddp_iters),
            seed=int(self.parkpp_pddp_seed),
            backend=self.parkpp_pddp_backend,
        )
        groups = torch.arange(n, device=features.device) // tile
        labels = torch.empty(bh, n, device=features.device, dtype=torch.int64)
        labels.scatter_(1, perm, groups[None].expand(bh, -1))
        count = (n + tile - 1) // tile
        sizes = torch.full(
            (bh, count),
            tile,
            device=features.device,
            dtype=torch.int32,
        )
        sizes[:, -1] = n - (count - 1) * tile
        return labels, sizes

    @torch.no_grad()
    def _parkpp_cluster(self, query, key, raw_k_init, initialized):
        b, h, n, d = query.shape
        q = query.reshape(b * h, n, d)
        k = key.reshape(b * h, n, d)
        features, transform = self.key_aware_query_features(q, k)
        del transform
        qlabels, qs = self._pddp_labels(features, self.parkpp_q_tile)
        del features
        self.num_q_centroids = qs.shape[-1]
        qcentroids, _ = triton_sorted_labeled_centroids(
            q,
            qlabels,
            self.num_q_centroids,
        )

        features, transform = self.query_aware_key_features(q, k)
        k_init = (
            self._transform_centroids(raw_k_init, transform, self.key_metric_mode)
            if raw_k_init is not None
            else None
        )
        del transform
        if self.parkpp_key_algorithm == "pddp":
            klabels, ks = self._pddp_labels(features, self.parkpp_k_tile)
            self.num_k_centroids = ks.shape[-1]
            kiter = self.parkpp_pddp_iters
        else:
            iterations = self.kmeans_iter_step if initialized else self.kmeans_iter_init
            klabels, _, ks, kiter = batch_kmeans_Euclid(
                features,
                n_clusters=int(self.num_k_centroids),
                max_iters=int(iterations),
                init_centroids=k_init,
            )
        return qcentroids.detach(), {
            "q_order": torch.argsort(qlabels, dim=-1).to(torch.int32).contiguous(),
            "k_order": torch.argsort(klabels, dim=-1).to(torch.int32).contiguous(),
            "qcluster_sizes": qs.detach(),
            "kcluster_sizes": ks.detach(),
            "qiter": self.parkpp_pddp_iters,
            "kiter": kiter,
        }

    def parkpp_attention(
        self,
        q,
        k,
        v,
        mask,
        q_sizes,
        k_sizes,
        *,
        video_length=None,
        prompt_length=0,
    ):
        from .parkpp_attention_dispatch import parkpp_attention

        if hasattr(self, "clustering_cache"):
            cache = self.clustering_cache
        else:
            cache = self.cached_clustering_data
        tile_plans = (
            cache.setdefault("value_centroid_tile_plans", {})
            if self.attn_compensate and cache is not None
            else None
        )

        return parkpp_attention(
            q,
            k,
            v,
            mask,
            q_sizes,
            k_sizes,
            q_tile=self.parkpp_q_tile,
            backend=self.parkpp_attention_backend,
            plan_backend=self.parkpp_plan_backend,
            compensate=self.attn_compensate,
            video_length=video_length,
            prompt_length=prompt_length,
            tile_plan_cache=tile_plans,
        )

    def parkpp_log_config(self):
        return {
            "method": "PARK++",
            "query_algorithm": "pddp",
            "key_algorithm": self.parkpp_key_algorithm,
            "attention_backend": self.parkpp_attention_backend,
            "plan_backend": self.parkpp_plan_backend,
            "q_tile": self.parkpp_q_tile,
            "k_tile": self.parkpp_k_tile,
            "max_topk_ratio": self.parkpp_max_topk_ratio,
            "pddp_backend": self.parkpp_pddp_backend,
            "pddp_iters": self.parkpp_pddp_iters,
            "pddp_seed": self.parkpp_pddp_seed,
        }
