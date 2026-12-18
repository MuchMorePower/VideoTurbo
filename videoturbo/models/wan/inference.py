from diffusers.models.transformers.transformer_wan import WanAttnProcessor2_0
from ...operator_kernel.wan_cross_q_rmsnorm import set_wan_cross_query_rmsnorm
from .parkpp_attention import WanAttn_PARKPlusPlus_Processor
from .park_attention import WanAttn_PARKAttn_Processor
import os

import torch

from ...logger import logger
from ..utils import visualize_sparse_bsr
from .attention import (
    DenseProcessor,
    WanAttn_SAPAttn_Processor,
    WanAttn_EARAttn_Processor,
    WanAttn_GSRS_Processor,
    WanAttn_SVGAttn_Processor2_0,
    prepare_flashinfer_attention,
    prepare_flexattention,
)
from .custom_models import replace_sparse_forward
from .utils import get_attention_mask, sparsity_to_width
from .paro_config import resolve_paro_profile
from ..gsrs_hilbert import configure_hilbert
from ..utils import get_unique_filename


def _iter_wan_transformer_blocks(pipe):
    for transformer_name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, transformer_name, None)
        if transformer is None:
            continue
        for layer_idx, block in enumerate(transformer.blocks):
            yield transformer_name, layer_idx, block


def _get_primary_wan_transformer(pipe):
    transformer = getattr(pipe, "transformer", None)
    if transformer is not None:
        return transformer
    transformer = getattr(pipe, "transformer_2", None)
    if transformer is not None:
        return transformer
    raise ValueError("Wan pipeline has neither transformer nor transformer_2")


def _set_wan_transformer_scheduler(pipe):
    for transformer_name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, transformer_name, None)
        if transformer is not None:
            transformer.scheduler = pipe.scheduler


def replace_wan_flashattention(pipe):
    """Restore Diffusers dense attention and clear the GSRS layout."""
    replace_sparse_forward(pipe, enabled=False)
    for name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, name, None)
        if transformer is not None:
            configure_hilbert(transformer, False)

    for _, _, block in _iter_wan_transformer_blocks(pipe):
        block.attn1.set_processor(WanAttnProcessor2_0())
        set_wan_cross_query_rmsnorm(block.attn2, enabled=False)


def replace_wan_attention(
    pipe,
    height,
    width,
    num_frames,
    first_layers_fp,
    first_times_fp,
    attention_backend="flexattn",
    pattern="SVG",  # Default to SVG for backward compatibility
    # SVG specific, but provide defaults for general call signature
    num_sampled_rows=64,
    sample_mse_max_row=10000,
    sparsity=0.25,
    # Pattern dispatcher and KMEANS_BLOCK specific args
    num_q_centroids=None,
    num_k_centroids=None,
    top_p_kmeans=None,
    min_kc_ratio=0,
    logging_file=None,
    kmeans_iter_init=0,
    kmeans_iter_step=0,
    zero_step_kmeans_init=False,
    # XAttention specific
    # GSRS specific
    prob_threshold=None,
    search_step=[10, 20, 30, 40],
    clustering_step=[10, 30],
    min_topk_ratio=0.1,
    # Independent PARK configuration.
    park_router_backend="auto",
    park_attn_compensate=True,
    park_num_inference_steps=None,
    park_warmup_steps=None,
    ear_value_aware_routing=True,
    ear_attn_compensate=True,
    gsrs_reorder_mode="svg",
    gsrs_paro_profile=None,
    gsrs_paro_allow_grid_transfer=False,
    parkpp_config=None,
    gsrs_attn_compensate=True,
):

    if pattern == "dense":
        return replace_wan_flashattention(pipe)

    context_length = 0  # This seems to be 0 for I2V in SVG
    primary_transformer = _get_primary_wan_transformer(pipe)
    for transformer_name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, transformer_name, None)
        if transformer is not None:
            configure_hilbert(transformer, False)
    num_frame_patches = 1 + num_frames // (
        pipe.vae_scale_factor_temporal * primary_transformer.config.patch_size[0]
    )
    mod_value = pipe.vae_scale_factor_spatial * primary_transformer.config.patch_size[1]
    frame_patches_one_frame = int(height // mod_value) * int(width // mod_value)

    dtype = torch.bfloat16  # Or pipe.dtype
    device = getattr(pipe, "_execution_device", pipe.device)

    replace_sparse_forward(
        pipe
    )  # Assuming this is a general patch; if not, it might need to be conditional.

    for _, _, block in _iter_wan_transformer_blocks(pipe):
        set_wan_cross_query_rmsnorm(block.attn2)

    num_layers = len(primary_transformer.blocks)

    _set_wan_transformer_scheduler(pipe)

    if pattern == "SVG":
        AttnModule = WanAttn_SVGAttn_Processor2_0
        AttnModule.num_sampled_rows = num_sampled_rows
        AttnModule.sample_mse_max_row = sample_mse_max_row
        AttnModule.sparsity = sparsity

        masks = ["spatial", "temporal"]
        AttnModule.attention_masks = [
            get_attention_mask(
                mask_name,
                sample_mse_max_row,
                context_length,
                num_frame_patches,
                frame_patches_one_frame,
            )
            for mask_name in masks
        ]
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp

        multiplier = diag_width = sparsity_to_width(
            sparsity, context_length, num_frame_patches, frame_patches_one_frame
        )

        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        print(
            f"context length:{context_length}, num_frame: {num_frame_patches}, frame_size:{frame_patches_one_frame}"
        )
        if attention_backend == "flexattn":
            block_mask = prepare_flexattention(
                1,
                primary_transformer.num_attention_heads,
                primary_transformer.attention_head_dim,
                dtype,
                device,
                context_length,
                context_length,
                num_frame_patches,
                frame_patches_one_frame,
                diag_width,
                multiplier,
            )
            AttnModule.block_mask = block_mask

            logger.info("Flexattn block_mask prepared.")
            logger.info(block_mask)

        elif attention_backend == "flashinfer":
            temporal_mask_metadata = prepare_flashinfer_attention(
                1,
                primary_transformer.num_attention_heads,
                primary_transformer.attention_head_dim,
                dtype,
                device,
                context_length,
                context_length,
                num_frame_patches,
                frame_patches_one_frame,
                diag_width,
                multiplier,
            )
            AttnModule.temporal_mask_metadata = temporal_mask_metadata

            print(
                visualize_sparse_bsr(
                    temporal_mask_metadata[0],
                    temporal_mask_metadata[1],
                    temporal_mask_metadata[2],
                )
            )

            logger.info("Flashinfer temporal_mask_metadata prepared.")
        else:
            raise ValueError(f"Attention backend {attention_backend} not supported")

        for _, layer_idx, m in _iter_wan_transformer_blocks(pipe):
            if hasattr(m.attn1, "processor"):  # Check if processor exists
                # Ensure layer_idx is set for SVG processor logic if it relies on it being an instance property after init
                current_processor = AttnModule(
                    layer_idx=layer_idx
                )  # Instantiate with layer_idx
                current_processor.num_layers = num_layers
                # Other SVG specific properties already set on AttnModule class can be used or copied if needed
                m.attn1.set_processor(current_processor)

    elif pattern == "GSRS":
        if gsrs_reorder_mode not in {"none", "svg", "paro", "hilbert_3d"}:
            raise ValueError("gsrs_reorder_mode must be none, svg, paro or hilbert_3d")
        if gsrs_reorder_mode == "paro":
            gsrs_paro_profile = resolve_paro_profile(
                gsrs_paro_profile,
                len(primary_transformer.blocks),
                int(primary_transformer.config.num_attention_heads),
            )
        token_height = int(
            height
            // (
                pipe.vae_scale_factor_spatial * primary_transformer.config.patch_size[1]
            )
        )
        token_width = int(
            width
            // (
                pipe.vae_scale_factor_spatial * primary_transformer.config.patch_size[2]
            )
        )
        frame_patches_one_frame = token_height * token_width
        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging GSRS density into unique file: {logging_file}")
            log_dir = os.path.dirname(logging_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = WanAttn_GSRS_Processor
        AttnModule.num_sampled_rows = int(num_sampled_rows)
        AttnModule.sample_mse_max_row = int(sample_mse_max_row)
        AttnModule.attention_masks = [
            get_attention_mask(
                mask_name,
                sample_mse_max_row,
                context_length,
                num_frame_patches,
                frame_patches_one_frame,
            )
            for mask_name in ("spatial", "temporal")
            if gsrs_reorder_mode == "svg"
        ]
        AttnModule.first_layers_fp = int(first_layers_fp)
        AttnModule.first_times_fp = first_times_fp
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        AttnModule.search_step = sorted(set(int(step) for step in search_step))
        if prob_threshold is None:
            prob_threshold = [0.95, 0.9, 0.85, 0.8]
        AttnModule.prob_threshold = prob_threshold
        AttnModule.min_topk_ratio = min_topk_ratio
        AttnModule.logging_file = logging_file
        AttnModule.reorder_mode = gsrs_reorder_mode
        AttnModule.paro_profile_path = gsrs_paro_profile
        AttnModule.paro_allow_grid_transfer = bool(gsrs_paro_allow_grid_transfer)
        AttnModule.attn_compensate = bool(gsrs_attn_compensate)
        AttnModule.token_height = token_height
        AttnModule.token_width = token_width

        logger.info(
            "Configuring Wan GSRS attention: "
            f"search_step={AttnModule.search_step}, "
            f"prob_threshold={prob_threshold}, min_topk_ratio={min_topk_ratio}, "
            f"reorder_mode={gsrs_reorder_mode}, "
            f"paro_profile={gsrs_paro_profile}, paro_allow_grid_transfer={gsrs_paro_allow_grid_transfer}"
        )
        print(
            f"context length:{context_length}, num_frame:{num_frame_patches}, frame_size:{frame_patches_one_frame}"
        )

        for _, layer_idx, m in _iter_wan_transformer_blocks(pipe):
            if hasattr(m.attn1, "processor"):
                current_processor = AttnModule(layer_idx=layer_idx)
                current_processor.reorder_mode = gsrs_reorder_mode
                current_processor.paro_profile_path = gsrs_paro_profile
                current_processor.paro_allow_grid_transfer = bool(
                    gsrs_paro_allow_grid_transfer
                )
                current_processor.token_height = token_height
                current_processor.token_width = token_width
                current_processor.num_layers = num_layers
                current_processor.reset_cache_data()
                m.attn1.set_processor(current_processor)

        if gsrs_reorder_mode == "hilbert_3d":
            for transformer_name in ("transformer", "transformer_2"):
                transformer = getattr(pipe, transformer_name, None)
                if transformer is not None:
                    configure_hilbert(
                        transformer,
                        True,
                        (num_frame_patches, token_height, token_width),
                    )

    elif pattern == "SAP":
        # Pass K-means specific parameters to the processor's constructor or set them as attributes
        # The processor itself will handle the K-means logic internally
        WanAttn_SAPAttn_Processor.centroids_init = False
        WanAttn_SAPAttn_Processor.q_centroids = None
        WanAttn_SAPAttn_Processor.k_centroids = None

        logger.info(
            f"Configuring KMEANS_BLOCK attention with QC: {num_q_centroids}, KC: {num_k_centroids}, P: {top_p_kmeans}, min_kc_ratio: {min_kc_ratio}"
        )

        # # Make dir and clear the logging file
        # if logging_file is not None:
        #     os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
        #     with open(logging_file, "w") as f:
        #         f.write("")

        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging density into unique file: {logging_file}")
            os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = WanAttn_SAPAttn_Processor

        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file

        # These might be needed by the processor if it has to adapt to sequence dimensions
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        print(
            f"context length:{context_length}, num_frame: {num_frame_patches}, frame_size:{frame_patches_one_frame}"
        )

        AttnModule.num_q_centroids = num_q_centroids
        AttnModule.num_k_centroids = num_k_centroids
        AttnModule.top_p_kmeans = top_p_kmeans
        AttnModule.min_kc_ratio = min_kc_ratio
        AttnModule.num_layers = num_layers
        AttnModule.kmeans_iter_init = kmeans_iter_init
        AttnModule.kmeans_iter_step = kmeans_iter_step
        AttnModule.zero_step_kmeans_init = zero_step_kmeans_init

        # KMEANS_BLOCK specific params for each instance, passed at init
        # replace_sparse_forward(pipe) was called earlier, assuming it's general.

        for _, layer_idx, m in _iter_wan_transformer_blocks(pipe):
            if hasattr(m.attn1, "processor"):  # Check if processor exists
                # Instantiate KMEANS_BLOCK processor with its specific parameters
                current_processor = AttnModule(
                    layer_idx=layer_idx,
                )
                m.attn1.set_processor(current_processor)

    elif pattern == "EAR":
        WanAttn_EARAttn_Processor.centroids_init = False
        WanAttn_EARAttn_Processor.q_centroids = None
        WanAttn_EARAttn_Processor.k_centroids = None

        logger.info(
            f"Configuring EAR attention with QC: {num_q_centroids}, KC: {num_k_centroids}, P: {top_p_kmeans}, min_kc_ratio: {min_kc_ratio}"
        )

        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging EAR density into unique file: {logging_file}")
            os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = WanAttn_EARAttn_Processor
        AttnModule.value_aware_routing = bool(ear_value_aware_routing)
        AttnModule.attn_compensate = bool(ear_attn_compensate)
        logger.info(
            f"EAR switches: value_aware_routing={AttnModule.value_aware_routing}, "
            f"attn_compensate={AttnModule.attn_compensate}"
        )
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        AttnModule.num_q_centroids = num_q_centroids
        AttnModule.num_k_centroids = num_k_centroids
        AttnModule.top_p_kmeans = top_p_kmeans
        AttnModule.min_kc_ratio = min_kc_ratio
        AttnModule.num_layers = num_layers
        AttnModule.kmeans_iter_init = kmeans_iter_init
        AttnModule.kmeans_iter_step = kmeans_iter_step
        AttnModule.zero_step_kmeans_init = zero_step_kmeans_init

        print(
            f"context length:{context_length}, num_frame: {num_frame_patches}, frame_size:{frame_patches_one_frame}"
        )
        print(
            f"EAR Config: kmeans_iter_init: {AttnModule.kmeans_iter_init}, "
            f"kmeans_iter_step: {AttnModule.kmeans_iter_step}, "
            f"zero_step_kmeans_init: {AttnModule.zero_step_kmeans_init}"
        )

        for transformer_name, layer_idx, m in _iter_wan_transformer_blocks(pipe):
            if hasattr(m.attn1, "processor"):
                current_processor = AttnModule(layer_idx=layer_idx)
                current_processor.num_layers = num_layers
                m.attn1.set_processor(current_processor)
                print(f"Replaced EAR block for {transformer_name} at layer {layer_idx}")

    elif pattern in ("PARK", "PARK++"):
        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging density into unique file: {logging_file}")
            os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        from ...park_schedule import resolve_park_schedules

        search_step, clustering_step, prob_threshold = resolve_park_schedules(
            search_step,
            clustering_step,
            prob_threshold,
            num_inference_steps=park_num_inference_steps,
            warmup_steps=park_warmup_steps,
        )
        missing_clustering_steps = sorted(set(clustering_step) - set(search_step))
        if missing_clustering_steps:
            raise ValueError(
                "Wan PARK requires clustering_step to be a subset of search_step; "
                f"missing={missing_clustering_steps}, clustering_step={clustering_step}, "
                f"search_step={search_step}."
            )

        AttnModule = (
            WanAttn_PARKPlusPlus_Processor
            if pattern == "PARK++"
            else WanAttn_PARKAttn_Processor
        )
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        AttnModule.num_layers = num_layers
        AttnModule.num_q_centroids = (
            256 if num_q_centroids is None else int(num_q_centroids)
        )
        AttnModule.num_k_centroids = (
            512 if num_k_centroids is None else int(num_k_centroids)
        )
        AttnModule.kmeans_iter_init = (
            int(kmeans_iter_init) if int(kmeans_iter_init) > 0 else 5
        )
        AttnModule.kmeans_iter_step = (
            int(kmeans_iter_step) if int(kmeans_iter_step) > 0 else 2
        )
        AttnModule.search_step = list(search_step)
        AttnModule.clustering_step = list(clustering_step)
        AttnModule.prob_threshold = list(prob_threshold)
        AttnModule.min_kc_ratio = float(min_topk_ratio)
        AttnModule.router_backend = str(park_router_backend)
        AttnModule.attn_compensate = bool(park_attn_compensate)

        if pattern == "PARK++":
            from ...parkpp_config import configure_parkpp_processor

            configure_parkpp_processor(AttnModule, parkpp_config)

        print(
            f"context length:{context_length}, num_frame: {num_frame_patches}, frame_size:{frame_patches_one_frame}"
        )
        print(
            "Wan PARK Config: "
            f"QC={AttnModule.num_q_centroids}, KC={AttnModule.num_k_centroids}, "
            f"kmeans_iters=({AttnModule.kmeans_iter_init},{AttnModule.kmeans_iter_step}), "
            f"metric={AttnModule.key_metric_mode}, "
            f"shrinkage={AttnModule.key_metric_shrinkage}, eps={AttnModule.key_metric_eps}, "
            "router_query=per_query, "
            f"router_backend={AttnModule.router_backend}, "
            f"router_head_batch_size={AttnModule.router_head_batch_size}, "
            f"attn_compensate={AttnModule.attn_compensate}, "
            f"search_step={AttnModule.search_step}, clustering_step={AttnModule.clustering_step}, "
            f"prob_threshold={AttnModule.prob_threshold}, min_kc_ratio={AttnModule.min_kc_ratio}"
        )

        for _, layer_idx, m in _iter_wan_transformer_blocks(pipe):
            if hasattr(m.attn1, "processor"):
                current_processor = AttnModule(layer_idx=layer_idx)
                current_processor.num_layers = num_layers
                m.attn1.set_processor(current_processor)
                print(f"Replaced Wan PARK block at layer {layer_idx}")

    else:  # dense or other patterns
        raise ValueError(f"Pattern '{pattern}' not supported")

    # Common logic for processors that were set
    # The loop for m.attn1.processor.layer_idx = layer_idx was integrated into SVG specific part.
    # For KMEANS_BLOCK, layer_idx is passed during instantiation.
    # The generic loop below might be redundant if all processors handle layer_idx internally or via init.
    # Ensure Attn2 (cross-attention) is not affected if it uses a different processor type or no processor.
    # The original code iterated all Attention modules, let's refine to target only self-attention (attn1)

    print(f"Attention processors replaced with {pattern} pattern.")


def install_dense(pipe):
    replace_sparse_forward(pipe)
    _set_wan_transformer_scheduler(pipe)
    for _, idx, block in _iter_wan_transformer_blocks(pipe):
        block.attn1.set_processor(DenseProcessor(idx))
        set_wan_cross_query_rmsnorm(block.attn2)
