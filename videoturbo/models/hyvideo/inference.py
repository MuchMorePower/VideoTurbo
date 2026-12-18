from diffusers.models.transformers.transformer_hunyuan_video import (
    HunyuanVideoAttnProcessor2_0,
)
from .parkpp_attention import Hunyuan_PARKPlusPlus_Processor2_0
from .park_attention import Hunyuan_PARKAttn_Processor2_0
import os

import torch

from ...logger import logger
from .attention import (
    DenseProcessor,
    Hunyuan_SAPAttn_Processor2_0,
    Hunyuan_EARAttn_Processor,
    Hunyuan_SVGAttn_Processor2_0,
    Hunyuan_GSRS_Processor2_0,
    prepare_flexattention,
)
from .paro_config import resolve_hunyuan_paro_profile
from ..gsrs_hilbert import configure_hilbert
from .custom_models import replace_sparse_forward
from .utils import get_attention_mask, sparsity_to_width
from ..utils import get_unique_filename


def replace_hyvideo_flashattention(pipe):
    """Restore Diffusers dense attention and clear the GSRS layout."""
    replace_sparse_forward(pipe, enabled=False)
    transformer = pipe.transformer
    configure_hilbert(transformer, False)
    for blocks in (
        transformer.transformer_blocks,
        transformer.single_transformer_blocks,
    ):
        for block in blocks:
            block.attn.set_processor(HunyuanVideoAttnProcessor2_0())


def replace_hyvideo_attention(
    pipe,
    height,
    width,
    num_frames,
    prompt_length,
    first_layers_fp,
    first_times_fp,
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
    gsrs_reorder_mode="svg",
    gsrs_paro_profile=None,
    gsrs_paro_allow_grid_transfer=False,
    # Independent PARK configuration.
    park_router_backend="auto",
    park_attn_compensate=True,
    park_num_inference_steps=None,
    park_warmup_steps=None,
    ear_value_aware_routing=True,
    ear_attn_compensate=True,
    parkpp_config=None,
    gsrs_attn_compensate=True,
):

    if pattern == "dense":
        return replace_hyvideo_flashattention(pipe)

    cfg_size, num_head, head_dim, dtype, device = 1, 24, 128, torch.bfloat16, "cuda"
    configure_hilbert(pipe.transformer, False)
    context_length, num_frame = 256, 1 + num_frames // 4  # TODO: Make it more formal
    frame_size = height * width // 256  # TODO: Make it more formal

    pipe.transformer.scheduler = pipe.scheduler

    if pattern == "SVG":
        masks = ["spatial", "temporal"]

        # Calculation
        spatial_width = temporal_width = sparsity_to_width(
            sparsity, context_length, num_frame, frame_size
        )

        print(
            f"Spatial_width: {spatial_width}, Temporal_width: {temporal_width}. Sparsity: {sparsity}"
        )

        AttnModule = Hunyuan_SVGAttn_Processor2_0

        # These might be needed by the processor if it has to adapt to sequence dimensions
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        print(
            f"context_length:{context_length}, num_frame:{num_frame}, frame_size:{frame_size}"
        )

        AttnModule.num_sampled_rows = num_sampled_rows
        AttnModule.sample_mse_max_row = sample_mse_max_row
        AttnModule.attention_masks = [
            get_attention_mask(
                mask_name, sample_mse_max_row, context_length, num_frame, frame_size
            )
            for mask_name in masks
        ]
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp

        block_mask = prepare_flexattention(
            cfg_size,
            num_head,
            head_dim,
            dtype,
            device,
            context_length,
            prompt_length,
            num_frame,
            frame_size,
            diag_width=spatial_width,
            multiplier=temporal_width,
        )
        AttnModule.block_mask = block_mask
        replace_sparse_forward(pipe)

        logger.info("Flexattn block_mask prepared.")
        logger.info(block_mask)

        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx)
            print(
                f"Replaced Sparse VideoGen block for Double Stream Transformer at layer {layer_idx}"
            )

        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(
                layer_idx=layer_idx + len(pipe.transformer.transformer_blocks)
            )
            print(
                f"Replaced Sparse VideoGen block for Single Stream Transformer at layer {layer_idx + len(pipe.transformer.transformer_blocks)}"
            )

    elif pattern in ["SAP"]:
        # Pass K-means specific parameters to the processor's constructor or set them as attributes
        # The processor itself will handle the K-means logic internally
        logger.info(
            f"Configuring KMEANS_BLOCK attention with QC: {num_q_centroids}, KC: {num_k_centroids}, P: {top_p_kmeans}, min_kc_ratio: {min_kc_ratio}"
        )

        # Make dir and clear the logging file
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

        Hunyuan_SAPAttn_Processor2_0.centroids_init.clear()
        Hunyuan_SAPAttn_Processor2_0.q_centroids.clear()
        Hunyuan_SAPAttn_Processor2_0.k_centroids.clear()

        AttnModule = Hunyuan_SAPAttn_Processor2_0

        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file

        # These might be needed by the processor if it has to adapt to sequence dimensions
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        print(
            f"context_length:{context_length}, num_frame:{num_frame}, frame_size:{frame_size}"
        )
        AttnModule.num_q_centroids = num_q_centroids
        AttnModule.num_k_centroids = num_k_centroids
        AttnModule.top_p_kmeans = top_p_kmeans
        AttnModule.min_kc_ratio = min_kc_ratio
        AttnModule.kmeans_iter_init = kmeans_iter_init
        AttnModule.kmeans_iter_step = kmeans_iter_step
        AttnModule.zero_step_kmeans_init = zero_step_kmeans_init
        print(
            f"SAP Config: kmeans_iter_init: {AttnModule.kmeans_iter_init}, kmeans_iter_step: {AttnModule.kmeans_iter_step}, zero_step_kmeans_init: {AttnModule.zero_step_kmeans_init}"
        )
        replace_sparse_forward(pipe)

        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx)
            print(
                f"Replaced Semantic Aware Permutation block for Double Stream Transformer at layer {layer_idx}"
            )

        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(
                layer_idx=layer_idx + len(pipe.transformer.transformer_blocks)
            )
            print(
                f"Replaced Semantic Aware Permutation block for Single Stream Transformer at layer {layer_idx + len(pipe.transformer.transformer_blocks)}"
            )

    elif pattern == "EAR":
        logger.info(
            f"Configuring EAR attention with QC: {num_q_centroids}, KC: {num_k_centroids}, P: {top_p_kmeans}, min_kc_ratio: {min_kc_ratio}"
        )

        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging EAR density into unique file: {logging_file}")
            os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        Hunyuan_EARAttn_Processor.centroids_init.clear()
        Hunyuan_EARAttn_Processor.q_centroids.clear()
        Hunyuan_EARAttn_Processor.k_centroids.clear()

        AttnModule = Hunyuan_EARAttn_Processor
        AttnModule.value_aware_routing = bool(ear_value_aware_routing)
        AttnModule.attn_compensate = bool(ear_attn_compensate)
        logger.info(
            f"EAR switches: value_aware_routing={AttnModule.value_aware_routing}, "
            f"attn_compensate={AttnModule.attn_compensate}"
        )
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        AttnModule.num_q_centroids = num_q_centroids
        AttnModule.num_k_centroids = num_k_centroids
        AttnModule.top_p_kmeans = top_p_kmeans
        AttnModule.min_kc_ratio = min_kc_ratio
        AttnModule.kmeans_iter_init = kmeans_iter_init
        AttnModule.kmeans_iter_step = kmeans_iter_step
        AttnModule.zero_step_kmeans_init = zero_step_kmeans_init

        print(
            f"context_length:{context_length}, num_frame:{num_frame}, frame_size:{frame_size}"
        )
        print(
            f"EAR Config: kmeans_iter_init: {AttnModule.kmeans_iter_init}, "
            f"kmeans_iter_step: {AttnModule.kmeans_iter_step}, "
            f"zero_step_kmeans_init: {AttnModule.zero_step_kmeans_init}"
        )
        replace_sparse_forward(pipe)

        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx)
            print(
                f"Replaced EAR block for Double Stream Transformer at layer {layer_idx}"
            )

        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            global_layer_idx = layer_idx + len(pipe.transformer.transformer_blocks)
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=global_layer_idx)
            print(
                f"Replaced EAR block for Single Stream Transformer at layer {global_layer_idx}"
            )

    elif pattern in ["GSRS"]:
        if gsrs_reorder_mode not in {"none", "svg", "paro", "hilbert_3d"}:
            raise ValueError("gsrs_reorder_mode must be none, svg, paro or hilbert_3d")
        if gsrs_reorder_mode == "paro":
            gsrs_paro_profile = resolve_hunyuan_paro_profile(
                gsrs_paro_profile,
                len(pipe.transformer.transformer_blocks)
                + len(pipe.transformer.single_transformer_blocks),
                int(pipe.transformer.config.num_attention_heads),
            )
        masks = ["spatial", "temporal"]

        if logging_file is not None:
            logging_file = get_unique_filename(logging_file)
            print(f"--> Logging density into unique file: {logging_file}")
            os.makedirs(os.path.dirname(logging_file) or ".", exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = Hunyuan_GSRS_Processor2_0
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        AttnModule.token_height = height // 16
        AttnModule.token_width = width // 16
        AttnModule.reorder_mode = gsrs_reorder_mode
        AttnModule.paro_profile_path = gsrs_paro_profile
        AttnModule.paro_allow_grid_transfer = bool(gsrs_paro_allow_grid_transfer)
        AttnModule.attn_compensate = bool(gsrs_attn_compensate)
        print(
            f"context_length:{context_length}, num_frame:{num_frame}, frame_size:{frame_size}"
        )
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp

        # GSRS specific
        AttnModule.num_sampled_rows = num_sampled_rows
        AttnModule.sample_mse_max_row = sample_mse_max_row
        AttnModule.attention_masks = [
            get_attention_mask(
                mask_name, sample_mse_max_row, context_length, num_frame, frame_size
            )
            for mask_name in masks
            if gsrs_reorder_mode == "svg"
        ]

        AttnModule.logging_file = logging_file
        if prob_threshold is None:
            prob_threshold = [0.95, 0.9, 0.85, 0.8]
        AttnModule.prob_threshold = prob_threshold
        AttnModule.search_step = sorted(set(int(step) for step in search_step))
        AttnModule.min_topk_ratio = min_topk_ratio
        print(
            f"GSRS Config: search step: {AttnModule.search_step}, prob threshold: {AttnModule.prob_threshold}, min topk ratio: {AttnModule.min_topk_ratio}"
        )
        print(
            f"GSRS layout: {gsrs_reorder_mode}, PARO profile: {gsrs_paro_profile}, "
            f"allow_grid_transfer: {gsrs_paro_allow_grid_transfer}"
        )

        replace_sparse_forward(pipe)

        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx)
            self_attn.processor.reset_cache_data()
            print(
                f"Replaced GSRS block for Double Stream Transformer at layer {layer_idx}"
            )

        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(
                layer_idx=layer_idx + len(pipe.transformer.transformer_blocks)
            )
            self_attn.processor.reset_cache_data()
            print(
                f"Replaced GSRS block for Single Stream Transformer at layer {layer_idx + len(pipe.transformer.transformer_blocks)}"
            )

        if gsrs_reorder_mode == "hilbert_3d":
            configure_hilbert(
                pipe.transformer, True, (num_frame, height // 16, width // 16)
            )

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
                "PARK requires clustering_step to be a subset of search_step so that "
                "a refreshed permutation always gets a refreshed sparse mask. "
                f"Missing from search_step: {missing_clustering_steps}; "
                f"clustering_step={clustering_step}, search_step={search_step}"
            )

        AttnModule = (
            Hunyuan_PARKPlusPlus_Processor2_0
            if pattern == "PARK++"
            else Hunyuan_PARKAttn_Processor2_0
        )
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.logging_file = logging_file

        AttnModule.num_q_centroids = (
            256 if num_q_centroids is None else int(num_q_centroids)
        )
        AttnModule.num_k_centroids = (
            512 if num_k_centroids is None else int(num_k_centroids)
        )
        AttnModule.search_step = list(search_step)
        AttnModule.clustering_step = list(clustering_step)
        AttnModule.prob_threshold = prob_threshold
        AttnModule.min_kc_ratio = float(min_topk_ratio)
        AttnModule.kmeans_iter_init = (
            int(kmeans_iter_init) if int(kmeans_iter_init) > 0 else 5
        )
        AttnModule.kmeans_iter_step = (
            int(kmeans_iter_step) if int(kmeans_iter_step) > 0 else 2
        )
        AttnModule.router_backend = str(park_router_backend)
        AttnModule.attn_compensate = bool(park_attn_compensate)

        if pattern == "PARK++":
            from ...parkpp_config import configure_parkpp_processor

            configure_parkpp_processor(AttnModule, parkpp_config)

        print(
            f"context_length:{context_length}, num_frame:{num_frame}, frame_size:{frame_size}"
        )
        print(
            "PARK Config: "
            f"QC={AttnModule.num_q_centroids}, KC={AttnModule.num_k_centroids}, "
            f"kmeans_iters=({AttnModule.kmeans_iter_init},{AttnModule.kmeans_iter_step}), "
            f"metric={AttnModule.key_metric_mode}, "
            "router_query=per_query, "
            f"router_backend={AttnModule.router_backend}, "
            f"shrinkage={AttnModule.key_metric_shrinkage}, eps={AttnModule.key_metric_eps}, "
            f"router_head_batch_size={AttnModule.router_head_batch_size}, "
            f"attn_compensate={AttnModule.attn_compensate}, "
            f"search_step={AttnModule.search_step}, "
            f"clustering_step={AttnModule.clustering_step}, "
            f"prob_threshold={AttnModule.prob_threshold}, "
            f"min_kc_ratio={AttnModule.min_kc_ratio}"
        )

        replace_sparse_forward(pipe)
        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            processor = AttnModule(layer_idx=layer_idx)
            processor.reset_cache_data()
            m.attn.processor = processor
            print(
                f"Replaced PARK block for Double Stream Transformer at layer {layer_idx}"
            )

        double_stream_layers = len(pipe.transformer.transformer_blocks)
        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            global_layer_idx = layer_idx + double_stream_layers
            processor = AttnModule(layer_idx=global_layer_idx)
            processor.reset_cache_data()
            m.attn.processor = processor
            print(
                f"Replaced PARK block for Single Stream Transformer at layer {global_layer_idx}"
            )

    else:
        assert pattern == "dense", f"Invalid pattern: {pattern}"


def install_dense(pipe):
    replace_sparse_forward(pipe)
    transformer = pipe.transformer
    transformer.scheduler = pipe.scheduler
    blocks = list(transformer.transformer_blocks)
    blocks.extend(transformer.single_transformer_blocks)
    for idx, block in enumerate(blocks):
        block.attn.set_processor(DenseProcessor(idx))
