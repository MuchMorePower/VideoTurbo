from videoturbo.models.wan.inference import install_dense
from videoturbo.parkpp_config import add_parkpp_arguments, parkpp_config_from_args
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import argparse
from videoturbo.park_schedule import resolve_park_schedules

# import os

import math
from copy import deepcopy
from glob import escape, glob
from dataloader import video_stem
from tqdm import tqdm
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video

from dataloader import load_prompt_or_image
from videoturbo.models.wan.inference import replace_wan_attention, replace_wan_flashattention
from videoturbo.utils.seed import seed_everything
from videoturbo.timer import print_operator_log_data

from videoturbo.logger import logger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate video from text prompt using Wan-Diffuser"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        help="Model ID to use for generation",
    )
    parser.add_argument(
        "--prompt", type=str, default=None, help="Text prompt for video generation"
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="Negative text prompt to avoid certain features",
    )

    parser.add_argument(
        "--prompt_source",
        type=str,
        default="prompt",
        choices=["prompt", "T2V_Wan_VBench", "T2V_Xingyang_VBench"],
        help="Source of the prompt",
    )
    parser.add_argument("--prompt_idx", type=int, default=0, help="Index of the prompt")

    parser.add_argument(
        "--height", type=int, default=720, help="Height of the generated video"
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Width of the generated video"
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help="Number of frames in the generated video",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps in the generated video",
    )
    parser.add_argument(
        "--output_file", type=str, default=None, help="Output video file name"
    )
    parser.add_argument(
        "--logging_file", type=str, default=None, help="Path to the logging file."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for generation"
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip generating existing output files",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./results", help="Output video file name"
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="dense",
        choices=[
            "SVG",
            "GSRS",
            "dense",
            "SAP",
            "EAR",
            "PARK",
            "PARK++",
        ],
    )
    parser.add_argument(
        "--first_layers_fp",
        type=float,
        default=0.025,
        help="Fraction of transformer layers kept dense at the start.",
    )
    parser.add_argument(
        "--first_times_fp",
        type=float,
        default=0.075,
        help="Only works for best config. Leave the first 10%% timestep in FP",
    )

    # SVG related
    parser.add_argument(
        "--num_sampled_rows", type=int, default=64, help="The number of sampled rows"
    )
    parser.add_argument(
        "--sample_mse_max_row",
        type=int,
        default=10000,
        help="The maximum number of rows in attention mask. Prevent OOM.",
    )
    parser.add_argument(
        "--sparsity",
        type=float,
        default=0.25,
        help="The sparsity of the striped attention pattern. Accepts one or two float values.",
    )

    # SAP related
    parser.add_argument(
        "--num_q_centroids",
        "--qc",
        type=int,
        default=50,
        help="Number of query centroids for SAP and EAR.",
    )
    parser.add_argument(
        "--num_k_centroids",
        "--kc",
        type=int,
        default=200,
        help="Number of key centroids for SAP and EAR.",
    )
    parser.add_argument(
        "--top_p_kmeans",
        type=float,
        default=0.9,
        help="Top-p threshold for block selection in SAP and EAR.",
    )
    parser.add_argument(
        "--min_kc_ratio",
        type=float,
        default=0,
        help="At least this proportion of key blocks to keep per query block in SAP and EAR.",
    )
    parser.add_argument(
        "--kmeans_iter_init",
        type=int,
        default=5,
        help="Number of KMeans iterations for initialization in SAP and EAR.",
    )
    parser.add_argument(
        "--kmeans_iter_step",
        type=int,
        default=2,
        help="Number of KMeans iterations for other diffusion steps in SAP and EAR.",
    )

    parser.add_argument(
        "--ear_value_aware_routing",
        type=int,
        choices=[0, 1],
        default=1,
        help="EAR value-aware routing; 0 uses the original SAP router.",
    )
    parser.add_argument(
        "--ear_attn_compensate",
        type=int,
        choices=[0, 1],
        default=1,
        help="EAR value centroid compensation; 0 runs sparse attention only.",
    )

    parser.add_argument(
        "--park_num_q_centroids",
        type=int,
        default=256,
        help="Number of Wan PARK query centroids.",
    )
    parser.add_argument(
        "--park_num_k_centroids",
        type=int,
        default=512,
        help="Number of Wan PARK key centroids.",
    )
    parser.add_argument(
        "--park_kmeans_iter_init",
        type=int,
        default=5,
        help="Initial Wan PARK KMeans iterations.",
    )
    parser.add_argument(
        "--park_kmeans_iter_step",
        type=int,
        default=2,
        help="Warm-start Wan PARK KMeans iterations.",
    )
    parser.add_argument(
        "--park_router_backend",
        type=str,
        default="auto",
        choices=[
            "auto",
            "triton_full_k",
            "triton_two_stage",
            "tilelang_full_k",
            "tilelang_two_stage",
        ],
        help="PARK fused router: auto uses full-K for KC<=1024, otherwise two-stage.",
    )
    parser.add_argument(
        "--park_attn_compensate",
        type=int,
        choices=[0, 1],
        default=1,
        help="Use centroid compensation for PARK and PARK++ (default 1).",
    )

    parser.add_argument(
        "--prob_threshold",
        type=float,
        nargs="+",
        default=None,
        help="Top-p threshold per search step (PARK and PARK++ default to 0.8)",
    )
    parser.add_argument(
        "--search_step",
        type=lambda v: "all" if v.lower() == "all" else int(v),
        nargs="+",
        default=[10, 20, 30, 40],
        help="Search steps to build sparse masks; PARK also accepts all after first_times_fp warmup.",
    )
    parser.add_argument(
        "--clustering_step",
        type=lambda v: "all" if v.lower() == "all" else int(v),
        nargs="+",
        default=[10, 30],
        help="Clustering steps, a subset of search_step; PARK also accepts all after warmup.",
    )
    parser.add_argument(
        "--min_topk_ratio",
        type=float,
        nargs="+",
        default=[0.1],
        help="Minimum key-block ratio: one value for all search steps, or one value per GSRS search step. ",
    )
    parser.add_argument(
        "--gsrs_reorder_mode",
        choices=["none", "svg", "paro", "hilbert_3d"],
        default="svg",
        help="GSRS token layout; hilbert_3d uses shared whole-DiT image order from the first forward.",
    )
    parser.add_argument(
        "--gsrs_paro_profile",
        type=str,
        default="auto",
        help="Offline paro_selected JSON, or auto to select by transformer layers/heads (Wan2.1 14B/1.3B).",
    )
    parser.add_argument(
        "--gsrs_attn_compensate",
        nargs="?",
        const=1,
        type=int,
        choices=[0, 1],
        default=1,
        help="Merge omitted K/V block centroids into GSRS sparse attention.",
    )
    parser.add_argument(
        "--gsrs_paro_allow_grid_transfer",
        action="store_true",
        help="Reuse PARO head rules on a different runtime token grid; keep architecture/schema and text policy checks.",
    )

    add_parkpp_arguments(parser)
    parser.add_argument(
        "--dense_backend",
        choices=("native", "triton", "tilelang"),
        default="native",
    )
    args = parser.parse_args()
    if args.pattern != "dense" and args.dense_backend != "native":
        parser.error("--dense_backend applies only to dense")
    optimized_dense = args.pattern == "dense" and args.dense_backend != "native"
    if optimized_dense:
        os.environ["VIDEOTURBO_BACKEND"] = args.dense_backend

    if args.pattern in ("PARK", "PARK++"):
        try:
            args.search_step, args.clustering_step, args.prob_threshold = (
                resolve_park_schedules(
                    args.search_step,
                    args.clustering_step,
                    args.prob_threshold,
                    num_inference_steps=args.num_inference_steps,
                    warmup_steps=math.floor(
                        args.first_times_fp * args.num_inference_steps
                    ),
                )
            )
        except (TypeError, ValueError) as error:
            parser.error(str(error))
    elif "all" in args.search_step or "all" in args.clustering_step:
        parser.error("all schedules are supported only for PARK")

    if any(not 0 <= ratio <= 1 for ratio in args.min_topk_ratio):
        parser.error("--min_topk_ratio values must be between 0 and 1")
    if len(args.min_topk_ratio) == 1:
        args.min_topk_ratio = args.min_topk_ratio[0]
    elif args.pattern != "GSRS":
        parser.error("Multiple --min_topk_ratio values are supported only for GSRS")
    elif len(args.min_topk_ratio) != len(set(args.search_step)):
        parser.error(
            "GSRS --min_topk_ratio requires one value or one per unique search step (ascending step order)"
        )

    seed_everything(args.seed)

    # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
    if torch.cuda.has_magma:
        torch.backends.cuda.preferred_linalg_library(backend="magma")

    if args.skip_existing and args.output_file:
        if os.path.exists(args.output_file):
            logger.info(
                f"Output file {args.output_file} already exists. Skipping generation."
            )
            exit(0)

    #########################################################
    # Load the model
    #########################################################
    # Available models: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers, Wan-AI/Wan2.2-T2V-A14B-Diffusers
    model_id = args.model_id
    print(f"model id: {model_id}")
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    # Wan uses flow_shift=3.0 for the 480p tier. Use the short side so the
    # same rule also covers portrait inputs; all other resolutions keep 5.0.
    is_480p = min(int(args.height), int(args.width)) == 480
    flow_shift = 3.0 if is_480p else 5.0
    logger.info(
        f"Wan scheduler flow_shift={flow_shift} for resolution {args.width}x{args.height}"
    )
    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        num_train_timesteps=1000,
        flow_shift=flow_shift,
    )
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = scheduler
    is_wan22 = getattr(pipe, "transformer_2", None) is not None
    if is_wan22:
        logger.info(
            "Detected Wan2.2 dual-transformer pipeline; enabling Diffusers model CPU offload."
        )
        pipe.enable_model_cpu_offload(device="cuda")
    else:
        pipe.to("cuda")

    if args.pattern == "PARK++":
        from videoturbo.parkpp_attention_dispatch import (
            install_parkpp_offload_cache_reuse,
            install_parkpp_vae_index_release,
        )

        install_parkpp_vae_index_release(pipe.vae)
        if is_wan22:
            install_parkpp_offload_cache_reuse(pipe)

    primary_transformer = (
        pipe.transformer if pipe.transformer is not None else pipe.transformer_2
    )
    config = primary_transformer.config

    #########################################################
    # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
    #########################################################
    ref_scheduler = deepcopy(pipe.scheduler)
    ref_scheduler.set_timesteps(args.num_inference_steps)
    ref_timesteps = ref_scheduler.timesteps

    num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
    num_fp_layers = math.floor(args.first_layers_fp * config.num_layers)
    if num_fp_timesteps > 0:
        args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
    else:
        args.first_times_fp = 1001  # 1000 is the first timestep
    args.first_layers_fp = num_fp_layers

    logger.info(
        f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP"
    )
    logger.info(f"Warmup of Layers: {num_fp_layers} / {config.num_layers} use FP")

    #########################################################
    # Load the prompt
    #########################################################
    args.prompt, _ = load_prompt_or_image(
        args.prompt_source, args.prompt_idx, args.prompt, None
    )

    if not args.prompt:
        args.prompt = "A cat walks on the grass, realistic"
    if args.prompt.endswith(".txt"):
        with open(args.prompt, "r") as f:
            prompts = [line.strip() for line in f.readlines() if line.strip()]
        logger.info(f"Loaded {len(prompts)} prompts from {args.prompt}")
    else:
        prompts = [args.prompt]

    if args.negative_prompt is None:
        args.negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

    # print("=" * 20 + " Prompts " + "=" * 20)
    # print(f"Prompt: {args.prompt}\n\n" + f"Negative Prompt: {args.negative_prompt}")
    if isinstance(prompts, str):
        prompts = [prompts]

    if not prompts:
        parser.error("The prompt file contains no nonempty lines")
    if args.output_file and len(prompts) != 1:
        parser.error("--output_file requires exactly one prompt")
    output_dir = args.output_dir
    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    elif optimized_dense:
        output_dir = os.path.join(output_dir, args.dense_backend)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    print(f"output dir: {output_dir}")
    # Print time logger
    for block in pipe.transformer.blocks:
        block.register_forward_hook(print_operator_log_data)

    pending_prompts = []
    for current_prompt in prompts:
        search_pattern = os.path.join(
            escape(output_dir), escape(video_stem(current_prompt)) + "-*.mp4"
        )
        existing_files = [] if args.output_file else glob(search_pattern)
        if existing_files:
            logger.info(
                f"Prompt '{current_prompt}' 已存在 {len(existing_files)} 个结果，跳过采样。"
            )
            continue
        pending_prompts.append(current_prompt)

    print(
        f"Prompts: total={len(prompts)}, skipped={len(prompts) - len(pending_prompts)}, pending={len(pending_prompts)}"
    )
    for current_prompt in tqdm(
        pending_prompts, desc="Generating videos", unit="prompt"
    ):
        logger.info(f"Start generating video for prompt: {current_prompt}")
        print(f"Prompt:{current_prompt}")
        for index in range(1):
            seed_everything(args.seed)
            print(f"Current Seed : {args.seed}")

            #########################################################
            # Replace the attention & time logger
            #########################################################
            replace_wan_flashattention(pipe)

            if optimized_dense:
                install_dense(pipe)
            elif args.pattern == "SVG":
                replace_wan_attention(
                    pipe,
                    args.height,
                    args.width,
                    args.num_frames,
                    first_layers_fp=args.first_layers_fp,
                    first_times_fp=args.first_times_fp,
                    pattern=args.pattern,
                    # SVG specific
                    num_sampled_rows=args.num_sampled_rows,
                    sample_mse_max_row=args.sample_mse_max_row,
                    sparsity=args.sparsity,
                )
            elif args.pattern == "GSRS":
                replace_wan_attention(
                    pipe,
                    args.height,
                    args.width,
                    args.num_frames,
                    first_layers_fp=args.first_layers_fp,
                    first_times_fp=args.first_times_fp,
                    pattern=args.pattern,
                    num_sampled_rows=args.num_sampled_rows,
                    sample_mse_max_row=args.sample_mse_max_row,
                    logging_file=args.logging_file,
                    prob_threshold=args.prob_threshold,
                    search_step=args.search_step,
                    min_topk_ratio=args.min_topk_ratio,
                    gsrs_reorder_mode=args.gsrs_reorder_mode,
                    gsrs_paro_profile=args.gsrs_paro_profile,
                    gsrs_paro_allow_grid_transfer=args.gsrs_paro_allow_grid_transfer,
                    gsrs_attn_compensate=bool(args.gsrs_attn_compensate),
                )
            elif args.pattern == "SAP":
                replace_wan_attention(
                    pipe,
                    args.height,
                    args.width,
                    args.num_frames,
                    first_layers_fp=args.first_layers_fp,
                    first_times_fp=args.first_times_fp,
                    pattern=args.pattern,
                    # SAP specific
                    num_q_centroids=args.num_q_centroids,
                    num_k_centroids=args.num_k_centroids,
                    top_p_kmeans=args.top_p_kmeans,
                    min_kc_ratio=args.min_kc_ratio,
                    logging_file=args.logging_file,
                    kmeans_iter_init=args.kmeans_iter_init,
                    kmeans_iter_step=args.kmeans_iter_step,
                )

            elif args.pattern == "EAR":
                replace_wan_attention(
                    pipe,
                    args.height,
                    args.width,
                    args.num_frames,
                    first_layers_fp=args.first_layers_fp,
                    first_times_fp=args.first_times_fp,
                    pattern=args.pattern,
                    ear_value_aware_routing=bool(args.ear_value_aware_routing),
                    ear_attn_compensate=bool(args.ear_attn_compensate),
                    num_q_centroids=args.num_q_centroids,
                    num_k_centroids=args.num_k_centroids,
                    top_p_kmeans=args.top_p_kmeans,
                    min_kc_ratio=args.min_kc_ratio,
                    logging_file=args.logging_file,
                    kmeans_iter_init=args.kmeans_iter_init,
                    kmeans_iter_step=args.kmeans_iter_step,
                )

            elif args.pattern in ("PARK", "PARK++"):
                replace_wan_attention(
                    pipe,
                    args.height,
                    args.width,
                    args.num_frames,
                    first_layers_fp=args.first_layers_fp,
                    first_times_fp=args.first_times_fp,
                    pattern=args.pattern,
                    num_q_centroids=args.park_num_q_centroids,
                    num_k_centroids=args.park_num_k_centroids,
                    logging_file=args.logging_file,
                    kmeans_iter_init=args.park_kmeans_iter_init,
                    kmeans_iter_step=args.park_kmeans_iter_step,
                    prob_threshold=args.prob_threshold,
                    search_step=args.search_step,
                    clustering_step=args.clustering_step,
                    min_topk_ratio=args.min_topk_ratio,
                    park_router_backend=args.park_router_backend,
                    park_attn_compensate=bool(args.park_attn_compensate),
                    parkpp_config=parkpp_config_from_args(args),
                )

            # Generate the video
            #########################################################
            output = pipe(
                # prompt=args.prompt,
                prompt=current_prompt,
                negative_prompt=args.negative_prompt,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                guidance_scale=5.0,
                num_inference_steps=args.num_inference_steps,
            ).frames[0]

            # Create parent directory for output file if it doesn't exist
            # output_dir = os.path.dirname(args.output_file)
            # if output_dir and not os.path.exists(output_dir):
            #     os.makedirs(output_dir, exist_ok=True)
            cur_save_path = args.output_file or os.path.join(
                output_dir, f"{video_stem(current_prompt)}-{index}.mp4"
            )
            # export_to_video(output, args.output_file, fps=8)
            export_to_video(output, cur_save_path, fps=16)
            print(f"video saved to: {cur_save_path}")
            del output
            # Keep allocator blocks available to the next video.
