# VideoTurbo

VideoTurbo supports Wan and HunyuanVideo inference.

Supported `--pattern` values for text-to-video (case-sensitive):
`dense`, `SVG`, `SAP`, `EAR`, `GSRS`, `PARK`, `PARK++`.

## Environment

Run from the checkout root on Linux with an NVIDIA GPU. The development environment used Python 3.12, PyTorch 2.8.0 with CUDA 12.8, Triton 3.4.0, FlashAttention 2.8.1, and Block-Sparse-Attention 0.0.2. Use a compatible CUDA toolkit for JIT compilation. The repository includes no model weights or compiled extensions.

Install PyTorch and torchvision for the target CUDA environment first. Install the remaining dependencies and the [Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention) extension from a checkout with its submodules. The shared model modules import the CUDA extensions even when selecting dense attention.

```bash
# Activate your Python environment first. Set CUDA_HOME if nvcc is outside PATH.
source scripts/cuda_env.sh
nvcc --version
gcc --version
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation flash-attn==2.8.1
# Skip the clone if you already have the source and its CUTLASS submodule.
export VIDEOTURBO_GSRS_BSA_ROOT="$PWD/../Block-Sparse-Attention"
git clone --recursive https://github.com/mit-han-lab/Block-Sparse-Attention.git "$VIDEOTURBO_GSRS_BSA_ROOT"
python -m pip install --no-build-isolation "$VIDEOTURBO_GSRS_BSA_ROOT"
python wan_t2v_inference.py --help
```

The release Python package is `videoturbo` (for example,
`from videoturbo.models.wan.inference import install_dense`). The `SVG`
attention pattern and `svg` GSRS reorder mode keep their algorithm names.
Set `VIDEOTURBO_DISABLE_FLASHINFER_PATCH=1` to disable the gated patch or
`VIDEOTURBO_FLASHINFER_PATCH_DEBUG=1` for diagnostics.

## Single prompt

```bash
python wan_t2v_inference.py --model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --pattern dense --dense_backend triton --height 480 --width 832 \
  --prompt "A wooden sailboat crosses a quiet lake." --output_file boat.mp4

python hyvideo_t2v_inference.py --model_id /path/to/hunyuan-diffusers \
  --pattern PARK --num_frames 125 --num_q_centroids 128 --num_k_centroids 1024 \
  --prompt "A wooden sailboat crosses a quiet lake." --output_file boat-park.mp4
```

Use a Diffusers directory or a model ID with a compatible Diffusers layout. For HunyuanVideo, use a converted checkpoint if the upstream model ID lacks the Diffusers files. The single-prompt scripts share their parsers with the VBench scripts. Pass a text file with one prompt per line to `--prompt` for a batch, and use `--output_dir` instead of `--output_file`. Use different output directories for experiments with different settings. Prompt-based batch output skips existing videos.

Image-to-video entry points retain their original scope. Wan supports dense, SVG and SAP. HunyuanVideo supports dense. For I2V token replacement the model retains the native conditioning gates and can optimize Q/K preparation. Supply an image via `--image_path`.

## Launchers

Each of `wan2.1_1.3B`, `wan2.1_14B`, `wan2.2_A14B` and `hyvideo` has seven launchers under `examples`. They share `run.sh`. Use `DRY_RUN=1` to print the command without loading a checkpoint. Extra CLI arguments are forwarded to Python.

```bash
DENSE_BACKEND=tilelang PROMPT="A boat at sunrise" \
  bash examples/wan2.1_14B/wan_t2v_720p_dense.sh

MODEL_ID=/path/to/hunyuan-diffusers PROMPT_FILE=prompts.txt \
  VIDEOTURBO_BACKEND=triton \
  bash examples/hyvideo/hyvideo_t2v_720p_park.sh

DRY_RUN=1 bash examples/run.sh wan2.2_A14B PARK++ --parkpp_q_tile 128
```

- `DENSE_BACKEND=native` is the default. Select `triton` or `tilelang` for optimized normalization, modulation, rotary embeddings and residual operations around full PyTorch SDPA. No sparse mask is constructed. Optimized dense batch outputs use separate `triton/` and `tilelang/` subdirectories. An explicit output file always wins.
- `VIDEOTURBO_BACKEND=triton|tilelang|pytorch` selects shared operators for sparse modes. Unsupported layouts may use the eager implementation. It does not change the algorithm-specific attention or routing backend.
- `QC`, `KC`, `KMEANS_ITER_INIT`, `KMEANS_ITER_STEP`, `FIRST_TIMES_FP`, and `FIRST_LAYERS_FP` control clustering and warmup where applicable. The launcher maps Wan and HunyuanVideo arguments separately.
- For PARK and PARK++, use `SEARCH_STEP=all CLUSTERING_STEP=all PROB_THRESHOLD=0.8` for every post-warmup step. The default schedule targets 50 steps. Adjust schedules and thresholds together for shorter runs.
- `GSRS_SEARCH_BACKEND=tilelang` is the portable launcher default. Optional Ampere CUDA search requires the local build below. GSRS PARO profiles are in `configs/gsrs_paro` and must match the model and token grid.
- PARK++ supports `PARKPP_ATTENTION_BACKEND=cuda|flashinfer|triton|tilelang|bsa`. The BSA option requires PDDP with 128-token query and key groups.

## Compile and test CUDA kernels

Run from the checkout root after installing the dependencies above. Use the
same Python environment, CUDA toolkit and GPU architecture for building and
inference. The scripts use `python` from PATH or the executable in `PYTHON`.
They require a visible GPU and do not download or load model weights.

```bash
# Select an available GPU. Example for an SM80 machine
export CUDA_VISIBLE_DEVICES=0
export MAX_JOBS=2
bash scripts/build_all.sh
```

Alternatively, run just the script for the backend you use. Each script
compares a masked 256-token attention result with PyTorch FP32. GSRS also
checks log-sum-exp and block probability mass. A failed build or numerical
check exits with a nonzero status.

### GSRS

The default `GSRS_SEARCH_BACKEND=tilelang` uses JIT compilation. The optional
CUDA search uses the external Block-Sparse-Attention source tree from the
environment setup. Keep `VIDEOTURBO_GSRS_BSA_ROOT` set when building.

```bash
# For an existing checkout with missing submodules
git -C "$VIDEOTURBO_GSRS_BSA_ROOT" submodule update --init --recursive
bash scripts/build_gsrs.sh
# Run only the checks after building
python -m scripts.check_kernels gsrs
```

The script builds both extensions in place under
`videoturbo/attn_kernel/cuda_kernel/gsrs_fused_search_cuda/`. Choose
`GSRS_SEARCH_BACKEND=cuda` on SM80/86/87 or `cuda_lse_free` on SM80.
Both require BF16, head dimension 128 and 128 by 128 blocks. Run the combined
check on SM80 to exercise both paths. Use TileLang on Hopper.

### PARK++ FlashInfer

`PARKPP_ATTENTION_BACKEND=cuda` (default) and `flashinfer` use the same
FlashInfer-derived kernel in `videoturbo/attn_kernel/fixed_q_variable_kv/vendor/`.
The installed `flashinfer-python==0.6.3` provides the JIT builder. The first
call compiles a missing variant automatically. To populate the cache before
loading a video model, run the matching command.

```bash
bash scripts/build_parkpp.sh                         # BF16, optimized plan
bash scripts/build_parkpp.sh --dtype fp16 --plan-backend reference
```

The options are independent. The default builds the mixed-index, head-dim
128 BF16 optimized variant. Different data types, planners and GPU targets
can require separate builds. Generated sources go under
`videoturbo/attn_kernel/fixed_q_variable_kv/results/build/`. FlashInfer stores
binaries in its user cache, typically
`~/.cache/flashinfer/<version>/<arch>/cached_ops/parkpp_fi_*/`.
Both locations must be writable during compilation.

### Compiler setup and troubleshooting

- The tested toolchain uses GCC 11.4 and CUDA 12.8. Use a host compiler
  supported by your toolkit. PARK++ checks `PARKPP_CUDA_HOST_COMPILER`,
  `NVCC_CCBIN`, then `CC`, falling back to `gcc` or `g++` on PATH.
  Set a single executable name or path, for example
  `export PARKPP_CUDA_HOST_COMPILER="$(command -v gcc)"`. Keep this setting
  during inference to reuse the same JIT cache entry.
- For missing `crt/host_defines.h` or `cannot find -lcudart`, check
  `CUDA_HOME` and install the CUDA development headers and libraries.
  Both builds source `scripts/cuda_env.sh` for split Conda toolkits. Run
  `source scripts/cuda_env.sh` in your inference shell as well for new JIT builds.
- For missing CUTLASS headers, verify the source checkout contains
  `csrc/cutlass/include` and `csrc/block_sparse_attn/src`. Installing only
  the Python package leaves the GSRS build without these source headers.
- If compilation runs out of host memory, retry with `MAX_JOBS=1`.

## Output structure

Default output paths for GSRS, PARK and PARK++ include the following directories.

```text
result/wan2.1_1.3B/t2v/GSRS/attn_compensate/Step_50-Res_720p/Prob_0.95_0.9_0.85_0.8-MinTopK_0.1/
result/wan2.1_1.3B/t2v/PARK/attn_compensate/Step_50-Res_720p/QC_128-KC_512/Prob_0.8-MinKC_0.15/
result/hyvideo/t2v/PARK++/attn_compensate/Step_50-Res_720p/QC_128-KC_1024/Prob_0.8-MinKC_0.15/
```

## Attribution

This code builds on Sparse VideoGen and Diffusers. See LICENSE.txt and the FlashInfer license and upstream manifest under `videoturbo/attn_kernel/fixed_q_variable_kv/vendor`. Model checkpoints and third-party dependencies have their own terms.

## Citation

If you use [PARK](https://arxiv.org/abs/2609.38978) or [GSRS](https://arxiv.org/abs/2610.21129) in your research, please cite the corresponding paper.

```bibtex
@misc{dai2026park,
  title         = {{PARK}: Accurate Block Retrieval for Sparse Attention in Video Diffusion Transformers},
  author        = {Yun Dai and Jiarui Wen and Huiping Zhuang and Cen Chen and Ziqian Zeng},
  year          = {2026},
  eprint        = {2609.38978},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.38978}
}

@misc{dai2026gsrs,
  title         = {Sparse Attention for Video Generation Acceleration via Growing Sparsity and Reduced Search},
  author        = {Yun Dai and Yuyun Chen and Jiarui Wen and Huiping Zhuang and Cen Chen and Ziqian Zeng},
  year          = {2026},
  eprint        = {2610.21129},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.21129}
}
```
