import os
from pathlib import Path

from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
REFERENCE = Path(os.environ["VIDEOTURBO_GSRS_BSA_ROOT"]).resolve()
CUTLASS = REFERENCE / "csrc/cutlass/include"
REFERENCE_SRC = REFERENCE / "csrc/block_sparse_attn/src"
LOCAL_SRC = ROOT / "csrc"
NVIDIA_ROOT = Path(torch.__file__).resolve().parent.parent / "nvidia"
NVIDIA_INCLUDES = sorted(
    str(path) for path in NVIDIA_ROOT.glob("*/include") if path.is_dir()
)

if not CUTLASS.exists():
    raise RuntimeError(
        "CUTLASS reference not found. Expected the provided "
        f"Block-Sparse-Attention checkout at {REFERENCE}"
    )

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-lineinfo",
    "-DFLASH_NAMESPACE=videoturbo_gsrs_fused_search_flash",
    "-gencode=arch=compute_80,code=sm_80",
]
if os.getenv("VIDEOTURBO_GSRS_FUSED_SEARCH_PTX", "0") == "1":
    nvcc_flags += ["-gencode=arch=compute_80,code=compute_80"]

setup(
    name="videoturbo-gsrs-fused-search-cuda",
    version="0.2.0",
    packages=["videoturbo_gsrs_fused_search_cuda"],
    ext_modules=[
        CUDAExtension(
            name="videoturbo_gsrs_fused_search_cuda._fused_search_cuda",
            sources=[
                str(LOCAL_SRC / "fused_search_api.cpp"),
                str(LOCAL_SRC / "fused_search_hdim128_bf16_sm80.cu"),
            ],
            include_dirs=[
                str(LOCAL_SRC),
                str(REFERENCE_SRC),
                str(CUTLASS),
                *NVIDIA_INCLUDES,
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++17",
                    "-DFLASH_NAMESPACE=videoturbo_gsrs_fused_search_flash",
                ],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
