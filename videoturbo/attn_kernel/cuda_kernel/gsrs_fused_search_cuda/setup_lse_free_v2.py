"""Independent build: does not rebuild/overwrite the existing GSRS extension."""

import os
from pathlib import Path
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
REFERENCE = Path(os.environ["VIDEOTURBO_GSRS_BSA_ROOT"]).resolve()
nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia"
flags = ["-O3", "-std=c++17", "-DFLASH_NAMESPACE=videoturbo_gsrs_lse_free_v2_helpers"]
setup(
    name="videoturbo-gsrs-lse-free-v2-cuda",
    version="0.1.0",
    packages=["videoturbo_gsrs_lse_free_v2_cuda"],
    ext_modules=[
        CUDAExtension(
            "videoturbo_gsrs_lse_free_v2_cuda._lse_free_cuda",
            [
                str(ROOT / "csrc" / f)
                for f in (
                    "lse_free_v2_api.cpp",
                    "lse_free_v2_kernel.cu",
                )
            ],
            include_dirs=[
                str(ROOT / "csrc"),
                str(REFERENCE / "csrc/block_sparse_attn/src"),
                str(REFERENCE / "csrc/cutlass/include"),
                *[str(x) for x in nvidia.glob("*/include")],
            ],
            extra_compile_args={
                "cxx": flags,
                "nvcc": flags
                + [
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-lineinfo",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-gencode=arch=compute_80,code=sm_80",
                    "--ptxas-options=-v",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
