"""Build the CUDA compatibility source through PyTorch's ROCm hipify path.

This benchmark-only extension intentionally uses CUDAExtension with the .cu
source.  On ROCm, PyTorch hipifies it in the same way as the upstream
custom_rasterizer build.
"""

import shutil
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parents[3]
BUILD_SOURCE = Path(__file__).resolve().parent / "build_source"
BUILD_SOURCE.mkdir(exist_ok=True)
shutil.copyfile(ROOT / "src/rasterizer_cuda.cu", BUILD_SOURCE / "rasterizer_gpu.cu")


setup(
    name="custom-rasterizer-upstream-hipified-benchmark",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "custom_rasterizer_upstream_kernel",
            [
                str(ROOT / "src/rasterizer.cpp"),
                str(ROOT / "src/grid_neighbor.cpp"),
                str(BUILD_SOURCE / "rasterizer_gpu.cu"),
            ],
            include_dirs=[str(ROOT / "src")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
