"""Build the UNPATCHED upstream CUDA sources through PyTorch's ROCm hipify path.

This benchmark-only extension intentionally uses CUDAExtension with the .cu
source.  On ROCm, PyTorch hipifies it in the same way as the upstream
custom_rasterizer build.

The sources are vendored verbatim in ``vendor_upstream_source/`` (snapshot of
``hy3dgen/texgen/custom_rasterizer/lib/custom_rasterizer_kernel``).  They
deliberately KEEP the original upstream z-buffer bug
(``#define INT64 uint64_t`` plus the unsigned 64-bit ``atomicMin`` in
rasterizer_gpu.cu) so the ``upstream_hipified`` backend measures the real
upstream behaviour.  Do NOT "fix" this baseline by copying files from ``src/``
- that would silently turn the baseline into the patched kernel and destroy
the meaning of the benchmark comparison.
"""

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor_upstream_source"


setup(
    name="custom-rasterizer-upstream-hipified-benchmark",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "custom_rasterizer_upstream_kernel",
            [
                str(VENDOR / "rasterizer.cpp"),
                str(VENDOR / "grid_neighbor.cpp"),
                str(VENDOR / "rasterizer_gpu.cu"),
            ],
            include_dirs=[str(VENDOR)],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
