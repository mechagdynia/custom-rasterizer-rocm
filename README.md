# custom-rasterizer-rocm

A native ROCm/HIP drop-in replacement for the [`custom_rasterizer`][upstream]
CUDA extension used by [Hunyuan3D][hunyuan3d] and the
[ComfyUI-Hunyuan3DWrapper][wrapper] nodes. It provides the exact same Python
API and the exact same rasterization semantics, compiled from a shared
HIP/C++ source that runs on AMD GPUs (RDNA3 and RDNA4 tested).

## What it is

- Same package name and module layout: `import custom_rasterizer` works as a
  drop-in replacement for the upstream CUDA wheel.
- The z-buffer rasterizer kernel (`custom_rasterizer_kernel`) is a native HIP
  port with a fixed-width 64-bit packed z-buffer token and
  `atomicMin`-based depth resolution, producing bit-identical face indices to
  the built-in CPU reference on tested hardware.
- A pure-PyTorch CPU reference implementation is included and used by the
  test-suite, so the package also works (slowly) without a GPU.

## Requirements

- Linux with a ROCm-enabled PyTorch build (`torch.version.hip is not None`),
  or a CUDA-enabled PyTorch for the compatibility build.
- An AMD GPU from the RDNA3/RDNA4 families for the native HIP kernels
  (see the tested matrix below).

## Installation

### 1. Install a ROCm PyTorch build first

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm7.14
# or use an official container:
#   docker run -d --device=/dev/kfd --device=/dev/dri \
#     -e HSA_OVERRIDE_GFX_VERSION=12.0.1 \
#     rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.13.0 sleep infinity
```

### 2. Install this package

```bash
git clone <this repo> && cd custom-rasterizer-rocm
pip install --no-build-isolation .
```

The build automatically detects the GPU architecture present on the machine.
To target specific architectures (e.g. to build a portable wheel), set
`PYTORCH_ROCM_ARCH`:

```bash
PYTORCH_ROCM_ARCH="gfx1100;gfx1200;gfx1201" pip install --no-build-isolation .
```

or use the helper script, which builds a wheel into `dist/`:

```bash
scripts/build_wheel.sh dist --arch gfx1100 gfx1200 gfx1201
```

### 3. Use with ComfyUI (Hunyuan3D wrapper)

Install the package inside the same Python environment as ComfyUI and it
replaces the upstream `custom_rasterizer` transparently — no wrapper changes
are required:

```bash
pip install --no-build-isolation /path/to/custom-rasterizer-rocm
```

The [ComfyUI-Hunyuan3DWrapper][wrapper] nodes import `custom_rasterizer` and
will pick up this ROCm build automatically.

## Tested configurations

All builds below were produced from this source tree inside the official
`rocm/pytorch` Docker images, on an **AMD Radeon AI PRO R9700 (gfx1201,
RDNA4)** and verified with the full `pytest` suite (8/8 passing, including
HIP-vs-CPU-reference bit-exactness tests) plus the benchmark below.

| ROCm | PyTorch | Image | Arch | Wheel | Tests |
|------|---------|-------|------|-------|-------|
| 7.14 | 2.10.0+rocm7.14.0 | `rocm/pytorch:rocm7.14_ubuntu24.04_py3.11_pytorch_release_2.10.0` | gfx1201 | `dist/rocm7.14/` | 8/8 passed |
| 10.2 | 2.13.0+rocm10.2.0 | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.13.0` | gfx1201 | `dist/rocm10.2/` | 8/8 passed |

Default wheel fallback architectures (when no GPU is visible at build time):
`gfx1100;gfx1200;gfx1201`.

### ROCm 7.14 build notes

The 7.14 release image ships only the TheRock *modular* SDK
(`rocm_sdk_core` / `rocm_sdk_libraries`), which lacks the development headers
(thrust, rocprim, hipsparse, hipblas, hipblaslt, hipsolver) needed to compile
PyTorch HIP extensions, and no `rocm-sdk-devel==7.14.0` wheel is downloadable.
The wheel was built by supplementing `CPATH` with the upstream header sets
(rocThrust, rocPRIM, hipBLAS, hipBLASLt, hipsparse, hipSOLVER) and adding a
scratch directory of unversioned `.so` symlinks to the linker path. ROCm 10.2
images ship the complete `rocm-sdk-devel==10.2.0` wheel, so they build with a
plain `pip wheel` invocation — no workarounds needed.

## Benchmarks

Measured with `benchmarks/bench.py` on the **AMD Radeon AI PRO R9700** with a
4096-vertex / 7938-face mesh rendered at 512×512, 10 iterations, median of
per-iteration timings. Raw JSON logs: `benchmarks/bench_rocm7.14_r9700.json`
and `benchmarks/bench_rocm10.2_r9700.json`.

| Backend | Device | ROCm 7.14 (median) | ROCm 10.2 (median) | Peak VRAM (10.2) |
|---------|--------|--------------------|--------------------|------------------|
| Compiled C++ CPU reference (`compiled_cpu`) | CPU | 36.94 ms | 19.36 ms | – |
| Pure-PyTorch CPU reference (`pure_pytorch_cpu`) | CPU | 70.52 ms | 43.82 ms | – |
| **Native HIP kernel (`native_hip`)** | **GPU** | **0.315 ms** | **0.287 ms** | **6.0 MiB** |
| Pure-PyTorch GPU port (`pure_pytorch_hip`) | GPU | 2.73 ms | 4.64 ms | 124.6 MiB |

The native HIP kernel is roughly **100–150× faster** than the compiled C++
CPU reference and **~10–16× faster** than the pure-PyTorch GPU port, while
using ~20× less device memory than the pure-PyTorch GPU implementation.

For a reproducible ComfyUI/API benchmark with ten workflow runs, CPU parity
checks, an upstream-style auto-hipified baseline, and an isolated ROCm Docker
environment, see [`benchmarks/comfyui/README.md`](benchmarks/comfyui/README.md).

## Tests

```bash
pip install pytest
pytest tests/test_rasterizer.py -v
```

The suite validates:

- CPU reference invariants (barycentric sums, depth finiteness, expected
  z-buffer winner on overlapping triangles).
- Degenerate/offscreen faces are invisible.
- The public drop-in API (`custom_rasterizer.rasterize`) matches the kernel.
- The HIP kernel produces **bit-identical** face indices to the CPU reference
  and matching barycentrics/depth (skipped automatically when no ROCm GPU is
  visible).

### Numerical-parity notes

The edge-function evaluation in `src/rasterizer.h` deliberately forces
separate float32 rounding of each product (`volatile` temporaries), and the
build disables FMA contraction on BOTH toolchains: the host compiler gets
`-ffp-contract=off` and the device compiler gets `--fmad=false` (nvcc /
hipcc-on-nvcc) or `-ffp-contract=off` (hipcc-on-clang, which rejects
`--fmad`). The `volatile` guard alone was NOT sufficient: the HIP compiler
honors the forced float32 rounding of the two products but still contracts
the final subtraction into an FMA with one of them, so CPU and GPU disagreed
by 1 ulp at pixels lying exactly on a shared triangle diagonal. On the
64x64 benchmark sine mesh exactly two such tie pixels exist ((276.5, 276.5)
and (450.5, 450.5), where both adjacent triangles are in-bounds and have
identical depth); the divergence flipped the z-buffer winner on those pixels
and made the whole GPU indices hash differ from CPU. With contraction
disabled on both sides, CPU and GPU results are bit-identical (verified on
gfx1201); the `benchmark_sine_mesh` case in `tests/test_rasterizer.py`
pins the tie-pixel winners so any regression is caught by pytest.

The z-buffer token comparison uses a **signed** 64-bit `atomicMin` on the GPU
(`src/rasterizer_hip.hip`, `src/rasterizer_cuda.cu`). Upstream compared the
packed `(depth, face-id)` tokens as `unsigned long long`, which inverts the
ordering for negative quantized depths: the CPU path uses signed `std::min`,
so any mesh with negative depth (e.g. sinusoidal surfaces around z = 0) made
the GPU pick the *farther* face on roughly half of covered pixels. The HIP
path implements the signed atomic as a race-free compare-and-swap loop built
on `atomicCAS(unsigned long long*, unsigned long long, unsigned long long)`
(the standard pattern from the HIP C++ language extensions docs; the
signature is defined in `/opt/rocm/include/hip/amd_detail/amd_hip_atomic.h`),
with the comparison done entirely in signed space; the CUDA path uses the
native signed `atomicMin(long long*, long long)` overload from the CUDA C++
Programming Guide. The fix keeps GPU and CPU z-buffer winners bit-identical;
the regression case `negative_depth_overlap` in `tests/test_rasterizer.py`
covers it on both CPU and HIP.

## License

Apache-2.0, matching the upstream project. See `LICENSE.txt` and `NOTICE`.

[upstream]: https://github.com/KUN-STUDIO/custom_rasterizer
[hunyuan3d]: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
[wrapper]: https://github.com/kijai/ComfyUI-Hunyuan3DWrapper
