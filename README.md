# custom-rasterizer-rocm

[![Python 3.10-3.14](https://img.shields.io/badge/python-3.10--3.14-3776AB)](https://www.python.org/downloads/)
[![ROCm / HIP](https://img.shields.io/badge/ROCm-HIP%20gfx1030--gfx1201-ED448D)](https://rocm.docs.amd.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C)](https://pytorch.org/)
[![pip / wheel](https://img.shields.io/badge/pip-wheel%20--%20no%20build%20isolation-0A66C2)](#installation)
[![Docker](https://img.shields.io/badge/Docker-rocm%2Fpytorch-2496ED?logo=docker&logoColor=white)](#docker)

A native HIP/ROCm port of the [`custom_rasterizer`][upstream] CUDA extension
(`custom_rasterizer_kernel`) used by [Hunyuan3D][hunyuan3d] and the
[ComfyUI-Hunyuan3DWrapper][wrapper] nodes. It builds as a drop-in replacement
for the upstream wheel with the same package names, same Python API, and same
rasterization semantics, compiled from a shared HIP/C++ source for AMD GPUs
(`gfx1030` through `gfx1201`). Face indices from the GPU kernel are
bit-identical to the C++ CPU reference on tested hardware.

## What changed vs. upstream

1. **Signed 64-bit depth packing (`atomicCAS`).** Upstream packed the
   `(depth, face-id)` z-buffer token as `uint64_t` and compared it with an
   unsigned 64-bit `atomicMin`. For negative quantized depths (when the high
   bit is set) that ordering inverts so tokens that should sort as "nearer"
   compare as huge unsigned values and the GPU keeps the *farther* face. Any
   mesh with depth around zero like sinusoidal surfaces or the Hunyuan3D
   benchmark grid hit this on roughly half of covered pixels.
   `src/rasterizer_hip.hip` now packs the key in signed order and resolves the
   z-buffer with a race-free 64-bit `atomicCAS` compare-and-swap loop
   (`atomic_min_int64`), matching the CPU path's signed `std::min`. The CUDA
   compatibility path uses the native signed `atomicMin(long long*, long long)`
   overload.

2. **Edge-function rounding parity (`-ffp-contract=off` / `--fmad=false`).**
   The edge test `calculateSignedArea2` computes `cross1 - cross2` from two
   products. With FMA contraction enabled, the HIP compiler fuses the final
   subtraction into one of the products and the edge function rounds 1 ulp
   differently than the host compiler. Pixels whose centers lie exactly on a
   shared triangle diagonal (a true tie where both triangles are in-bounds
   with identical depth) then pick different winners on CPU vs GPU. The build
   now disables contraction on both toolchains: `-ffp-contract=off` for the
   host compiler and `--fmad=false` (or `-ffp-contract=off` for
   hipcc-on-clang, which rejects `--fmad`) for the device compiler, so host
   and device round identically. Measured effect on the 512x512 benchmark
   mesh: max barycentric drift vs the CPU reference went from non-zero (2 tie
   pixels per 262144) to `0.0`.

3. **Modular ROCm SDK (TheRock) runtime loading.** The extension is built as
   `custom_rasterizer_kernel._C` with transitive `DT_RPATH` entries
   (`$ORIGIN/../_rocm_sdk_core/lib`, `$ORIGIN/../torch/lib`, ...). The
   package `__init__` imports torch, nudges `torch.cuda.is_available()` so
   PyTorch initialises its `rocm_sdk` runtime, and preloads
   `librocm-openblas*.so*` from the sibling modular SDK directories with
   `RTLD_GLOBAL` before dlopening `_C`. This is needed because glibc stops
   honouring a parent object's RPATH once the dependency search crosses an
   intermediate object with its own `DT_RUNPATH` (`libc10_hip.so` has one),
   which otherwise breaks transitive dependencies like
   `librocm-openblas.so.0` inside ROCm 7.x/10.x containers without having to
   set `LD_LIBRARY_PATH` by hand

## Requirements

- Linux with a ROCm-enabled PyTorch build (`torch.version.hip is not None`),
  or a CUDA-enabled PyTorch for the compatibility build.
- Windows (`win_amd64`) with the AMD HIP SDK for Windows or the ROCm/HIP
  PyTorch wheels (TheRock modular SDK) -- **EXPERIMENTAL (unverified on
  hardware)**: the Windows build/runtime path is implemented and CI-built,
  but on-GPU parity has only been verified on Linux ROCm (`gfx1201`) so
  far. `win_amd64` wheels are NOT published to PyPI until
  `scripts/verify_windows_gpu.ps1` passes on a real RDNA2/3/4 GPU.
- An AMD GPU from the RDNA2, RDNA3, or RDNA4 families (`gfx1030` through
  `gfx1201`) for the native HIP kernels (tested on `gfx1201`; portable
  wheel fallback build targets are `gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201`).
- Python 3.10-3.14 (see the compatibility matrix below).

## Installation

Install a ROCm PyTorch build first, for example:

```bash
pip install torch --index-url [https://download.pytorch.org/whl/rocm7.1](https://download.pytorch.org/whl/rocm7.1)
# or an official container:
#   docker run -d --device=/dev/kfd --device=/dev/dri \
#     rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 sleep infinity
```

### Prebuilt wheels (Linux x86_64, manylinux)

Releases ship platform-specific `manylinux_x86_64` wheels with the compiled
HIP extension (`custom_rasterizer_kernel/_C*.so`) prebuilt for
`gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201`. The PyTorch and ROCm
shared libraries are deliberately not bundled; they resolve at runtime from
the installed ROCm PyTorch via RPATH and modular SDK preload. With a ROCm
PyTorch already installed:

```bash
pip install custom-rasterizer-rocm
```

The wheel's `torch>=2.5` dependency is satisfied by any ROCm/CUDA torch
build, so pip does not upgrade an existing ROCm torch installation.

### Prebuilt wheels (Windows x86_64, experimental)

**EXPERIMENTAL**: Windows `win_amd64` wheels are available as GitHub pre-releases for community testing. These wheels are CI-built but **unverified on physical Windows AMD GPU hardware**.

To test the experimental Windows wheel (requires Python 3.12 and ROCm 7.2.1 from TheRock):

```bash
pip install --no-deps https://github.com/mechagdynia/custom-rasterizer-rocm/releases/download/v0.1.1-win-exp1/custom_rasterizer_rocm-0.1.1-cp312-cp312-win_amd64.whl
```

If you have a compatible AMD GPU (RDNA2/3/4: `gfx1030` through `gfx1201`) on Windows, please [run the verification script](https://github.com/mechagdynia/custom-rasterizer-rocm/issues/4) and report your results in [Issue #4](https://github.com/mechagdynia/custom-rasterizer-rocm/issues/4).

**Note**: Windows wheels are NOT published to PyPI until hardware verification is complete. See the [v0.1.1-win-exp1 release](https://github.com/mechagdynia/custom-rasterizer-rocm/releases/tag/v0.1.1-win-exp1) for known issues (e.g., Windows 11 Smart App Control).

### Source builds

Building from source requires the ROCm HIP compiler (`hipcc`, e.g. the
`hip-dev` package from the ROCm apt repo) and build isolation off so the
build sees the installed torch:

```bash
pip install --no-build-isolation .
```

On Windows, install the HIP SDK for Windows (or the TheRock
`rocm-sdk-devel` wheel) plus a ROCm-enabled PyTorch build, then:
(Note: with the ROCm 7.2.1 TheRock Windows wheels the headers are split
across module wheels -- torch's HIP headers chain into `thrust/complex.h`
and `hipsparse/hipsparse.h`, which ship inside `rocm-sdk-devel`'s
`_devel.tar` payload that pip never extracts, while the HIP runtime
headers ship in `rocm-sdk-core`. The Windows CI workflow extracts the
full devel `include/` tree and the math-library `*.lib` import libs from
`_devel.tar` into the core tree (zero file overlap; `amdhip64.lib`
already ships in core) before building, and `setup.py` puts every
discovered `_rocm_sdk_*/include` dir on the include path automatically.
AMD's Windows PyTorch is itself clang-cl-built and its `c10.lib` is
missing the inherited `c10::ValueError` constructor export that MSVC
`cl.exe` expects -- `llvm/llvm-project#174204` /
`ROCm/TheRock#2733` -- so the extension must be compiled with ROCm's own
`clang-cl.exe` instead: activate the VS x64 environment (vcvarsall),
prepend the SDK's `lib\llvm\bin` to `PATH`, set `CC`/`CXX` to
`clang-cl` with `DISTUTILS_USE_SDK=1`, and keep `ninja` on `PATH`
(torch's `cpp_extension` only honours `CC`/`CXX` on the ninja path).

Troubleshooting: the CI-built `cp312` wheels pair with the ROCm 7.2.1
torch stack; on Windows 11 with Smart App Control enabled, unsigned
TheRock DLLs (e.g. `amdhip64_7.dll`) can fail to load with
`OSError: [WinError 4551]` -- turn Smart App Control off or allow the
DLL to verify it.)

```powershell
$env:PYTORCH_ROCM_ARCH = "gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
# Use ROCm's clang-cl as the host compiler (see note above).
$env:PATH = "$env:HIP_PATH\lib\llvm\bin;$env:PATH"
$env:CC = "clang-cl"; $env:CXX = "clang-cl"; $env:DISTUTILS_USE_SDK = "1"
pip install --no-build-isolation .
```

Setting `PYTORCH_ROCM_ARCH` is also the documented workaround for the
broken `offload-arch.exe` launchers shipped in some Windows ROCm portable
distributions (`ComfyUI_windows_portable`): when the variable is set, the
build never invokes the GPU architecture auto-detection path.

To force a source build even when a prebuilt wheel exists (for example to
target your own GPU architectures):

```bash
pip install --no-binary custom-rasterizer-rocm --no-build-isolation custom-rasterizer-rocm
```

To build a wheel:

```bash
python3 -m pip wheel --no-build-isolation . -w dist/
```

The build auto-detects the GPU architecture present on the machine. To target
specific architectures (for example a portable wheel), set `PYTORCH_ROCM_ARCH`:

```bash
PYTORCH_ROCM_ARCH="gfx1100;gfx1201" python3 -m pip wheel --no-build-isolation . -w dist/
```

With ComfyUI, install the package into the same Python environment as
ComfyUI; the Hunyuan3D wrapper nodes import `custom_rasterizer` and pick up
this build without any wrapper changes

### Docker

The root `Dockerfile` builds on the verified stack
(`rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`),
compiles the extension for `gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201`
(override with `--build-arg PYTORCH_ROCM_ARCH=...`) and installs the wheel:

```bash
docker build -t custom-rasterizer-rocm .
```

Run it on an AMD GPU (the container defaults to
`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`):

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  custom-rasterizer-rocm <command>
```

## Verification

Testbed for the numbers below: AMD Radeon AI PRO R9700 (`gfx1201`), Ubuntu
26.04, ROCm 10.2.0 (TheRock modular SDK), PyTorch `2.15.0+rocm10.2.0`,
Python 3.12.3, inside the `benchmarks/comfyui` Docker environment.

Full GPU result (7 CPU cases + 5 HIP-to-CPU parity cases, all executed):

```
12 passed, 0 skipped in 1.95s
```

The suite covers CPU reference invariants, degenerate/offscreen faces, the
public drop-in API, negative-depth z-buffer overlap (the signed-`atomicMin`
regression), and the 64x64 sine-wave benchmark mesh with 45-degree
shared-diagonal tie pixels at 512x512 (the edge-function rounding
regression), asserting exact CPU==GPU index equality.

Python compatibility matrix (build, import, `readelf -d` RPATH check, and
`pytest`):

| Python | PyTorch | CPU-only run | Coverage |
|--------|---------|--------------|----------|
| 3.10.22 | 2.9.1+rocm6.4 | 7 passed, 5 skipped | 12/12 on GPU |
| 3.11.17 | 2.9.1+rocm6.4 | 7 passed, 5 skipped | 12/12 on GPU |
| 3.12.16 | 2.9.1+rocm6.4 | 7 passed, 5 skipped | 12/12 on GPU |
| 3.13.18 | 2.9.1+rocm6.4 | 7 passed, 5 skipped | 12/12 on GPU |
| 3.14.4  | 2.9.1+rocm6.4 | 7 passed, 5 skipped | 12/12 on GPU |

All 12 core rasterizer tests (7 CPU + 5 HIP-to-CPU parity) are covered by the
suite; the matrix runs were executed on CPU-only hosts with
`HIP_VISIBLE_DEVICES=` intentionally emptied, so the 5 parity tests skip by
design there. With a ROCm GPU visible the same suite runs 12/12 with 0
skipped, verified in full on Python 3.12.3 / PyTorch `2.15.0+rocm10.2.0` /
`gfx1201` (`12 passed, 0 skipped`).

### ComfyUI benchmark

Measured through the ComfyUI workflow API
(`benchmarks/comfyui/results/comfyui-rasterizer-20261215T191658Z.json`):
512x512 rasterization of a 64x64 sine-wave mesh (4096 vertices, 7938 faces),
10 runs per backend after 2 warmups. Parity compares face indices and
barycentrics against the compiled C++ CPU reference.

| Backend | Median | Slower than native | Peak VRAM | Max bary diff vs CPU | Parity |
|---------|--------|--------------------|-----------|----------------------|--------|
| `native_hip` | 0.397 ms | 1.0x | 6.0 MiB | 0.0 | pass |
| `upstream_hipified` (unpatched) | 0.195 ms | 0.5x | 6.0 MiB | 0.9954 | **fail** |
| `pure_pytorch_hip` | 3.658 ms | 9.2x | 124.6 MiB | 1.2e-07 | pass |
| `compiled_cpu` | 20.863 ms | 52.6x | - | 0.0 | pass |
| `pure_pytorch_cpu` | 40.418 ms | 101.8x | - | 1.8e-07 | pass |

The unpatched upstream baseline is faster only because its unsigned
`atomicMin` produces wrong results on negative-depth geometry; its parity
check fails with a 0.9954 max barycentric drift, which is exactly the bug
this port fixes. All patched backends produce the identical face-index hash
(`ff6da2da...`) as the CPU reference.

### Running the tests and the benchmark

```bash
# CPU-only (GPU parity tests skip automatically):
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= pytest tests -q

# ComfyUI end-to-end benchmark (builds the benchmark image, starts ComfyUI,
# runs the workflow, writes results/*.json):
cd benchmarks/comfyui && ./benchctl up && ./benchctl benchmark
```

`scripts/verify_gpu_after_stop.sh` rebuilds the extension inside the
benchmark container and re-runs the full pytest + benchmark suite on the GPU

## PyPI publishing

Releases are published to PyPI through Trusted Publishing (OIDC). When a
GitHub release is published, `.github/workflows/publish.yml` runs on
`ubuntu-latest`, installs `hip-dev` from the ROCm apt repository, builds the
platform-specific `manylinux_x86_64` wheel and sdist against a ROCm PyTorch
wheel, runs `auditwheel repair` to keep PyTorch and ROCm runtime libraries
unbundled, and uploads everything with `pypa/gh-action-pypi-publish@release/v1`
inside the `pypi` environment (`permissions: id-token: write`). No API token
is stored anywhere.

Prebuilt wheels are published for Linux ROCm (`x86_64`), while Windows
supports source builds when a local HIP SDK is installed. Full on-hardware
GPU parity is verified on Linux ROCm (`gfx1201`); Windows GPU testing is
experimental. On Windows the extension loads its HIP/CUDA DLLs through
`os.add_dll_directory` registration in the package `__init__` (no
`RTLD_GLOBAL`/RPATH machinery), and the build uses `/O2 /fp:precise` on the
host side with FMA contraction disabled on the device compiler to keep the
edge-function rounding identical across platforms.

## License / attribution

Derived from the [custom_rasterizer][upstream] rasterizer shipped with
[Hunyuan3D-2.1][hunyuan3d], Copyright (c) 2025 Tencent, licensed under the
Tencent Hunyuan 3D 2.0 Community License Agreement (see `LICENSE.txt` and
`NOTICE`). Modified files (`src/rasterizer.h`, `src/rasterizer.cpp`,
`src/rasterizer_hip.hip`, `src/rasterizer_cuda.cu`) carry notices describing
the changes.

[upstream]: https://github.com/KUN-STUDIO/custom_rasterizer
[hunyuan3d]: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
[wrapper]: https://github.com/kijai/ComfyUI-Hunyuan3DWrapper
