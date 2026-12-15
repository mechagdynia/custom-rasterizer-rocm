# ComfyUI ROCm benchmark kit

This directory prepares an isolated ComfyUI instance for correctness and speed
comparisons of `custom_rasterizer`. It does not share ComfyUI's normal
`custom_nodes`, user database, input, output, or model directories. Building the
image does not expose a GPU to Docker. Starting or benchmarking requires an
explicit `ALLOW_GPU_BENCHMARK=1` guard.

## What is compared

The API workflow is queued through ComfyUI for every sample. The benchmark node
uses the same deterministic 4096-vertex / 7938-face mesh at 512x512 for each
backend.

| Backend | Meaning | Status |
|---|---|---|
| `native_hip` | This project's native `.hip` implementation | Candidate |
| `upstream_hipified` | The same CUDA compatibility source built through PyTorch `CUDAExtension`, which invokes ROCm hipify | De-facto upstream build route |
| `pure_pytorch_hip` | Portable `scatter_reduce_` implementation on ROCm | Community fallback |
| `compiled_cpu` | Compiled C++ implementation on CPU | Correctness reference |
| `pure_pytorch_cpu` | Portable PyTorch implementation on CPU | Portable CPU baseline |

Each measured workflow records kernel time, total workflow latency, allocator
peak VRAM, the face-index SHA-256, exact face-index/mask equality to CPU, and
barycentric agreement with `atol=rtol=2e-5`. A fast result that fails parity is
reported as invalid.

Defaults are two unreported warmups followed by ten measured workflow runs per
backend. Measured runs are interleaved in a deterministic shuffled order to
reduce thermal/order bias. Raw samples and medians/p95/speedups are saved under
`results/`.

## Current ROCm research (2026-12-14)

- AMD recommends prebuilt Docker images for PyTorch on ROCm and requires
  `/dev/kfd` plus `/dev/dri` for GPU access. The Compose file follows those
  device and security settings: [AMD PyTorch installation](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html).
- The current verified AMD `rocm/pytorch:latest` image is ROCm 10.2.0, Ubuntu
  24.04, Python 3.12, PyTorch 2.15.0. AMD's image list explicitly includes
  `gfx1201`/Navi48 support: [AMD ROCm PyTorch images](https://hub.docker.com/r/rocm/pytorch).
  The Docker configuration pins that image to digest `sha256:fe66c7b7…`.
- AMD also publishes `rocm/comfyui`, but the current ComfyUI 0.18.2 support
  matrix lists Instinct MI355X/MI325X/MI300X, not the Radeon AI PRO R9700. The
  benchmark therefore uses the official `rocm/pytorch` base and the local
  ComfyUI checkout: [AMD ComfyUI installation matrix](https://rocm.docs.amd.com/projects/comfyui/en/docs-26.04/install/comfyui-install.html).
- The Hunyuan3D ComfyUI wrapper documents CUDA wheels and a source build based
  on `CUDAExtension`; it does not publish an official ROCm rasterizer wheel:
  [ComfyUI-Hunyuan3DWrapper](https://github.com/kijai/ComfyUI-Hunyuan3DWrapper).
- A pure-PyTorch ROCm rasterizer is available in the community Hunyuan3D fork,
  which is why it is included as a portability baseline, but it is not an
  official AMD/Tencent rasterizer:
  [TwelveNights/Hunyuan3D-2.1-rocm](https://github.com/TwelveNights/Hunyuan3D-2.1-rocm).

There is therefore no official native ROCm `custom_rasterizer` implementation
to compare against. The meaningful current comparison is native HIP versus the
upstream-style auto-hipified build, the available pure-PyTorch fallback, and the
CPU semantic reference.

## Prepare now without using VRAM

```bash
cd /mnt/magazyn/custom-rasterizer-rocm/benchmarks/comfyui
cp .env.example .env
./benchctl build
```

`build` downloads/builds on CPU only. It never starts ComfyUI and does not map
the GPU devices. The official development base makes the unpacked local image
large (about 42.5 GB). The image is intentionally pinned. To repeat the already known
ROCm 10.2 / PyTorch 2.13 environment instead, set:

```bash
BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.13.0 \
IMAGE_TAG=rocm10.2-torch2.13 ./benchctl build
```

## Run later, after Qwen releases VRAM

```bash
cd /mnt/magazyn/custom-rasterizer-rocm/benchmarks/comfyui
ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark
./benchctl stop
```

To run only the CPU paths (the ComfyUI process still initializes its ROCm
environment because it uses the same comparison image):

```bash
ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark \
  --backend compiled_cpu --backend pure_pytorch_cpu
```

Useful overrides:

```bash
ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark \
  --runs 10 --warmup 2 --mesh-size 64 --resolution 512
```

The stack binds the current local ComfyUI source read-only and uses a separate
named runtime volume. It does not load Hunyuan/Qwen weights, scan the normal
custom-node collection, or modify the working ComfyUI installation.
The image dependency snapshot corresponds to local ComfyUI commit
`63b5b281051a86b543edcf405843caa2374994fc`; update
`comfyui-requirements.txt` if that checkout is upgraded before publishing the
benchmark.

## Interpreting results

Use `kernel_median_ms` for the rasterizer comparison and
`workflow_wall_median_ms` to quantify ComfyUI/API overhead. The speedup is
calculated as `baseline median / native HIP median`. Before publishing a number,
require:

1. `parity_pass: true` for the candidate;
2. exactly ten measured samples;
3. the same mesh, resolution, image, GPU and power profile;
4. no other GPU workload;
5. the raw JSON report committed alongside the summary.

The synthetic workflow isolates rasterizer performance. A full Hunyuan3D
workflow measures mostly model inference and should be reported separately; it
is not a substitute for this microbenchmark.
