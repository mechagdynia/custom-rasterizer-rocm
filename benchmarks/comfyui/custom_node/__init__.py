from __future__ import annotations

import hashlib
import json
import time

import torch

import custom_rasterizer_kernel

from . import torch_reference

try:
    import custom_rasterizer_upstream_kernel
except ImportError:
    custom_rasterizer_upstream_kernel = None


BACKENDS = ("native_hip", "upstream_hipified", "pure_pytorch_hip", "compiled_cpu", "pure_pytorch_cpu")


def _make_grid(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-0.98, 0.98, size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    zz = 0.18 * torch.sin(xx * 4.0) * torch.cos(yy * 3.0)
    vertices = torch.stack([xx, yy, zz, torch.ones_like(xx)], dim=-1).reshape(-1, 4).float()
    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            first = row * size + col
            faces.extend(((first, first + 1, first + size + 1), (first, first + size + 1, first + size)))
    return vertices, torch.tensor(faces, dtype=torch.int32)


def _run_extension(module, vertices, faces, empty, resolution):
    return module.rasterize_image(vertices, faces, empty, resolution, resolution, 1e-6, 0)


class RasterizerBackendBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "backend": (BACKENDS,),
                "mesh_size": ("INT", {"default": 64, "min": 4, "max": 512}),
                "resolution": ("INT", {"default": 512, "min": 32, "max": 4096}),
                "nonce": ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("metrics_json",)
    FUNCTION = "benchmark"
    OUTPUT_NODE = True
    CATEGORY = "testing/rasterizer"

    def benchmark(self, backend: str, mesh_size: int, resolution: int, nonce: int):
        del nonce
        cpu_vertices, cpu_faces = _make_grid(mesh_size)
        empty_cpu = torch.empty(0, dtype=torch.float32)

        if backend.endswith("_hip") or backend == "upstream_hipified":
            if torch.version.hip is None or not torch.cuda.is_available():
                raise RuntimeError(f"{backend} requires a visible ROCm GPU")
            device = torch.device("cuda")
            vertices = cpu_vertices.to(device)
            faces = cpu_faces.to(device)
            empty = empty_cpu.to(device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            memory_baseline = torch.cuda.memory_allocated(device)
        else:
            device = torch.device("cpu")
            vertices, faces, empty = cpu_vertices, cpu_faces, empty_cpu
            memory_baseline = 0

        if backend == "native_hip" or backend == "compiled_cpu":
            candidate = lambda: _run_extension(custom_rasterizer_kernel, vertices, faces, empty, resolution)
        elif backend == "upstream_hipified":
            if custom_rasterizer_upstream_kernel is None:
                raise RuntimeError("The upstream hipified benchmark extension is not installed")
            candidate = lambda: _run_extension(custom_rasterizer_upstream_kernel, vertices, faces, empty, resolution)
        else:
            candidate = lambda: torch_reference.rasterize_image(
                vertices, faces, empty, resolution, resolution, 1e-6, 0
            )

        started = time.perf_counter_ns()
        face_indices, barycentric = candidate()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        kernel_ms = (time.perf_counter_ns() - started) / 1_000_000
        peak_vram = None
        if device.type == "cuda":
            peak_vram = (torch.cuda.max_memory_allocated(device) - memory_baseline) / (1024**2)

        candidate_indices = face_indices.cpu()
        candidate_barycentric = barycentric.cpu()
        if backend == "compiled_cpu":
            reference_indices, reference_barycentric = candidate_indices, candidate_barycentric
        else:
            reference_indices, reference_barycentric = _run_extension(
                custom_rasterizer_kernel, cpu_vertices, cpu_faces, empty_cpu, resolution
            )

        visible = reference_indices > 0
        indices_equal = torch.equal(candidate_indices, reference_indices)
        visible_mask_equal = torch.equal(candidate_indices > 0, visible)
        if visible.any():
            barycentric_max_abs = float(
                (candidate_barycentric[visible] - reference_barycentric[visible]).abs().max()
            )
            barycentric_close = torch.allclose(
                candidate_barycentric[visible], reference_barycentric[visible], atol=2e-5, rtol=2e-5
            )
        else:
            barycentric_max_abs = 0.0
            barycentric_close = True

        metrics = {
            "backend": backend,
            "device": str(device),
            "kernel_ms": round(kernel_ms, 6),
            "peak_vram_mib": None if peak_vram is None else round(peak_vram, 3),
            "mesh_vertices": int(cpu_vertices.shape[0]),
            "mesh_faces": int(cpu_faces.shape[0]),
            "resolution": resolution,
            "torch": torch.__version__,
            "torch_hip": torch.version.hip,
            "indices_sha256": hashlib.sha256(candidate_indices.numpy().tobytes()).hexdigest(),
            "indices_equal_cpu": indices_equal,
            "visible_mask_equal_cpu": visible_mask_equal,
            "barycentric_close_cpu": bool(barycentric_close),
            "barycentric_max_abs_cpu": barycentric_max_abs,
            "parity_pass": indices_equal and visible_mask_equal and bool(barycentric_close),
        }
        rendered = json.dumps(metrics, sort_keys=True)
        return {"ui": {"rasterizer_benchmark": [rendered]}, "result": (rendered,)}


NODE_CLASS_MAPPINGS = {"RasterizerBackendBenchmark": RasterizerBackendBenchmark}
NODE_DISPLAY_NAME_MAPPINGS = {"RasterizerBackendBenchmark": "Rasterizer Backend Benchmark"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
