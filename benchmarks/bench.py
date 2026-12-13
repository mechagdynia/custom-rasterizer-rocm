#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

import custom_rasterizer_kernel


ROOT = Path(__file__).resolve().parents[1]


def make_grid(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-0.98, 0.98, size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    zz = 0.18 * torch.sin(xx * 4.0) * torch.cos(yy * 3.0)
    vertices = torch.stack([xx, yy, zz, torch.ones_like(xx)], dim=-1).reshape(-1, 4)
    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            a = row * size + col
            faces.extend(((a, a + 1, a + size + 1), (a, a + size + 1, a + size)))
    return vertices.float(), torch.tensor(faces, dtype=torch.int32)


def load_torch_reference(path: Path):
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("custom_rasterizer_torch_reference", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def measure(
    name: str,
    function: Callable[[], object],
    device: torch.device,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    for _ in range(warmup):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    else:
        baseline = 0

    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)

    peak = torch.cuda.max_memory_allocated(device) - baseline if device.type == "cuda" else None
    return {
        "backend": name,
        "device": str(device),
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "peak_vram_mib": None if peak is None else round(peak / (1024**2), 3),
        "iterations": iterations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-size", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--torch-reference",
        type=Path,
        default=ROOT / "_ref_pytorch_rocm/hy3dpaint/DifferentiableRenderer/rasterizer_torch.py",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    vertices, faces = make_grid(args.mesh_size)
    empty_cpu = torch.empty(0, dtype=torch.float32)
    results = [
        measure(
            "compiled_cpu",
            lambda: custom_rasterizer_kernel.rasterize_image(
                vertices, faces, empty_cpu, args.resolution, args.resolution, 1e-6, 0
            ),
            torch.device("cpu"),
            args.warmup,
            args.iterations,
        )
    ]

    torch_reference = load_torch_reference(args.torch_reference)
    if torch_reference is not None:
        results.append(
            measure(
                "pure_pytorch_cpu",
                lambda: torch_reference.rasterize_image(
                    vertices, faces, empty_cpu, args.resolution, args.resolution, 1e-6, 0
                ),
                torch.device("cpu"),
                args.warmup,
                args.iterations,
            )
        )

    if torch.version.hip is not None and torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_vertices = vertices.to(device)
        gpu_faces = faces.to(device)
        empty_gpu = empty_cpu.to(device)
        results.append(
            measure(
                "native_hip",
                lambda: custom_rasterizer_kernel.rasterize_image(
                    gpu_vertices, gpu_faces, empty_gpu, args.resolution, args.resolution, 1e-6, 0
                ),
                device,
                args.warmup,
                args.iterations,
            )
        )
        if torch_reference is not None:
            results.append(
                measure(
                    "pure_pytorch_hip",
                    lambda: torch_reference.rasterize_image(
                        gpu_vertices, gpu_faces, empty_gpu, args.resolution, args.resolution, 1e-6, 0
                    ),
                    device,
                    args.warmup,
                    args.iterations,
                )
            )

    payload = {
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "gpu_available": torch.cuda.is_available(),
        "mesh_vertices": vertices.shape[0],
        "mesh_faces": faces.shape[0],
        "resolution": args.resolution,
        "results": results,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
