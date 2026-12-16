from __future__ import annotations

import math

import pytest
import torch

# The CPU reference tests exercise the compiled rasterizer kernel. On a
# CPU-only build host (no hipcc/nvcc, or CUSTOM_RASTERIZER_SKIP_NATIVE=1)
# the package installs without the _C extension; skip this module instead
# of erroring at collection time (a module-level collect_ignore is honoured
# before the module is imported, so tests/conftest.py declares it).
import custom_rasterizer
import custom_rasterizer_kernel


def _simple_triangle() -> tuple[torch.Tensor, torch.Tensor]:
    vertices = torch.tensor(
        [
            [-0.8, -0.8, -0.2, 1.0],
            [0.8, -0.8, 0.1, 1.0],
            [0.0, 0.8, 0.4, 1.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    return vertices, faces


def _dense_grid(size: int = 18) -> tuple[torch.Tensor, torch.Tensor]:
    xy = torch.linspace(-0.95, 0.95, size)
    vertices = []
    for y in xy:
        for x in xy:
            z = 0.22 * math.sin(float(x) * 3.0) * math.cos(float(y) * 2.0)
            w = 1.0 + 0.12 * math.sin(float(x + y))
            vertices.append([float(x) * w, float(y) * w, z * w, w])

    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            a = row * size + col
            b = a + 1
            c = a + size
            d = c + 1
            faces.extend([[a, b, d], [a, d, c]])
    return torch.tensor(vertices, dtype=torch.float32), torch.tensor(faces, dtype=torch.int32)


def _overlapping_triangles() -> tuple[torch.Tensor, torch.Tensor]:
    # Face 1 is behind face 2. The packed z-buffer key must therefore select
    # one-based face index 2 throughout the common interior.
    vertices = torch.tensor(
        [
            [-0.85, -0.85, 0.60, 1.0],
            [0.85, -0.85, 0.60, 1.0],
            [0.00, 0.85, 0.60, 1.0],
            [-0.85, -0.85, -0.40, 1.0],
            [0.85, -0.85, -0.40, 1.0],
            [0.00, 0.85, -0.40, 1.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    return vertices, faces


def _negative_depth_overlap() -> tuple[torch.Tensor, torch.Tensor]:
    # Regression case for the signed/unsigned z-buffer bug: face 1 sits at
    # z = -0.5 (in front, smaller depth) and face 2 at z = +0.2 (behind).
    # The packed token z_quantize * MAXINT + (idx + 1) is NEGATIVE for face 1.
    # Upstream GPU kernels compared tokens with an unsigned 64-bit atomicMin,
    # which orders negative tokens as huge values and therefore let the
    # *farther* face 2 win. The CPU path uses signed std::min and always
    # picks face 1 here. Any divergence between CPU and GPU shows up as
    # face-index mismatches across the shared interior.
    vertices = torch.tensor(
        [
            [-0.85, -0.85, -0.50, 1.0],
            [0.85, -0.85, -0.50, 1.0],
            [0.00, 0.85, -0.50, 1.0],
            [-0.85, -0.85, 0.20, 1.0],
            [0.85, -0.85, 0.20, 1.0],
            [0.00, 0.85, 0.20, 1.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    return vertices, faces


def _benchmark_sine_mesh(size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    # EXACT replica of benchmarks/comfyui/custom_node/__init__.py::_make_grid:
    # the sine-wave grid the ComfyUI benchmark rasterizes at 512x512. On this
    # mesh exactly two pixel centers ((276.5, 276.5) and (450.5, 450.5)) lie
    # precisely on the diagonal shared by two adjacent triangles, where both
    # triangles are in-bounds and have identical depth (a true z-tie). The
    # host and HIP compilers used to round the edge function differently
    # (FMA contraction of `a*b - c*d`), so the GPU picked the neighbouring
    # triangle on those pixels and the whole indices hash diverged from CPU
    # (5cc97936... vs ff6da2da...). With FMA contraction disabled on both
    # toolchains (setup.py: -ffp-contract=off / --fmad=false or
    # -ffp-contract=off for hipcc-on-clang) both backends must agree exactly.
    axis = torch.linspace(-0.98, 0.98, size)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    zz = 0.18 * torch.sin(xx * 4.0) * torch.cos(yy * 3.0)
    vertices = torch.stack([xx, yy, zz, torch.ones_like(xx)], dim=-1).reshape(-1, 4)
    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            first = row * size + col
            faces.extend(
                [
                    [first, first + 1, first + size + 1],
                    [first, first + size + 1, first + size],
                ]
            )
    return vertices.contiguous(), torch.tensor(faces, dtype=torch.int32).contiguous()


CASES = {
    "simple_triangle": (_simple_triangle, (73, 61)),
    "dense_grid": (_dense_grid, (128, 96)),
    "overlapping_zbuffer": (_overlapping_triangles, (79, 79)),
    "negative_depth_overlap": (_negative_depth_overlap, (79, 79)),
    "benchmark_sine_mesh": (_benchmark_sine_mesh, (512, 512)),
}


def _run(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: tuple[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = resolution
    vertices = vertices.to(device=device, dtype=torch.float32).contiguous()
    faces = faces.to(device=device, dtype=torch.int32).contiguous()
    depth_prior = torch.empty(0, device=device, dtype=torch.float32)
    return custom_rasterizer_kernel.rasterize_image(
        vertices, faces, depth_prior, width, height, 1e-6, 0
    )


def _derived_depth(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    findices: torch.Tensor,
    barycentric: torch.Tensor,
) -> torch.Tensor:
    # Output barycentrics are perspective-correct. Interpolating clip-space z
    # and w and dividing produces the corresponding NDC depth map.
    safe_face = (findices.to(torch.int64) - 1).clamp_min(0)
    selected = vertices[faces.to(torch.int64)[safe_face]]
    clip_z = (barycentric * selected[..., 2]).sum(dim=-1)
    clip_w = (barycentric * selected[..., 3]).sum(dim=-1)
    depth = clip_z / clip_w
    return torch.where(findices > 0, depth, torch.zeros_like(depth))


@pytest.mark.parametrize("case_name", CASES)
def test_cpu_reference_invariants(case_name: str) -> None:
    factory, resolution = CASES[case_name]
    vertices, faces = factory()
    findices, barycentric = _run(vertices, faces, resolution, torch.device("cpu"))
    visible_mask = findices > 0
    depth = _derived_depth(vertices, faces, findices, barycentric)

    assert findices.dtype == torch.int32
    assert barycentric.dtype == torch.float32
    assert findices.shape == resolution
    assert barycentric.shape == (*resolution, 3)
    assert visible_mask.any()
    assert torch.isfinite(depth).all()
    assert torch.allclose(
        barycentric[visible_mask].sum(dim=-1),
        torch.ones_like(depth[visible_mask]),
        atol=2e-5,
        rtol=2e-5,
    )

    if case_name == "overlapping_zbuffer":
        assert int(findices[resolution[0] // 2, resolution[1] // 2]) == 2
        assert float(depth[resolution[0] // 2, resolution[1] // 2]) == pytest.approx(
            -0.4, abs=2e-5
        )

    if case_name == "negative_depth_overlap":
        # The nearer face (index 1, z = -0.5) must win the entire shared
        # interior. A signed-vs-unsigned z-buffer comparison bug makes the
        # farther face (index 2, z = +0.2) win instead.
        center = int(findices[resolution[0] // 2, resolution[1] // 2])
        assert center == 1
        assert float(depth[resolution[0] // 2, resolution[1] // 2]) == pytest.approx(
            -0.5, abs=2e-5
        )
        # The [10:-10] margin band still contains pixels outside the
        # triangle, so require every visible pixel in it to belong to face 1.
        interior = findices[10:-10, 10:-10]
        assert torch.all(interior[interior > 0] == 1)
        assert (interior > 0).any()

    if case_name == "benchmark_sine_mesh":
        # Pin the exact shared-edge tie winners on the benchmark mesh. These
        # two pixel centers lie exactly on the diagonal shared by adjacent
        # triangles; any change to the edge-function rounding (e.g. FMA
        # contraction re-enabled on either toolchain) flips them to the
        # neighbouring face and the GPU hash diverges from CPU.
        assert int(findices[276, 276]) == 4353
        assert int(findices[450, 450]) == 7041
        # The tie pixels must keep valid (summing to one) barycentrics.
        for y, x in ((276, 276), (450, 450)):
            bary = barycentric[y, x]
            assert torch.allclose(bary.sum(), torch.tensor(1.0), atol=2e-5, rtol=2e-5)
            assert bool((bary >= 0).all())


def test_degenerate_and_offscreen_faces_are_invisible() -> None:
    vertices = torch.tensor(
        [
            [2.0, 2.0, 0.0, 1.0],
            [3.0, 2.0, 0.0, 1.0],
            [2.5, 3.0, 0.0, 1.0],
            [-0.4, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.4, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    findices, barycentric = _run(vertices, faces, (48, 48), torch.device("cpu"))
    assert not (findices > 0).any()
    assert torch.count_nonzero(barycentric) == 0


def test_public_drop_in_api_matches_kernel() -> None:
    vertices, faces = _simple_triangle()
    direct = _run(vertices, faces, (40, 36), torch.device("cpu"))
    public = custom_rasterizer.rasterize(vertices[None], faces, (40, 36))
    torch.testing.assert_close(public[0], direct[0], rtol=0, atol=0)
    torch.testing.assert_close(public[1], direct[1], rtol=0, atol=0)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="ROCm PyTorch GPU is not visible (requires /dev/kfd and /dev/dri)",
)
@pytest.mark.parametrize("case_name", CASES)
def test_hip_matches_builtin_cpu_reference(case_name: str) -> None:
    factory, resolution = CASES[case_name]
    vertices, faces = factory()
    cpu_indices, cpu_barycentric = _run(vertices, faces, resolution, torch.device("cpu"))
    hip_indices, hip_barycentric = _run(vertices, faces, resolution, torch.device("cuda"))

    hip_indices_cpu = hip_indices.cpu()
    hip_barycentric_cpu = hip_barycentric.cpu()
    torch.testing.assert_close(hip_indices_cpu, cpu_indices, rtol=0, atol=0)

    visible_mask = cpu_indices > 0
    torch.testing.assert_close(
        hip_barycentric_cpu[visible_mask],
        cpu_barycentric[visible_mask],
        atol=2e-5,
        rtol=2e-5,
    )

    cpu_depth = _derived_depth(vertices, faces, cpu_indices, cpu_barycentric)
    hip_depth = _derived_depth(vertices, faces, hip_indices_cpu, hip_barycentric_cpu)
    torch.testing.assert_close(hip_depth[visible_mask], cpu_depth[visible_mask], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(hip_indices_cpu > 0, visible_mask, rtol=0, atol=0)
