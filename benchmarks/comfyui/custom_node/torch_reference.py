"""Pure-PyTorch custom_rasterizer reference used only by the benchmark."""

import torch


_MAXINT = 2147483647
_EMPTY = _MAXINT * _MAXINT + (_MAXINT - 1)
_PIXELS_PER_CHUNK = 1 << 24


def _to_screen(v4: torch.Tensor, width: int, height: int) -> torch.Tensor:
    w = v4[:, 3:4]
    x = (v4[:, 0:1] / w * 0.5 + 0.5) * (width - 1) + 0.5
    y = (0.5 + 0.5 * v4[:, 1:2] / w) * (height - 1) + 0.5
    z = v4[:, 2:3] / w * 0.49999 + 0.5
    return torch.cat([x, y, z], dim=1)


def _barycentric(a, b, c, px, py):
    area = (c[..., 0] - a[..., 0]) * (b[..., 1] - a[..., 1]) - (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
    beta_tri = (c[..., 0] - a[..., 0]) * (py - a[..., 1]) - (px - a[..., 0]) * (c[..., 1] - a[..., 1])
    gamma_tri = (px - a[..., 0]) * (b[..., 1] - a[..., 1]) - (b[..., 0] - a[..., 0]) * (py - a[..., 1])
    degenerate = area == 0
    inv = 1.0 / torch.where(degenerate, torch.ones_like(area), area)
    beta = beta_tri * inv
    gamma = gamma_tri * inv
    alpha = 1.0 - beta - gamma
    bary = torch.stack([alpha, beta, gamma], dim=-1)
    return torch.where(degenerate[..., None], torch.full_like(bary, -1.0), bary)


@torch.no_grad()
def rasterize_image(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    depth: torch.Tensor,
    width: int,
    height: int,
    occlusion_truncation: float,
    use_depth_prior: int,
):
    device = vertices.device
    vertices = vertices.float()
    faces = faces.long()
    screen = _to_screen(vertices, width, height)
    triangles = screen[faces]
    x_min = triangles[:, :, 0].amin(1)
    x_max = triangles[:, :, 0].amax(1)
    y_min = triangles[:, :, 1].amin(1)
    y_max = triangles[:, :, 1].amax(1)
    px0 = torch.trunc(x_min).clamp(min=0)
    py0 = torch.trunc(y_min).clamp(min=0)
    px1 = torch.minimum(torch.ceil(x_max + 1) - 1, torch.full_like(x_max, width - 1))
    py1 = torch.minimum(torch.ceil(y_max + 1) - 1, torch.full_like(y_max, height - 1))
    box_width = (px1 - px0 + 1).clamp(min=0).long()
    box_height = (py1 - py0 + 1).clamp(min=0).long()
    count = box_width * box_height

    zbuffer = torch.full((height * width,), _EMPTY, dtype=torch.int64, device=device)
    depth_prior = depth.float().reshape(-1) if use_depth_prior else None
    visible_faces = torch.nonzero(count > 0, as_tuple=True)[0]
    cumulative = torch.cumsum(count[visible_faces], 0)
    start = 0
    while start < visible_faces.numel():
        base = cumulative[start - 1] if start > 0 else torch.zeros((), dtype=cumulative.dtype, device=device)
        end = int(torch.searchsorted(cumulative, base + _PIXELS_PER_CHUNK, right=True))
        end = max(end, start + 1)
        face_range = visible_faces[start:end]
        samples_per_face = count[face_range]
        face_ids = torch.repeat_interleave(face_range, samples_per_face)
        offsets = torch.arange(face_ids.numel(), device=device) - torch.repeat_interleave(
            torch.cumsum(samples_per_face, 0) - samples_per_face, samples_per_face
        )
        px = px0[face_ids] + (offsets % box_width[face_ids]).float()
        py = py0[face_ids] + torch.div(offsets, box_width[face_ids], rounding_mode="floor").float()
        triangle = triangles[face_ids]
        bary = _barycentric(triangle[:, 0, :2], triangle[:, 1, :2], triangle[:, 2, :2], px + 0.5, py + 0.5)
        inside = ((bary >= 0) & (bary <= 1)).all(-1)
        sample_depth = (bary * triangle[:, :, 2]).sum(-1)
        pixel = py.long() * width + px.long()
        if depth_prior is not None:
            inside &= sample_depth >= depth_prior[pixel] * 0.49999 + 0.5 + occlusion_truncation
        quantized_depth = torch.trunc(sample_depth * (2 << 17)).long()
        inside &= quantized_depth >= 0
        token = quantized_depth * _MAXINT + (face_ids + 1)
        zbuffer.scatter_reduce_(0, pixel[inside], token[inside], reduce="amin")
        start = end

    all_faces = zbuffer % _MAXINT
    empty = all_faces == _MAXINT - 1
    face_indices = torch.where(empty, torch.zeros_like(all_faces), all_faces).to(torch.int32).view(height, width)
    barycentric = torch.zeros((height * width, 3), dtype=torch.float32, device=device)
    covered = torch.nonzero(face_indices.view(-1) > 0, as_tuple=True)[0]
    if covered.numel():
        selected_faces = face_indices.view(-1)[covered].long() - 1
        selected_vertices = vertices[faces[selected_faces]]
        w = selected_vertices[:, :, 3]
        sx = (selected_vertices[:, :, 0] / w * 0.5 + 0.5) * (width - 1) + 0.5
        sy = (0.5 + 0.5 * selected_vertices[:, :, 1] / w) * (height - 1) + 0.5
        screen_xy = torch.stack([sx, sy], dim=-1)
        px = (covered % width).float() + 0.5
        py = torch.div(covered, width, rounding_mode="floor").float() + 0.5
        values = _barycentric(screen_xy[:, 0], screen_xy[:, 1], screen_xy[:, 2], px, py) / w
        barycentric[covered] = values / values.sum(-1, keepdim=True)
    return face_indices, barycentric.view(height, width, 3)
