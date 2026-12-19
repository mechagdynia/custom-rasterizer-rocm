#requires -Version 5.1
<#
.SYNOPSIS
    Gate 4: on-hardware GPU parity verification for the Windows win_amd64
    wheel of custom-rasterizer-rocm (AMD RDNA2/3/4 GPU required).

.DESCRIPTION
    Single copy-paste script to run on a real Windows machine with an AMD GPU:

      1. Creates a FRESH virtual environment (separate from any build env).
      2. Installs a ROCm-enabled PyTorch (if not already present) and the
         CI-built wheel (pass -WheelPath, or it downloads the latest
         windows-wheel.yml artifact is NOT automated -- download the .whl
         from the GitHub Actions run and pass its path).
     3. Runs the rasterizer suite: `pytest tests/test_rasterizer.py -v`
        must report 12 passed, 0 skipped (7 CPU + 5 GPU parity tests;
        the parity tests must NOT skip).
      4. Asserts 0.0 max barycentric diff vs the C++ CPU reference and the
         identical face-index hash (ff6da2da...) on the 512x512 64x64
         sine-wave benchmark mesh (signed 64-bit atomicCAS z-buffer +
         FMA rounding parity on Windows MSVC/HIP).
      5. Runs a drop-in smoke test matching ComfyUI-Hunyuan3DWrapper's
         HY3DRenderMultiview call signature (custom_rasterizer.rasterize
         + interpolate on a batched (1, V, 4) position tensor).

    Exit code 0 = all gates passed. Any failure exits non-zero and prints
    the failing assertion output.

.PARAMETER WheelPath
    Path to the win_amd64 .whl to install (e.g. from the CI artifact).

.PARAMETER Python
    Optional python executable to create the venv from (default: python).

.PARAMETER KeepVenv
    Keep the verification venv for manual inspection.

.EXAMPLE
    .\scripts\verify_windows_gpu.ps1 -WheelPath .\dist\custom_rasterizer_rocm-0.1.1-cp312-cp312-win_amd64.whl
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$WheelPath,

    [string]$Python = "python",

    [switch]$KeepVenv
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $env:TEMP "cr-win-gpu-verify-venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

function Invoke-Step {
    param([string]$Name, [scriptblock]$Block)
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name (exit $LASTEXITCODE)" -ForegroundColor Red
        exit 1
    }
}

# ---------------------------------------------------------------------------
# 0. Preconditions
# ---------------------------------------------------------------------------
if (-not (Test-Path $WheelPath)) {
    Write-Error "Wheel not found: $WheelPath (download the win_amd64 .whl from the CI run first)"
}
if (-not ($WheelPath -match "win_amd64")) {
    Write-Error "Wheel is not a win_amd64 build: $WheelPath"
}

Invoke-Step "Precondition: AMD GPU visible via torch" {
    & $Python -c @"
import torch, sys
assert torch.version.hip is not None, 'installed torch is NOT a ROCm build'
assert torch.cuda.is_available(), 'no ROCm GPU visible (check GPU/drivers)'
name = torch.cuda.get_device_name(0)
arch = torch.cuda.get_device_properties(0).gcnArchName
print(f'torch {torch.__version__} HIP {torch.version.hip}; GPU: {name} ({arch})')
assert arch.startswith('gfx10') or arch.startswith('gfx11') or arch.startswith('gfx12'), \
    f'unexpected GPU architecture {arch} (need RDNA2/3/4)'
"@
}

# ---------------------------------------------------------------------------
# 1. Fresh venv + install ROCm torch and the wheel
# ---------------------------------------------------------------------------
if (Test-Path $VenvDir) { Remove-Item -Recurse -Force $VenvDir }

Invoke-Step "Create fresh venv" {
    & $Python -m venv $VenvDir
}

Invoke-Step "Install ROCm PyTorch into fresh venv" {
    & $VenvPython -m pip install --quiet --upgrade pip
    # Reuse the exact torch already installed on this machine when possible
    # (the wheel resolves the HIP runtime from it at import time).
    $torchVersion = & $Python -c "import torch; print(torch.__version__)"
    & $VenvPython -m pip install --quiet "torch==$torchVersion" `
        --index-url https://download.pytorch.org/whl/rocm
    if ($LASTEXITCODE -ne 0) {
        & $VenvPython -m pip install --quiet torch --index-url https://download.pytorch.org/whl/rocm
    }
}

Invoke-Step "Install wheel + test dependencies (no build isolation, no deps resolution of torch)" {
    & $VenvPython -m pip install --quiet pytest numpy opencv-python-headless Pillow pygltflib scipy
    & $VenvPython -m pip install --quiet --no-deps $WheelPath
    if ($LASTEXITCODE -ne 0) { throw "wheel install failed: $WheelPath" }
}

# ---------------------------------------------------------------------------
# 2. Clean-room import check (no DLL load failures)
# ---------------------------------------------------------------------------
Invoke-Step "Gate 2: import check in clean venv" {
    $env:HIP_VISIBLE_DEVICES = ""
    $env:ROCR_VISIBLE_DEVICES = ""
    $env:CUDA_VISIBLE_DEVICES = ""
    & $VenvPython -c @"
import custom_rasterizer, custom_rasterizer_kernel
print('extension:', custom_rasterizer_kernel._C.__file__)
assert custom_rasterizer_kernel.__extension_file__ is not None
"@
    if ($LASTEXITCODE -ne 0) { throw "import failed (DLL load error?)" }
}

# ---------------------------------------------------------------------------
# 3. Rasterizer suite: 12 passed, 0 skipped
#    (tests/test_rasterizer.py = 7 CPU + 5 HIP parity; the GPU must stay
#    UNMASKED here -- masking HIP/ROCR/CUDA VISIBLE_DEVICES would force
#    the parity tests to skip and this gate requires 0 skipped. Only this
#    file is run: test_platform_win32.py is a CI-side unit-test module
#    that exercises Gate 3 territory, not on-hardware parity.)
# ---------------------------------------------------------------------------
Invoke-Step "Gate 4: rasterizer pytest (must be 12 passed, 0 skipped)" {
    Push-Location $RepoRoot
    try {
        # GPU visible on purpose: the parity tests need the ROCm device.
        $output = & $VenvPython -m pytest tests/test_rasterizer.py -v 2>&1 | Out-String
        if ($output -notmatch "12 passed" -or $output -match "skipped") {
            Write-Host $output
            throw "expected '12 passed' with 0 skipped; got: $output"
        }
        Write-Host $output
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------------------
# 4. Barycentric diff + face-index hash parity on the benchmark mesh
# ---------------------------------------------------------------------------
Invoke-Step "Gate 4: 0.0 max bary diff + ff6da2da face-index hash (512x512 sine mesh)" {
    Push-Location $RepoRoot
    try {
        & $VenvPython - @"
import hashlib, math, sys
import torch
import custom_rasterizer_kernel

# EXACT replica of tests/test_rasterizer.py::_benchmark_sine_mesh and the
# ComfyUI benchmark mesh (64x64 sine-wave grid, 4096 verts / 7938 faces).
size = 64
axis = torch.linspace(-0.98, 0.98, size)
xx, yy = torch.meshgrid(axis, axis, indexing="ij")
zz = 0.18 * torch.sin(xx * 4.0) * torch.cos(yy * 3.0)
vertices = torch.stack([xx, yy, zz, torch.ones_like(xx)], dim=-1).reshape(-1, 4)
faces = []
for row in range(size - 1):
    for col in range(size - 1):
        first = row * size + col
        faces.extend([
            [first, first + 1, first + size + 1],
            [first, first + size + 1, first + size],
        ])
vertices = vertices.contiguous()
faces = torch.tensor(faces, dtype=torch.int32).contiguous()

def run(device):
    v = vertices.to(device).contiguous()
    f = faces.to(device).contiguous()
    depth_prior = torch.empty(0, device=device, dtype=torch.float32)
    return custom_rasterizer_kernel.rasterize_image(v, f, depth_prior, 512, 512, 1e-6, 0)

cpu_idx, cpu_bary = run(torch.device("cpu"))
gpu_idx, gpu_bary = run(torch.device("cuda"))
gpu_idx_cpu, gpu_bary_cpu = gpu_idx.cpu(), gpu_bary.cpu()

# Face indices must be BIT-identical (the signed atomicCAS z-buffer +
# FMA-parity regression gate).
assert torch.equal(gpu_idx_cpu, cpu_idx), "face indices diverge CPU vs GPU"

visible = cpu_idx > 0
max_bary_diff = float((gpu_bary_cpu[visible] - cpu_bary[visible]).abs().max())
assert max_bary_diff == 0.0, f"max barycentric diff {max_bary_diff} != 0.0"

digest = hashlib.sha256(cpu_idx.contiguous().view(torch.int32).numpy().tobytes()).hexdigest()
print("face-index sha256:", digest)
print("max barycentric diff:", max_bary_diff)
assert digest.startswith("ff6da2da"), f"unexpected face-index hash {digest} (expected ff6da2da...)"
print("PARITY OK: 0.0 bary diff, ff6da2da hash match")
"@
        if ($LASTEXITCODE -ne 0) { throw "GPU parity assertion failed" }
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------------------
# 5. ComfyUI-Hunyuan3DWrapper HY3DRenderMultiview drop-in smoke test
# ---------------------------------------------------------------------------
Invoke-Step "Gate 4: HY3DRenderMultiview drop-in smoke test" {
    Push-Location $RepoRoot
    try {
        & $VenvPython - @"
# Mirrors the call signature used by ComfyUI-Hunyuan3DWrapper's
# HY3DRenderMultiview node (kijai/ComfyUI-Hunyuan3DWrapper):
#   findices, barycentric = custom_rasterizer.rasterize(
#       pos[None] (1, V, 4), tri, (width, height))
#   color = custom_rasterizer.interpolate(col[None], findices, barycentric, tri)
import torch
import custom_rasterizer

device = torch.device("cuda")
num_vertices, num_faces = 4096, 7938
torch.manual_seed(0)
pos = (torch.rand((1, num_vertices, 4), device=device, dtype=torch.float32) * 2 - 1)
pos[..., 3] = 1.0
tri = torch.randint(0, num_vertices, (num_faces, 3), device=device, dtype=torch.int32)
col = torch.rand((1, num_vertices, 3), device=device, dtype=torch.float32)

findices, barycentric = custom_rasterizer.rasterize(pos, tri, (512, 512))
assert findices.shape == (512, 512), findices.shape
assert barycentric.shape == (512, 512, 3), barycentric.shape
rendered = custom_rasterizer.interpolate(col, findices, barycentric, tri)
assert rendered.shape == (1, 3, 512, 512), rendered.shape
assert torch.isfinite(rendered).all()
print("HY3DRenderMultiview smoke test OK:", tuple(rendered.shape))
"@
        if ($LASTEXITCODE -ne 0) { throw "ComfyUI drop-in smoke test failed" }
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------------------
Write-Host "ALL GATES PASSED: Windows GPU parity verified." -ForegroundColor Green
Write-Host "Windows can be marked 'Verified' in README and win_amd64 wheels"
Write-Host "may be published to PyPI."

if (-not $KeepVenv) {
    Remove-Item -Recurse -Force $VenvDir -ErrorAction SilentlyContinue
}
exit 0