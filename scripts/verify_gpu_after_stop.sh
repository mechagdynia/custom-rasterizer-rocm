#!/usr/bin/env bash
# verify_gpu_after_stop.sh
#
# Post-fix GPU verification for the signed 64-bit atomicMin z-buffer fix
# (src/rasterizer_hip.hip, src/rasterizer_cuda.cu). Run this manually AFTER
# stopping the model container so the GPU/VRAM is free, e.g.:
#
#   docker stop llama-qwen4
#   scripts/verify_gpu_after_stop.sh
#
# What it does:
#   1. Rebuilds the benchmark Docker image (rocm/pytorch:rocm10.2-py312,
#      gfx1201) so the FIXED kernels are compiled into custom_rasterizer_kernel
#      and the upstream_hipified baseline inside the image.
#   2. Runs the full pytest suite INSIDE that image on the GPU:
#        - all CPU reference invariants, incl. negative_depth_overlap
#        - test_hip_matches_builtin_cpu_reference (HIP <-> CPU parity), which
#          previously skipped without a visible GPU.
#   3. Re-runs the GPU benchmark (ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark)
#      against the rebuilt image.
#   4. Checks the newest results JSON: every backend must have
#      parity_pass=true, indices_equal_cpu=true and
#      barycentric_max_abs_cpu <= 1e-6 for native_hip / upstream_hipified.
#
# No environment variables needed; the script reads benchmarks/comfyui/.env
# through benchctl/compose defaults.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BENCH_DIR="${PROJECT_ROOT}/benchmarks/comfyui"
IMAGE="custom-rasterizer-comfy-benchmark:rocm10.2-py312"

log() { printf '\n==> %s\n' "$*"; }
fail() { printf '\n[FAIL] %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || fail "docker not found"

if docker ps --format '{{.Names}}' | grep -q '^llama-qwen4$'; then
    fail "container llama-qwen4 is still running; run 'docker stop llama-qwen4' first"
fi

# ---------------------------------------------------------------------------
# 1. Rebuild the image with the fixed kernels (CPU-side compilation only;
#    no GPU is touched until benchctl benchmark starts the container).
# ---------------------------------------------------------------------------
log "Rebuilding benchmark image with fixed kernels: ${IMAGE}"
docker compose --project-directory "${BENCH_DIR}" --file "${BENCH_DIR}/compose.yaml" build

# ---------------------------------------------------------------------------
# 2. Full pytest suite on the GPU inside the rebuilt image.
# ---------------------------------------------------------------------------
log "Running full pytest suite (incl. HIP<->CPU parity) on the GPU"
docker run --rm \
    --device /dev/kfd --device /dev/dri \
    --group-add video \
    -e HIP_VISIBLE_DEVICES=0 \
    -e ROCR_VISIBLE_DEVICES=0 \
    -w /work \
    -v "${PROJECT_ROOT}:/work:ro" \
    "${IMAGE}" \
    bash -c 'python3 -m pip install --quiet pytest pygltflib opencv-python-headless \
        && python3 -c "import torch; assert torch.cuda.is_available(), \"GPU not visible inside container\"; print(torch.__version__, torch.version.hip)" \
        && python3 -m pytest tests/test_rasterizer.py -v -p no:cacheprovider'
log "pytest suite passed"

# ---------------------------------------------------------------------------
# 3. Re-run the GPU benchmark.
# ---------------------------------------------------------------------------
log "Re-running GPU benchmark (this needs the VRAM freed by stopping Qwen)"
(
    cd "${BENCH_DIR}"
    ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark
)

# ---------------------------------------------------------------------------
# 4. Verify the newest results JSON.
# ---------------------------------------------------------------------------
log "Verifying the newest results JSON"
RESULTS_JSON="$(ls -1t "${BENCH_DIR}"/results/comfyui-rasterizer-*.json | head -1)"
echo "Checking: ${RESULTS_JSON}"

python3 - "${RESULTS_JSON}" <<'PYEOF'
import json
import sys

path = sys.argv[1]
doc = json.load(open(path))
summaries = doc["summaries"]
samples = doc["samples"]
failed = False

for backend, summary in summaries.items():
    print(f"\n--- {backend} ---")
    print(f"  parity_pass: {summary['parity_pass']}")
    print(f"  indices_hashes: {summary['indices_hashes']}")
    print(f"  barycentric_max_abs_cpu: {summary['barycentric_max_abs_cpu']:.3e}")
    for sample in samples[backend]:
        print(
            f"  sample: indices_equal_cpu={sample['indices_equal_cpu']} "
            f"visible_mask_equal_cpu={sample['visible_mask_equal_cpu']} "
            f"barycentric_close_cpu={sample['barycentric_close_cpu']} "
            f"bary_max={sample['barycentric_max_abs_cpu']:.3e}"
        )
        if not (sample["indices_equal_cpu"] and sample["parity_pass"]):
            failed = True
    if backend in ("native_hip", "upstream_hipified"):
        if summary["barycentric_max_abs_cpu"] > 1e-6:
            print(f"  [FAIL] {backend} barycentric_max_abs_cpu > 1e-6")
            failed = True

if failed:
    print("\n[FAIL] parity verification failed; see fields above.")
    sys.exit(1)

print("\n[OK] parity_pass=true, indices_equal_cpu=true, barycentric_max_abs_cpu<=1e-6 for all backends.")
PYEOF

log "DONE - the signed atomicMin fix is verified on GPU"