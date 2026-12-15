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
#   1. Sanity check: refuse to run if the working tree is dirty or HEAD is
#      not the commit under test (avoids verifying stale source).
#   2. Rebuilds the benchmark Docker image (rocm/pytorch:rocm10.2-py312,
#      gfx1201) with a SOURCE_CACHE_BUSTER build-arg placed right before
#      COPY . /opt/custom-rasterizer-rocm, so the pip-install/compile layer
#      re-runs against the current source while the expensive
#      comfyui-requirements layer stays cached (~1 min instead of ~10 min).
#   3. Verifies the extension INSIDE the image is the freshly built one
#      (prints the resolved module path).
#   4. Runs the full pytest suite INSIDE that image on the GPU from a CLEAN
#      directory copy - the repo is mounted read-only and the repo root
#      contains stale local .so build artifacts that would otherwise shadow
#      the package installed in the image.
#   5. Tears down any leftover benchmark container (docker compose down) so
#      'benchctl benchmark' starts a container from the FRESH image instead
#      of reusing a stale one from a previous run.
#   6. Re-runs the GPU benchmark (ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark).
#   7. Checks the newest results JSON:
#        - native_hip / pure_pytorch_hip / compiled_cpu / pure_pytorch_cpu:
#          parity_pass=true, indices_equal_cpu=true and
#          barycentric_max_abs_cpu <= 1e-6.
#        - upstream_hipified: built from the VENDORED UNPATCHED upstream
#          sources, so it is EXPECTED to differ from the CPU reference on
#          negative-depth meshes; it must produce output and stay finite.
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
# 1. Source sanity check.
# ---------------------------------------------------------------------------
log "Checking working tree state"
if ! git -C "${PROJECT_ROOT}" diff --quiet || ! git -C "${PROJECT_ROOT}" diff --cached --quiet; then
    fail "working tree has uncommitted changes; commit them before verifying so the tested source is unambiguous"
fi
echo "HEAD: $(git -C "${PROJECT_ROOT}" log --oneline -1)"
if ! grep -q "atomicCAS" "${PROJECT_ROOT}/src/rasterizer_hip.hip"; then
    fail "src/rasterizer_hip.hip does not contain the atomicCAS-based fix; wrong commit checked out?"
fi

# ---------------------------------------------------------------------------
# 2. Rebuild the image with the fixed kernels (CPU-side compilation only;
#    no GPU is touched until benchctl benchmark starts the container).
#    The Dockerfile has an unused ARG SOURCE_CACHE_BUSTER right before
#    COPY . /opt/custom-rasterizer-rocm; passing a fresh value here invalidates
#    only the source-copy + pip-install/compile layers, while the expensive
#    comfyui-requirements layer above stays cached.  This replaces the old
#    --no-cache build (~10 min) with a ~1 min rebuild.
# ---------------------------------------------------------------------------
log "Rebuilding benchmark image with fixed kernels: ${IMAGE}"
SOURCE_CACHE_BUSTER="$(date +%s)"
docker compose --project-directory "${BENCH_DIR}" --file "${BENCH_DIR}/compose.yaml" build \
    --build-arg SOURCE_CACHE_BUSTER="${SOURCE_CACHE_BUSTER}"
echo "SOURCE_CACHE_BUSTER=${SOURCE_CACHE_BUSTER}"

# ---------------------------------------------------------------------------
# 3. Prove which extension the image will use, then run the full pytest
#    suite on the GPU inside the rebuilt image.
#
#    CRITICAL: copy ONLY tests/ into the container and run pytest with
#    -P (PYTHONSAFEPATH). Copying the unbuilt source tree would let
#    CWD-shadowing pick /tmp/verify_tests/../custom_rasterizer_kernel
#    (no _C*.so there) instead of the wheel installed in the image's
#    site-packages (PyPA flat-layout source shadowing, pypa/cibuildwheel#1534).
# ---------------------------------------------------------------------------
log "Running full pytest suite (incl. HIP<->CPU parity) on the GPU"
docker run --rm \
    --device /dev/kfd --device /dev/dri \
    --group-add video \
    -e HIP_VISIBLE_DEVICES=0 \
    -e ROCR_VISIBLE_DEVICES=0 \
    -e PYTHONSAFEPATH=1 \
    -v "${PROJECT_ROOT}/tests:/verify_tests:ro" \
    "${IMAGE}" \
    bash -c '
        set -euo pipefail
        python3 -m pip install --quiet pytest pygltflib opencv-python-headless
        # Pre-import check from /tmp with -P: resolves custom_rasterizer_kernel
        # exclusively from site-packages (the wheel compiled into this image).
        cd /tmp
        python3 -P -c "import torch; assert torch.cuda.is_available(), \"GPU not visible inside container\"; print(torch.__version__, torch.version.hip)"
        python3 -P - <<PYEOF
import custom_rasterizer_kernel as k
path = k.__file__
print("extension module:", path)
print("compiled _C:", k._C.__file__)
if path.startswith("/verify_tests") or path.startswith("/work"):
    raise SystemExit(
        f"[FAIL] imported a source-tree copy instead of the installed wheel: {path}"
    )
PYEOF
        # -P keeps CWD off sys.path; tests import only installed packages.
        python3 -P -m pytest -v /verify_tests/test_rasterizer.py -p no:cacheprovider
    '
log "pytest suite passed"

# ---------------------------------------------------------------------------
# 4. Tear down any leftover benchmark container, then re-run the GPU
#    benchmark.
#
#    CRITICAL: 'benchctl benchmark' only runs 'docker compose up --detach
#    --wait', which REUSES an already-running container created from an older
#    image.  Without this teardown the benchmark would silently execute the
#    previous (buggy) kernel even though the image was just rebuilt - which
#    is exactly how native_hip previously produced upstream_hipified's hash.
# ---------------------------------------------------------------------------
log "Stopping any stale benchmark container from previous runs"
(
    cd "${BENCH_DIR}"
    docker compose --project-directory "${BENCH_DIR}" --file "${BENCH_DIR}/compose.yaml" down --remove-orphans || true
)

log "Re-running GPU benchmark (this needs the VRAM freed by stopping Qwen)"
(
    cd "${BENCH_DIR}"
    ALLOW_GPU_BENCHMARK=1 ./benchctl benchmark
)

# ---------------------------------------------------------------------------
# 5. Verify the newest results JSON.
# ---------------------------------------------------------------------------
log "Verifying the newest results JSON"
RESULTS_JSON="$(ls -1t "${BENCH_DIR}"/results/comfyui-rasterizer-*.json | head -1)"
echo "Checking: ${RESULTS_JSON}"

python3 - "${RESULTS_JSON}" <<'PYEOF'
import json
import math
import sys

path = sys.argv[1]
doc = json.load(open(path))
summaries = doc["summaries"]
samples = doc["samples"]
failed = False

# Backends built from the PATCHED source must match the CPU reference.
PARITY_BACKENDS = ("native_hip", "pure_pytorch_hip", "compiled_cpu", "pure_pytorch_cpu")
# upstream_hipified is built from the VENDORED UNPATCHED upstream sources
# (benchmarks/baselines/upstream_hipified/vendor_upstream_source, which keep
# the unsigned 64-bit atomicMin z-buffer bug), so on negative-depth meshes it
# is EXPECTED to differ from the CPU reference.  It must still run and stay
# finite - we only require its hashes to be computable, not equal to CPU.
EXPECTED_TO_DIFFER = ("upstream_hipified",)

for backend, summary in summaries.items():
    print(f"\n--- {backend} ---")
    print(f"  parity_pass: {summary['parity_pass']}")
    print(f"  indices_hashes: {summary['indices_hashes']}")
    print(f"  barycentric_max_abs_cpu: {summary['barycentric_max_abs_cpu']:.3e}")

    if backend in EXPECTED_TO_DIFFER:
        hashes = summary.get("indices_hashes") or []
        if not hashes:
            print(f"  [FAIL] {backend} produced no indices hashes; backend did not run")
            failed = True
        for sample in samples[backend]:
            print(
                f"  sample: indices_equal_cpu={sample['indices_equal_cpu']} "
                f"visible_mask_equal_cpu={sample['visible_mask_equal_cpu']} "
                f"bary_max={sample['barycentric_max_abs_cpu']:.3e}"
            )
            if not math.isfinite(sample["barycentric_max_abs_cpu"]):
                print(f"  [FAIL] {backend} produced non-finite barycentric values")
                failed = True
        continue

    if backend not in PARITY_BACKENDS:
        print(f"  [WARN] unknown backend {backend!r}; not checking parity")
        continue

    for sample in samples[backend]:
        print(
            f"  sample: indices_equal_cpu={sample['indices_equal_cpu']} "
            f"visible_mask_equal_cpu={sample['visible_mask_equal_cpu']} "
            f"barycentric_close_cpu={sample['barycentric_close_cpu']} "
            f"bary_max={sample['barycentric_max_abs_cpu']:.3e}"
        )
        if not (sample["indices_equal_cpu"] and sample["parity_pass"]):
            failed = True
    if summary["barycentric_max_abs_cpu"] > 1e-6:
        print(f"  [FAIL] {backend} barycentric_max_abs_cpu > 1e-6")
        failed = True

if failed:
    print("\n[FAIL] parity verification failed; see fields above.")
    sys.exit(1)

print(
    "\n[OK] parity_pass=true, indices_equal_cpu=true, barycentric_max_abs_cpu<=1e-6 "
    "for all patched backends; upstream_hipified ran and stayed finite "
    "(expected to differ from CPU on negative-depth meshes)."
)
PYEOF

log "DONE - the signed atomicMin fix is verified on GPU"