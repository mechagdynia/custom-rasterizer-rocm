#!/usr/bin/env bash
# Build a custom-rasterizer-rocm wheel for one or more ROCm GPU
# architectures. Run this from inside an environment that already has a
# ROCm-enabled PyTorch installed (e.g. an official rocm/pytorch container).
#
# Usage:
#   scripts/build_wheel.sh [OUTPUT_DIR] [--arch gfx1100 gfx1200 gfx1201 ...]
#
# Environment:
#   PYTORCH_ROCM_ARCH  Target architectures (space separated). Defaults to
#                      "gfx1100 gfx1200 gfx1201" (RDNA3 / RDNA4 family).
#
# Notes:
#   * Wheels embed the GPU ISA of the requested architectures; build one
#     wheel per (PyTorch/ROCm version, arch set) combination you ship.
#   * If your ROCm install only ships runtime libraries (no unversioned
#     .so dev symlinks), setup.py automatically adds the TheRock modular
#     SDK lib directories; no extra LDFLAGS are needed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTPUT_DIR="${PROJECT_ROOT}/dist"
ARCHES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                ARCHES+=("$1")
                shift
            done
            continue
            ;;
        --arch=*)
            IFS=' ' read -r -a _tmp <<< "${1#--arch=}"
            ARCHES+=("${_tmp[@]}")
            shift
            continue
            ;;
        *)
            OUTPUT_DIR="$1"
            shift
            ;;
    esac
done

if [[ ${#ARCHES[@]} -eq 0 ]]; then
    ARCHES=(gfx1100 gfx1200 gfx1201)
fi

export PYTORCH_ROCM_ARCH="$(
    IFS=';'
    echo "${ARCHES[*]}"
)"

echo "==> Building custom-rasterizer-rocm for: ${PYTORCH_ROCM_ARCH}"
python3 -c "import torch; print(f'==> torch {torch.__version__} (HIP {torch.version.hip})')"

rm -rf "${PROJECT_ROOT}/build"
mkdir -p "${OUTPUT_DIR}"

cd "${PROJECT_ROOT}"
python3 -m pip wheel --no-build-isolation --no-deps . --wheel-dir "${OUTPUT_DIR}"

echo "==> Wheel written to: ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"