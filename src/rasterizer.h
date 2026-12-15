#ifndef RASTERIZER_H_
#define RASTERIZER_H_

// Modified for custom-rasterizer-rocm: fixed-width z-buffer types and a
// backend-neutral header suitable for native HIP and CUDA compilation.
#include <torch/types.h>
#include <vector>
#include <ATen/ATen.h>
#include <cstdint>

using RasterizerInt64 = std::int64_t;
constexpr RasterizerInt64 MAXINT = 2147483647LL;

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RASTERIZER_HOST_DEVICE __host__ __device__
#else
#define RASTERIZER_HOST_DEVICE
#endif

// The signed-area (edge-function) evaluation must round IDENTICALLY on the
// host and device compilers. GPU compilers contract `a*b - c*d` into a single
// fused operation (FMA), which changes the rounding of the edge test and can
// flip pixels that lie exactly on a triangle edge. The previous `volatile`
// guard was NOT sufficient: the HIP compiler honors the forced float32
// rounding for the two products but still contracts the final subtraction
// into an FMA with one of them (e.g. cross1 = fma(-cross2, 1.0, cross1)),
// so CPU and GPU disagreed by 1 ulp at pixels lying exactly on a shared
// triangle diagonal (2 of 262144 pixels on the 64x64 benchmark mesh, which
// flipped the z-buffer winner and the whole downstream hash).
//
// The fix is to disable FMA contraction on BOTH sides of the build:
//   * host:   setup.py passes -ffp-contract=off (GCC/Clang/ICX)
//   * device: setup.py passes --fmad=false (hipcc/nvcc)
// and the expression below is kept in the plain, unfusable shape
// `p - q` with each product materialized through a volatile temporary so no
// compiler can re-associate it into `fma(p, 1, -q)` form. With contraction
// disabled on both toolchains this evaluates to mulss/mulss/subss on the
// host and v_mul_f32/v_mul_f32/v_sub_f32 on the device: bit-identical
// float32 rounding everywhere.
RASTERIZER_HOST_DEVICE inline float calculateSignedArea2(float* a, float* b, float* c) {
    volatile float cross1 = (c[0] - a[0]) * (b[1] - a[1]);
    volatile float cross2 = (b[0] - a[0]) * (c[1] - a[1]);
    return cross1 - cross2;
}

RASTERIZER_HOST_DEVICE inline void calculateBarycentricCoordinate(float* a, float* b, float* c, float* p,
    float* barycentric)
{
    float beta_tri = calculateSignedArea2(a, p, c);
    float gamma_tri = calculateSignedArea2(a, b, p);
    float area = calculateSignedArea2(a, b, c);
    if (area == 0) {
        barycentric[0] = -1.0;
        barycentric[1] = -1.0;
        barycentric[2] = -1.0;
        return;
    }
    float tri_inv = 1.0 / area;
    float beta = beta_tri * tri_inv;
    float gamma = gamma_tri * tri_inv;
    float alpha = 1.0 - beta - gamma;
    barycentric[0] = alpha;
    barycentric[1] = beta;
    barycentric[2] = gamma;
}

RASTERIZER_HOST_DEVICE inline bool isBarycentricCoordInBounds(float* barycentricCoord) {
    return barycentricCoord[0] >= 0.0 && barycentricCoord[0] <= 1.0 &&
           barycentricCoord[1] >= 0.0 && barycentricCoord[1] <= 1.0 &&
           barycentricCoord[2] >= 0.0 && barycentricCoord[2] <= 1.0;
}

std::vector<torch::Tensor> rasterize_image_gpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);

std::vector<std::vector<torch::Tensor>> build_hierarchy(std::vector<torch::Tensor> view_layer_positions, std::vector<torch::Tensor> view_layer_normals, int num_level, int resolution);

std::vector<std::vector<torch::Tensor>> build_hierarchy_with_feat(
    std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals,
    std::vector<torch::Tensor> view_layer_feats,
    int num_level, int resolution);

#undef RASTERIZER_HOST_DEVICE

#endif
