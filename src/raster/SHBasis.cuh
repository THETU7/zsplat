#pragma once

namespace zsplat::cuda_detail {
constexpr float kShC0 = 0.28209479177387814F;
constexpr float kShC1 = 0.4886025119029199F;

// Real SH basis for a unit direction, one value per coefficient slot in the
// PLY exchange order (degree-major, 16 slots for degree 3). The degree-2/3
// constant arrays are function-local constexpr: nvcc cannot address
// namespace-scope constexpr arrays from device code.
__device__ inline void sh_basis(
    float x, float y, float z, float* basis, float3* grad = nullptr) {
    constexpr float c2[5] = {1.0925484305920792F,
                             -1.0925484305920792F,
                             0.31539156525252005F,
                             -1.0925484305920792F,
                             0.5462742152960396F};
    constexpr float c3[7] = {-0.5900435899266435F,
                             2.89061144264055F,
                             -0.4570457994644658F,
                             0.3731763325901154F,
                             -0.4570457994644658F,
                             1.445305721320277F,
                             -0.5900435899266435F};
    basis[0] = kShC0;
    basis[1] = -kShC1 * y;
    basis[2] = kShC1 * z;
    basis[3] = -kShC1 * x;
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float yz = y * z;
    const float xz = x * z;
    basis[4] = c2[0] * xy;
    basis[5] = c2[1] * yz;
    basis[6] = c2[2] * (2.0F * zz - xx - yy);
    basis[7] = c2[3] * xz;
    basis[8] = c2[4] * (xx - yy);
    // Preserve the rasterizer's fused cubic terms when this function is
    // compiled in AdamCUDA.cu, where implicit contraction is disabled.
    basis[9] = c3[0] * y * __fmaf_rn(3.0F, xx, -yy);
    basis[10] = c3[1] * xy * z;
    basis[11] = c3[2] * y * (4.0F * zz - xx - yy);
    basis[12] =
        c3[3] * z * __fmaf_rn(-3.0F, yy, __fmaf_rn(-3.0F, xx, 2.0F * zz));
    basis[13] = c3[4] * x * (4.0F * zz - xx - yy);
    basis[14] = c3[5] * z * (xx - yy);
    basis[15] = c3[6] * x * __fmaf_rn(-3.0F, yy, xx);
    if (grad == nullptr) {
        return;
    }
    grad[1] = make_float3(0, -kShC1, 0);
    grad[2] = make_float3(0, 0, kShC1);
    grad[3] = make_float3(-kShC1, 0, 0);
    grad[4] = make_float3(c2[0] * y, c2[0] * x, 0);
    grad[5] = make_float3(0, c2[1] * z, c2[1] * y);
    grad[6] = make_float3(-2 * c2[2] * x, -2 * c2[2] * y, 4 * c2[2] * z);
    grad[7] = make_float3(c2[3] * z, 0, c2[3] * x);
    grad[8] = make_float3(2 * c2[4] * x, -2 * c2[4] * y, 0);
    grad[9] = make_float3(6 * c3[0] * xy, 3 * c3[0] * (xx - yy), 0);
    grad[10] = make_float3(c3[1] * yz, c3[1] * xz, c3[1] * xy);
    grad[11] = make_float3(
        -2 * c3[2] * xy, c3[2] * (4 * zz - xx - 3 * yy), 8 * c3[2] * yz);
    grad[12] = make_float3(
        -6 * c3[3] * xz, -6 * c3[3] * yz, 3 * c3[3] * (2 * zz - xx - yy));
    // The original derivative rounds 3*xx before the subtraction.
    grad[13] = make_float3(c3[4] * (4 * zz - __fmul_rn(3.F, xx) - yy),
                           -2 * c3[4] * xy,
                           8 * c3[4] * xz);
    grad[14] = make_float3(2 * c3[5] * xz, -2 * c3[5] * yz, c3[5] * (xx - yy));
    grad[15] = make_float3(3 * c3[6] * (xx - yy), -6 * c3[6] * xy, 0);
}

}  // namespace zsplat::cuda_detail
