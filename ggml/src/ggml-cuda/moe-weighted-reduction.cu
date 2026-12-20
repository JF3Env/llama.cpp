#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

#include <cstdint>

template <int K_EXPERTS, bool HAS_SCALE, bool HAS_ADD>
static __global__ void moe_weighted_reduction_f32_vec4(const float4 * __restrict__ experts,
                                                       const float4 * __restrict__ experts_add,
                                                       const float * __restrict__ expert_scale,
                                                       const float * __restrict__ weights,
                                                       float4 * __restrict__ dst,
                                                       const int64_t n_embd4,
                                                       const int     n_expert_used) {
    const int64_t col4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }
    const int64_t  token     = blockIdx.y;
    const int      n_exp     = K_EXPERTS > 0 ? K_EXPERTS : n_expert_used;
    const uint64_t first_row = (uint64_t) token * (uint32_t) n_exp;
    const uint64_t base_off  = first_row * (uint64_t) n_embd4 + col4;
    const float4 * base      = experts + base_off;
    const float4 * base_b    = HAS_ADD ? (experts_add + base_off) : nullptr;

    const float w0 = __ldg(weights + first_row);
    float4 x0 = base[0];
    if constexpr (HAS_ADD) {
        const float4 b0 = base_b[0];
        x0.x += b0.x;
        x0.y += b0.y;
        x0.z += b0.z;
        x0.w += b0.w;
    }
    float4 sum;
    if constexpr (HAS_SCALE) {
        const float s0 = __ldg(expert_scale + first_row);
        sum.x = (x0.x * s0) * w0;
        sum.y = (x0.y * s0) * w0;
        sum.z = (x0.z * s0) * w0;
        sum.w = (x0.w * s0) * w0;
    } else {
        sum.x = x0.x * w0;
        sum.y = x0.y * w0;
        sum.z = x0.z * w0;
        sum.w = x0.w * w0;
    }

    if constexpr (K_EXPERTS > 0) {
#pragma unroll
        for (int expert = 1; expert < K_EXPERTS; ++expert) {
            const float  w = __ldg(weights + first_row + expert);
            const int64_t off = (int64_t) expert * n_embd4;
            float4 x = base[off];
            if constexpr (HAS_ADD) {
                const float4 b = base_b[off];
                x.x += b.x;
                x.y += b.y;
                x.z += b.z;
                x.w += b.w;
            }
            if constexpr (HAS_SCALE) {
                const float s = __ldg(expert_scale + first_row + expert);
                sum.x += (x.x * s) * w;
                sum.y += (x.y * s) * w;
                sum.z += (x.z * s) * w;
                sum.w += (x.w * s) * w;
            } else {
                sum.x += x.x * w;
                sum.y += x.y * w;
                sum.z += x.z * w;
                sum.w += x.w * w;
            }
        }
    } else {
        for (int expert = 1; expert < n_expert_used; ++expert) {
            const float  w = __ldg(weights + first_row + expert);
            const int64_t off = (int64_t) expert * n_embd4;
            float4 x = base[off];
            if constexpr (HAS_ADD) {
                const float4 b = base_b[off];
                x.x += b.x;
                x.y += b.y;
                x.z += b.z;
                x.w += b.w;
            }
            if constexpr (HAS_SCALE) {
                const float s = __ldg(expert_scale + first_row + expert);
                sum.x += (x.x * s) * w;
                sum.y += (x.y * s) * w;
                sum.z += (x.z * s) * w;
                sum.w += (x.w * s) * w;
            } else {
                sum.x += x.x * w;
                sum.y += x.y * w;
                sum.z += x.z * w;
                sum.w += x.w * w;
            }
        }
    }

    dst[token * n_embd4 + col4] = sum;
}

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32. experts_add is F32 only.
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const T *     __restrict__ experts_add,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    first_val   = ggml_cuda_cast<float>(experts[first_row * n_embd + col]) + (experts_add != nullptr ? ggml_cuda_cast<float>(experts_add[first_row * n_embd + col]) : 0.0f);
    float          sum         = (first_val * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    val   = ggml_cuda_cast<float>(experts[row * n_embd + col]) + (experts_add != nullptr ? ggml_cuda_cast<float>(experts_add[row * n_embd + col]) : 0.0f);
        sum += (val * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <bool HAS_SCALE, bool HAS_ADD>
static void dispatch_moe_weighted_reduction_vec4(const float4 * experts,
                                                 const float4 * experts_add,
                                                 const float *  expert_scale,
                                                 const float *  weights,
                                                 float4 *       dst,
                                                 int64_t        n_embd4,
                                                 int64_t        n_tokens,
                                                 int            n_expert_used,
                                                 cudaStream_t   stream) {
    const int  threads = (n_tokens < 8) ? 64 : 128;
    const dim3 blocks((unsigned int) ((n_embd4 + threads - 1) / threads), (unsigned int) n_tokens, 1);
    switch (n_expert_used) {
        case 2:
            moe_weighted_reduction_f32_vec4<2, HAS_SCALE, HAS_ADD><<<blocks, threads, 0, stream>>>(
                experts, experts_add, expert_scale, weights, dst, n_embd4, 2);
            break;
        case 4:
            moe_weighted_reduction_f32_vec4<4, HAS_SCALE, HAS_ADD><<<blocks, threads, 0, stream>>>(
                experts, experts_add, expert_scale, weights, dst, n_embd4, 4);
            break;
        case 6:
            moe_weighted_reduction_f32_vec4<6, HAS_SCALE, HAS_ADD><<<blocks, threads, 0, stream>>>(
                experts, experts_add, expert_scale, weights, dst, n_embd4, 6);
            break;
        case 8:
            moe_weighted_reduction_f32_vec4<8, HAS_SCALE, HAS_ADD><<<blocks, threads, 0, stream>>>(
                experts, experts_add, expert_scale, weights, dst, n_embd4, 8);
            break;
        default:
            moe_weighted_reduction_f32_vec4<0, HAS_SCALE, HAS_ADD><<<blocks, threads, 0, stream>>>(
                experts, experts_add, expert_scale, weights, dst, n_embd4, n_expert_used);
            break;
    }
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const T *     experts_add,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    const bool can_vec4 = std::is_same_v<T, float> && (n_embd % 4 == 0) &&
                          (n_tokens <= 65535) &&
                          ((((uintptr_t) experts | (uintptr_t) experts_add | (uintptr_t) dst) & 15) == 0);
    if (can_vec4) {
        const int64_t n_embd4 = n_embd >> 2;
        if (experts_add != nullptr) {
            if (expert_scale != nullptr) {
                dispatch_moe_weighted_reduction_vec4<true, true>(
                    (const float4 *) experts, (const float4 *) experts_add, expert_scale, weights, (float4 *) dst,
                    n_embd4, n_tokens, n_expert_used, stream);
            } else {
                dispatch_moe_weighted_reduction_vec4<false, true>(
                    (const float4 *) experts, (const float4 *) experts_add, nullptr, weights, (float4 *) dst,
                    n_embd4, n_tokens, n_expert_used, stream);
            }
        } else if (expert_scale != nullptr) {
            dispatch_moe_weighted_reduction_vec4<true, false>(
                (const float4 *) experts, nullptr, expert_scale, weights, (float4 *) dst,
                n_embd4, n_tokens, n_expert_used, stream);
        } else {
            dispatch_moe_weighted_reduction_vec4<false, false>(
                (const float4 *) experts, nullptr, nullptr, weights, (float4 *) dst,
                n_embd4, n_tokens, n_expert_used, stream);
        }
        return;
    }

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, experts_add, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         experts_add,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(experts_add == nullptr || (experts->type == GGML_TYPE_F32 && experts_add->type == GGML_TYPE_F32 && ggml_is_contiguous(experts_add) && ggml_are_same_shape(experts, experts_add)));
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, (const nv_bfloat16 *) nullptr, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, experts_add ? (const float *) experts_add->data : nullptr, expert_scale_d,
                                      (const float *) weights->data, (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
