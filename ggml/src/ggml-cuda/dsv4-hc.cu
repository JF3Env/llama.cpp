#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "q8_1-few-store.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T, int q8_mode = 0>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        block_q8_1 * q8_1_dst = nullptr,
        int4 *       few_d4   = nullptr,
        int4 *       few_ds4  = nullptr) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
            float wv;
            if constexpr (gated) {
                wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
            } else if constexpr (affine) {
                const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
                wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
            } else {
                wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
            }
            sum += xv * wv;
        }

        const float out = scale * sum;
        dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(out);
        if constexpr (q8_mode == 1) {
            ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd / QK8_1) + (i0 >> 5), threadIdx.x & 31, out);
        } else if constexpr (q8_mode == 2) {
            if (q8_1_dst != nullptr) {
                ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd / QK8_1) + (i0 >> 5), threadIdx.x & 31, out);
            }
            if (few_d4 != nullptr || few_ds4 != nullptr) {
                ggml_cuda_store_mmq_few_warp32(
                    few_d4, few_ds4, i0, it, 0, n_embd >> 8, (n_tokens + GGML_CUDA_Q8_1_FEW_NCOLS - 1) >> 3, n_tokens, out);
            }
        } else if constexpr (q8_mode == 3) {
            if (q8_1_dst != nullptr) {
                ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd / QK8_1) + (i0 >> 5), threadIdx.x & 31, out);
            }
            if (few_d4 != nullptr || few_ds4 != nullptr) {
                ggml_cuda_store_mmq_warp32(few_d4, few_ds4, i0, it, 0, n_embd >> 7, n_tokens, out);
            }
        }
    }
}

template <bool gated, int q8_mode = 0, int HC = 0>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd1_4,
        float   scale,
        block_q8_1 * __restrict__ q8_1_dst = nullptr,
        int4 * __restrict__       few_d4   = nullptr,
        int4 * __restrict__       few_ds4  = nullptr) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float4 * __restrict__ x4   = (const float4 *) x;
    float4       * __restrict__ dst4 = (float4 *) dst;
    const float4 * __restrict__ w4   = (const float4 *) weights;

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int64_t x_base = it * sx2_4 + i4;
        if constexpr (gated) {
            const int64_t w_base = it * sw2 + i4;
            if constexpr (HC > 0) {
                float4 xv[HC];
                float4 gv[HC];
#pragma unroll
                for (int ih = 0; ih < HC; ++ih) {
                    xv[ih] = x4[x_base + ih * sx1_4];
                    gv[ih] = w4[w_base + ih * sw1];
                }
#pragma unroll
                for (int ih = 0; ih < HC; ++ih) {
                    sum.x += xv[ih].x / (1.0f + expf(-gv[ih].x));
                    sum.y += xv[ih].y / (1.0f + expf(-gv[ih].y));
                    sum.z += xv[ih].z / (1.0f + expf(-gv[ih].z));
                    sum.w += xv[ih].w / (1.0f + expf(-gv[ih].w));
                }
            } else {
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float4 xv = x4[x_base + ih * sx1_4];
                    const float4 gv = w4[w_base + ih * sw1];
                    sum.x += xv.x / (1.0f + expf(-gv.x));
                    sum.y += xv.y / (1.0f + expf(-gv.y));
                    sum.z += xv.z / (1.0f + expf(-gv.z));
                    sum.w += xv.w / (1.0f + expf(-gv.w));
                }
            }
        } else {
            if constexpr (HC > 0) {
#pragma unroll
                for (int ih = 0; ih < HC; ++ih) {
                    const float4 xv = x4[x_base + ih * sx1_4];
                    const float  wv = weights[ih * sw0 + it * sw1];
                    sum.x = fmaf(xv.x, wv, sum.x);
                    sum.y = fmaf(xv.y, wv, sum.y);
                    sum.z = fmaf(xv.z, wv, sum.z);
                    sum.w = fmaf(xv.w, wv, sum.w);
                }
            } else {
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float4 xv = x4[x_base + ih * sx1_4];
                    const float  wv = weights[ih * sw0 + it * sw1];
                    sum.x = fmaf(xv.x, wv, sum.x);
                    sum.y = fmaf(xv.y, wv, sum.y);
                    sum.z = fmaf(xv.z, wv, sum.z);
                    sum.w = fmaf(xv.w, wv, sum.w);
                }
            }
        }

        const float4 out4 = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
        dst4[it * sd1_4 + i4] = out4;
        if constexpr (q8_mode == 1) {
            ggml_cuda_store_q8_1_vec4(q8_1_dst, it * (n_embd4 >> 3) + (i4 >> 3), threadIdx.x & 7, out4);
        } else if constexpr (q8_mode == 2) {
            if (q8_1_dst != nullptr) {
                ggml_cuda_store_q8_1_vec4(q8_1_dst, it * (n_embd4 >> 3) + (i4 >> 3), threadIdx.x & 7, out4);
            }
            if (few_d4 != nullptr || few_ds4 != nullptr) {
                ggml_cuda_store_mmq_few_vec4(
                    few_d4, few_ds4, i4, it, 0, n_embd4 >> 6, (n_tokens + GGML_CUDA_Q8_1_FEW_NCOLS - 1) >> 3, n_tokens, out4);
            }
        } else if constexpr (q8_mode == 3) {
            if (q8_1_dst != nullptr) {
                ggml_cuda_store_q8_1_vec4(q8_1_dst, it * (n_embd4 >> 3) + (i4 >> 3), threadIdx.x & 7, out4);
            }
            if (few_d4 != nullptr || few_ds4 != nullptr) {
                ggml_cuda_store_mmq_vec4(few_d4, few_ds4, i4, it, 0, n_embd4 >> 5, n_tokens, out4);
            }
        }
    }
}

template <bool gated, int q8_mode>
static __global__ void dsv4_hc_pre_f32_hc4_scalar(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        int64_t n_embd,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd1,
        float   scale,
        block_q8_1 * __restrict__ q8_1_dst,
        int4 * __restrict__       few_d4,
        int4 * __restrict__       few_ds4) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t it = blockIdx.y;
    const int64_t x_base = it * sx2 + i0;
    float sum = 0.0f;
    if constexpr (gated) {
        const int64_t w_base = it * sw2 + i0;
        const float x0 = x[x_base + 0 * sx1];
        const float x1 = x[x_base + 1 * sx1];
        const float x2 = x[x_base + 2 * sx1];
        const float x3 = x[x_base + 3 * sx1];
        const float g0 = weights[w_base + 0 * sw1];
        const float g1 = weights[w_base + 1 * sw1];
        const float g2 = weights[w_base + 2 * sw1];
        const float g3 = weights[w_base + 3 * sw1];
        const float w0 = 1.0f / (1.0f + expf(-g0));
        const float w1 = 1.0f / (1.0f + expf(-g1));
        const float w2 = 1.0f / (1.0f + expf(-g2));
        const float w3 = 1.0f / (1.0f + expf(-g3));
        sum = fmaf(x0, w0, sum);
        sum = fmaf(x1, w1, sum);
        sum = fmaf(x2, w2, sum);
        sum = fmaf(x3, w3, sum);
    } else {
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            sum = fmaf(x[x_base + ih * sx1], weights[ih * sw0 + it * sw1], sum);
        }
    }
    const float out = scale * sum;
    dst[it * sd1 + i0] = out;
    if constexpr (q8_mode == 1) {
        ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + (i0 >> 5), threadIdx.x & 31, out);
    } else if constexpr (q8_mode == 2) {
        if (q8_1_dst != nullptr) {
            ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + (i0 >> 5), threadIdx.x & 31, out);
        }
        if (few_d4 != nullptr || few_ds4 != nullptr) {
            ggml_cuda_store_mmq_few_warp32(
                few_d4, few_ds4, i0, it, 0, n_embd >> 8, (n_tokens + GGML_CUDA_Q8_1_FEW_NCOLS - 1) >> 3, n_tokens, out);
        }
    } else if constexpr (q8_mode == 3) {
        if (q8_1_dst != nullptr) {
            ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + (i0 >> 5), threadIdx.x & 31, out);
        }
        if (few_d4 != nullptr || few_ds4 != nullptr) {
            ggml_cuda_store_mmq_warp32(few_d4, few_ds4, i0, it, 0, n_embd >> 7, n_tokens, out);
        }
    }
}

// Q4_K x Q8_1 partial dot of one lane, identical to mmvq_load_q8_1_for_q45_K + mmvq_vec_dot_q45_K_u (mmvq.cu)
// so that the fused gate matches the unfused MUL_MAT bit for bit.
static __device__ __forceinline__ void dsv4_hc_q4k_load_y(
        const block_q8_1 * __restrict__ bq8_1, const int iqs,
        int (&u)[2 * QR4_K], int (&sumu)[QR4_K], float (&d8)[QR4_K]) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_off     = (iqs / 2) % 4;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + q8_off;
        u[2*i + 0] = q8[0];
        u[2*i + 1] = q8[4];
        sumu[i] = ggml_cuda_dp4a(0x01010101, u[2*i + 1], ggml_cuda_dp4a(0x01010101, u[2*i + 0], 0));
    }
}

static __device__ __forceinline__ float dsv4_hc_q4k_dot(
        const block_q4_K * __restrict__ bq4_K, const int (&u)[2 * QR4_K], const int (&sumu)[QR4_K],
        const float (&d8)[QR4_K], const int iqs) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q_off      = (iqs / 2) % 4;
    const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * q_off);
    const int v0 = q4[0];
    const int v1 = q4[4];
    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i  = (v0 >> (4 * i)) & 0x0F0F0F0F;
        const int v1i  = (v1 >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i + 1], ggml_cuda_dp4a(v0i, u[2*i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (sumu[i] * m[i]);
    }
    const float2 dm4f = __half22float2(bq4_K->dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// Q6_K x Q8_1 partial dot of one lane, matching vec_dot_q6_K_q8_1 (vecdotq.cuh) bit for bit.
static __device__ __forceinline__ void dsv4_hc_q6k_load_y(
        const block_q8_1 * __restrict__ bq8_1, const int iqs,
        int (&u)[2 * QR6_K], int (&sumu)[QR6_K], float (&d8)[QR6_K]) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int q8_off     = iqs % QI8_1;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + 2 * i;
        d8[i]        = __low2float(bq8i->ds);
        u[2 * i + 0] = get_int_b4(bq8i->qs, q8_off + 0);
        u[2 * i + 1] = get_int_b4(bq8i->qs, q8_off + 1);
        sumu[i]      = ggml_cuda_dp4a(0xE0E0E0E0, u[2 * i + 1], ggml_cuda_dp4a(0xE0E0E0E0, u[2 * i + 0], 0));
    }
}

static __device__ __forceinline__ float dsv4_hc_q6k_dot(
        const block_q6_K * __restrict__ bq6_K, const int (&u)[2 * QR6_K], const int (&sumu)[QR6_K],
        const float (&d8)[QR6_K], const int iqs) {
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_off       = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
    const int vl0          = get_int_b2(bq6_K->ql, iqs + 0);
    const int vl1          = get_int_b2(bq6_K->ql, iqs + 1);
    const int vh0          = get_int_b2(bq6_K->qh, qh_off + 0) >> vh_shift;
    const int vh1          = get_int_b2(bq6_K->qh, qh_off + 1) >> vh_shift;
    const int8_t * scales  = bq6_K->scales + scale_offset;

    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int vil0 = (vl0 >> (4 * i)) & 0x0F0F0F0F;
        const int vih0 = ((vh0 >> (4 * i)) << 4) & 0x30303030;
        const int vil1 = (vl1 >> (4 * i)) & 0x0F0F0F0F;
        const int vih1 = ((vh1 >> (4 * i)) << 4) & 0x30303030;
        int sumi = sumu[i];
        sumi = ggml_cuda_dp4a(vil0 | vih0, u[2 * i + 0], sumi);
        sumi = ggml_cuda_dp4a(vil1 | vih1, u[2 * i + 1], sumi);
        sumf += d8[i] * (sumi * (int) scales[4 * i]);
    }
    return __half2float(bq6_K->d) * sumf;
}

// Fused [SCALE -> [VIEW] -> SILU ->] MUL_MAT(w_up [QK_K, DSV4_HC*n_embd] Q4_K/Q6_K, lo) -> DSV4_HC_PRE(gated, hc = 4) (+ Q8_1).
// lo_mode: 0 = pre-quantized lo_q8 in global memory, 1 = inline scale+silu->SMEM Q8_1, 2 = same + write scale_dst from blockIdx.x == 0.
template <ggml_type wtype, int q8_mode, int nw, int lo_mode = 0>
__launch_bounds__(nw*WARP_SIZE, 1)
static __global__ void dsv4_hc_pre_k256_fused(
        const void * __restrict__ w_void,
        const block_q8_1 * __restrict__ lo_q8,
        const int64_t lo_stride,
        const float * __restrict__ x,
        float * __restrict__ dst,
        const int     n_embd,
        const int     n_tokens,
        const int64_t sx1,
        const int64_t sx2,
        const int64_t sd1,
        const float   scale,
        block_q8_1 * __restrict__ q8_1_dst,
        int4 * __restrict__       few_d4,
        int4 * __restrict__       few_ds4,
        const float * __restrict__ lo_raw = nullptr,
        float * __restrict__       scale_dst = nullptr,
        const float   scale_lo = 1.0f,
        const float   bias_lo  = 0.0f,
        const int     ne_scale = 0) {
    static_assert(wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q6_K, "unsupported weight type");
    static_assert(lo_mode == 0 || nw >= QK_K / QK8_1, "need at least QK_K/QK8_1 warps for inline Q8_1");
    static_assert(lo_mode != 2 || nw > QK_K / QK8_1, "need an extra warp to write scale_dst tail");
    __shared__ float s_out[32];
    __shared__ block_q8_1 s_lo[lo_mode != 0 ? (QK_K / QK8_1) : 1];

    constexpr int vdr       = 2;           // VDR_Q4_K / VDR_Q6_K
    constexpr int k_threads = QI4_K / vdr; // 16 (identical for Q4_K and Q6_K)
    constexpr int n_per_grp = 32 / (nw * (WARP_SIZE / k_threads));
    static_assert(n_per_grp >= 1 && n_per_grp * nw * (WARP_SIZE / k_threads) == 32, "one Q8_1 block per CTA");

    const int lane   = threadIdx.x;
    const int lane16 = lane % k_threads;
    const int grp    = threadIdx.y * (WARP_SIZE / k_threads) + lane / k_threads;
    const int it     = blockIdx.y;
    const int iqs    = vdr * lane16;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    int   u[2 * QR4_K];
    int   sumu[QR4_K];
    float d8[QR4_K];
    if constexpr (lo_mode != 0) {
        const int wy = threadIdx.y;
        const float * lo_in = lo_raw + (int64_t) it * ne_scale;
        if (wy < QK_K / QK8_1) {
            const int idx = wy * WARP_SIZE + lane;
            const float s = scale_lo * lo_in[idx] + bias_lo;
            if constexpr (lo_mode == 2) {
                if (blockIdx.x == 0) {
                    scale_dst[(int64_t) it * ne_scale + idx] = s;
                }
            }
            const float v = ggml_cuda_op_silu_single(s);
            float amax = fabsf(v);
            amax = warp_reduce_max<QK8_1>(amax);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
            s_lo[wy].qs[lane] = q;
            if (lane == 0) {
                s_lo[wy].ds = make_half2(d, 0.0f);
            }
        } else if constexpr (lo_mode == 2) {
            if (blockIdx.x == 0) {
                const int tid = wy * WARP_SIZE + lane;
                for (int idx = tid; idx < ne_scale; idx += (nw - QK_K / QK8_1) * WARP_SIZE) {
                    scale_dst[(int64_t) it * ne_scale + idx] = scale_lo * lo_in[idx] + bias_lo;
                }
            }
        }
        __syncthreads();
        if constexpr (wtype == GGML_TYPE_Q4_K) {
            dsv4_hc_q4k_load_y(s_lo, iqs, u, sumu, d8);
        } else {
            dsv4_hc_q6k_load_y(s_lo, iqs, u, sumu, d8);
        }
    } else {
        if constexpr (wtype == GGML_TYPE_Q4_K) {
            dsv4_hc_q4k_load_y(lo_q8 + it * lo_stride, iqs, u, sumu, d8);
        } else {
            dsv4_hc_q6k_load_y(lo_q8 + it * lo_stride, iqs, u, sumu, d8);
        }
    }

    float g[n_per_grp][DSV4_HC];
#pragma unroll
    for (int e = 0; e < n_per_grp; ++e) {
        const int i0 = blockIdx.x * 32 + grp * n_per_grp + e;
#pragma unroll
        for (int c = 0; c < DSV4_HC; ++c) {
            const int64_t row = (int64_t) c * n_embd + i0;
            if constexpr (wtype == GGML_TYPE_Q4_K) {
                g[e][c] = dsv4_hc_q4k_dot((const block_q4_K *) w_void + row, u, sumu, d8, iqs);
            } else {
                g[e][c] = dsv4_hc_q6k_dot((const block_q6_K *) w_void + row, u, sumu, d8, iqs);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < n_per_grp; ++e) {
#pragma unroll
        for (int c = 0; c < DSV4_HC; ++c) {
            g[e][c] = warp_reduce_sum<k_threads, true>(g[e][c]);
        }
    }

    if (lane16 == 0) {
#pragma unroll
        for (int e = 0; e < n_per_grp; ++e) {
            const int     elem   = grp * n_per_grp + e;
            const int     i0     = blockIdx.x * 32 + elem;
            const int64_t x_base = it * sx2 + i0;
            const float x0 = x[x_base + 0 * sx1];
            const float x1 = x[x_base + 1 * sx1];
            const float x2 = x[x_base + 2 * sx1];
            const float x3 = x[x_base + 3 * sx1];
            const float w0 = 1.0f / (1.0f + expf(-g[e][0]));
            const float w1 = 1.0f / (1.0f + expf(-g[e][1]));
            const float w2 = 1.0f / (1.0f + expf(-g[e][2]));
            const float w3 = 1.0f / (1.0f + expf(-g[e][3]));
            float sum = 0.0f;
            sum = fmaf(x0, w0, sum);
            sum = fmaf(x1, w1, sum);
            sum = fmaf(x2, w2, sum);
            sum = fmaf(x3, w3, sum);
            const float out = scale * sum;
            dst[it * sd1 + i0] = out;
            s_out[elem] = out;
        }
    }

    if constexpr (q8_mode != 0) {
        __syncthreads();
        if (threadIdx.y == 0) {
            const float v  = s_out[lane];
            const int   iq = blockIdx.x * 32 + lane;
            if constexpr (q8_mode == 1) {
                ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + blockIdx.x, lane, v);
            } else if constexpr (q8_mode == 2) {
                if (q8_1_dst != nullptr) {
                    ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + blockIdx.x, lane, v);
                }
                if (few_d4 != nullptr || few_ds4 != nullptr) {
                    ggml_cuda_store_mmq_few_warp32(
                        few_d4, few_ds4, iq, it, 0, n_embd >> 8, (n_tokens + GGML_CUDA_Q8_1_FEW_NCOLS - 1) >> 3, n_tokens, v);
                }
            } else {
                if (q8_1_dst != nullptr) {
                    ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd >> 5) + blockIdx.x, lane, v);
                }
                if (few_d4 != nullptr || few_ds4 != nullptr) {
                    ggml_cuda_store_mmq_warp32(few_d4, few_ds4, iq, it, 0, n_embd >> 7, n_tokens, v);
                }
            }
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]);
        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }

            float sum = xv * p;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
                }
            } else {
                sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
        }
    }
}

template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32_vec4(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s_post[16];

    ggml_cuda_pdl_sync();

    const float4 * x4   = (const float4 *) x;
    const float4 * res4 = (const float4 *) residual;
    float4       * dst4 = (float4 *) dst;

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        if (hc <= 16) {
            if (threadIdx.x < (unsigned int) hc) {
                float p = post[threadIdx.x * sp0 + it * sp1];
                if constexpr (gated) {
                    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
                }
                s_post[threadIdx.x] = p;
            }
            __syncthreads();
        }

        if (i4 < n_embd4) {
            const float4 xv = x4[it * sx1_4 + i4];
            const int64_t r_base = it * sr2_4 + i4;
            const int64_t d_base = it * sd2_4 + i4;
            for (int64_t idst = 0; idst < hc; ++idst) {
                float p;
                if (hc <= 16) {
                    p = s_post[idst];
                } else {
                    p = post[idst * sp0 + it * sp1];
                    if constexpr (gated) {
                        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
                    }
                }

                float4 out;
                if constexpr (has_comb) {
                    out = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                        const float4 rv = res4[r_base + isrc * sr1_4];
                        const float  cv = comb[idst * sc0 + isrc * sc1 + it * sc2];
                        out.x = fmaf(rv.x, cv, out.x);
                        out.y = fmaf(rv.y, cv, out.y);
                        out.z = fmaf(rv.z, cv, out.z);
                        out.w = fmaf(rv.w, cv, out.w);
                    }
                } else {
                    const float4 rv = res4[r_base + idst * sr1_4];
                    out = make_float4(fmaf(xv.x, p, rv.x), fmaf(xv.y, p, rv.y), fmaf(xv.z, p, rv.z), fmaf(xv.w, p, rv.w));
                }
                dst4[d_base + idst * sd1_4] = out;
            }
        }

        if (hc <= 16 && it + gridDim.y < n_tokens) {
            __syncthreads();
        }
    }
}

// Low-token parallel-stream vec4 path: assigns (n_embd/4, hc, n_tokens) across all SMs with zero barriers.
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32_vec4_par(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float4 * x4   = (const float4 *) x;
    const float4 * res4 = (const float4 *) residual;
    float4       * dst4 = (float4 *) dst;

    const int64_t idst = blockIdx.y;
    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        float p = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        const float4 xv = x4[it * sx1_4 + i4];
        const int64_t r_base = it * sr2_4 + i4;
        float4 out;
        if constexpr (has_comb) {
            out = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float4 rv = res4[r_base + isrc * sr1_4];
                const float  cv = comb[idst * sc0 + isrc * sc1 + it * sc2];
                out.x = fmaf(rv.x, cv, out.x);
                out.y = fmaf(rv.y, cv, out.y);
                out.z = fmaf(rv.z, cv, out.z);
                out.w = fmaf(rv.w, cv, out.w);
            }
        } else {
            const float4 rv = res4[r_base + idst * sr1_4];
            out = make_float4(fmaf(xv.x, p, rv.x), fmaf(xv.y, p, rv.y), fmaf(xv.z, p, rv.z), fmaf(xv.w, p, rv.w));
        }
        dst4[it * sd2_4 + idst * sd1_4 + i4] = out;
    }
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ih = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ih >= hc) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float sc = scale_in[0];
    const float bs = base[ih];
    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float v = x[ih + it*sx1] * sc + bs;
        dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
    }
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = hc <= 32 ? 32 : 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((hc + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1_targets = {},
        const ggml_tensor * weights_scale = nullptr) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int64_t sx0 = nbx0 / sizeof(T);
    const int64_t sx1 = nbx1 / sizeof(T);
    const int64_t sx2 = nbx2 / sizeof(T);
    const int64_t sw0 = nbw0 / sizeof(T);
    const int64_t sw1 = nbw1 / sizeof(T);
    const int64_t sw2 = nbw2 / sizeof(T);
    const int64_t sd0 = nbd0 / sizeof(T);
    const int64_t sd1 = nbd1 / sizeof(T);

    GGML_ASSERT(!(gated && affine));

    if constexpr (std::is_same_v<T, float>) {
        GGML_ASSERT(q8_1_targets.mmvq == nullptr || (n_embd % QK8_1 == 0 && sd0 == 1 && (n_tokens == 1 || sd1 == n_embd)));
        GGML_ASSERT(!q8_1_targets.has_few() || (n_embd % QK_K == 0 && sd0 == 1 && (n_tokens == 1 || sd1 == n_embd)));
        GGML_ASSERT(!q8_1_targets.has_mmq() || (n_embd % MATRIX_ROW_PADDING == 0 && sd0 == 1 && (n_tokens == 1 || sd1 == n_embd)));
        // Low-token (n_tokens < 8) HC==4 fast path: block_size=64 launches 32 CTAs/token (1 full wave on
        // mid-SM GPUs vs 8 CTAs with bs=256), with unrolled HC=4 loads and REG:20 (eliminating 16x runtime loop bloat).
        if (!affine && n_tokens < 8 && hc == DSV4_HC && sx0 == 1 && sd0 == 1 && (!gated || sw0 == 1)) {
            const int block_size = 64;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            if (q8_1_targets.has_mmq()) {
                auto kernel = gated ? dsv4_hc_pre_f32_hc4_scalar<true, 3> : dsv4_hc_pre_f32_hc4_scalar<false, 3>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd, n_tokens, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                        (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4);
            } else if (q8_1_targets.has_few()) {
                auto kernel = gated ? dsv4_hc_pre_f32_hc4_scalar<true, 2> : dsv4_hc_pre_f32_hc4_scalar<false, 2>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd, n_tokens, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                        (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4);
            } else if (q8_1_targets.mmvq != nullptr) {
                auto kernel = gated ? dsv4_hc_pre_f32_hc4_scalar<true, 1> : dsv4_hc_pre_f32_hc4_scalar<false, 1>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd, n_tokens, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                        (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr);
            } else {
                auto kernel = gated ? dsv4_hc_pre_f32_hc4_scalar<true, 0> : dsv4_hc_pre_f32_hc4_scalar<false, 0>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd, n_tokens, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                        nullptr, nullptr, nullptr);
            }
            return;
        }
        const bool can_vec4 = !affine && (n_tokens >= 8) && (n_embd % 4 == 0) && sx0 == 1 && sd0 == 1 &&
            ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0) &&
            (sx1 % 4 == 0) && (sx2 % 4 == 0) && (sd1 % 4 == 0) &&
            (!gated || (sw0 == 1 && ((uintptr_t) weights->data % 16 == 0) && (sw1 % 4 == 0) && (sw2 % 4 == 0)));
        if (can_vec4) {
            const int64_t n_embd4 = n_embd / 4;
            const int block_size = 256;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            if (hc == DSV4_HC) {
                if (q8_1_targets.has_mmq()) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 3, DSV4_HC> : dsv4_hc_pre_f32_vec4<false, 3, DSV4_HC>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4);
                } else if (q8_1_targets.has_few()) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 2, DSV4_HC> : dsv4_hc_pre_f32_vec4<false, 2, DSV4_HC>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4);
                } else if (q8_1_targets.mmvq != nullptr) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 1, DSV4_HC> : dsv4_hc_pre_f32_vec4<false, 1, DSV4_HC>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr);
                } else {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 0, DSV4_HC> : dsv4_hc_pre_f32_vec4<false, 0, DSV4_HC>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, nullptr, nullptr, nullptr);
                }
            } else {
                if (q8_1_targets.has_mmq()) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 3, 0> : dsv4_hc_pre_f32_vec4<false, 3, 0>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4);
                } else if (q8_1_targets.has_few()) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 2, 0> : dsv4_hc_pre_f32_vec4<false, 2, 0>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4);
                } else if (q8_1_targets.mmvq != nullptr) {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 1, 0> : dsv4_hc_pre_f32_vec4<false, 1, 0>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr);
                } else {
                    auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, 0, 0> : dsv4_hc_pre_f32_vec4<false, 0, 0>;
                    ggml_cuda_kernel_launch(kernel, launch_params,
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            n_embd4, hc, n_tokens,
                            sx1 / 4, sx2 / 4,
                            sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                            sd1 / 4, scale, nullptr, nullptr, nullptr);
                }
            }
            return;
        }
    }

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    const float * w_scale_in  = affine ? (const float *) mul->src[1]->data : nullptr;
    const float * w_base      = affine ? (const float *) add->src[1]->data : nullptr;
    const float   w_scale_out = affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f;
    const float   w_bias_out  = affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f;

    // the kernel for the weights (gated, affine or plain) and the Q8_1 outputs
    auto pick = [&](auto q8_mode) {
        constexpr int qm = decltype(q8_mode)::value;
        return gated ? dsv4_hc_pre<true, false, T, qm> : (affine ? dsv4_hc_pre<false, true, T, qm> : dsv4_hc_pre<false, false, T, qm>);
    };

    if constexpr (std::is_same_v<T, float>) {
        if (q8_1_targets.has_mmq()) {
            ggml_cuda_kernel_launch(pick(std::integral_constant<int, 3>{}), launch_params,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd, hc, n_tokens,
                    sx0, sx1, sx2,
                    sw0, sw1, sw2,
                    sd0, sd1,
                    scale, w_scale_in, w_base, w_scale_out, w_bias_out,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4);
            return;
        }
        if (q8_1_targets.has_few()) {
            ggml_cuda_kernel_launch(pick(std::integral_constant<int, 2>{}), launch_params,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd, hc, n_tokens,
                    sx0, sx1, sx2,
                    sw0, sw1, sw2,
                    sd0, sd1,
                    scale, w_scale_in, w_base, w_scale_out, w_bias_out,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4);
            return;
        }
        if (q8_1_targets.mmvq != nullptr) {
            ggml_cuda_kernel_launch(pick(std::integral_constant<int, 1>{}), launch_params,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd, hc, n_tokens,
                    sx0, sx1, sx2,
                    sw0, sw1, sw2,
                    sd0, sd1,
                    scale, w_scale_in, w_base, w_scale_out, w_bias_out,
                    (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr);
            return;
        }
    }
    auto kernel = pick(std::integral_constant<int, 0>{});
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1, sx2,
            sw0, sw1, sw2,
            sd0, sd1,
            scale, w_scale_in, w_base, w_scale_out, w_bias_out, nullptr, nullptr, nullptr);
}

void ggml_cuda_op_dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1_targets,
        const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, q8_1_targets, weights_scale);
            break;
        case GGML_TYPE_BF16:
            GGML_ASSERT(!q8_1_targets.any());
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale, void * q8_1_dst) {
    ggml_cuda_q8_1_targets targets = {};
    targets.mmvq = q8_1_dst;
    ggml_cuda_op_dsv4_hc_pre_q8_1(ctx, dst, targets, weights_scale);
}

// Only for a single token: the kernel reads the w_up rows once per token, so from 2 tokens on the batched MMVQ/MMQ
// MUL_MAT + DSV4_HC_PRE pair is faster (nt=2: 5.63 vs 5.3 us, nt=8: 14.4 vs 10.8 us per site on an RTX 4070).
bool ggml_cuda_dsv4_hc_pre_q4k_fused_supported(const ggml_tensor * mm, const ggml_tensor * hc_pre) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = hc_pre->src[0];
    if (mm->op != GGML_OP_MUL_MAT || hc_pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(hc_pre, 1) == 0) {
        return false;
    }
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || w->ne[0] != QK_K || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        return false;
    }
    if (lo->type != GGML_TYPE_F32 || lo->ne[0] != QK_K || lo->ne[2] != 1 || lo->ne[3] != 1 || lo->nb[0] != sizeof(float)) {
        return false;
    }
    if (mm->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];
    if (x->ne[1] != DSV4_HC || x->ne[3] != 1 || x->nb[0] != sizeof(float) || n_embd % 32 != 0 ||
            n_tokens != 1 || lo->ne[1] != n_tokens || w->ne[1] != DSV4_HC * n_embd) {
        return false;
    }
    if (hc_pre->ne[0] != n_embd || hc_pre->nb[0] != sizeof(float) || (n_tokens > 1 && hc_pre->nb[1] != n_embd * sizeof(float))) {
        return false;
    }
    return true;
}

void ggml_cuda_op_dsv4_hc_pre_q4k_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * hc_pre,
        const ggml_cuda_q8_1_targets & q8_1_targets, ggml_tensor * scale_node, bool write_scale_dst) {
    GGML_ASSERT(ggml_cuda_dsv4_hc_pre_q4k_fused_supported(mm, hc_pre));
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = hc_pre->src[0];
    cudaStream_t stream = ctx.stream();

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];

    ggml_cuda_pool_alloc<char> lo_pool(ctx.pool());
    const block_q8_1 * lod      = nullptr;
    int64_t            los      = 0;
    const float *      lo_raw   = nullptr;
    float *            scale_d  = nullptr;
    float              scale_lo = 1.0f;
    float              bias_lo  = 0.0f;
    int                ne_scale = 0;

    if (scale_node != nullptr) {
        const ggml_tensor * scale_src = scale_node->src[0];
        GGML_ASSERT(scale_src != nullptr && scale_src->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(scale_src) && ggml_is_contiguous(scale_node));
        GGML_ASSERT(scale_node->ne[0] >= QK_K && ggml_nrows(scale_node) == n_tokens);
        memcpy(&scale_lo, (const float *) scale_node->op_params + 0, sizeof(float));
        memcpy(&bias_lo,  (const float *) scale_node->op_params + 1, sizeof(float));
        lo_raw   = (const float *) scale_src->data;
        scale_d  = write_scale_dst ? (float *) scale_node->data : nullptr;
        ne_scale = (int) scale_node->ne[0];
    } else {
        // Q8_1 of lo exactly as ggml_cuda_mul_mat_vec_q obtains it (the producer usually left it in the cache).
        const int64_t ne10        = lo->ne[0];
        const int64_t ne11        = lo->ne[1];
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const size_t  nbytes_lo   = ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
        size_t nbytes_key = 0;
        const ggml_cuda_q8_1_cache::key_t key = ggml_cuda_q8_1_cache::make_mmvq_key(lo, nbytes_key);
        GGML_ASSERT(nbytes_key == nbytes_lo);
        bool hit = false;
        void * lo_q8 = ctx.q8_1_cache.lookup_or_acquire(ggml_cuda_q8_1_cache::SLOT_MMVQ, ctx.device, lo, key, nbytes_lo, hit);
        if (lo_q8 == nullptr) {
            lo_pool.alloc(nbytes_lo);
            lo_q8 = lo_pool.get();
        }
        if (!hit) {
            const int64_t s11 = lo->nb[1] / sizeof(float);
            quantize_row_q8_1_cuda(lo->data, lo->type, lo_q8, ne10, s11, s11 * ne11, s11 * ne11, ne10_padded, ne11, 1, 1, stream);
        }
        lod = (const block_q8_1 *) lo_q8;
        los = ne10_padded / QK8_1;
    }

    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sx2 = x->nb[2] / sizeof(float);
    const int64_t sd1 = hc_pre->nb[1] / sizeof(float);
    const float scale = ggml_get_op_params_f32(hc_pre, 0);

    const dim3 grid_dims((unsigned int) (n_embd / 32), (unsigned int) n_tokens, 1);
    constexpr int nw = 16; // 16 warps: one Q8_1 block per CTA, 1 element per half-warp (8 warps: 4.53 us vs 4.30 us)
    const dim3 block_dims(WARP_SIZE, nw, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    const void *  wd = w->data;
    const float * xd = (const float *) x->data;
    float *       dd = (float *) hc_pre->data;

    auto dispatch_q8 = [&](auto wt_tag, auto lo_tag) {
        constexpr ggml_type WT = decltype(wt_tag)::value;
        constexpr int       LM = decltype(lo_tag)::value;
        if (q8_1_targets.has_mmq()) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_k256_fused<WT, 3, nw, LM>, lp, wd, lod, los, xd, dd, (int) n_embd, (int) n_tokens,
                sx1, sx2, sd1, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4,
                lo_raw, scale_d, scale_lo, bias_lo, ne_scale);
        } else if (q8_1_targets.has_few()) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_k256_fused<WT, 2, nw, LM>, lp, wd, lod, los, xd, dd, (int) n_embd, (int) n_tokens,
                sx1, sx2, sd1, scale, (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4,
                lo_raw, scale_d, scale_lo, bias_lo, ne_scale);
        } else if (q8_1_targets.mmvq != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_k256_fused<WT, 1, nw, LM>, lp, wd, lod, los, xd, dd, (int) n_embd, (int) n_tokens,
                sx1, sx2, sd1, scale, (block_q8_1 *) q8_1_targets.mmvq, (int4 *) nullptr, (int4 *) nullptr,
                lo_raw, scale_d, scale_lo, bias_lo, ne_scale);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_pre_k256_fused<WT, 0, nw, LM>, lp, wd, lod, los, xd, dd, (int) n_embd, (int) n_tokens,
                sx1, sx2, sd1, scale, (block_q8_1 *) nullptr, (int4 *) nullptr, (int4 *) nullptr,
                lo_raw, scale_d, scale_lo, bias_lo, ne_scale);
        }
    };

    auto dispatch_lo = [&](auto wt_tag) {
        if (scale_node != nullptr) {
            if (write_scale_dst) {
                dispatch_q8(wt_tag, std::integral_constant<int, 2>{});
            } else {
                dispatch_q8(wt_tag, std::integral_constant<int, 1>{});
            }
        } else {
            dispatch_q8(wt_tag, std::integral_constant<int, 0>{});
        }
    };

    if (w->type == GGML_TYPE_Q4_K) {
        dispatch_lo(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    } else {
        dispatch_lo(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t sx0 = nbx0 / sizeof(T);
    const int64_t sx1 = nbx1 / sizeof(T);
    const int64_t sr0 = nbr0 / sizeof(T);
    const int64_t sr1 = nbr1 / sizeof(T);
    const int64_t sr2 = nbr2 / sizeof(T);
    const int64_t sp0 = nbp0 / sizeof(T);
    const int64_t sp1 = nbp1 / sizeof(T);
    const int64_t sc0 = nbc0 / sizeof(T);
    const int64_t sc1 = nbc1 / sizeof(T);
    const int64_t sc2 = nbc2 / sizeof(T);
    const int64_t sd0 = nbd0 / sizeof(T);
    const int64_t sd1 = nbd1 / sizeof(T);
    const int64_t sd2 = nbd2 / sizeof(T);

    if constexpr (std::is_same_v<T, float>) {
        const bool can_vec4 = (n_embd % 4 == 0) && sx0 == 1 && sr0 == 1 && sd0 == 1 &&
            ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) residual->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0) &&
            (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) && (sd1 % 4 == 0) && (sd2 % 4 == 0);
        if (can_vec4) {
            const int64_t n_embd4 = n_embd / 4;
            if (n_tokens < 8 && hc <= 65535) {
                const int block_size = 32;
                const dim3 block_dims(block_size, 1, 1);
                const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) hc, (unsigned int) std::min<int64_t>(n_tokens, 65535));
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
                auto kernel = comb ? (gated ? dsv4_hc_post_f32_vec4_par<true,  true> : dsv4_hc_post_f32_vec4_par<true,  false>)
                                   : (gated ? dsv4_hc_post_f32_vec4_par<false, true> : dsv4_hc_post_f32_vec4_par<false, false>);
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) residual->data,
                        (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                        n_embd4, hc, n_tokens,
                        sx1 / 4, sr1 / 4, sr2 / 4,
                        sp0, sp1,
                        sc0, sc1, sc2,
                        sd1 / 4, sd2 / 4,
                        gate_in, gate_out);
                return;
            }
            const int block_size = 256;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            auto kernel = comb ? (gated ? dsv4_hc_post_f32_vec4<true,  true> : dsv4_hc_post_f32_vec4<true,  false>)
                               : (gated ? dsv4_hc_post_f32_vec4<false, true> : dsv4_hc_post_f32_vec4<false, false>);
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                    n_embd4, hc, n_tokens,
                    sx1 / 4, sr1 / 4, sr2 / 4,
                    sp0, sp1,
                    sc0, sc1, sc2,
                    sd1 / 4, sd2 / 4,
                    gate_in, gate_out);
            return;
        }
    }

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(hc, 65535), (unsigned int) std::min<int64_t>(n_tokens, 65535));
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1,
            sr0, sr1, sr2,
            sp0, sp1,
            sc0, sc1, sc2,
            sd0, sd1, sd2,
            gate_in, gate_out);
}

template <int block_size, bool gated, int q8_mode, int shexp_mode = 0>
static __global__ void dsv4_hc_post_rms_norm_mul_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ norm_w,
        float * __restrict__ hc_dst,
        float * __restrict__ norm_dst,
        block_q8_1 * __restrict__ q8_1_dst,
        int4 * __restrict__ few_d4,
        int4 * __restrict__ few_ds4,
        int few_collapse,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sw1_4,
        int64_t sd1_4,
        int64_t sd2_4,
        int64_t snd1_4,
        int64_t snd2_4,
        float gate_scale_in,
        float gate_scale_out,
        float eps,
        const float * __restrict__ shexp = nullptr,
        const float * __restrict__ gate_w = nullptr,
        const float * __restrict__ gate_x = nullptr) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x;
    const int64_t idst = blockIdx.x;

    __shared__ float s_sum[block_size / WARP_SIZE];
    __shared__ float s_dot[shexp_mode == 2 ? (block_size / WARP_SIZE) : 1];

    ggml_cuda_pdl_sync();

    const float4 * x4      = (const float4 *) x;
    const float4 * res4    = (const float4 *) residual;
    const float4 * nw4     = (const float4 *) norm_w;
    float4       * hc_dst4 = (float4 *) hc_dst;
    float4       * nd_dst4 = (float4 *) norm_dst;

    const float4 mw = (tid < n_embd4) ? nw4[idst * sw1_4 + tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] const float4 wg = (shexp_mode == 2 && tid < n_embd4)
        ? ((const float4 *) gate_w)[tid]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float inv_n_embd = 1.0f / (float) (n_embd4 * 4);

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        [[maybe_unused]] float g_shexp = 0.0f;
        if constexpr (shexp_mode == 2) {
            float dot_part = 0.0f;
            if (tid < n_embd4) {
                const float4 xi = ((const float4 *) gate_x)[it * n_embd4 + tid];
                dot_part = fmaf(wg.x, xi.x, fmaf(wg.y, xi.y, fmaf(wg.z, xi.z, wg.w * xi.w)));
            }
            const float dot = block_reduce<block_reduce_method::SUM, block_size>(dot_part, s_dot);
            g_shexp = 1.0f / (1.0f + expf(-dot));
        } else if constexpr (shexp_mode == 1) {
            g_shexp = 1.0f / (1.0f + expf(-gate_w[it]));
        }

        float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  ss  = 0.0f;
        if (tid < n_embd4) {
            float p = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }
            float4 xv = x4[it * sx1_4 + tid];
            if constexpr (shexp_mode != 0) {
                const float4 sv = ((const float4 *) shexp)[it * n_embd4 + tid];
                xv = make_float4(xv.x + sv.x * g_shexp, xv.y + sv.y * g_shexp, xv.z + sv.z * g_shexp, xv.w + sv.w * g_shexp);
            }
            const float4 rv = res4[it * sr2_4 + idst * sr1_4 + tid];
            out = make_float4(fmaf(xv.x, p, rv.x), fmaf(xv.y, p, rv.y), fmaf(xv.z, p, rv.z), fmaf(xv.w, p, rv.w));
            hc_dst4[it * sd2_4 + idst * sd1_4 + tid] = out;
            ss = out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w;
        }

        const float sum_sq = block_reduce<block_reduce_method::SUM, block_size>(ss, s_sum);
        const float scale  = rsqrtf(sum_sq * inv_n_embd + eps);

        if (tid < n_embd4) {
            float4 r = make_float4(scale * out.x, scale * out.y, scale * out.z, scale * out.w);
            r.x *= mw.x;
            r.y *= mw.y;
            r.z *= mw.z;
            r.w *= mw.w;
            nd_dst4[it * snd2_4 + idst * snd1_4 + tid] = r;
            if constexpr (q8_mode == 1) {
                ggml_cuda_store_q8_1_vec4(q8_1_dst, (it * hc + idst) * (n_embd4 >> 3) + (tid >> 3), tid & 7, r);
            } else if constexpr (q8_mode == 2) {
                if (q8_1_dst != nullptr) {
                    ggml_cuda_store_q8_1_vec4(q8_1_dst, (it * hc + idst) * (n_embd4 >> 3) + (tid >> 3), tid & 7, r);
                }
                if (few_d4 != nullptr || few_ds4 != nullptr) {
                    const int few_col4   = few_collapse ? (int) (idst * n_embd4 + tid) : tid;
                    const int few_row    = few_collapse ? (int) it : (int) idst;
                    const int few_ch     = few_collapse ? 0 : (int) it;
                    const int few_ne11   = few_collapse ? (int) n_tokens : (int) hc;
                    const int few_nunits = few_collapse ? (int) ((hc * n_embd4) >> 6) : (int) (n_embd4 >> 6);
                    const int few_ncg    = (few_ne11 + GGML_CUDA_Q8_1_FEW_NCOLS - 1) / GGML_CUDA_Q8_1_FEW_NCOLS;
                    ggml_cuda_store_mmq_few_vec4(
                        few_d4, few_ds4, few_col4, few_row, few_ch, few_nunits, few_ncg, few_ne11, r);
                }
            } else if constexpr (q8_mode == 3) {
                if (q8_1_dst != nullptr) {
                    ggml_cuda_store_q8_1_vec4(q8_1_dst, (it * hc + idst) * (n_embd4 >> 3) + (tid >> 3), tid & 7, r);
                }
                if (few_d4 != nullptr || few_ds4 != nullptr) {
                    const int mmq_col4    = few_collapse ? (int) (idst * n_embd4 + tid) : tid;
                    const int mmq_row     = few_collapse ? (int) it : (int) idst;
                    const int mmq_ch      = few_collapse ? 0 : (int) it;
                    const int mmq_ne11    = few_collapse ? (int) n_tokens : (int) hc;
                    const int mmq_nkblock = few_collapse ? (int) ((hc * n_embd4) >> 5) : (int) (n_embd4 >> 5);
                    ggml_cuda_store_mmq_vec4(few_d4, few_ds4, mmq_col4, mmq_row, mmq_ch, mmq_nkblock, mmq_ne11, r);
                }
            }
        }

        if (it + gridDim.y < n_tokens) {
            __syncthreads();
        }
    }
}

template <int BS, bool G, int Q8M, int SHEXP = 0>
static void launch_dsv4_hc_post_rms_norm_mul(
        cudaStream_t stream, const dim3 grid_dims,
        const float * x, const float * res, const float * post, const float * nw,
        float * hc_dst, float * norm_dst, block_q8_1 * q8_1_dst,
        int4 * few_d4, int4 * few_ds4, int few_collapse,
        int64_t n_embd4, int64_t hc, int64_t n_tokens,
        int64_t sx1_4, int64_t sr1_4, int64_t sr2_4,
        int64_t sp0, int64_t sp1, int64_t sw1_4,
        int64_t sd1_4, int64_t sd2_4, int64_t snd1_4, int64_t snd2_4,
        float gate_in, float gate_out, float eps,
        const float * shexp = nullptr, const float * gate_w = nullptr, const float * gate_x = nullptr) {
    const dim3 block_dims(BS, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32_vec4<BS, G, Q8M, SHEXP>, lp,
            x, res, post, nw, hc_dst, norm_dst, q8_1_dst, few_d4, few_ds4, few_collapse,
            n_embd4, hc, n_tokens, sx1_4, sr1_4, sr2_4, sp0, sp1, sw1_4,
            sd1_4, sd2_4, snd1_4, snd2_4, gate_in, gate_out, eps, shexp, gate_w, gate_x);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post_dst, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * norm_dst,
        const ggml_cuda_q8_1_targets & q8_1_targets) {
    const ggml_tensor * x        = hc_post_dst->src[0];
    const ggml_tensor * residual = hc_post_dst->src[1];
    const ggml_tensor * comb     = hc_post_dst->src[3];
    if (comb != nullptr) {
        return false;
    }

    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : hc_post_dst->src[2];

    if (hc_post_dst->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
            post->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 || norm_dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    // For large batches (> 128 tokens, > 13 MiB working set), simultaneous writes to both hc_dst and norm_dst
    // exceed the L2 residency window where the two-pass unfused path keeps hc_dst hot in L2 for rms_norm.
    if (n_embd % 4 != 0 || n_embd / 4 > 1024 || hc <= 0 || hc > 65535 || n_tokens <= 0 || n_tokens > 128) {
        return false;
    }
    if (!ggml_are_same_shape(hc_post_dst, norm_dst) ||
            norm_w->ne[0] != n_embd || (norm_w->ne[1] != 1 && norm_w->ne[1] != hc) ||
            norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }

    const int64_t sx0  = x->nb[0] / sizeof(float);
    const int64_t sx1  = x->nb[1] / sizeof(float);
    const int64_t sr0  = residual->nb[0] / sizeof(float);
    const int64_t sr1  = residual->nb[1] / sizeof(float);
    const int64_t sr2  = residual->nb[2] / sizeof(float);
    const int64_t sp0  = post->nb[0] / sizeof(float);
    const int64_t sp1  = post->nb[1] / sizeof(float);
    const int64_t sw0  = norm_w->nb[0] / sizeof(float);
    const int64_t sw1  = (norm_w->ne[1] > 1) ? (int64_t) (norm_w->nb[1] / sizeof(float)) : 0;
    const int64_t sd0  = hc_post_dst->nb[0] / sizeof(float);
    const int64_t sd1  = hc_post_dst->nb[1] / sizeof(float);
    const int64_t sd2  = hc_post_dst->nb[2] / sizeof(float);
    const int64_t snd0 = norm_dst->nb[0] / sizeof(float);
    const int64_t snd1 = norm_dst->nb[1] / sizeof(float);
    const int64_t snd2 = norm_dst->nb[2] / sizeof(float);

    const bool aligned = (sx0 == 1 && sr0 == 1 && sw0 == 1 && sd0 == 1 && snd0 == 1) &&
        ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) residual->data % 16 == 0) &&
        ((uintptr_t) norm_w->data % 16 == 0) && ((uintptr_t) hc_post_dst->data % 16 == 0) &&
        ((uintptr_t) norm_dst->data % 16 == 0) &&
        (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) && (sw1 % 4 == 0) &&
        (sd1 % 4 == 0) && (sd2 % 4 == 0) && (snd1 % 4 == 0) && (snd2 % 4 == 0);
    if (!aligned) {
        return false;
    }

    const int64_t n_embd4 = n_embd / 4;
    if (q8_1_targets.any()) {
        const bool mmvq_ok = q8_1_targets.mmvq == nullptr || (n_embd % QK8_1 == 0 && (n_embd4 % 8 == 0));
        const bool few_ok  = !q8_1_targets.has_few() || (n_embd % QK_K == 0);
        const bool mmq_ok  = !q8_1_targets.has_mmq() || (q8_1_targets.mmq_collapse ? (n_embd % 128 == 0 && (hc * n_embd) % MATRIX_ROW_PADDING == 0) : (n_embd % MATRIX_ROW_PADDING == 0));
        if (!mmvq_ok || !few_ok || !mmq_ok || snd1 != n_embd || snd2 != hc * n_embd) {
            return false;
        }
    }

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    const float eps      = ggml_get_op_params_f32(rms_node, 0);

    const dim3 grid_dims((unsigned int) hc, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);

    if (n_embd4 <= 512) {
        if (q8_1_targets.has_mmq()) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<512, true, 3>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4, (int) q8_1_targets.mmq_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<512, false, 3>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4, (int) q8_1_targets.mmq_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else if (q8_1_targets.has_few()) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<512, true, 2>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4, (int) q8_1_targets.few_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<512, false, 2>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4, (int) q8_1_targets.few_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else if (q8_1_targets.mmvq != nullptr) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<512, true, 1>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<512, false, 1>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<512, true, 0>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data, nullptr, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<512, false, 0>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data, nullptr, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        }
    } else {
        if (q8_1_targets.has_mmq()) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<1024, true, 3>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4, (int) q8_1_targets.mmq_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<1024, false, 3>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4, (int) q8_1_targets.mmq_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else if (q8_1_targets.has_few()) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<1024, true, 2>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4, (int) q8_1_targets.few_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<1024, false, 2>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4, (int) q8_1_targets.few_collapse,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else if (q8_1_targets.mmvq != nullptr) {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<1024, true, 1>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<1024, false, 1>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data,
                    (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        } else {
            if (gated) {
                launch_dsv4_hc_post_rms_norm_mul<1024, true, 0>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data, nullptr, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            } else {
                launch_dsv4_hc_post_rms_norm_mul<1024, false, 0>(ctx.stream(), grid_dims,
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                    (float *) hc_post_dst->data, (float *) norm_dst->data, nullptr, nullptr, nullptr, 0,
                    n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4, gate_in, gate_out, eps);
            }
        }
    }
    return true;
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post_dst, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * norm_dst,
        void * q8_1_dst) {
    ggml_cuda_q8_1_targets targets = {};
    targets.mmvq = q8_1_dst;
    return ggml_cuda_op_dsv4_hc_post_rms_norm_mul_q8_1(ctx, hc_post_dst, gate_scale_in, gate_scale_out, rms_node, norm_w, norm_dst, targets);
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul_shexp_q8_1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * x_in, const ggml_tensor * gate_in,
        const ggml_tensor * shexp, const ggml_tensor * moe_out,
        ggml_tensor * hc_post_dst, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * norm_dst,
        const ggml_cuda_q8_1_targets & q8_1_targets) {
    const ggml_tensor * residual = hc_post_dst->src[1];
    const ggml_tensor * comb     = hc_post_dst->src[3];
    if (comb != nullptr || gate_scale_out == nullptr) {
        return false;
    }

    const int shexp_mode = (w_gate != nullptr && x_in != nullptr && gate_in == nullptr) ? 2 :
                           (gate_in != nullptr && w_gate == nullptr && x_in == nullptr) ? 1 : 0;
    if (shexp_mode == 0) {
        return false;
    }

    const ggml_tensor * post = gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0];
    if (hc_post_dst->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 || shexp->type != GGML_TYPE_F32 ||
            residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
            norm_w->type != GGML_TYPE_F32 || norm_dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = moe_out->ne[0];
    const int64_t n_tokens = moe_out->ne[1];
    const int64_t hc       = residual->ne[1];
    if (n_embd % 4 != 0 || n_embd / 4 > 512 || hc <= 0 || hc > 65535 || n_tokens <= 0 || n_tokens > 128) {
        return false;
    }
    if (!ggml_is_contiguous(shexp) || !ggml_is_contiguous(moe_out) ||
            !ggml_are_same_shape(shexp, moe_out) ||
            !ggml_are_same_shape(hc_post_dst, norm_dst) ||
            norm_w->ne[0] != n_embd || (norm_w->ne[1] != 1 && norm_w->ne[1] != hc) ||
            norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }

    const float * gate_w_ptr = nullptr;
    const float * gate_x_ptr = nullptr;
    if (shexp_mode == 2) {
        if (w_gate->type != GGML_TYPE_F32 || x_in->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w_gate) || !ggml_is_contiguous(x_in) ||
                w_gate->ne[0] != n_embd || w_gate->ne[1] != 1 || w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
                x_in->ne[0] != n_embd || x_in->ne[1] != n_tokens || x_in->ne[2] != 1 || x_in->ne[3] != 1 ||
                ((uintptr_t) w_gate->data % 16 != 0) || ((uintptr_t) x_in->data % 16 != 0)) {
            return false;
        }
        gate_w_ptr = (const float *) w_gate->data;
        gate_x_ptr = (const float *) x_in->data;
    } else {
        if (gate_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_in) ||
                gate_in->ne[0] != 1 || ggml_nrows(gate_in) != n_tokens) {
            return false;
        }
        gate_w_ptr = (const float *) gate_in->data;
    }

    const int64_t sx0  = moe_out->nb[0] / sizeof(float);
    const int64_t sx1  = moe_out->nb[1] / sizeof(float);
    const int64_t sr0  = residual->nb[0] / sizeof(float);
    const int64_t sr1  = residual->nb[1] / sizeof(float);
    const int64_t sr2  = residual->nb[2] / sizeof(float);
    const int64_t sp0  = post->nb[0] / sizeof(float);
    const int64_t sp1  = post->nb[1] / sizeof(float);
    const int64_t sw0  = norm_w->nb[0] / sizeof(float);
    const int64_t sw1  = (norm_w->ne[1] > 1) ? (int64_t) (norm_w->nb[1] / sizeof(float)) : 0;
    const int64_t sd0  = hc_post_dst->nb[0] / sizeof(float);
    const int64_t sd1  = hc_post_dst->nb[1] / sizeof(float);
    const int64_t sd2  = hc_post_dst->nb[2] / sizeof(float);
    const int64_t snd0 = norm_dst->nb[0] / sizeof(float);
    const int64_t snd1 = norm_dst->nb[1] / sizeof(float);
    const int64_t snd2 = norm_dst->nb[2] / sizeof(float);

    const bool aligned = (sx0 == 1 && sr0 == 1 && sw0 == 1 && sd0 == 1 && snd0 == 1) &&
        ((uintptr_t) moe_out->data % 16 == 0) && ((uintptr_t) shexp->data % 16 == 0) &&
        ((uintptr_t) residual->data % 16 == 0) && ((uintptr_t) norm_w->data % 16 == 0) &&
        ((uintptr_t) hc_post_dst->data % 16 == 0) && ((uintptr_t) norm_dst->data % 16 == 0) &&
        (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) && (sw1 % 4 == 0) &&
        (sd1 % 4 == 0) && (sd2 % 4 == 0) && (snd1 % 4 == 0) && (snd2 % 4 == 0);
    if (!aligned) {
        return false;
    }

    const int64_t n_embd4 = n_embd / 4;
    if (q8_1_targets.any()) {
        const bool mmvq_ok = q8_1_targets.mmvq == nullptr || (n_embd % QK8_1 == 0 && (n_embd4 % 8 == 0));
        const bool few_ok  = !q8_1_targets.has_few() || (n_embd % QK_K == 0);
        const bool mmq_ok  = !q8_1_targets.has_mmq() || (q8_1_targets.mmq_collapse ? (n_embd % 128 == 0 && (hc * n_embd) % MATRIX_ROW_PADDING == 0) : (n_embd % MATRIX_ROW_PADDING == 0));
        if (!mmvq_ok || !few_ok || !mmq_ok || snd1 != n_embd || snd2 != hc * n_embd) {
            return false;
        }
    }

    const float gate_in_s = gate_scale_in != nullptr ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out  = ggml_get_op_params_f32(gate_scale_out, 0);
    const float eps       = ggml_get_op_params_f32(rms_node, 0);

    const dim3 grid_dims((unsigned int) hc, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);

    auto dispatch = [&](auto shexp_tag) {
        constexpr int SM = decltype(shexp_tag)::value;
        if (q8_1_targets.has_mmq()) {
            launch_dsv4_hc_post_rms_norm_mul<512, true, 3, SM>(ctx.stream(), grid_dims,
                (const float *) moe_out->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                (float *) hc_post_dst->data, (float *) norm_dst->data,
                (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.mmq_d4, q8_1_targets.mmq_ds4, (int) q8_1_targets.mmq_collapse,
                n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4,
                gate_in_s, gate_out, eps, (const float *) shexp->data, gate_w_ptr, gate_x_ptr);
        } else if (q8_1_targets.has_few()) {
            launch_dsv4_hc_post_rms_norm_mul<512, true, 2, SM>(ctx.stream(), grid_dims,
                (const float *) moe_out->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                (float *) hc_post_dst->data, (float *) norm_dst->data,
                (block_q8_1 *) q8_1_targets.mmvq, q8_1_targets.few_d4, q8_1_targets.few_ds4, (int) q8_1_targets.few_collapse,
                n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4,
                gate_in_s, gate_out, eps, (const float *) shexp->data, gate_w_ptr, gate_x_ptr);
        } else if (q8_1_targets.mmvq != nullptr) {
            launch_dsv4_hc_post_rms_norm_mul<512, true, 1, SM>(ctx.stream(), grid_dims,
                (const float *) moe_out->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                (float *) hc_post_dst->data, (float *) norm_dst->data,
                (block_q8_1 *) q8_1_targets.mmvq, nullptr, nullptr, 0,
                n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4,
                gate_in_s, gate_out, eps, (const float *) shexp->data, gate_w_ptr, gate_x_ptr);
        } else {
            launch_dsv4_hc_post_rms_norm_mul<512, true, 0, SM>(ctx.stream(), grid_dims,
                (const float *) moe_out->data, (const float *) residual->data, (const float *) post->data, (const float *) norm_w->data,
                (float *) hc_post_dst->data, (float *) norm_dst->data, nullptr, nullptr, nullptr, 0,
                n_embd4, hc, n_tokens, sx1 / 4, sr1 / 4, sr2 / 4, sp0, sp1, sw1 / 4, sd1 / 4, sd2 / 4, snd1 / 4, snd2 / 4,
                gate_in_s, gate_out, eps, (const float *) shexp->data, gate_w_ptr, gate_x_ptr);
        }
    };

    if (shexp_mode == 2) {
        dispatch(std::integral_constant<int, 2>{});
    } else {
        dispatch(std::integral_constant<int, 1>{});
    }
    return true;
}
