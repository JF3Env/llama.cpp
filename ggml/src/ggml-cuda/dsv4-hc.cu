#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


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

template <bool gated, typename T, bool write_q8_1 = false>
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
        block_q8_1 * q8_1_dst = nullptr) {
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
            } else {
                wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
            }
            sum += xv * wv;
        }

        const float out = scale * sum;
        dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(out);
        if constexpr (write_q8_1) {
            ggml_cuda_store_q8_1_warp32(q8_1_dst, it * (n_embd / QK8_1) + (i0 >> 5), threadIdx.x & 31, out);
        }
    }
}

template <bool gated, bool write_q8_1 = false>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float * x,
        const float * weights,
        float * dst,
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
        block_q8_1 * q8_1_dst = nullptr) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float4 * x4   = (const float4 *) x;
    float4       * dst4 = (float4 *) dst;
    const float4 * w4   = (const float4 *) weights;

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int64_t x_base = it * sx2_4 + i4;
        if constexpr (gated) {
            const int64_t w_base = it * sw2 + i4;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float4 xv = x4[x_base + ih * sx1_4];
                const float4 gv = w4[w_base + ih * sw1];
                sum.x += xv.x / (1.0f + expf(-gv.x));
                sum.y += xv.y / (1.0f + expf(-gv.y));
                sum.z += xv.z / (1.0f + expf(-gv.z));
                sum.w += xv.w / (1.0f + expf(-gv.w));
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

        const float4 out4 = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
        dst4[it * sd1_4 + i4] = out4;
        if constexpr (write_q8_1) {
            ggml_cuda_store_q8_1_vec4(q8_1_dst, it * (n_embd4 / 8) + (i4 >> 3), threadIdx.x & 7, out4);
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
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_dst = nullptr) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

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

    if constexpr (std::is_same_v<T, float>) {
        GGML_ASSERT(q8_1_dst == nullptr || (n_embd % MATRIX_ROW_PADDING == 0 && sd0 == 1 && (n_tokens == 1 || sd1 == n_embd)));
        const bool can_vec4 = (n_tokens >= 8) && (n_embd % 4 == 0) && sx0 == 1 && sd0 == 1 &&
            ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0) &&
            (sx1 % 4 == 0) && (sx2 % 4 == 0) && (sd1 % 4 == 0) &&
            (!gated || (sw0 == 1 && ((uintptr_t) weights->data % 16 == 0) && (sw1 % 4 == 0) && (sw2 % 4 == 0)));
        if (can_vec4) {
            const int64_t n_embd4 = n_embd / 4;
            const int block_size = 256;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            if (q8_1_dst != nullptr) {
                auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, true> : dsv4_hc_pre_f32_vec4<false, true>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd4, hc, n_tokens,
                        sx1 / 4, sx2 / 4,
                        sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                        sd1 / 4, scale, (block_q8_1 *) q8_1_dst);
            } else {
                auto kernel = gated ? dsv4_hc_pre_f32_vec4<true, false> : dsv4_hc_pre_f32_vec4<false, false>;
                ggml_cuda_kernel_launch(kernel, launch_params,
                        (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                        n_embd4, hc, n_tokens,
                        sx1 / 4, sx2 / 4,
                        sw0, gated ? sw1 / 4 : sw1, gated ? sw2 / 4 : sw2,
                        sd1 / 4, scale, nullptr);
            }
            return;
        }
    }

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if constexpr (std::is_same_v<T, float>) {
        if (q8_1_dst != nullptr) {
            auto kernel = gated ? dsv4_hc_pre<true, float, true> : dsv4_hc_pre<false, float, true>;
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd, hc, n_tokens,
                    sx0, sx1, sx2,
                    sw0, sw1, sw2,
                    sd0, sd1,
                    scale, (block_q8_1 *) q8_1_dst);
            return;
        }
    }
    auto kernel = gated ? dsv4_hc_pre<true, T, false> : dsv4_hc_pre<false, T, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1, sx2,
            sw0, sw1, sw2,
            sd0, sd1,
            scale, nullptr);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8_1_dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, q8_1_dst);
            break;
        case GGML_TYPE_BF16:
            GGML_ASSERT(q8_1_dst == nullptr);
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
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
