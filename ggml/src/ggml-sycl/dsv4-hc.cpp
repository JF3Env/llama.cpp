#include "ggml-impl.h"
#include "dsv4-hc.hpp"

#if defined(__INTEL_LLVM_COMPILER)
#    include <sycl/ext/intel/esimd.hpp>
#    include "esimd.hpp"
#endif

#include <cmath>
#include <type_traits>

static constexpr int DSV4_HC = 4;

// tunable: one work-item per (embedding element, token)
static constexpr int dsv4_hc_pre_block_size = 256;

// gated: the weight is a per-element gate [n_embd, hc, n_tokens] passed through a sigmoid.
// otherwise it is one weight per (stream, token).
template <bool gated>
static void dsv4_hc_pre_f32_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd0, int64_t sd1,
        float scale,
        queue_ptr stream) {
    if (sx0 == 1 && (!gated || sw0 == 1) && sd0 == 1 && (n_embd & 3) == 0 &&
        (((uintptr_t) x & 15u) == 0) && (!gated || (((uintptr_t) weights & 15u) == 0)) &&
        (((uintptr_t) dst & 15u) == 0) && (sx1 & 3) == 0 && (sx2 & 3) == 0 &&
        (!gated || ((sw1 & 3) == 0 && (sw2 & 3) == 0)) && (sd1 & 3) == 0) {
        const int64_t n_embd4    = n_embd / 4;
        const int64_t sx1_4      = sx1 / 4;
        const int64_t sx2_4      = sx2 / 4;
        const int64_t sw1_4      = sw1 / 4;
        const int64_t sw2_4      = sw2 / 4;
        const int64_t sd1_4      = sd1 / 4;
        const int64_t num_blocks = (n_embd4 + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;
        const sycl::float4 * x4  = reinterpret_cast<const sycl::float4 *>(x);
        const sycl::float4 * w4  = gated ? reinterpret_cast<const sycl::float4 *>(weights) : nullptr;
        sycl::float4 * dst4      = reinterpret_cast<sycl::float4 *>(dst);

        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, (size_t) (num_blocks * dsv4_hc_pre_block_size)),
                              sycl::range<2>(1, dsv4_hc_pre_block_size)),
            [=](sycl::nd_item<2> item) {
                const int64_t it = (int64_t) item.get_group(0);
                const int64_t i4 = (int64_t) item.get_global_id(1);
                if (i4 >= n_embd4) {
                    return;
                }

                sycl::float4 sum(0.0f, 0.0f, 0.0f, 0.0f);
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const sycl::float4 xv = x4[i4 + ih * sx1_4 + it * sx2_4];
                    if constexpr (gated) {
                        const sycl::float4 gv = w4[i4 + ih * sw1_4 + it * sw2_4];
                        const sycl::float4 wv(
                            1.0f / (1.0f + sycl::native::exp(-gv.x())),
                            1.0f / (1.0f + sycl::native::exp(-gv.y())),
                            1.0f / (1.0f + sycl::native::exp(-gv.z())),
                            1.0f / (1.0f + sycl::native::exp(-gv.w())));
                        sum += xv * wv;
                    } else {
                        sum += xv * weights[ih * sw0 + it * sw1];
                    }
                }
                dst4[i4 + it * sd1_4] = sum * scale;
            });
        return;
    }

    const int64_t num_blocks = (n_embd + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, (size_t) (num_blocks * dsv4_hc_pre_block_size)),
                          sycl::range<2>(1, dsv4_hc_pre_block_size)),
        [=](sycl::nd_item<2> item) {
            const int64_t it = (int64_t) item.get_group(0);
            const int64_t i0 = (int64_t) item.get_global_id(1);
            if (i0 >= n_embd) {
                return;
            }

            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
                float wv;
                if constexpr (gated) {
                    const float gv = weights[i0*sw0 + ih*sw1 + it*sw2];
                    wv = 1.0f / (1.0f + sycl::native::exp(-gv));
                } else {
                    wv = weights[ih*sw0 + it*sw1];
                }
                sum += xv * wv;
            }

            dst[i0*sd0 + it*sd1] = scale * sum;
        });
}

static void dsv4_hc_comb_norm_cols(float * comb, float eps) {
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

static void dsv4_hc_comb_norm_rows(float * comb, float eps) {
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

static void dsv4_hc_comb_f32_sycl(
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
        int32_t n_iter,
        queue_ptr stream) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t block_size = 256;
    const int64_t num_blocks = (n_tokens + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t it = item_ct1.get_global_id(0);

            if (it >= n_tokens) {
                return;
            }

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
        });
}

// tunable: one work-item per (embedding element, stream, token)
static constexpr int dsv4_hc_post_block_size = 256;

static __dpct_inline__ float hc_sigmoid(float x) {
    const float t = sycl::native::exp(-sycl::fabs(x));
    return (x >= 0.0f ? 1.0f : t) / (1.0f + t);
}

// comb == nullptr is identity mixing: each destination stream keeps its own residual
// instead of summing across the streams.
template <bool has_comb, bool gated>
static void dsv4_hc_post_f32_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        float gate_in, float gate_out,
        queue_ptr stream) {
    const int64_t nr = n_embd * hc * n_tokens;
    const int64_t block_size = dsv4_hc_post_block_size;
    const int64_t num_blocks = (nr + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = item.get_global_id(0);
            if (ir >= nr) {
                return;
            }

            const int64_t i0   = ir % n_embd;
            const int64_t idst = (ir / n_embd) % hc;
            const int64_t it   = ir / (n_embd * hc);

            float w = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                w = gate_out * hc_sigmoid(gate_in * w);
            }

            float sum = x[i0 * sx0 + it * sx1] * w;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += residual[i0 * sr0 + isrc * sr1 + it * sr2] * comb[idst * sc0 + isrc * sc1 + it * sc2];
                }
            } else {
                sum += residual[i0 * sr0 + idst * sr1 + it * sr2];
            }

            dst[i0 * sd0 + idst * sd1 + it * sd2] = sum;
        });
}

template <bool has_comb, bool gated>
static void dsv4_hc_post_f32_vec4(
        const sycl::float4 * x4, const sycl::float4 * res4, const float * post, const float * comb, sycl::float4 * dst4,
        int64_t n_embd4, int64_t hc, int64_t n_tokens,
        int64_t sx1_4, int64_t sr1_4, int64_t sr2_4,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd1_4, int64_t sd2_4,
        float gate_in, float gate_out,
        queue_ptr stream) {
    constexpr int block_size = 256;
    const int64_t num_blocks = (n_embd4 + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_tokens, (size_t) hc, (size_t) (num_blocks * block_size)),
                          sycl::range<3>(1, 1, block_size)),
        [=](sycl::nd_item<3> item) {
            const int64_t it   = (int64_t) item.get_group(0);
            const int64_t idst = (int64_t) item.get_group(1);
            const int64_t i4   = (int64_t) item.get_global_id(2);
            if (i4 >= n_embd4) {
                return;
            }

            float w = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                w = gate_out * hc_sigmoid(gate_in * w);
            }

            sycl::float4 sum = x4[i4 + it * sx1_4] * w;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += res4[i4 + isrc * sr1_4 + it * sr2_4] * comb[idst * sc0 + isrc * sc1 + it * sc2];
                }
            } else {
                sum += res4[i4 + idst * sr1_4 + it * sr2_4];
            }

            dst4[i4 + idst * sd1_4 + it * sd2_4] = sum;
        });
}

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    queue_ptr stream = ctx.stream();

    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    }
}

void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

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

    queue_ptr stream = ctx.stream();

    dsv4_hc_comb_f32_sycl(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter, stream);
}

void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                               const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t sx0 = nbx0 / sizeof(float);
    const int64_t sx1 = nbx1 / sizeof(float);
    const int64_t sr0 = nbr0 / sizeof(float);
    const int64_t sr1 = nbr1 / sizeof(float);
    const int64_t sr2 = nbr2 / sizeof(float);
    const int64_t sp0 = nbp0 / sizeof(float);
    const int64_t sp1 = nbp1 / sizeof(float);
    const int64_t sc0 = nbc0 / sizeof(float);
    const int64_t sc1 = nbc1 / sizeof(float);
    const int64_t sc2 = nbc2 / sizeof(float);
    const int64_t sd0 = nbd0 / sizeof(float);
    const int64_t sd1 = nbd1 / sizeof(float);
    const int64_t sd2 = nbd2 / sizeof(float);

    queue_ptr stream = ctx.stream();

    const bool can_vec4 = (n_embd % 4 == 0) && sx0 == 1 && sr0 == 1 && sd0 == 1 &&
        ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) residual->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0) &&
        (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) && (sd1 % 4 == 0) && (sd2 % 4 == 0);

    const auto launch = [&](auto has_comb, auto is_gated) {
        if (can_vec4) {
            dsv4_hc_post_f32_vec4<decltype(has_comb)::value, decltype(is_gated)::value>(
                (const sycl::float4 *) x->data, (const sycl::float4 *) residual->data,
                (const float *) post->data, comb ? (const float *) comb->data : nullptr, (sycl::float4 *) dst->data,
                n_embd / 4, hc, n_tokens,
                sx1 / 4, sr1 / 4, sr2 / 4,
                sp0, sp1, sc0, sc1, sc2, sd1 / 4, sd2 / 4,
                gate_in, gate_out, stream);
            return;
        }
        dsv4_hc_post_f32_sycl<decltype(has_comb)::value, decltype(is_gated)::value>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1, sr0, sr1, sr2, sp0, sp1, sc0, sc1, sc2, sd0, sd1, sd2,
            gate_in, gate_out, stream);
    };

    if (comb) {
        if (gated) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (gated) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
}

enum dsv4_hc_shexp_mode {
    DSV4_HC_SHEXP_NONE = 0,
    DSV4_HC_SHEXP_GATE,
    DSV4_HC_SHEXP_GATE_DOT,
};

template <int block_size, int k_steps, dsv4_hc_shexp_mode shexp_mode, int n_expert_fixed, bool has_moe_scale, bool has_moe_add>
static void dsv4_hc_post_rms_norm_mul_f32_vec4(
        const sycl::float4 * x4,
        const sycl::float4 * res4,
        const float *        post,
        const sycl::float4 * nw4,
        sycl::float4 *       hc_dst4,
        sycl::float4 *       nd_dst4,
        int64_t              n_embd4,
        int64_t              hc,
        int64_t              n_tokens,
        int64_t              sx1_4,
        int64_t              sr1_4,
        int64_t              sr2_4,
        int64_t              sp0,
        int64_t              sp1,
        int64_t              sw1_4,
        int64_t              sd1_4,
        int64_t              sd2_4,
        int64_t              snd1_4,
        int64_t              snd2_4,
        float                gate_scale_out,
        float                eps,
        const sycl::float4 * shexp4,
        const float *        gate_w,
        const sycl::float4 * gate_x4,
        const sycl::float4 * moe_experts4,
        const sycl::float4 * moe_experts_add4,
        const float *        moe_expert_scale,
        const float *        moe_weights,
        int                  moe_n_expert_used,
        queue_ptr            stream) {
    const int64_t y_blocks   = std::min<int64_t>(n_tokens, 65535);
    const float   inv_n_embd = 1.0f / (float) (n_embd4 * 4);
    constexpr bool has_moe   = n_expert_fixed >= 0;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(y_blocks, (size_t) hc * block_size),
                          sycl::range<2>(1, block_size)),
        [=](sycl::nd_item<2> item) {
            const int     tid  = (int) item.get_local_id(1);
            const int64_t idst = (int64_t) item.get_group(1);

            sycl::float4 mw[k_steps];
            sycl::float4 wg[k_steps];
#pragma unroll
            for (int k = 0; k < k_steps; ++k) {
                const int col = tid + k * block_size;
                mw[k] = (col < n_embd4) ? nw4[idst * sw1_4 + col] : sycl::float4(0.0f);
                if constexpr (shexp_mode == DSV4_HC_SHEXP_GATE_DOT) {
                    wg[k] = (col < n_embd4) ? ((const sycl::float4 *) gate_w)[col] : sycl::float4(0.0f);
                } else {
                    wg[k] = sycl::float4(0.0f);
                }
            }

            for (int64_t it = (int64_t) item.get_group(0); it < n_tokens; it += (int64_t) item.get_group_range(0)) {
                float g_shexp = 0.0f;
                if constexpr (shexp_mode == DSV4_HC_SHEXP_GATE_DOT) {
                    float dot_part = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_steps; ++k) {
                        const int col = tid + k * block_size;
                        if (col < n_embd4) {
                            dot_part += sycl::dot(wg[k], gate_x4[it * n_embd4 + col]);
                        }
                    }
                    const float dot = sycl::reduce_over_group(item.get_group(), dot_part, sycl::plus<float>());
                    g_shexp = hc_sigmoid(dot);
                } else if constexpr (shexp_mode == DSV4_HC_SHEXP_GATE) {
                    g_shexp = hc_sigmoid(gate_w[it]);
                }

                const float  p  = gate_scale_out * hc_sigmoid(post[idst * sp0 + it * sp1]);
                sycl::float4 out[k_steps];
                float        ss = 0.0f;
#pragma unroll
                for (int k = 0; k < k_steps; ++k) {
                    const int col = tid + k * block_size;
                    if (col < n_embd4) {
                        sycl::float4 xv(0.0f);
                        if constexpr (has_moe) {
                            const int    n_exp     = n_expert_fixed > 0 ? n_expert_fixed : moe_n_expert_used;
                            const size_t first_row = (size_t) it * (size_t) n_exp;
                            auto load_exp = [&](const size_t row) {
                                sycl::float4 e = moe_experts4[row * n_embd4 + col];
                                if constexpr (has_moe_add) {
                                    e += moe_experts_add4[row * n_embd4 + col];
                                }
                                if constexpr (has_moe_scale) {
                                    e *= moe_expert_scale[row];
                                }
                                return e;
                            };
                            xv = load_exp(first_row) * moe_weights[first_row];
                            if constexpr (n_expert_fixed > 0) {
#pragma unroll
                                for (int expert = 1; expert < n_expert_fixed; ++expert) {
                                    xv += load_exp(first_row + expert) * moe_weights[first_row + expert];
                                }
                            } else {
                                for (int expert = 1; expert < n_exp; ++expert) {
                                    xv += load_exp(first_row + expert) * moe_weights[first_row + expert];
                                }
                            }
                        } else {
                            xv = x4[it * sx1_4 + col];
                        }
                        if constexpr (shexp_mode != DSV4_HC_SHEXP_NONE) {
                            xv += shexp4[it * n_embd4 + col] * g_shexp;
                        }
                        const sycl::float4 rv = res4[it * sr2_4 + idst * sr1_4 + col];
                        out[k] = xv * p + rv;
                        hc_dst4[it * sd2_4 + idst * sd1_4 + col] = out[k];
                        ss += sycl::dot(out[k], out[k]);
                    } else {
                        out[k] = sycl::float4(0.0f);
                    }
                }

                const float sum_sq = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
                const float scale  = sycl::native::rsqrt(sum_sq * inv_n_embd + eps);

#pragma unroll
                for (int k = 0; k < k_steps; ++k) {
                    const int col = tid + k * block_size;
                    if (col < n_embd4) {
                        nd_dst4[it * snd2_4 + idst * snd1_4 + col] = (scale * out[k]) * mw[k];
                    }
                }
            }
        });
}

static const ggml_tensor * hc_post_rms_mul_post(const ggml_sycl_hc_post_rms_mul_args & a) {
    return a.scale->src[0]->src[0];
}

bool ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(int device, const ggml_sycl_hc_post_rms_mul_args & a) {
    const ggml_tensor * x        = a.x;
    const ggml_tensor * residual = a.hc_post->src[1];
    const ggml_tensor * post     = hc_post_rms_mul_post(a);
    const ggml_tensor * norm_w   = a.norm_w;
    const ggml_tensor * hc_dst   = a.hc_post;
    const ggml_tensor * dst      = a.dst;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    const int64_t max_wg   = ggml_sycl_info().max_work_group_sizes[device];
    const int64_t max_n_embd4 = std::min<int64_t>(a.shexp != nullptr ? 512 : 1024, max_wg);
    if (n_embd % 4 != 0 || n_embd / 4 > max_n_embd4 || hc <= 0 || hc > 65535 || n_tokens <= 0 || n_tokens > 128) {
        return false;
    }
    if (post->type != GGML_TYPE_F32) {
        return false;
    }
    for (const ggml_tensor * t : { hc_dst, x, residual, norm_w, dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    if (!ggml_are_same_shape(hc_dst, dst) || norm_w->ne[0] != n_embd || (norm_w->ne[1] != 1 && norm_w->ne[1] != hc) ||
            norm_w->ne[2] != 1 || norm_w->ne[3] != 1 ||
            x->nb[1] % 16 != 0 || residual->nb[1] % 16 != 0 || residual->nb[2] % 16 != 0 || (norm_w->ne[1] > 1 && norm_w->nb[1] % 16 != 0) ||
            hc_dst->nb[1] % 16 != 0 || hc_dst->nb[2] % 16 != 0 || dst->nb[1] % 16 != 0 || dst->nb[2] % 16 != 0) {
        return false;
    }
    const ggml_tensor * moe_exp   = a.moe_experts;
    const ggml_tensor * moe_add   = a.moe_experts_add;
    const ggml_tensor * moe_scale = a.moe_expert_scale;
    const ggml_tensor * moe_w     = a.moe_weights;
    if (moe_exp != nullptr) {
        if (moe_w == nullptr || a.moe_n_expert_used < 2 || x->ne[2] != 1 || x->ne[3] != 1 ||
                moe_exp->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_exp) ||
                moe_exp->ne[0] != n_embd || moe_exp->ne[1] != a.moe_n_expert_used ||
                moe_exp->ne[2] * moe_exp->ne[3] != n_tokens || (uintptr_t) moe_exp->data % 16 != 0 ||
                moe_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_w) ||
                moe_w->ne[0] != 1 || moe_w->ne[1] != a.moe_n_expert_used ||
                moe_w->ne[2] * moe_w->ne[3] != n_tokens) {
            return false;
        }
        if (moe_add != nullptr && (moe_add->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_add) ||
                !ggml_are_same_shape(moe_exp, moe_add) || (uintptr_t) moe_add->data % 16 != 0)) {
            return false;
        }
        if (moe_scale != nullptr && (moe_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_scale) ||
                !ggml_are_same_shape(moe_w, moe_scale))) {
            return false;
        }
    }
    if (a.shexp == nullptr) {
        return true;
    }

    const ggml_tensor * shexp = a.shexp;
    if (shexp->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp) || !ggml_is_contiguous(x) || !ggml_are_same_shape(shexp, x) ||
            x->ne[2] != 1 || x->ne[3] != 1 || (uintptr_t) shexp->data % 16 != 0) {
        return false;
    }
    if (a.w_gate != nullptr) {
        const ggml_tensor * w_gate = a.w_gate;
        const ggml_tensor * x_in   = a.x_in;
        return w_gate->type == GGML_TYPE_F32 && x_in->type == GGML_TYPE_F32 && ggml_is_contiguous(w_gate) && ggml_is_contiguous(x_in) &&
            w_gate->ne[0] == n_embd && ggml_nrows(w_gate) == 1 &&
            x_in->ne[0] == n_embd && x_in->ne[1] == n_tokens && x_in->ne[2] == 1 && x_in->ne[3] == 1 &&
            (uintptr_t) w_gate->data % 16 == 0 && (uintptr_t) x_in->data % 16 == 0;
    }
    const ggml_tensor * gate_in = a.gate_in;
    return gate_in->type == GGML_TYPE_F32 && ggml_is_contiguous(gate_in) && gate_in->ne[0] == 1 && ggml_nrows(gate_in) == n_tokens;
}

void ggml_sycl_op_dsv4_hc_post_rms_norm_mul(ggml_backend_sycl_context & ctx, const ggml_sycl_hc_post_rms_mul_args & a) {
    GGML_ASSERT(ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(ctx.device, a));

    const ggml_tensor * x        = a.x;
    const ggml_tensor * residual = a.hc_post->src[1];
    const ggml_tensor * post     = hc_post_rms_mul_post(a);
    const ggml_tensor * norm_w   = a.norm_w;

    const int64_t n_embd4  = x->ne[0] / 4;
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t sx1  = x->nb[1] / sizeof(sycl::float4);
    const int64_t sr1  = residual->nb[1] / sizeof(sycl::float4);
    const int64_t sr2  = residual->nb[2] / sizeof(sycl::float4);
    const int64_t sp0  = post->nb[0] / sizeof(float);
    const int64_t sp1  = post->nb[1] / sizeof(float);
    const int64_t sw1  = norm_w->ne[1] > 1 ? (int64_t) (norm_w->nb[1] / sizeof(sycl::float4)) : 0;
    const int64_t sd1  = a.hc_post->nb[1] / sizeof(sycl::float4);
    const int64_t sd2  = a.hc_post->nb[2] / sizeof(sycl::float4);
    const int64_t snd1 = a.dst->nb[1] / sizeof(sycl::float4);
    const int64_t snd2 = a.dst->nb[2] / sizeof(sycl::float4);

    const float gate_out = ggml_get_op_params_f32(a.scale, 0);
    const float eps      = ggml_get_op_params_f32(a.rms, 0);

    const sycl::float4 * shexp4           = a.shexp  != nullptr ? (const sycl::float4 *) a.shexp->data  : nullptr;
    const float *        gate_w           = a.w_gate != nullptr ? (const float *) a.w_gate->data :
                                            a.gate_in != nullptr ? (const float *) a.gate_in->data : nullptr;
    const sycl::float4 * gate_x           = a.x_in   != nullptr ? (const sycl::float4 *) a.x_in->data   : nullptr;
    const sycl::float4 * moe_experts4     = a.moe_experts      != nullptr ? (const sycl::float4 *) a.moe_experts->data      : nullptr;
    const sycl::float4 * moe_experts_add4 = a.moe_experts_add  != nullptr ? (const sycl::float4 *) a.moe_experts_add->data  : nullptr;
    const float *        moe_expert_scale = a.moe_expert_scale != nullptr ? (const float *) a.moe_expert_scale->data        : nullptr;
    const float *        moe_weights      = a.moe_weights      != nullptr ? (const float *) a.moe_weights->data             : nullptr;
    const int            moe_n_exp        = a.moe_n_expert_used;
    const dsv4_hc_shexp_mode shexp_mode = a.w_gate != nullptr ? DSV4_HC_SHEXP_GATE_DOT :
                                          a.gate_in != nullptr ? DSV4_HC_SHEXP_GATE : DSV4_HC_SHEXP_NONE;
    queue_ptr stream = ctx.stream();

    auto launch_full = [&](auto block_size, auto k_steps, auto mode_tag, auto n_exp_tag, auto scale_tag, auto add_tag) {
        constexpr int bs   = decltype(block_size)::value;
        constexpr int ks   = decltype(k_steps)::value;
        constexpr dsv4_hc_shexp_mode m = decltype(mode_tag)::value;
        constexpr int nexp = decltype(n_exp_tag)::value;
        constexpr bool hs  = decltype(scale_tag)::value;
        constexpr bool ha  = decltype(add_tag)::value;
        dsv4_hc_post_rms_norm_mul_f32_vec4<bs, ks, m, nexp, hs, ha>(
            (const sycl::float4 *) x->data, (const sycl::float4 *) residual->data,
            (const float *) post->data, (const sycl::float4 *) norm_w->data,
            (sycl::float4 *) a.hc_post->data, (sycl::float4 *) a.dst->data,
            n_embd4, hc, n_tokens, sx1, sr1, sr2, sp0, sp1, sw1, sd1, sd2, snd1, snd2,
            gate_out, eps, shexp4, gate_w, gate_x,
            moe_experts4, moe_experts_add4, moe_expert_scale, moe_weights, moe_n_exp, stream);
    };

    auto launch_moe = [&](auto block_size, auto k_steps, auto mode_tag) {
        if (moe_experts4 == nullptr) {
            launch_full(block_size, k_steps, mode_tag, std::integral_constant<int, -1>{}, std::false_type{}, std::false_type{});
            return;
        }
        auto dispatch_scale_add = [&](auto n_exp_tag) {
            if (moe_expert_scale != nullptr) {
                if (moe_experts_add4 != nullptr) {
                    launch_full(block_size, k_steps, mode_tag, n_exp_tag, std::true_type{}, std::true_type{});
                } else {
                    launch_full(block_size, k_steps, mode_tag, n_exp_tag, std::true_type{}, std::false_type{});
                }
            } else {
                if (moe_experts_add4 != nullptr) {
                    launch_full(block_size, k_steps, mode_tag, n_exp_tag, std::false_type{}, std::true_type{});
                } else {
                    launch_full(block_size, k_steps, mode_tag, n_exp_tag, std::false_type{}, std::false_type{});
                }
            }
        };
        if (moe_n_exp == 8) {
            dispatch_scale_add(std::integral_constant<int, 8>{});
        } else {
            dispatch_scale_add(std::integral_constant<int, 0>{});
        }
    };

    auto launch_shape = [&](auto mode_tag) {
        if (n_embd4 <= 128) {
            launch_moe(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, mode_tag);
        } else if (n_embd4 <= 512) {
            launch_moe(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, mode_tag);
        } else {
            launch_moe(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, mode_tag);
        }
    };

    if (shexp_mode == DSV4_HC_SHEXP_GATE_DOT) {
        launch_shape(std::integral_constant<dsv4_hc_shexp_mode, DSV4_HC_SHEXP_GATE_DOT>{});
    } else if (shexp_mode == DSV4_HC_SHEXP_GATE) {
        launch_shape(std::integral_constant<dsv4_hc_shexp_mode, DSV4_HC_SHEXP_GATE>{});
    } else {
        launch_shape(std::integral_constant<dsv4_hc_shexp_mode, DSV4_HC_SHEXP_NONE>{});
    }
}

void ggml_sycl_op_sigmoid_bcast_mul_add(ggml_backend_sycl_context & ctx, const ggml_tensor * gate_in,
                                        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst) {
    GGML_ASSERT(gate_in->type == GGML_TYPE_F32 && shexp->type == GGML_TYPE_F32 &&
                moe_out->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(gate_in) && ggml_is_contiguous(shexp) &&
                ggml_is_contiguous(moe_out) && ggml_is_contiguous(dst));

    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    GGML_ASSERT(gate_in->ne[0] == 1 && ggml_nrows(gate_in) == nrows && nrows <= 65535);
    GGML_ASSERT(ne0 % 4 == 0 && (((uintptr_t) shexp->data | (uintptr_t) moe_out->data | (uintptr_t) dst->data) & 15u) == 0);

    const int64_t        ne04     = ne0 / 4;
    constexpr int        bs       = 256;
    const size_t         n_blocks = (size_t) ((ne04 + bs - 1) / bs);
    const float *        g_d      = (const float *) gate_in->data;
    const sycl::float4 * s4_d     = (const sycl::float4 *) shexp->data;
    const sycl::float4 * m4_d     = (const sycl::float4 *) moe_out->data;
    sycl::float4 *       d4_d     = (sycl::float4 *) dst->data;

    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) nrows, n_blocks * bs), sycl::range<2>(1, bs)),
        [=](sycl::nd_item<2> item) {
            const int64_t i4  = (int64_t) item.get_global_id(1);
            const int64_t row = (int64_t) item.get_group(0);
            if (i4 >= ne04) {
                return;
            }
            const float        g = hc_sigmoid(g_d[row]);
            const int64_t      o = row * ne04 + i4;
            const sycl::float4 s = s4_d[o];
            const sycl::float4 m = m4_d[o];
            d4_d[o] = m + s * g;
        });
}

template <int block_size>
static void dot_sigmoid_bcast_mul_add_f32_vec4(
        const sycl::float4 * w4, const sycl::float4 * x4, const sycl::float4 * shexp4,
        const sycl::float4 * moe4, sycl::float4 * dst4,
        const int k4, const int ne04, const int nrows, queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) nrows * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int row = (int) item.get_group(0);
            const int tid = (int) item.get_local_id(0);

            const sycl::float4 * x4_row = x4 + (int64_t) row * k4;
            float sum = 0.0f;
            for (int col4 = tid; col4 < k4; col4 += block_size) {
                sum += sycl::dot(w4[col4], x4_row[col4]);
            }
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            const float g = hc_sigmoid(sum);

            const int64_t base = (int64_t) row * ne04;
            for (int col4 = tid; col4 < ne04; col4 += block_size) {
                dst4[base + col4] = moe4[base + col4] + shexp4[base + col4] * g;
            }
        });
}

void ggml_sycl_op_dot_sigmoid_bcast_mul_add(ggml_backend_sycl_context & ctx, const ggml_tensor * w_gate,
                                            const ggml_tensor * x, const ggml_tensor * shexp,
                                            const ggml_tensor * moe_out, ggml_tensor * dst) {
    GGML_ASSERT(w_gate->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                shexp->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w_gate) && ggml_is_contiguous(x) &&
                ggml_is_contiguous(shexp) && ggml_is_contiguous(moe_out) && ggml_is_contiguous(dst));

    const int64_t k     = w_gate->ne[0];
    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    GGML_ASSERT(k % 4 == 0 && ne0 % 4 == 0 && nrows > 0 && nrows <= 65535);
    GGML_ASSERT((((uintptr_t) w_gate->data | (uintptr_t) x->data |
                  (uintptr_t) shexp->data | (uintptr_t) moe_out->data | (uintptr_t) dst->data) & 15u) == 0);

    const int k4   = (int) (k / 4);
    const int ne04 = (int) (ne0 / 4);
    const bool use_bs128 = (k < 256 * 4) || (nrows <= 256 && k <= 2048);
    if (use_bs128) {
        dot_sigmoid_bcast_mul_add_f32_vec4<128>(
            (const sycl::float4 *) w_gate->data, (const sycl::float4 *) x->data,
            (const sycl::float4 *) shexp->data, (const sycl::float4 *) moe_out->data,
            (sycl::float4 *) dst->data, k4, ne04, (int) nrows, ctx.stream());
    } else {
        dot_sigmoid_bcast_mul_add_f32_vec4<256>(
            (const sycl::float4 *) w_gate->data, (const sycl::float4 *) x->data,
            (const sycl::float4 *) shexp->data, (const sycl::float4 *) moe_out->data,
            (sycl::float4 *) dst->data, k4, ne04, (int) nrows, ctx.stream());
    }
}

#if defined(__INTEL_LLVM_COMPILER)
template <int N_TOK, bool HAS_SCALE, bool WRITE_SCALE, ggml_type W_TYPE = GGML_TYPE_Q6_K>
struct dsv4_hc_pre_k256_fused_esimd_kernel {
    ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q6_K>::ptrs pa;
    const int8_t *     q8_qs;
    const sycl::half * q8_d;
    const float * raw_src;
    float *       scale_dst;
    const float * act_src;
    const float * x;
    float *       dst;
    int64_t       n_embd;
    int64_t       sx1;
    int64_t       sx2;
    int64_t       raw_stride1;
    int64_t       dst_stride1;
    int64_t       scale_ne0;
    float         scale_val;
    float         scale_bias;
    float         hc_scale;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        namespace esimd = sycl::ext::intel::esimd;

        const int64_t i0 = (int64_t) item.get_global_id(0);
        if (i0 >= n_embd) {
            return;
        }

        constexpr float log2e = 1.4426950408889634f;
        // Cooperative 32-thread N_TOK KiB SLM prologue cuts redundant exp2 32x and keeps GRFs under 128.
        esimd::slm_init<N_TOK * QK_K * sizeof(float)>();
        const int tid = (int) item.get_local_id(0);
#pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            if constexpr (HAS_SCALE) {
                const int64_t off_t = (int64_t) t * raw_stride1;
                simd<float, 8> v = block_load<float, 8>(raw_src + off_t + tid * 8) * scale_val + scale_bias;
                if constexpr (WRITE_SCALE) {
                    if (item.get_group(0) == 0) {
                        block_store<float, 8>(scale_dst + off_t + tid * 8, v);
                        for (int64_t k = QK_K + tid; k < scale_ne0; k += 32) {
                            scale_dst[off_t + k] = raw_src[off_t + k] * scale_val + scale_bias;
                        }
                    }
                }
                simd<float, 8> sig = 1.0f / (1.0f + esimd::exp2(-v * log2e));
                esimd::slm_block_store<float, 8>((uint32_t) (t * QK_K + tid * 8) * (uint32_t) sizeof(float), v * sig);
            } else {
                simd<float, 8> v = block_load<float, 8>(act_src + (int64_t) t * QK_K + tid * 8);
                esimd::slm_block_store<float, 8>((uint32_t) (t * QK_K + tid * 8) * (uint32_t) sizeof(float), v);
            }
        }
        esimd::barrier();

        const esimd::properties l1uc_l2uc{
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>,
            esimd::alignment<64>
        };
        const esimd::properties l1uc_l2uc_el{
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>
        };

        simd<float, 4> gates[N_TOK];
#pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            gates[t] = 0.0f;
        }

        if constexpr (W_TYPE == GGML_TYPE_Q8_0) {
            simd<int8_t, 256>    qs_cur = block_load<int8_t, 256>(q8_qs + (size_t) i0 * QK_K, l1uc_l2uc);
            simd<sycl::half, 8>  d_cur  = block_load<sycl::half, 8>(q8_d + (size_t) i0 * 8, l1uc_l2uc_el);
#pragma clang loop unroll(disable)
            for (int c = 0; c < DSV4_HC; ++c) {
                simd<int8_t, 256>   qs_next;
                simd<sycl::half, 8> d_next;
                if (c + 1 < DSV4_HC) {
                    const size_t row_next = (size_t) i0 + (size_t) (c + 1) * (size_t) n_embd;
                    qs_next = block_load<int8_t, 256>(q8_qs + row_next * QK_K, l1uc_l2uc);
                    d_next  = block_load<sycl::half, 8>(q8_d + row_next * 8, l1uc_l2uc_el);
                }
                simd<float, 8>  df = convert<float>(d_cur);
                simd<float, 32> acc[N_TOK];
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    acc[t] = 0.0f;
                }
#pragma clang loop unroll(disable)
                for (int g = 0; g < 8; ++g) {
                    const float sg = df[g];
                    simd<float, 32> wf = convert<float>(qs_cur.select<32, 1>(g * 32).read()) * sg;
#pragma unroll
                    for (int t = 0; t < N_TOK; ++t) {
                        simd<float, 32> y_g = esimd::slm_block_load<float, 32>((uint32_t) (t * QK_K + 32 * g) * (uint32_t) sizeof(float));
                        acc[t] += y_g * wf;
                    }
                }
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    gates[t][c] = reduce<float>(acc[t], std::plus<>{});
                }
                if (c + 1 < DSV4_HC) {
                    qs_cur = qs_next;
                    d_cur  = d_next;
                }
            }
        } else {
            // Double-buffer stream c+1 loads to saturate GDDR6 within 128 GRFs.
            simd<uint8_t, 128> ql_cur = block_load<uint8_t, 128>(pa.ql + (size_t) i0 * 128, l1uc_l2uc);
            simd<uint8_t, 64>  qh_cur = block_load<uint8_t, 64>(pa.qh + (size_t) i0 * 64, l1uc_l2uc);
            simd<int8_t, 16>   sc_cur = block_load<int8_t, 16>(pa.scales + (size_t) i0 * 16, l1uc_l2uc_el);
            float              d_cur  = (float) pa.d[i0];

            const simd<uint32_t, 8> M0F(0x0F0F0F0Fu);
            const simd<uint32_t, 8> M3F(0x3F3F3F3Fu);
#pragma clang loop unroll(disable)
            for (int c = 0; c < DSV4_HC; ++c) {
                simd<uint8_t, 128> ql_next;
                simd<uint8_t, 64>  qh_next;
                simd<int8_t, 16>   sc_next;
                float              d_next = 0.0f;
                if (c + 1 < DSV4_HC) {
                    const size_t row_next = (size_t) i0 + (size_t) (c + 1) * (size_t) n_embd;
                    ql_next = block_load<uint8_t, 128>(pa.ql + row_next * 128, l1uc_l2uc);
                    qh_next = block_load<uint8_t, 64>(pa.qh + row_next * 64, l1uc_l2uc);
                    sc_next = block_load<int8_t, 16>(pa.scales + row_next * 16, l1uc_l2uc_el);
                    d_next  = (float) pa.d[row_next];
                }

                simd<float, 16> sc_f = convert<float>(sc_cur) * d_cur;
                simd<float, 32> acc[N_TOK];
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    acc[t] = 0.0f;
                }
#pragma clang loop unroll(disable)
                for (int im = 0; im < 2; ++im) {
                    simd<uint32_t, 8> ql_lo_u = ql_cur.select<32, 1>(64 * im).bit_cast_view<uint32_t>().read();
                    simd<uint32_t, 8> ql_hi_u = ql_cur.select<32, 1>(64 * im + 32).bit_cast_view<uint32_t>().read();
                    simd<uint32_t, 8> qh_u    = qh_cur.select<32, 1>(32 * im).bit_cast_view<uint32_t>().read();
#pragma clang loop unroll(disable)
                    for (int g = 0; g < 4; ++g) {
                        const float     sc_lo  = sc_f[8 * im + 2 * g + 0];
                        const float     sc_hi  = sc_f[8 * im + 2 * g + 1];
                        simd<float, 32> sc_vec = ggml_sycl_esimd::splat_lo_hi(sc_lo, sc_hi);

                        simd<uint32_t, 8> qa_u;
                        switch (g) {
                            case 0:
                                qa_u = esimd::bfn<static_cast<esimd::bfn_t>(0xACu)>(ql_lo_u, qh_u << 4, M0F) & M3F;
                                break;
                            case 1:
                                qa_u = esimd::bfn<static_cast<esimd::bfn_t>(0xACu)>(ql_hi_u, qh_u << 2, M0F) & M3F;
                                break;
                            case 2:
                                qa_u = esimd::bfn<static_cast<esimd::bfn_t>(0xACu)>(ql_lo_u >> 4, qh_u, M0F) & M3F;
                                break;
                            default:
                                qa_u = esimd::bfn<static_cast<esimd::bfn_t>(0xACu)>(ql_hi_u >> 4, qh_u >> 2, M0F) & M3F;
                                break;
                        }
                        simd<float, 32> wf = convert<float>(qa_u.bit_cast_view<int8_t>() - int8_t(32)) * sc_vec;
#pragma unroll
                        for (int t = 0; t < N_TOK; ++t) {
                            simd<float, 32> y_g = esimd::slm_block_load<float, 32>((uint32_t) (t * QK_K + 32 * (4 * im + g)) * (uint32_t) sizeof(float));
                            acc[t] += y_g * wf;
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    gates[t][c] = reduce<float>(acc[t], std::plus<>{});
                }

                if (c + 1 < DSV4_HC) {
                    ql_cur = ql_next;
                    qh_cur = qh_next;
                    sc_cur = sc_next;
                    d_cur  = d_next;
                }
            }
        }

        if ((int64_t) item.get_group(0) * 32 + 32 <= n_embd) {
            esimd::barrier();
#pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                esimd::slm_block_store<float, 4>((uint32_t) ((t * 32 + tid) * 16), gates[t]);
            }
            esimd::barrier();
            if (tid < 2 * N_TOK) {
                const int     t    = tid >> 1;
                const int     half = tid & 1;
                const int64_t r0   = (int64_t) item.get_group(0) * 32 + (int64_t) half * 16;
                simd<float, 64> g64 = esimd::slm_block_load<float, 64>((uint32_t) ((t * 32 + half * 16) * 16));
                simd<float, 16> acc16 = 0.0f;
#pragma unroll
                for (int c = 0; c < DSV4_HC; ++c) {
                    simd<float, 16> gc = g64.select<16, 4>(c);
                    simd<float, 16> wc = 1.0f / (1.0f + esimd::exp2(-gc * log2e));
                    simd<float, 16> xc = block_load<float, 16>(x + r0 + (int64_t) c * sx1 + (int64_t) t * sx2, element_aligned_tag{});
                    acc16 += xc * wc;
                }
                const simd<float, 16> out16 = acc16 * hc_scale;
                float * const dst_row = dst + (int64_t) t * dst_stride1 + r0;
                if (((uintptr_t) dst_row & 63u) == 0) {
                    block_store<float, 16>(dst_row, out16, properties{ alignment<64> });
                } else {
                    block_store<float, 16>(dst_row, out16, element_aligned_tag{});
                }
            }
            return;
        }

#pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            // Pad to 16 lanes because width-1/4 exp2 can scalarize on Xe2.
            simd<float, 16> gv16 = 0.0f;
            gv16.select<DSV4_HC, 1>(0) = gates[t];
            simd<float, 16> w16 = 1.0f / (1.0f + esimd::exp2(-gv16 * log2e));
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < DSV4_HC; ++c) {
                sum += x[i0 + (int64_t) c * sx1 + (int64_t) t * sx2] * (float) w16[c];
            }
            dst[i0 + (int64_t) t * dst_stride1] = hc_scale * sum;
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }
};
#endif

bool ggml_sycl_dsv4_hc_pre_gate_mm_supported(int device, const ggml_tensor * mm, const ggml_tensor * hc) {
#if defined(__INTEL_LLVM_COMPILER)
    if (!g_ggml_sycl_enable_esimd || mm == nullptr || hc == nullptr ||
            mm->op != GGML_OP_MUL_MAT || hc->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    const auto arch = ggml_sycl_info().devices[device].hw_info.arch;
    if (arch == gpu_arch::unknown) {
        return false;
    }
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * act = mm->src[1];
    const ggml_tensor * x   = hc->src[0];
    if (w == nullptr || act == nullptr || x == nullptr) {
        return false;
    }
    if ((w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) || act->type != GGML_TYPE_F32 ||
            x->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[0] != QK_K || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (act->ne[0] != QK_K || act->ne[1] < 1 || act->ne[1] > 16 || act->ne[2] != 1 || act->ne[3] != 1 || !ggml_is_contiguous(act)) {
        return false;
    }
    const int64_t nt = act->ne[1];
    if (hc->ne[1] != nt || hc->ne[2] != 1 || hc->ne[3] != 1 || !ggml_is_contiguous(hc)) {
        return false;
    }
    const int64_t n_embd = hc->ne[0];
    if (n_embd < 32 || (n_embd % 32) != 0) {
        return false;
    }
    if (w->ne[1] != n_embd * DSV4_HC || mm->ne[0] != n_embd * DSV4_HC ||
            mm->ne[1] != nt || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] != n_embd || x->ne[1] != DSV4_HC || x->ne[2] != nt || x->ne[3] != 1 || x->nb[0] != sizeof(float)) {
        return false;
    }
    if (ggml_get_op_params_i32(hc, 1) == 0) {
        return false;
    }
    if (w->buffer == nullptr || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_sycl_buffer_type(device)) {
        return false;
    }
    const auto * extra_w = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (!extra_w || !extra_w->optimized_feature.reorder) {
        return false;
    }
    if (((uintptr_t) w->data & 63u) != 0) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(mm);
    GGML_UNUSED(hc);
    return false;
#endif
}

void ggml_sycl_op_dsv4_hc_pre_gate_mm(ggml_backend_sycl_context & ctx, const ggml_tensor * mm, ggml_tensor * hc,
                                      const ggml_tensor * scale, bool write_scale_dst) {
#if defined(__INTEL_LLVM_COMPILER)
    scope_op_debug_print scope_dbg_print(__func__, hc, /*num_src=*/2,
                                         scale ? " : fused scale+silu+mul_mat+dsv4_hc_pre"
                                               : " : fused mul_mat+dsv4_hc_pre");
    GGML_ASSERT(ggml_sycl_dsv4_hc_pre_gate_mm_supported(ctx.device, mm, hc));

    const ggml_tensor * w           = mm->src[0];
    const ggml_tensor * act         = mm->src[1];
    const ggml_tensor * x           = hc->src[0];
    const int64_t       n_embd      = hc->ne[0];
    const int64_t       nt          = act->ne[1];
    const int64_t       sx1         = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t       sx2         = (int64_t) (x->nb[2] / sizeof(float));
    const int64_t       dst_stride1 = (int64_t) (hc->nb[1] / sizeof(float));
    const float         hc_scale    = ggml_get_op_params_f32(hc, 0);
    const ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q6_K>::ptrs pa =
        w->type == GGML_TYPE_Q6_K
            ? ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q6_K>::make_ptrs(w->data, (size_t) w->ne[1])
            : ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q6_K>::ptrs{};
    const int8_t *     q8_qs = static_cast<const int8_t *>(w->data);
    const sycl::half * q8_d  = reinterpret_cast<const sycl::half *>(q8_qs + (size_t) w->ne[1] * QK_K);

    const float * raw_src     = nullptr;
    float *       scale_dst   = nullptr;
    int64_t       raw_stride1 = QK_K;
    int64_t       scale_ne0   = QK_K;
    float         scale_val   = 1.0f;
    float         scale_bias  = 0.0f;
    if (scale != nullptr) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32 && scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(scale) && ggml_is_contiguous(scale->src[0]));
        scale_ne0   = scale->ne[0];
        raw_stride1 = (int64_t) (scale->src[0]->nb[1] / sizeof(float));
        GGML_ASSERT(scale_ne0 >= QK_K && scale->ne[1] == nt && scale->src[0]->ne[0] >= scale_ne0);
        raw_src   = static_cast<const float *>(scale->src[0]->data);
        scale_dst = static_cast<float *>(scale->data);
        memcpy(&scale_val,  (const float *) scale->op_params + 0, sizeof(float));
        memcpy(&scale_bias, (const float *) scale->op_params + 1, sizeof(float));
    } else {
        write_scale_dst = false;
    }

    const float * act_src = static_cast<const float *>(act->data);
    const float * x_ptr   = static_cast<const float *>(x->data);
    float *       dst_ptr = static_cast<float *>(hc->data);

    constexpr int wg_size = 32;
    const sycl::nd_range<1> nd_range(sycl::range<1>((size_t) n_embd), sycl::range<1>(wg_size));
    queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    auto launch = [&](auto n_tok_tag, auto has_scale_tag, auto write_scale_tag, int64_t t0) {
        constexpr int  N_TOK       = decltype(n_tok_tag)::value;
        constexpr bool HAS_SCALE   = decltype(has_scale_tag)::value;
        constexpr bool WRITE_SCALE = decltype(write_scale_tag)::value;
        if (w->type == GGML_TYPE_Q8_0) {
            dsv4_hc_pre_k256_fused_esimd_kernel<N_TOK, HAS_SCALE, WRITE_SCALE, GGML_TYPE_Q8_0> kernel{
                pa, q8_qs, q8_d,
                raw_src ? (raw_src + t0 * raw_stride1) : nullptr,
                scale_dst ? (scale_dst + t0 * scale_ne0) : nullptr,
                act_src + t0 * QK_K,
                x_ptr + t0 * sx2,
                dst_ptr + t0 * dst_stride1,
                n_embd, sx1, sx2, raw_stride1, dst_stride1, scale_ne0, scale_val, scale_bias, hc_scale
            };
            stream->parallel_for(nd_range, kernel);
        } else {
            dsv4_hc_pre_k256_fused_esimd_kernel<N_TOK, HAS_SCALE, WRITE_SCALE, GGML_TYPE_Q6_K> kernel{
                pa, q8_qs, q8_d,
                raw_src ? (raw_src + t0 * raw_stride1) : nullptr,
                scale_dst ? (scale_dst + t0 * scale_ne0) : nullptr,
                act_src + t0 * QK_K,
                x_ptr + t0 * sx2,
                dst_ptr + t0 * dst_stride1,
                n_embd, sx1, sx2, raw_stride1, dst_stride1, scale_ne0, scale_val, scale_bias, hc_scale
            };
            stream->parallel_for(nd_range, kernel);
        }
    };

    auto launch_tok = [&](auto n_tok_tag, int64_t t0) {
        if (scale != nullptr) {
            if (write_scale_dst) {
                launch(n_tok_tag, std::true_type{}, std::true_type{}, t0);
            } else {
                launch(n_tok_tag, std::true_type{}, std::false_type{}, t0);
            }
        } else {
            launch(n_tok_tag, std::false_type{}, std::false_type{}, t0);
        }
    };

    for (int64_t t0 = 0; t0 < nt; t0 += 8) {
        const int64_t chunk = std::min<int64_t>(8, nt - t0);
        switch (chunk) {
            case 1: launch_tok(std::integral_constant<int, 1>{}, t0); break;
            case 2: launch_tok(std::integral_constant<int, 2>{}, t0); break;
            case 3: launch_tok(std::integral_constant<int, 3>{}, t0); break;
            case 4: launch_tok(std::integral_constant<int, 4>{}, t0); break;
            case 5: launch_tok(std::integral_constant<int, 5>{}, t0); break;
            case 6: launch_tok(std::integral_constant<int, 6>{}, t0); break;
            case 7: launch_tok(std::integral_constant<int, 7>{}, t0); break;
            case 8: launch_tok(std::integral_constant<int, 8>{}, t0); break;
            default: GGML_ABORT("unsupported chunk=%lld in dsv4_hc_pre_gate_mm", (long long) chunk);
        }
    }
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(mm);
    GGML_UNUSED(hc);
    GGML_UNUSED(scale);
    GGML_UNUSED(write_scale_dst);
    GGML_ABORT("dsv4_hc_pre_gate_mm requires Intel LLVM ESIMD");
#endif
}
