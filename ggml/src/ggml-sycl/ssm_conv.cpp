#include "ssm_conv.hpp"
#include "common.hpp"
#include "element_wise.hpp"
#include "fusion.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <initializer_list>

using namespace sycl;

// One output element of the conv. DC is d_conv as a compile-time constant (0 keeps the
// runtime loop); unfused callers pass literal false/nullptr so the epilogue folds away.
template <int DC>
static __dpct_inline__ void ssm_conv_element(
    size_t idx,
    const float *src_data,
    const float *weights,
    float *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    // src is token-contiguous per channel, dst is channel-contiguous per token,
    // so indexing token-fastest coalesces the d_conv loads.
    const int token   = static_cast<int>(idx % n_t);
    const int channel = static_cast<int>((idx / n_t) % d_inner);
    const int seq     = static_cast<int>(idx / (static_cast<size_t>(n_t) * static_cast<size_t>(d_inner)));

    const float *s = src_data
        + static_cast<size_t>(seq) * static_cast<size_t>(src_stride_seq)
        + static_cast<size_t>(channel) * static_cast<size_t>(src_stride_inner)
        + static_cast<size_t>(token);

    const float *c = weights + static_cast<size_t>(channel) * static_cast<size_t>(d_conv);

    float sumf = 0.0f;
    if constexpr (DC > 0) {
#pragma unroll
        for (int i0 = 0; i0 < DC; ++i0) {
            sumf += s[i0] * c[i0];
        }
    } else {
        for (int i0 = 0; i0 < d_conv; ++i0) {
            sumf += s[i0] * c[i0];
        }
    }

    // fused bias add: the ADD node broadcasts a 1-D channel bias over tokens
    if (bias != nullptr) {
        sumf += bias[channel];
    }

    const size_t dst_idx =
        static_cast<size_t>(seq) * static_cast<size_t>(dst_stride_seq) +
        static_cast<size_t>(token) * static_cast<size_t>(dst_stride_token) +
        static_cast<size_t>(channel);

    dst_data[dst_idx] = apply_silu ? op_silu(sumf) : sumf;
}

// FUSED=false keeps apply_silu/bias out of the kernel capture list, so the unfused launch
// takes the pre-fusion argument list; matters at n_t == 1, where the op is launch-bound.
template <int DC, bool FUSED>
static void kernel_ssm_conv_impl(
    queue &q,
    const float *src_data,
    const float *weights,
    float *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int n_s,
    int ncs __attribute__((unused)),
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    const size_t total_work = static_cast<size_t>(d_inner) * static_cast<size_t>(n_t) * static_cast<size_t>(n_s);
    const size_t work_group_size = 256;
    const size_t num_work_groups = (total_work + work_group_size - 1) / work_group_size;

    const range<1> global_range(num_work_groups * work_group_size);
    const range<1> local_range(work_group_size);

    if constexpr (FUSED) {
        q.submit([&](handler &h) {
            h.parallel_for(
                nd_range<1>(global_range, local_range),
                [=](nd_item<1> item) {
                    const size_t idx = item.get_global_id(0);
                    if (idx >= total_work) {
                        return;
                    }

                    ssm_conv_element<DC>(idx, src_data, weights, dst_data, d_conv, d_inner, n_t,
                                         src_stride_inner, src_stride_seq, dst_stride_token,
                                         dst_stride_seq, apply_silu, bias);
                }
            );
        });
    } else {
        GGML_UNUSED(apply_silu);
        GGML_UNUSED(bias);

        q.submit([&](handler &h) {
            h.parallel_for(
                nd_range<1>(global_range, local_range),
                [=](nd_item<1> item) {
                    const size_t idx = item.get_global_id(0);
                    if (idx >= total_work) {
                        return;
                    }

                    ssm_conv_element<DC>(idx, src_data, weights, dst_data, d_conv, d_inner, n_t,
                                         src_stride_inner, src_stride_seq, dst_stride_token,
                                         dst_stride_seq, false, nullptr);
                }
            );
        });
    }
}

// SLM transpose tile: coalesces both the loads and the stores. The +1 pad makes the row
// stride 33, coprime with 32 banks, so both phases are bank-conflict-free.
template <int DC, int TT, int TC, int WG>
static __dpct_inline__ void ssm_conv_tile(
    nd_item<1> it, local_accessor<float, 1> tile, const float *src_data, const float *weights,
    float *dst_data, int n_t, int nt_tiles, int nc_tiles, int src_stride_inner,
    int src_stride_seq, int dst_stride_token, int dst_stride_seq, bool apply_silu,
    const float *bias
) {
    const int    lid = static_cast<int>(it.get_local_id(0));
    const size_t g   = it.get_group(0);
    const int    tt  = static_cast<int>(g % nt_tiles);
    const int    ct  = static_cast<int>((g / nt_tiles) % nc_tiles);
    const int    seq = static_cast<int>(g / (static_cast<size_t>(nt_tiles) * nc_tiles));
    const int    t0 = tt * TT, c0 = ct * TC;

    const int ti = lid % TT;
    const int cj = lid / TT;
#pragma unroll
    for (int r = 0; r < TC / (WG / TT); ++r) {
        const int c   = cj + r * (WG / TT);
        const int tok = t0 + ti;
        float sumf = 0.0f;
        if (tok < n_t) {
            const float *s = src_data + static_cast<size_t>(seq) * src_stride_seq
                           + static_cast<size_t>(c0 + c) * src_stride_inner + tok;
            const float *cw = weights + static_cast<size_t>(c0 + c) * DC;
#pragma unroll
            for (int i = 0; i < DC; ++i) sumf += s[i] * cw[i];
            if (bias != nullptr) sumf += bias[c0 + c];
            if (apply_silu) sumf = op_silu(sumf);
        }
        tile[c * (TT + 1) + ti] = sumf;
    }
    sycl::group_barrier(it.get_group());

    const int cc = lid % TC;
    const int tj = lid / TC;
#pragma unroll
    for (int r = 0; r < TT / (WG / TC); ++r) {
        const int t   = tj + r * (WG / TC);
        const int tok = t0 + t;
        if (tok < n_t) {
            dst_data[static_cast<size_t>(seq) * dst_stride_seq
                     + static_cast<size_t>(tok) * dst_stride_token + c0 + cc]
                = tile[cc * (TT + 1) + t];
        }
    }
}

// Same FUSED split as kernel_ssm_conv_impl. The fused instantiation keeps the runtime
// apply_silu/bias branches: at n_t >= 32 they are amortized over the whole tile.
template <int DC, bool FUSED>
static void kernel_ssm_conv_tiled(
    queue &q, const float *src_data, const float *weights, float *dst_data,
    int d_inner, int n_t, int n_s, int src_stride_inner, int src_stride_seq,
    int dst_stride_token, int dst_stride_seq, bool apply_silu, const float *bias
) {
    constexpr int TT = 32, TC = 32, WG = 256;
    const int nt_tiles = (n_t + TT - 1) / TT;
    const int nc_tiles = d_inner / TC;
    const size_t groups = static_cast<size_t>(nt_tiles) * nc_tiles * n_s;

    if constexpr (FUSED) {
        q.submit([&](handler &h) {
            local_accessor<float, 1> tile(range<1>(TC * (TT + 1)), h);
            h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), [=](nd_item<1> it) {
                ssm_conv_tile<DC, TT, TC, WG>(it, tile, src_data, weights, dst_data, n_t, nt_tiles,
                                              nc_tiles, src_stride_inner, src_stride_seq,
                                              dst_stride_token, dst_stride_seq, apply_silu, bias);
            });
        });
    } else {
        GGML_UNUSED(apply_silu);
        GGML_UNUSED(bias);

        q.submit([&](handler &h) {
            local_accessor<float, 1> tile(range<1>(TC * (TT + 1)), h);
            h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), [=](nd_item<1> it) {
                ssm_conv_tile<DC, TT, TC, WG>(it, tile, src_data, weights, dst_data, n_t, nt_tiles,
                                              nc_tiles, src_stride_inner, src_stride_seq,
                                              dst_stride_token, dst_stride_seq, false, nullptr);
            });
        });
    }
}

// Channel-major fast path for d_conv=4, small n_t: zero 64-bit div/mod, float4 weight load, coalesced stores.
template <bool FUSED>
static void kernel_ssm_conv_chmajor4(
    queue & q,
    const float * src_data,
    const float * weights,
    float * dst_data,
    int d_inner,
    int n_t,
    int n_s,
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float * bias) {
    constexpr int wg_size = 256;
    const size_t  gx      = ((size_t) d_inner + wg_size - 1) / wg_size * wg_size;
    const bool    w_vec4  = (((uintptr_t) weights & 15u) == 0);

    if constexpr (FUSED) {
        q.parallel_for(nd_range<2>({ (size_t) n_s, gx }, { 1, wg_size }), [=](nd_item<2> it) {
            const int seq     = (int) it.get_group(0);
            const int channel = (int) it.get_global_id(1);
            if (channel >= d_inner) {
                return;
            }
            const float * s = src_data + (size_t) seq * src_stride_seq + (size_t) channel * src_stride_inner;
            const float * c = weights + (size_t) channel * 4;
            const sycl::float4 w = w_vec4
                ? *reinterpret_cast<const sycl::float4 *>(c)
                : sycl::float4(c[0], c[1], c[2], c[3]);
            const float b = bias != nullptr ? bias[channel] : 0.0f;
            float s0 = s[0], s1 = s[1], s2 = s[2];
            float * dst_base = dst_data + (size_t) seq * dst_stride_seq + (size_t) channel;
            for (int t = 0; t < n_t; ++t) {
                const float s3 = s[t + 3];
                float sumf = s0 * w.x() + s1 * w.y() + s2 * w.z() + s3 * w.w() + b;
                dst_base[(size_t) t * dst_stride_token] = apply_silu ? op_silu(sumf) : sumf;
                s0 = s1;
                s1 = s2;
                s2 = s3;
            }
        });
    } else {
        q.parallel_for(nd_range<2>({ (size_t) n_s, gx }, { 1, wg_size }), [=](nd_item<2> it) {
            const int seq     = (int) it.get_group(0);
            const int channel = (int) it.get_global_id(1);
            if (channel >= d_inner) {
                return;
            }
            const float * s = src_data + (size_t) seq * src_stride_seq + (size_t) channel * src_stride_inner;
            const float * c = weights + (size_t) channel * 4;
            const sycl::float4 w = w_vec4
                ? *reinterpret_cast<const sycl::float4 *>(c)
                : sycl::float4(c[0], c[1], c[2], c[3]);
            float s0 = s[0], s1 = s[1], s2 = s[2];
            float * dst_base = dst_data + (size_t) seq * dst_stride_seq + (size_t) channel;
            for (int t = 0; t < n_t; ++t) {
                const float s3 = s[t + 3];
                dst_base[(size_t) t * dst_stride_token] = s0 * w.x() + s1 * w.y() + s2 * w.z() + s3 * w.w();
                s0 = s1;
                s1 = s2;
                s2 = s3;
            }
        });
    }
}

static void kernel_ssm_conv(
    queue &q,
    const float *src_data,
    const float *weights,
    float *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int n_s,
    int ncs,
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    // Only the fused instantiations carry apply_silu/bias as kernel arguments; the plain
    // ssm_conv launch keeps the argument list it had before the fusion landed.
    const bool fused = apply_silu || bias != nullptr;

    // d_inner must be a multiple of 32 so the channel tiles are exact; the transpose is only
    // worth it for n_t >= 32. d_conv == 4 is the only window with a DC-specialized kernel.
    if (d_conv == 4 && n_t >= 32 && (d_inner % 32) == 0) {
        if (fused) {
            kernel_ssm_conv_tiled<4, true>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                           src_stride_inner, src_stride_seq, dst_stride_token,
                                           dst_stride_seq, apply_silu, bias);
        } else {
            kernel_ssm_conv_tiled<4, false>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                            src_stride_inner, src_stride_seq, dst_stride_token,
                                            dst_stride_seq, apply_silu, bias);
        }
        return;
    }

    if (d_conv == 4) {
        if (n_t >= 1 && n_t <= 31) {
            if (fused) {
                kernel_ssm_conv_chmajor4<true>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                               src_stride_inner, src_stride_seq, dst_stride_token,
                                               dst_stride_seq, apply_silu, bias);
            } else {
                kernel_ssm_conv_chmajor4<false>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                                src_stride_inner, src_stride_seq, dst_stride_token,
                                                dst_stride_seq, apply_silu, bias);
            }
            return;
        }
        if (fused) {
            kernel_ssm_conv_impl<4, true>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                          ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                          dst_stride_seq, apply_silu, bias);
        } else {
            kernel_ssm_conv_impl<4, false>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                           ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                           dst_stride_seq, apply_silu, bias);
        }
        return;
    }

    if (fused) {
        kernel_ssm_conv_impl<0, true>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                      ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                      dst_stride_seq, apply_silu, bias);
    } else {
        kernel_ssm_conv_impl<0, false>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                       ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                       dst_stride_seq, apply_silu, bias);
    }
}

inline void ggml_sycl_op_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst = nullptr, const float * bias = nullptr) {
    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(bias == nullptr || silu_dst != nullptr);

    const int d_conv   = src1->ne[0];
    const int ncs      = src0->ne[0];
    const int d_inner  = src0->ne[1];
    const int n_t      = dst->ne[1];
    const int n_s      = dst->ne[2];

    GGML_ASSERT(src0->ne[0] == d_conv - 1 + n_t);
    GGML_ASSERT(src0->ne[1] == d_inner);
    GGML_ASSERT(src1->ne[1] == d_inner);

    GGML_ASSERT(dst->ne[0] == d_inner);
    GGML_ASSERT(dst->ne[1] == n_t);
    GGML_ASSERT(dst->ne[2] == n_s);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const int src_stride_inner = ncs;
    const int src_stride_seq   = ncs * d_inner;
    const int dst_stride_token = d_inner;
    const int dst_stride_seq   = d_inner * n_t;

    try {
        queue *q = ctx.stream();

        const float *src_data = static_cast<const float *>(src0->data);
        const float *weights  = static_cast<const float *>(src1->data);
        const bool apply_silu = silu_dst != nullptr;
        float *dst_data       = static_cast<float *>((silu_dst ? silu_dst : dst)->data);

        GGML_ASSERT(src_data && weights && dst_data);

        kernel_ssm_conv(
            *q,
            src_data,
            weights,
            dst_data,
            d_conv,
            d_inner,
            n_t,
            n_s,
            ncs,
            src_stride_inner,
            src_stride_seq,
            dst_stride_token,
            dst_stride_seq,
            apply_silu,
            bias
        );

    } catch (const std::exception &e) {
        std::fprintf(stderr, "[SYCL-SSM_CONV] ERROR: %s\n", e.what());
        throw;
    }
}

void ggml_sycl_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_ssm_conv(ctx, dst);
}

// Fused ssm_conv + ADD + SiLU: write silu(conv(x) + b) straight into silu_dst, eliding the
// standalone SiLU launch and its HBM round-trip of the conv output.
void ggml_sycl_ssm_conv_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * add, ggml_tensor * silu_dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    GGML_ASSERT(silu_dst && ggml_are_same_shape(dst, silu_dst) && silu_dst->type == GGML_TYPE_F32);
    // the fused kernel reads only the ADD's bias operand; the ADD result is never written
    const float * bias = nullptr;
    if (add != nullptr) {
        const ggml_tensor * bias_t = (add->src[0] == dst) ? add->src[1] : add->src[0];
        bias = static_cast<const float *>(bias_t->data);
    }
    ggml_sycl_op_ssm_conv(ctx, dst, silu_dst, bias);
}

static const ggml_tensor * conv_window_base(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// true if writing t leaves the inputs of the window kernel as they are
static bool conv_window_keeps(const ggml_tensor * t, std::initializer_list<const ggml_tensor *> inputs) {
    return std::all_of(inputs.begin(), inputs.end(), [t](const ggml_tensor * in) { return ggml_sycl_spans_disjoint(t, in); });
}

static bool conv_window_f32_strides(const ggml_tensor * t) {
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->nb[d] % sizeof(float) != 0) {
            return false;
        }
    }
    return true;
}

static bool ggml_sycl_match_conv_window_replay(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_conv_window_match & m) {
    const ggml_tensor * get_rows = cgraph->nodes[node_idx];
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->type != GGML_TYPE_F32 ||
        (get_rows->flags & GGML_TENSOR_FLAG_OUTPUT) || get_rows->ne[3] != 1 ||
        get_rows->ne[1] != 3 || ggml_node_get_use_count(cgraph, node_idx) != 1) {
        return false;
    }
    const ggml_tensor * hist     = get_rows->src[0];
    const ggml_tensor * win_cols = get_rows->src[1];
    if (hist == nullptr || win_cols == nullptr ||
        hist->type != GGML_TYPE_F32 || !conv_window_f32_strides(hist) || hist->nb[0] != sizeof(float) ||
        win_cols->type != GGML_TYPE_I32 || win_cols->ne[0] != 3 || win_cols->ne[2] != 1 || win_cols->ne[3] != 1 ||
        win_cols->nb[0] != sizeof(int32_t) || win_cols->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }

    const int64_t channels = hist->ne[0];
    const int64_t n_seqs   = hist->ne[2];
    if (channels <= 0 || channels > INT_MAX - 255 || n_seqs <= 0 || n_seqs > INT_MAX ||
        get_rows->ne[0] != channels || get_rows->ne[2] != n_seqs ||
        (win_cols->ne[1] != 1 && win_cols->ne[1] != n_seqs)) {
        return false;
    }

    const ggml_tensor * hist_base = conv_window_base(hist);
    const ggml_tensor * win_base  = conv_window_base(win_cols);
    const ggml_tensor * concat    = nullptr;
    int                 concat_idx = -1;
    const int           c_end      = std::min(cgraph->n_nodes, node_idx + 16);
    for (int j = node_idx + 1; j < c_end && concat == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
            n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op == GGML_OP_CONCAT && n->src[0] == get_rows) {
            concat     = n;
            concat_idx = j;
            break;
        }
        const ggml_tensor * b = conv_window_base(n);
        if (b == hist_base || b == win_base || b == get_rows || !conv_window_keeps(n, { hist, win_cols })) {
            return false;
        }
    }
    if (concat == nullptr || ggml_get_op_params_i32(concat, 0) != 1 || concat->type != GGML_TYPE_F32 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || concat->ne[3] != 1 || !ggml_is_contiguous(concat) ||
        concat->ne[0] != channels || concat->ne[2] != n_seqs || concat->ne[1] <= 3) {
        return false;
    }

    const ggml_tensor * xt = concat->src[1];
    const int64_t       n_t = concat->ne[1] - 3;
    if (xt->type != GGML_TYPE_F32 || !conv_window_f32_strides(xt) || xt->nb[0] != sizeof(float) ||
        xt->ne[0] != channels || xt->ne[1] != n_t || xt->ne[2] != n_seqs || xt->ne[3] != 1 ||
        n_t <= 0 || n_t > INT_MAX - 7) {
        return false;
    }

    if (ggml_node_get_use_count(cgraph, concat_idx) != 2) {
        return false;
    }

    ggml_sycl_conv_window_match r;
    r.is_replay = true;
    r.get_rows  = get_rows;
    r.concat    = concat;

    const ggml_tensor * cont  = nullptr;
    const ggml_tensor * cache = nullptr;
    const int           end   = std::min(cgraph->n_nodes, concat_idx + 64);
    for (int j = concat_idx + 1; j < end && r.conv == nullptr; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_CONT && cont == nullptr && n->src[0]->op == GGML_OP_TRANSPOSE &&
            n->src[0]->src[0] == concat && (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            n->type == GGML_TYPE_F32 && ggml_is_contiguous(n) && ggml_node_has_n_uses(cgraph, j, 1)) {
            cont      = n;
            r.cont[0] = n;
        } else if (n->op == GGML_OP_CPY && r.n_slots == 0 &&
                   n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat) {
            const ggml_tensor * tail = n->src[0];
            const ggml_tensor * dst  = n->src[1];
            const int64_t       n_dst = tail->ne[1];
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || (tail->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                tail->ne[0] != channels || tail->ne[2] != n_seqs || tail->ne[3] != 1 ||
                (n_dst != 3 && n_dst != 3 + n_t) ||
                tail->nb[0] != sizeof(float) || tail->nb[1] != concat->nb[1] || tail->nb[2] != concat->nb[2] ||
                tail->view_offs != (3 + n_t - n_dst) * concat->nb[1] ||
                dst->type != GGML_TYPE_F32 || !conv_window_f32_strides(dst) || dst->nb[0] != sizeof(float) ||
                dst->ne[0] != channels || dst->ne[1] != n_dst || dst->ne[2] != n_seqs || dst->ne[3] != 1) {
                return false;
            }
            cache      = conv_window_base(dst);
            r.cpy[0]   = n;
            r.n_slots  = 1;
        } else if (n->op == GGML_OP_SSM_CONV && cont != nullptr && n->src[0] == cont) {
            r.conv     = n;
            r.conv_idx = j;
        }
    }

    if (cont == nullptr || r.n_slots != 1 || r.conv == nullptr || cache == nullptr) {
        return false;
    }

    const ggml_tensor * weights = r.conv->src[1];
    if (weights->type != GGML_TYPE_F32 || weights->ne[0] != 4 || weights->ne[1] != channels ||
        !ggml_is_contiguous(weights) || r.conv->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * x_base = conv_window_base(xt);
    const ggml_tensor * w_base = conv_window_base(weights);
    // a history that is stored over itself: one item does all rows of a channel and reads the old ones first
    const ggml_tensor * hist_dst = r.cpy[0]->src[1];
    const bool          in_place = hist->view_offs == hist_dst->view_offs && hist->nb[1] == hist_dst->nb[1] && (n_seqs == 1 || hist->nb[2] == hist_dst->nb[2]);
    if ((hist_base == cache && !in_place) || win_base == cache || x_base == cache || w_base == cache) {
        return false;
    }

    for (int j = concat_idx + 1; j < r.conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
            n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE ||
            n == cont || n == r.cpy[0]) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * b = conv_window_base(src);
            if (b == cache || b == concat || b == cont || b == get_rows) {
                return false;
            }
        }
        const ggml_tensor * b = conv_window_base(n);
        if (b == cache || b == hist_base || b == win_base || b == x_base || b == w_base ||
            !conv_window_keeps(n, { hist, win_cols, xt, weights })) {
            return false;
        }
    }

    if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.add      = cgraph->nodes[r.conv_idx + 1];
        r.silu     = cgraph->nodes[r.conv_idx + 2];
        r.last_idx = r.conv_idx + 2;
    } else if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.silu     = cgraph->nodes[r.conv_idx + 1];
        r.last_idx = r.conv_idx + 1;
    } else {
        return false;
    }
    if (r.silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(r.silu) || !conv_window_keeps(r.silu, { hist, win_cols, xt, weights })) {
        return false;
    }
    if (r.add != nullptr) {
        const ggml_tensor * bias = r.add->src[0] == r.conv ? r.add->src[1] : r.add->src[0];
        if (conv_window_base(bias) == cache) {
            return false;
        }
    }

    m = r;
    return true;
}

bool ggml_sycl_match_conv_window(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_conv_window_match & m) {
    if (!g_ggml_sycl_fuse_conv_window || !g_ggml_sycl_enable_fusion) {
        return false;
    }

    const ggml_tensor * concat = cgraph->nodes[node_idx];
    if (concat->op == GGML_OP_GET_ROWS) {
        return ggml_sycl_match_conv_window_replay(cgraph, node_idx, m);
    }
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return false;
    }

    const ggml_tensor * state = concat->src[0];
    const ggml_tensor * xt    = concat->src[1];
    if (state->type != GGML_TYPE_F32 || xt->type != GGML_TYPE_F32 || !conv_window_f32_strides(state) ||
        !conv_window_f32_strides(xt)) {
        return false;
    }

    // the kernel is written for d_conv == 4: three state columns
    const int64_t state_cols = state->ne[0];
    const int64_t channels   = concat->ne[1];
    const int64_t n_seqs     = concat->ne[2];
    if (state_cols != 3 || channels <= 0 || channels > INT_MAX - 255 ||
        xt->ne[0] <= 0 || xt->ne[0] > INT_MAX - 7 || n_seqs <= 0 || n_seqs > INT_MAX) {
        return false;
    }

    ggml_sycl_conv_window_match r;
    r.concat = concat;

    const ggml_tensor * cache   = nullptr;
    const ggml_tensor * pending = nullptr;  // a cont still waiting for its cpy
    int                 n_views = 0;

    // Check intervening nodes after the cache is known.
    const int end = std::min(cgraph->n_nodes, node_idx + 64);
    for (int j = node_idx + 1; j < end && r.conv == nullptr; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->src[0] == concat) {
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || n->ne[0] != state_cols || n->ne[1] != channels || n->ne[2] != n_seqs || n->ne[3] != 1 ||
                n->nb[1] != concat->nb[1] || n->nb[2] != concat->nb[2] || n->view_offs % sizeof(float) != 0 ||
                ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            n_views++;
        } else if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat) {
            if (pending != nullptr || r.n_slots == GGML_SYCL_CONV_WINDOW_MAX_SLOTS ||
                !ggml_node_has_n_uses(cgraph, j, 1)) {
                return false;
            }
            pending = n;
        } else if (n->op == GGML_OP_CPY && ((pending != nullptr && n->src[0] == pending) ||
                   (pending == nullptr && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat))) {
            if (r.n_slots == GGML_SYCL_CONV_WINDOW_MAX_SLOTS) {
                return false;
            }
            // dst is a [state_cols * channels, n_seqs] view of the cache rows
            const ggml_tensor * dst = n->src[1];
            if (dst->type != GGML_TYPE_F32 || dst->ne[0] != state_cols * channels || dst->ne[1] != n_seqs ||
                dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[1] < dst->ne[0] * sizeof(float)) {
                return false;
            }
            if (cache == nullptr) {
                cache = conv_window_base(dst);
            }
            // one seq stride for all slots, and the tail must stay inside one channel row
            const ggml_tensor * tail = pending != nullptr ? pending->src[0] : n->src[0];
            const int64_t s_idx = tail->view_offs / sizeof(float);
            if (conv_window_base(dst) != cache || (r.n_slots > 0 && dst->nb[1] != r.cpy[0]->src[1]->nb[1]) ||
                s_idx + state_cols > concat->ne[0]) {
                return false;
            }
            for (int p = 0; p < r.n_slots; ++p) {
                const ggml_tensor * prev = r.cpy[p]->src[1];
                if (dst->view_offs >= prev->view_offs ? dst->view_offs - prev->view_offs < ggml_nbytes(prev) :
                                                      prev->view_offs - dst->view_offs < ggml_nbytes(dst)) {
                    return false;
                }
            }
            r.cont[r.n_slots] = pending;
            r.cpy[r.n_slots]  = n;
            r.n_slots++;
            pending = nullptr;
        } else if (n->op == GGML_OP_SSM_CONV && n->src[0] == concat) {
            r.conv     = n;
            r.conv_idx = j;
        }
    }

    if (r.conv == nullptr || r.n_slots == 0 || pending != nullptr || n_views != r.n_slots ||
        ggml_node_get_use_count(cgraph, node_idx) != n_views + 1) {
        return false;
    }

    const ggml_tensor * weights = r.conv->src[1];
    if (weights->type != GGML_TYPE_F32 || weights->ne[0] != state_cols + 1 || !ggml_is_contiguous(weights) ||
        r.conv->type != GGML_TYPE_F32 || conv_window_base(weights) == cache) {
        return false;
    }

    // the window reads state and x, the kernel writes the cache: allow in-place single-slot
    // state == dst (post-#30139 build_rs view) where each work-item loads state before storing
    const ggml_tensor * state_base = conv_window_base(state);
    const ggml_tensor * x_base     = conv_window_base(xt);
    if (x_base == cache) {
        return false;
    }
    if (state_base == cache) {
        const ggml_tensor * dst0 = r.cpy[0]->src[1];
        if (r.n_slots != 1 || state->view_offs != dst0->view_offs ||
            state->nb[0] != sizeof(float) || state->nb[1] != state_cols * sizeof(float) ||
            (n_seqs > 1 && state->nb[2] != dst0->nb[1])) {
            return false;
        }
    }

    // Delayed cache copies must not cross a reader or an input write.
    for (int j = node_idx + 1; j < r.conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
            n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (std::find(r.cont, r.cont + r.n_slots, n) != r.cont + r.n_slots ||
            std::find(r.cpy, r.cpy + r.n_slots, n) != r.cpy + r.n_slots) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * b = conv_window_base(src);
            if (b == cache || b == concat || std::find(r.cont, r.cont + r.n_slots, b) != r.cont + r.n_slots) {
                return false;
            }
        }
        const ggml_tensor * b = conv_window_base(n);
        if (b == cache || b == state_base || b == x_base || !conv_window_keeps(n, { state, xt })) {
            return false;
        }
    }

    if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.add      = cgraph->nodes[r.conv_idx + 1];
        r.silu     = cgraph->nodes[r.conv_idx + 2];
        r.last_idx = r.conv_idx + 2;
    } else if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.silu     = cgraph->nodes[r.conv_idx + 1];
        r.last_idx = r.conv_idx + 1;
    } else {
        return false;
    }
    if (r.silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(r.silu) || !conv_window_keeps(r.silu, { state, xt })) {
        return false;
    }

    if (r.add != nullptr) {
        const ggml_tensor * bias = r.add->src[0] == r.conv ? r.add->src[1] : r.add->src[0];
        if (conv_window_base(bias) == cache) {
            return false;
        }
    }

    m = r;
    return true;
}

struct conv_window_slots {
    float * dst[GGML_SYCL_CONV_WINDOW_MAX_SLOTS];
    int     s_idx[GGML_SYCL_CONV_WINDOW_MAX_SLOTS];
    int     n;
};

// Decode fast path (n_t == 1, single cache slot): scalar registers only, 0 private memory.
template <bool HAS_BIAS>
static void kernel_ssm_conv_window_decode_1slot(
        queue & q, const float * state, const float * x, const float * weights, const float * bias,
        float * dst, float * cache_dst, int d_inner, int n_s, int s_idx,
        int64_t st_col, int64_t st_ch, int64_t st_seq,
        int64_t x_ch, int64_t x_seq, int64_t cache_seq) {
    constexpr int wg = 256;
    const size_t total = static_cast<size_t>(n_s) * d_inner;
    const size_t n_wg  = (total + wg - 1) / wg;

    q.parallel_for(nd_range<1>(range<1>(n_wg * wg), range<1>(wg)), [=](nd_item<1> item) {
        const size_t gid = item.get_global_id(0);
        if (gid >= total) {
            return;
        }
        const int s = n_s == 1 ? 0 : static_cast<int>(gid / d_inner);
        const int c = n_s == 1 ? static_cast<int>(gid) : static_cast<int>(gid % d_inner);

        const float * sp = state + s * st_seq + c * st_ch;
        const float   w0 = sp[0 * st_col];
        const float   w1 = sp[1 * st_col];
        const float   w2 = sp[2 * st_col];
        const float   w3 = x[s * x_seq + c * x_ch];

        const float * cw = weights + static_cast<size_t>(c) * 4;
        float sumf = w0 * cw[0] + w1 * cw[1] + w2 * cw[2] + w3 * cw[3];
        if constexpr (HAS_BIAS) {
            sumf += bias[c];
        }
        dst[static_cast<size_t>(s) * d_inner + c] = op_silu(sumf);

        float * cd = cache_dst + s * cache_seq + static_cast<size_t>(c) * 3;
        if (s_idx == 1) {
            cd[0] = w1;
            cd[1] = w2;
            cd[2] = w3;
        } else {
            cd[0] = w0;
            cd[1] = w1;
            cd[2] = w2;
        }
    });
}

// Single-slot sliding window (n_t > 1): avoids conv_window_slots array in private memory.
static void kernel_ssm_conv_window_1slot(
        queue & q, const float * state, const float * x, const float * weights, const float * bias,
        float * dst, float * slot_dst, int slot_s_idx, int d_inner, int n_t, int n_s,
        int64_t st_col, int64_t st_ch, int64_t st_seq,
        int64_t x_tok, int64_t x_ch, int64_t x_seq, int64_t cache_seq) {
    constexpr int DC = 4;
    constexpr int NC = DC - 1;
    constexpr int TT = 8;

    const int wg    = 256;
    const int c_pad = (d_inner + wg - 1) / wg * wg;
    const int n_tb  = (n_t + TT - 1) / TT;

    q.parallel_for(nd_range<3>(range<3>(n_s, n_tb, c_pad), range<3>(1, 1, wg)), [=](nd_item<3> item) {
        const int c  = static_cast<int>(item.get_global_id(2));
        const int t0 = static_cast<int>(item.get_global_id(1)) * TT;
        const int s  = static_cast<int>(item.get_global_id(0));
        if (c >= d_inner) {
            return;
        }
        const int t1 = sycl::min(t0 + TT, n_t);

        const float * sp     = state + s * st_seq + c * st_ch;
        const float * xp     = x + s * x_seq + c * x_ch;
        const auto    column = [=](int w) { return w < NC ? sp[w * st_col] : xp[(w - NC) * x_tok]; };

        float win[DC];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            win[k + 1] = column(t0 + k);
        }
        if (t0 == 0) {
            // the slot can be the state itself: only the item that reads the old columns may write the new ones
            float   tail[NC];
            float * cd = slot_dst + s * cache_seq + static_cast<size_t>(c) * NC;
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                tail[k] = column(slot_s_idx + k);
            }
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                cd[k] = tail[k];
            }
        }

        const float * cwp = weights + static_cast<size_t>(c) * DC;
        const float   cw0 = cwp[0], cw1 = cwp[1], cw2 = cwp[2], cw3 = cwp[3];
        const float   b   = bias != nullptr ? bias[c] : 0.0f;

        for (int t = t0; t < t1; ++t) {
            const float w0 = win[1];
            const float w1 = win[2];
            const float w2 = win[3];
            const float w3 = xp[t * x_tok];
            win[1] = w1;
            win[2] = w2;
            win[3] = w3;

            float sumf = w0 * cw0 + w1 * cw1 + w2 * cw2 + w3 * cw3;
            if (bias != nullptr) {
                sumf += b;
            }
            dst[(static_cast<size_t>(s) * n_t + t) * d_inner + c] = op_silu(sumf);
        }
    });
}

// Each work-item slides a four-value window over up to eight tokens.
// Token max(0, w - 3) writes cache column w, so each cache value has one writer.
static void kernel_ssm_conv_window(queue & q, const float * state, const float * x, const float * weights,
                                   const float * bias, float * dst, conv_window_slots slots, int d_inner, int n_t,
                                   int n_s, int64_t st_col, int64_t st_ch, int64_t st_seq, int64_t x_tok,
                                   int64_t x_ch, int64_t x_seq, int64_t cache_seq) {
    constexpr int DC = 4;
    constexpr int NC = DC - 1;
    constexpr int TT = 8;

    // a 3D range: 64-bit div/mod of a flat index is emulated and costs a lot at the prefill shape
    const int wg    = 256;
    const int c_pad = (d_inner + wg - 1) / wg * wg;
    const int n_tb  = (n_t + TT - 1) / TT;

    q.parallel_for(nd_range<3>(range<3>(n_s, n_tb, c_pad), range<3>(1, 1, wg)), [=](nd_item<3> item) {
        const int c  = static_cast<int>(item.get_global_id(2));
        const int t0 = static_cast<int>(item.get_global_id(1)) * TT;
        const int s  = static_cast<int>(item.get_global_id(0));
        if (c >= d_inner) {
            return;
        }
        const int t1 = sycl::min(t0 + TT, n_t);

        const float * sp = state + s * st_seq + c * st_ch;
        const float * xp = x + s * x_seq + c * x_ch;

        float win[DC];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const int w = t0 + k;
            win[k + 1] = w < NC ? sp[w * st_col] : xp[(w - NC) * x_tok];
        }

        float cw[DC];
#pragma unroll
        for (int k = 0; k < DC; ++k) {
            cw[k] = weights[static_cast<size_t>(c) * DC + k];
        }
        const float b = bias != nullptr ? bias[c] : 0.0f;

        for (int t = t0; t < t1; ++t) {
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                win[k] = win[k + 1];
            }
            win[NC] = xp[t * x_tok];

            float sumf = 0.0f;
#pragma unroll
            for (int k = 0; k < DC; ++k) {
                sumf += win[k] * cw[k];
            }
            if (bias != nullptr) {
                sumf += b;
            }
            dst[(static_cast<size_t>(s) * n_t + t) * d_inner + c] = op_silu(sumf);

            // constant win[] indices keep the window in registers
            for (int p = 0; p < slots.n; ++p) {
                float * cd = slots.dst[p] + s * cache_seq + static_cast<size_t>(c) * NC;
#pragma unroll
                for (int k = 0; k < DC; ++k) {
                    const int w = t + k;
                    const int j = w - slots.s_idx[p];
                    if (j >= 0 && j < NC && sycl::max(w - NC, 0) == t) {
                        cd[j] = win[k];
                    }
                }
            }
        }
    });
}

template <bool HAS_BIAS>
static void kernel_ssm_conv_window_replay(
        queue & q, const float * hist, const int32_t * win_cols, const float * x,
        const float * weights, const float * bias, float * dst, float * hist_dst,
        int d_inner, int n_t, int n_s, int n_dst,
        int64_t h_col, int64_t h_seq, int64_t wc_seq,
        int64_t x_tok, int64_t x_seq,
        int64_t hd_col, int64_t hd_seq) {
    constexpr int wg = 256;
    const int c_pad = (d_inner + wg - 1) / wg * wg;

    q.parallel_for(nd_range<2>(range<2>(n_s, c_pad), range<2>(1, wg)), [=](nd_item<2> item) {
        const int s = static_cast<int>(item.get_global_id(0));
        const int c = static_cast<int>(item.get_global_id(1));
        if (c >= d_inner) {
            return;
        }

        const int32_t * wc = win_cols + s * wc_seq;
        const float *   hp = hist + s * h_seq + c;
        float w0 = hp[wc[0] * h_col];
        float w1 = hp[wc[1] * h_col];
        float w2 = hp[wc[2] * h_col];

        float * hd = hist_dst + s * hd_seq + c;
        if (n_dst > 3) {
            hd[0 * hd_col] = w0;
            hd[1 * hd_col] = w1;
            hd[2 * hd_col] = w2;
        }

        const float * cwp = weights + static_cast<size_t>(c) * 4;
        const float   cw0 = cwp[0], cw1 = cwp[1], cw2 = cwp[2], cw3 = cwp[3];
        const float   b   = HAS_BIAS ? bias[c] : 0.0f;
        const float * xp  = x + s * x_seq + c;
        float *       dp  = dst + static_cast<size_t>(s) * n_t * d_inner + c;

        for (int t = 0; t < n_t; ++t) {
            const float w3 = xp[t * x_tok];
            float sumf = w0 * cw0 + w1 * cw1 + w2 * cw2 + w3 * cw3;
            if constexpr (HAS_BIAS) {
                sumf += b;
            }
            dp[static_cast<size_t>(t) * d_inner] = op_silu(sumf);
            if (n_dst > 3) {
                hd[(3 + t) * hd_col] = w3;
            }
            w0 = w1;
            w1 = w2;
            w2 = w3;
        }
        if (n_dst == 3) {
            hd[0 * hd_col] = w0;
            hd[1 * hd_col] = w1;
            hd[2 * hd_col] = w2;
        }
    });
}

void ggml_sycl_ssm_conv_window(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_window_match & m) {
    if (m.is_replay) {
        const ggml_tensor * hist     = m.get_rows->src[0];
        const ggml_tensor * win_cols = m.get_rows->src[1];
        const ggml_tensor * xt       = m.concat->src[1];
        const ggml_tensor * hist_dst = m.cpy[0]->src[1];

        const int d_inner = m.concat->ne[0];
        const int n_t     = xt->ne[1];
        const int n_s     = m.concat->ne[2];
        const int n_dst   = hist_dst->ne[1];

        GGML_ASSERT(m.conv->ne[0] == d_inner && m.conv->ne[1] == n_t && m.conv->ne[2] == n_s);

        const float * bias = nullptr;
        if (m.add != nullptr) {
            const ggml_tensor * bias_t = (m.add->src[0] == m.conv) ? m.add->src[1] : m.add->src[0];
            bias = static_cast<const float *>(bias_t->data);
        }

        constexpr int64_t fs = sizeof(float);
        const int64_t wc_seq = win_cols->ne[1] > 1 ? static_cast<int64_t>(win_cols->nb[1] / sizeof(int32_t)) : 0;
        auto launch = [&](auto has_bias) {
            kernel_ssm_conv_window_replay<decltype(has_bias)::value>(
                *ctx.stream(), static_cast<const float *>(hist->data),
                static_cast<const int32_t *>(win_cols->data), static_cast<const float *>(xt->data),
                static_cast<const float *>(m.conv->src[1]->data), bias,
                static_cast<float *>(m.silu->data), static_cast<float *>(hist_dst->data),
                d_inner, n_t, n_s, n_dst,
                hist->nb[1] / fs, hist->nb[2] / fs, wc_seq,
                xt->nb[1] / fs, xt->nb[2] / fs,
                hist_dst->nb[1] / fs, hist_dst->nb[2] / fs);
        };
        if (bias != nullptr) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
        return;
    }

    const ggml_tensor * state = m.concat->src[0];
    const ggml_tensor * xt    = m.concat->src[1];

    const int d_inner = m.concat->ne[1];
    const int n_t     = xt->ne[0];
    const int n_s     = m.concat->ne[2];

    GGML_ASSERT(m.conv->ne[0] == d_inner && m.conv->ne[1] == n_t && m.conv->ne[2] == n_s);

    const float * bias = nullptr;
    if (m.add != nullptr) {
        const ggml_tensor * bias_t = (m.add->src[0] == m.conv) ? m.add->src[1] : m.add->src[0];
        bias = static_cast<const float *>(bias_t->data);
    }

    constexpr int64_t fs = sizeof(float);
    if (m.n_slots == 1) {
        const ggml_tensor * tail = m.cpy[0]->src[0];
        if (tail->op == GGML_OP_CONT) {
            tail = tail->src[0];
        }
        float *   slot_dst   = static_cast<float *>(m.cpy[0]->src[1]->data);
        const int slot_s_idx = static_cast<int>(tail->view_offs / sizeof(float));

        if (n_t == 1) {
            auto launch = [&](auto has_bias) {
                kernel_ssm_conv_window_decode_1slot<decltype(has_bias)::value>(
                    *ctx.stream(), static_cast<const float *>(state->data),
                    static_cast<const float *>(xt->data), static_cast<const float *>(m.conv->src[1]->data),
                    bias, static_cast<float *>(m.silu->data), slot_dst, d_inner, n_s, slot_s_idx,
                    state->nb[0] / fs, state->nb[1] / fs, state->nb[2] / fs,
                    xt->nb[1] / fs, xt->nb[2] / fs, m.cpy[0]->src[1]->nb[1] / fs);
            };
            if (bias != nullptr) {
                launch(std::true_type{});
            } else {
                launch(std::false_type{});
            }
            return;
        }

        kernel_ssm_conv_window_1slot(
            *ctx.stream(), static_cast<const float *>(state->data),
            static_cast<const float *>(xt->data), static_cast<const float *>(m.conv->src[1]->data),
            bias, static_cast<float *>(m.silu->data), slot_dst, slot_s_idx, d_inner, n_t, n_s,
            state->nb[0] / fs, state->nb[1] / fs, state->nb[2] / fs,
            xt->nb[0] / fs, xt->nb[1] / fs, xt->nb[2] / fs, m.cpy[0]->src[1]->nb[1] / fs);
        return;
    }

    conv_window_slots slots = {};
    slots.n = m.n_slots;
    for (int p = 0; p < m.n_slots; ++p) {
        const ggml_tensor * tail = m.cpy[p]->src[0];
        if (tail->op == GGML_OP_CONT) {
            tail = tail->src[0];
        }
        slots.dst[p]   = static_cast<float *>(m.cpy[p]->src[1]->data);
        slots.s_idx[p] = static_cast<int>(tail->view_offs / sizeof(float));
    }

    kernel_ssm_conv_window(*ctx.stream(), static_cast<const float *>(state->data),
                           static_cast<const float *>(xt->data), static_cast<const float *>(m.conv->src[1]->data),
                           bias, static_cast<float *>(m.silu->data), slots, d_inner, n_t, n_s, state->nb[0] / fs,
                           state->nb[1] / fs, state->nb[2] / fs, xt->nb[0] / fs, xt->nb[1] / fs, xt->nb[2] / fs,
                           m.cpy[0]->src[1]->nb[1] / fs);
}
