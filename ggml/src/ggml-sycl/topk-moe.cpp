#include <cfloat>
#include <initializer_list>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "topk-moe.hpp"
#include "inkling2.hpp"
#include "dmmv.hpp"

// SYCL port of ggml-cuda/topk-moe.cu. The kernel is a translation of the CUDA no-bias, no-PDL
// path of topk_moe_cuda; the fusion-detection helpers below are ported near-verbatim from
// ggml-cuda.cu (pure graph / pointer inspection, backend-agnostic). Bias is not implemented here:
// if a routing bias is detected, the fusion is declined and the eager path runs unchanged.

struct ggml_sycl_topk_moe_args {
    bool sigmoid{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool scale{};
};

struct topk_moe_config {
    bool use_sigmoid;
    bool with_norm;
    bool delayed_softmax;
};

// warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path
template <int experts_per_thread, bool use_limit>
static inline void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = sycl::fmax(max_val, vals[i]);
        }
    }
    max_val = warp_reduce_max<WARP_SIZE>(max_val);

    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = sycl::native::exp(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }
    sum = warp_reduce_sum<WARP_SIZE>(sum);

    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = lane + i * WARP_SIZE;
        if (!use_limit || idx < limit) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
static inline void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        const float v     = vals[i];
        const float t     = sycl::native::exp(-sycl::fabs(v));
        vals[i]           = active ? (v >= 0.0f ? 1.0f : t) / (1.0f + t) : -INFINITY;
    }
}

/*
    This kernel does the following:
    1. optionally softmax/sigmoid over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as a fusion of the softmax->top-k->get_rows pipeline for MoE models.
    One sub-group handles one row/token, mirroring topk_moe_cuda's one-warp-per-row layout.
*/
template <int n_experts, bool small_k>
static void topk_moe_kernel(const float * __restrict__ logits,
                            float * __restrict__       weights,
                            int32_t * __restrict__     ids,
                            const int                  n_rows,
                            const int                  n_expert_used,
                            const float                clamp_val,
                            const float                scale_val,
                            const topk_moe_config      config) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int row       = item_ct1.get_group(0);
    if (row >= n_rows) {
        return;
    }
    const int lane = item_ct1.get_local_id(0);

    logits  += (size_t) n_experts * row;
    weights += (size_t) n_expert_used * row;
    ids     += (size_t) n_experts * row;  // ids row stride is n_experts (matches the argsort tensor)

    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;

    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + lane;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
            softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs. NaN comparisons
    // always return false, which would cause the same expert to be selected repeatedly.
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (sycl::isnan(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    const sycl::sub_group sg = item_ct1.get_sub_group();

    if constexpr (small_k) {
        // Hold selected weights in one register per lane so no array spill occurs at n_experts=256.
        float wt_sum = 0.f;
        float out_w  = 0.f;

        for (int k = 0; k < n_expert_used; k++) {
            float max_val    = wt[0];
            int   max_expert = lane;
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const float val    = dpct::permute_sub_group_by_xor(sg, max_val, mask);
                const int   expert = dpct::permute_sub_group_by_xor(sg, max_expert, mask);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            const bool match_expert = (max_expert & (WARP_SIZE - 1)) == lane;
            const int  target_blk   = max_expert / WARP_SIZE;
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                wt[i] = (match_expert && i == target_blk) ? -INFINITY : wt[i];
            }
            if (lane == 0) {
                ids[k] = max_expert;
            }
            if (config.with_norm) {
                wt_sum += max_val;
            }
            if (lane == k) {
                out_w = max_val;
            }
        }

        if (config.with_norm) {
            wt_sum = sycl::fmax(wt_sum, clamp_val);
            out_w *= (1.0f / wt_sum);
        }
        if (config.delayed_softmax) {
            float ow[1] = { out_w };
            softmax_warp_inplace<1, true>(ow, n_expert_used, lane);
            out_w = ow[0];
        }
        if (lane < n_expert_used) {
            weights[lane] = out_w * scale_val;
        }
        return;
    }

    float wt_sum = 0.f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;
#pragma unroll
        for (int i = 1; i < experts_per_thread; i++) {
            const int expert = lane + i * WARP_SIZE;
            if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float val    = dpct::permute_sub_group_by_xor(sg, max_val, mask);
            const int   expert = dpct::permute_sub_group_by_xor(sg, max_expert, mask);
            if (val > max_val || (val == max_val && expert < max_expert)) {
                max_val    = val;
                max_expert = expert;
            }
        }

        const bool match_expert = (max_expert & (WARP_SIZE - 1)) == lane;
        const int  target_blk   = max_expert / WARP_SIZE;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            wt[i] = (match_expert && i == target_blk) ? -INFINITY : wt[i];
        }
        if (match_expert) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
        const bool match_k = (k & (WARP_SIZE - 1)) == lane;
        if constexpr (experts_per_thread == 1) {
            if (match_k) {
                output_weights[0] = max_val;
            }
        } else {
            const int k_blk = k / WARP_SIZE;
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                output_weights[i] = (match_k && i == k_blk) ? max_val : output_weights[i];
            }
        }
    }

    if (config.with_norm) {
        wt_sum          = warp_reduce_sum<WARP_SIZE>(wt_sum);
        wt_sum          = sycl::fmax(wt_sum, clamp_val);
        const float inv = 1.0f / wt_sum;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * WARP_SIZE + lane;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template <int n_experts, bool aligned16, int K_USED = 0, int SG = WARP_SIZE>
static void topk_moe_softmax_norm_fast_kernel(const float * __restrict__ logits,
                                              float * __restrict__       weights,
                                              int32_t * __restrict__     ids,
                                              const int                  n_rows,
                                              const int                  n_expert_used,
                                              const float                scale_val) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int row      = item_ct1.get_group(0);
    if (row >= n_rows) {
        return;
    }
    constexpr int experts_per_thread = n_experts / SG;
    const int     lane               = item_ct1.get_local_id(0);

    logits  += (size_t) n_experts * row;
    weights += (size_t) n_expert_used * row;
    ids     += (size_t) n_experts * row;

    float wt[experts_per_thread];
    if constexpr (aligned16 && (experts_per_thread % 4 == 0)) {
        const sycl::float4 * l4 = reinterpret_cast<const sycl::float4 *>(logits);
#pragma unroll
        for (int v = 0; v < experts_per_thread / 4; ++v) {
            const sycl::float4 ld = l4[v * SG + lane];
            wt[v * 4 + 0] = sycl::isnan(ld.x()) ? -FLT_MAX : ld.x();
            wt[v * 4 + 1] = sycl::isnan(ld.y()) ? -FLT_MAX : ld.y();
            wt[v * 4 + 2] = sycl::isnan(ld.z()) ? -FLT_MAX : ld.z();
            wt[v * 4 + 3] = sycl::isnan(ld.w()) ? -FLT_MAX : ld.w();
        }
    } else {
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const float ld = logits[i * SG + lane];
            wt[i]          = sycl::isnan(ld) ? -FLT_MAX : ld;
        }
    }

    const sycl::sub_group sg = item_ct1.get_sub_group();
    // Skip full-row softmax when clamp_val <= n_expert_used / n_experts; exp cancels out on top-K winners.
    const int k_used = K_USED > 0 ? K_USED : n_expert_used;
    uint32_t  alive_mask = (experts_per_thread >= 32) ? 0xFFFFFFFFu : ((1u << (experts_per_thread & 31)) - 1u);
    float     out_z  = 0.0f;
    int32_t   out_id = 0;
    float     max_z  = -INFINITY;

#pragma unroll
    for (int k = 0; k < k_used; ++k) {
        float max_val    = -INFINITY;
        int   max_expert = n_experts;
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            if ((alive_mask & (1u << i)) != 0u) {
                const float v = wt[i];
                const int   e = (aligned16 && (experts_per_thread % 4 == 0))
                    ? ((i >> 2) * SG + lane) * 4 + (i & 3)
                    : (i * SG + lane);
                if (v > max_val || (v == max_val && e < max_expert)) {
                    max_val    = v;
                    max_expert = e;
                }
            }
        }
#pragma unroll
        for (int mask = SG / 2; mask > 0; mask >>= 1) {
            const float val = dpct::permute_sub_group_by_xor(sg, max_val, mask);
            const int   exp = dpct::permute_sub_group_by_xor(sg, max_expert, mask);
            if (val > max_val || (val == max_val && exp < max_expert)) {
                max_val    = val;
                max_expert = exp;
            }
        }

        if (k == 0) {
            max_z = max_val;
        }
        if (lane == k) {
            out_z  = max_val;
            out_id = max_expert;
        }
        if constexpr (aligned16 && (experts_per_thread % 4 == 0)) {
            const int max_q = max_expert >> 2;
            if ((max_q & (SG - 1)) == lane) {
                const int target_i = (max_q / SG) * 4 + (max_expert & 3);
                alive_mask &= ~(1u << target_i);
            }
        } else {
            const bool match_lane = (max_expert & (SG - 1)) == lane;
            const int  target_i   = max_expert / SG;
            if (match_lane) {
                alive_mask &= ~(1u << target_i);
            }
        }
    }

    const float w_unnorm = (lane < k_used && out_z > -INFINITY && sycl::isfinite(max_z))
        ? sycl::native::exp2((out_z - max_z) * 1.4426950408889634f)
        : 0.0f;
    const float w_sum     = sycl::reduce_over_group(sg, w_unnorm, sycl::plus<float>());
    const float inv_w_sum = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    if (lane < k_used) {
        ids[lane]     = out_id;
        weights[lane] = (w_unnorm * inv_w_sum) * scale_val;
    }
}

template <int n_experts>
static void launch_topk_moe(queue_ptr stream, const float * logits, float * weights, int32_t * ids, int n_rows,
                            int n_expert_used, float clamp_val, float scale_val, const topk_moe_config & config) {
    if constexpr (n_experts >= WARP_SIZE && (n_experts % WARP_SIZE) == 0 && (n_experts / WARP_SIZE) <= 32) {
        if (!config.use_sigmoid && !config.delayed_softmax && config.with_norm &&
            n_expert_used >= 1 && n_expert_used <= WARP_SIZE && clamp_val <= (float) n_expert_used / (float) n_experts) {
            const sycl::range<1> block_dims(WARP_SIZE);
            const sycl::range<1> block_nums(n_rows);
            if (((uintptr_t) logits & 15u) == 0) {
                if (n_expert_used == 8) {
                    stream->parallel_for(
                        sycl::nd_range<1>(block_nums * block_dims, block_dims),
                        [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                            topk_moe_softmax_norm_fast_kernel<n_experts, true, 8, WARP_SIZE>(
                                logits, weights, ids, n_rows, 8, scale_val);
                            GGML_UNUSED(item_ct1);
                        });
                } else {
                    stream->parallel_for(
                        sycl::nd_range<1>(block_nums * block_dims, block_dims),
                        [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                            topk_moe_softmax_norm_fast_kernel<n_experts, true, 0, WARP_SIZE>(
                                logits, weights, ids, n_rows, n_expert_used, scale_val);
                            GGML_UNUSED(item_ct1);
                        });
                }
            } else {
                stream->parallel_for(
                    sycl::nd_range<1>(block_nums * block_dims, block_dims),
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        topk_moe_softmax_norm_fast_kernel<n_experts, false, 0, WARP_SIZE>(
                            logits, weights, ids, n_rows, n_expert_used, scale_val);
                        GGML_UNUSED(item_ct1);
                    });
            }
            return;
        }
    }
    const sycl::range<1> block_dims(WARP_SIZE);
    const sycl::range<1> block_nums(n_rows);
    if (n_expert_used <= WARP_SIZE) {
        stream->parallel_for(
            sycl::nd_range<1>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                topk_moe_kernel<n_experts, true>(logits, weights, ids, n_rows, n_expert_used, clamp_val,
                                                 scale_val, config);
                GGML_UNUSED(item_ct1);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<1>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                topk_moe_kernel<n_experts, false>(logits, weights, ids, n_rows, n_expert_used, clamp_val,
                                                  scale_val, config);
                GGML_UNUSED(item_ct1);
            });
    }
}

static void ggml_sycl_op_topk_moe(ggml_backend_sycl_context &     ctx,
                                  const ggml_tensor *             logits,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             clamp,
                                  const ggml_tensor *             scale,
                                  const ggml_sycl_topk_moe_args & args) {
    GGML_ASSERT(logits->type  == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type     == GGML_TYPE_I32);

    const int n_experts     = logits->ne[0];
    const int n_rows        = logits->ne[1];
    const int n_expert_used = weights->ne[1];

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;

    const bool  with_norm = clamp != nullptr;
    const float clamp_val = clamp ? ggml_get_op_params_f32(clamp, 0) : -INFINITY;
    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    topk_moe_config config;
    config.use_sigmoid     = args.sigmoid;
    config.with_norm       = with_norm;
    config.delayed_softmax = args.delayed_softmax;

    queue_ptr stream = ctx.stream();
    ggml_sycl_set_device(ctx.device);

    switch (n_experts) {
        case 1:
            launch_topk_moe<1>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                               config);
            break;
        case 2:
            launch_topk_moe<2>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                               config);
            break;
        case 4:
            launch_topk_moe<4>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                               config);
            break;
        case 8:
            launch_topk_moe<8>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                               config);
            break;
        case 16:
            launch_topk_moe<16>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                config);
            break;
        case 32:
            launch_topk_moe<32>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                config);
            break;
        case 64:
            launch_topk_moe<64>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                config);
            break;
        case 128:
            launch_topk_moe<128>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                 config);
            break;
        case 256:
            launch_topk_moe<256>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                 config);
            break;
        case 512:
            launch_topk_moe<512>(stream, logits_d, weights_d, ids_d, n_rows, n_expert_used, clamp_val, scale_val,
                                 config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

static bool ggml_sycl_should_use_topk_moe(const ggml_tensor * gating_op, const ggml_tensor * weights,
                                          const ggml_tensor * logits, const ggml_tensor * ids) {
    const int n_expert = ids->nb[1] / ids->nb[0];
    if ((n_expert & (n_expert - 1)) != 0 || n_expert > 512) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        float scale    = 1.0f;
        float max_bias = 0.0f;

        memcpy(&scale, (const float *) gating_op->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) gating_op->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(gating_op->src[0])) {
            return false;
        }
        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }
        // don't fuse when masks or sinks are present
        if (gating_op->src[1] || gating_op->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(gating_op) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
    }

    return true;
}

// ported from ggml_cuda_topk_moe_fusion - pure graph inspection, backend-agnostic
static bool ggml_sycl_topk_moe_fusion(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_topk_moe_args & args) {
    args = ggml_sycl_topk_moe_args{};

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(nodes[node_idx]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        args.sigmoid = true;
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT -> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // at this point we can check for norm + scale; everything is now at least valid up to the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        // check RESHAPE -> SUM_ROWS -> CLAMP -> DIV -> RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// ported from ggml_cuda_check_fusion_memory_ranges - pure pointer/range inspection
// may_alias is a src that the fused kernel reads completely before it writes over it
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
bool ggml_sycl_check_fusion_memory_ranges(const ggml_cgraph * cgraph, const int node_idx, const int node_count,
                                          const int * out_nodes, const int out_count, const bool is_topk_moe,
                                          const ggml_tensor * may_alias) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // loop over all srcs of all nodes in the fusion. If the src overlaps the destination and
            // the src is not an intermediate node that's being elided, then disable fusion.
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) &&
                     ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

static int ggml_sycl_fuse_router_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
#if defined(GGML_SYCL_DMMV_HAS_ESIMD)
    if (!g_ggml_sycl_enable_esimd || i + 1 >= cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor * logits = cgraph->nodes[i];
    if (logits->op != GGML_OP_MUL_MAT || !logits->src[0] || !logits->src[1]) {
        return 0;
    }

    const ggml_tensor * W   = logits->src[0];
    const ggml_tensor * act = logits->src[1];
    const ggml_backend_buffer_type_t dev_buft = ggml_backend_sycl_buffer_type(ctx.device);
    if (W->type != GGML_TYPE_F32 || act->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(W) || !ggml_is_contiguous(act) || !ggml_is_contiguous(logits) ||
        W->ne[0] != 2048 || W->ne[1] != 256 || W->ne[2] != 1 || W->ne[3] != 1 ||
        act->ne[0] != 2048 || act->ne[1] != 1 || act->ne[2] != 1 || act->ne[3] != 1 ||
        logits->ne[0] != 256 || logits->ne[1] != 1 || logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ((uintptr_t) logits->data & 15u) != 0 || ((uintptr_t) W->data & 15u) != 0 ||
        ggml_prec_get_acc(logits) != GGML_PREC_UNDEFINED ||
        !W->buffer || W->buffer->buft != dev_buft ||
        !act->buffer || act->buffer->buft != dev_buft ||
        !logits->buffer || logits->buffer->buft != dev_buft) {
        return 0;
    }

    ggml_tensor * softmax = cgraph->nodes[i + 1];
    if (softmax->op != GGML_OP_SOFT_MAX || softmax->src[0] != logits) {
        return 0;
    }

    ggml_sycl_topk_moe_args args;
    if (!ggml_sycl_topk_moe_fusion(cgraph, i + 1, args)) {
        return 0;
    }
    if (args.prob_bias || args.sigmoid || args.delayed_softmax || !args.norm) {
        return 0;
    }

    ggml_op ops_mm[17];
    int     n_ops = 0;
    ops_mm[n_ops++] = GGML_OP_MUL_MAT;
    ops_mm[n_ops++] = GGML_OP_SOFT_MAX;
    ops_mm[n_ops++] = GGML_OP_RESHAPE;
    ops_mm[n_ops++] = GGML_OP_ARGSORT;
    ops_mm[n_ops++] = GGML_OP_VIEW;
    ops_mm[n_ops++] = GGML_OP_GET_ROWS;
    ggml_tensor * ids = cgraph->nodes[i + 4];
    int out_nodes[2] = { i + 4, 0 };

    ops_mm[n_ops++] = GGML_OP_RESHAPE;
    ops_mm[n_ops++] = GGML_OP_SUM_ROWS;
    ops_mm[n_ops++] = GGML_OP_CLAMP;
    const ggml_tensor * clamp = cgraph->nodes[i + n_ops - 1];
    ops_mm[n_ops++] = GGML_OP_DIV;
    ops_mm[n_ops++] = GGML_OP_RESHAPE;
    const ggml_tensor * scale = nullptr;
    if (args.scale) {
        ops_mm[n_ops++] = GGML_OP_SCALE;
        scale = cgraph->nodes[i + n_ops - 1];
    }
    ggml_tensor * weights = cgraph->nodes[i + n_ops - 1];
    out_nodes[1] = i + n_ops - 1;

    if (weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        weights->ne[1] != 8 || ids->nb[1] / ggml_type_size(ids->type) != 256 ||
        !ggml_sycl_should_use_topk_moe(softmax, weights, logits, ids)) {
        return 0;
    }
    const float clamp_val = ggml_get_op_params_f32(clamp, 0);
    if (clamp_val > 8.0f / 256.0f) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, (size_t) n_ops, ops_mm, out_nodes, 2) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i + 1, n_ops - 1, out_nodes, 2, true)) {
        return 0;
    }

    auto overlap_check = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t as = (uintptr_t) a->data;
        const uintptr_t ae = as + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const uintptr_t bs = (uintptr_t) b->data;
        const uintptr_t be = bs + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
        return (bs < ae && as < be);
    };
    if (overlap_check(ids, W) || overlap_check(ids, act) ||
        overlap_check(weights, W) || overlap_check(weights, act) ||
        overlap_check(logits, W) || overlap_check(logits, act)) {
        return 0;
    }

    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    queue_ptr   stream    = ctx.stream();
    ggml_sycl_set_device(ctx.device);
    ggml_sycl_mul_mat_vec_f32_topk_moe_esimd(
        ctx.get_group_counters(stream)->router_done, (const float *) W->data, (const float *) act->data,
        (float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
        (int) W->ne[0], (int) W->ne[1], scale_val, stream);
    return n_ops - 1;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return 0;
#endif
}

int ggml_sycl_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    if (int n = ggml_sycl_fuse_router_topk_moe(ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_sycl_try_fuse_inkling2(ctx, cgraph, i)) {
        return n;
    }

    return ggml_sycl_fuse_topk_moe(ctx, cgraph, i);
}

int ggml_sycl_fuse_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    if (node->op != GGML_OP_UNARY && node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_ARGSORT) {
        return 0;
    }

    ggml_sycl_topk_moe_args args;
    if (!ggml_sycl_topk_moe_fusion(cgraph, i, args)) {
        return 0;
    }

    // this kernel implements the no-bias path only; decline anything with a routing bias
    if (args.prob_bias) {
        return 0;
    }

    const ggml_tensor * logits  = node->src[0];
    ggml_tensor *       weights = nullptr;
    ggml_tensor *       ids     = nullptr;
    const ggml_tensor * clamp   = nullptr;
    const ggml_tensor * scale   = nullptr;

    ggml_op ops[16];
    int     n_ops = 0;
    int     out_nodes[2];

    if (!args.delayed_softmax) {
        const ggml_op gating_op = args.sigmoid ? GGML_OP_UNARY : GGML_OP_SOFT_MAX;
        ops[n_ops++] = gating_op;
        ops[n_ops++] = GGML_OP_RESHAPE;
        ops[n_ops++] = GGML_OP_ARGSORT;
        ops[n_ops++] = GGML_OP_VIEW;
        ops[n_ops++] = GGML_OP_GET_ROWS;
        out_nodes[0] = i + 3;
        ids          = cgraph->nodes[i + 3];

        if (args.norm) {
            ops[n_ops++] = GGML_OP_RESHAPE;
            ops[n_ops++] = GGML_OP_SUM_ROWS;
            ops[n_ops++] = GGML_OP_CLAMP;
            ops[n_ops++] = GGML_OP_DIV;
            ops[n_ops++] = GGML_OP_RESHAPE;
            clamp = cgraph->nodes[i + n_ops - 3];
        }
        if (args.scale) {
            ops[n_ops++] = GGML_OP_SCALE;
            scale = cgraph->nodes[i + n_ops - 1];
        }

        weights      = cgraph->nodes[i + n_ops - 1];
        out_nodes[1] = i + n_ops - 1;

        if (ggml_can_fuse_subgraph(cgraph, i, (size_t) n_ops, ops, out_nodes, 2) &&
            ggml_sycl_should_use_topk_moe(node, weights, logits, ids) &&
            ggml_sycl_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
            ggml_sycl_op_topk_moe(ctx, logits, weights, ids, clamp, scale, args);
            return n_ops - 1;
        }
    } else if (!args.norm && !args.prob_bias) {
        // gpt-oss style: argsort -> view -> get_rows -> reshape -> softmax -> reshape, no norm/bias
        ops[n_ops++] = GGML_OP_ARGSORT;
        ops[n_ops++] = GGML_OP_VIEW;
        ops[n_ops++] = GGML_OP_GET_ROWS;
        ops[n_ops++] = GGML_OP_RESHAPE;
        ops[n_ops++] = GGML_OP_SOFT_MAX;
        ops[n_ops++] = GGML_OP_RESHAPE;
        weights                     = cgraph->nodes[i + 5];
        ids                         = cgraph->nodes[i + 1];
        const ggml_tensor * softmax = cgraph->nodes[i + 4];
        out_nodes[0]                = i + 1;
        out_nodes[1]                = i + 5;

        if (ggml_can_fuse_subgraph(cgraph, i, (size_t) n_ops, ops, out_nodes, 2) &&
            ggml_sycl_should_use_topk_moe(softmax, weights, logits, ids) &&
            ggml_sycl_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
            ggml_sycl_op_topk_moe(ctx, logits, weights, ids, clamp, scale, args);
            return n_ops - 1;
        }
    }

    return 0;
}
