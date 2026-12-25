#include "fusion.hpp"
#include "binbcast.hpp"
#include "dsv4-hc.hpp"
#include "element_wise.hpp"
#include "fwht.hpp"
#include "gated_delta_net.hpp"
#include "ggml-backend-impl.h"
#include "lightning-indexer.hpp"
#include "mmvq.hpp"
#include "norm.hpp"
#include "rope.hpp"
#include "set_rows.hpp"
#include "top-k-mask.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static size_t sycl_tensor_span_bytes(const ggml_tensor * t) {
    if (ggml_is_empty(t)) {
        return 0;
    }
    size_t span = ggml_type_size(t->type);
    const int64_t blck = ggml_blck_size(t->type);
    if (t->ne[0] > blck) {
        span += ((size_t) (t->ne[0] - 1) / (size_t) blck) * t->nb[0];
    }
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            span += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ggml_nbytes(t));
}

bool ggml_sycl_spans_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return true;
    }
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b->data);
    return ab + sycl_tensor_span_bytes(a) <= bb || bb + sycl_tensor_span_bytes(b) <= ab;
}

const ggml_tensor * ggml_sycl_view_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

bool ggml_sycl_is_idle(const ggml_tensor * node) {
    return ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
           node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
}

static int sycl_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

int ggml_sycl_gather_run(ggml_cgraph * cgraph, const std::vector<const ggml_tensor *> & nodes, ggml_backend_graph_optimize_params * params) {
    const int last  = sycl_node_idx(cgraph, nodes.back(), 0, cgraph->n_nodes);
    int       first = last;
    for (const ggml_tensor * t : nodes) {
        const int j = sycl_node_idx(cgraph, t, 0, last + 1);
        if (j < 0) {
            return -1;
        }
        first = std::min(first, j);
    }

    std::unordered_set<const ggml_tensor *> members(nodes.begin(), nodes.end());
    std::unordered_set<const ggml_tensor *> touched;  // the memory that the run has used so far
    std::vector<ggml_tensor *>              run, others;
    for (int j = first; j <= last; ++j) {
        ggml_tensor * t         = cgraph->nodes[j];
        const bool    is_reader = std::any_of(t->src, t->src + GGML_MAX_SRC, [&](const ggml_tensor * src) { return src != nullptr && members.count(src) > 0; });
        if (members.count(t) == 0 && !is_reader) {
            // it will run before the nodes of the run that are in front of it now
            if (!ggml_sycl_is_idle(t) && t->view_src != nullptr && touched.count(ggml_sycl_view_root(t)) > 0) {
                return -1;
            }
            others.push_back(t);
            continue;
        }
        if (members.insert(t).second && !ggml_sycl_is_idle(t)) {
            return -1;
        }
        run.push_back(t);
        for (const ggml_tensor * src : t->src) {
            if (src != nullptr) {
                touched.insert(ggml_sycl_view_root(src));
            }
        }
    }

    std::copy(others.begin(), others.end(), cgraph->nodes + first);
    std::copy(run.begin(), run.end(), cgraph->nodes + first + others.size());
    for (const ggml_tensor * t : touched) {
        if (members.count(t) == 0) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), run.back());
        }
    }
    return last;
}

int ggml_sycl_match_run(const ggml_cgraph * cgraph, int i, const std::vector<const ggml_tensor *> & nodes) {
    const ggml_tensor *                          out = nodes.back();
    std::unordered_map<const ggml_tensor *, int> uses;  // of the results in the run
    size_t                                       n_found = 0;
    int                                          end     = i;
    while (n_found < nodes.size()) {
        if (end == cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * t = cgraph->nodes[end++];
        if (!ggml_sycl_is_idle(t)) {
            if (std::find(nodes.begin(), nodes.end(), t) == nodes.end()) {
                return 0;
            }
            ++n_found;
        }
        for (const ggml_tensor * src : t->src) {
            const auto it = uses.find(src);
            if (it != uses.end()) {
                ++it->second;
            } else if (!ggml_sycl_spans_disjoint(out, src)) {
                return 0;
            }
        }
        uses.emplace(t, 0);
    }
    for (int j = i; j < end - 1; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == out || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || uses[t] != ggml_node_get_use_count(cgraph, j)) {
            return 0;
        }
    }
    return cgraph->nodes[end - 1] == out ? end - i : 0;
}

static bool sycl_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data || ggml_sycl_spans_disjoint(a, b);
}

// mul_mat(gate) + mul_mat(up) + GLU: graph shape and tensor properties only. Backend state
// (weight layout, split buffers, DMMV) is checked by ggml_sycl_op_mul_mat_glu_fused().
static bool ggml_sycl_should_fuse_mul_mat_glu(const ggml_tensor * gate, const ggml_tensor * up,
                                              const ggml_tensor * glu) {
    // the fused epilogue implements these two; the rest fall back to the standalone GLU kernels
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    // the kernel always treats src[0] as the activated operand and src[1] as the multiplier
    if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
        return false;
    }

    if (ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * act = up->src[1];

    // one activation and one output indexing must serve both weights; the block types
    // may differ, since the plain-layout fused kernel runs each operand's own vec_dot
    // (different types then imply different byte strides, so only the shape must agree)
    if (!ggml_are_same_shape(wu, wg)) {
        return false;
    }
    if (act != gate->src[1]) {
        return false;
    }

    // fused K-quant GEMVs walk whole QK_K super-blocks: the reorder kernel covers same-type
    // q4_K, the plain-layout kernel covers q5_K / iq4_xs pairs incl. mixed gate/up types
    const bool reorder_pair = wu->type == GGML_TYPE_Q4_K && wg->type == GGML_TYPE_Q4_K;
    const bool plain_pair   = (wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_IQ4_XS) &&
                            (wg->type == GGML_TYPE_Q5_K || wg->type == GGML_TYPE_IQ4_XS);
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    // same-type pairs of the types of the XMX kernels, which also take a few more columns
    // (the XMX kernels walk whole QK_K super-blocks, so they need rows of a multiple of QK_K)
    const bool xmx_pair = wu->type == wg->type && ggml_sycl_xmx_supports_type(wu->type) && wu->ne[0] % QK_K == 0;
#else
    const bool xmx_pair = false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
    // the ESIMD kernel covers same-type q2_K..q6_K and q8_0, single column only (as unfused DMMV)
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    const bool esimd_pair   = g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
                            (wu->type == GGML_TYPE_Q2_K || wu->type == GGML_TYPE_Q3_K || wu->type == GGML_TYPE_Q4_K ||
                             wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_Q6_K || wu->type == GGML_TYPE_Q8_0);
#else
    const bool esimd_pair   = false;
#endif
    // q8_0 rows are walked in 32-wide blocks, so they only need to be a multiple of QK8_0
    const int64_t row_align = esimd_pair && wu->type == GGML_TYPE_Q8_0 ? QK8_0 : QK_K;
    if ((!reorder_pair && !plain_pair && !xmx_pair && !esimd_pair) || wu->ne[0] % row_align != 0) {
        return false;
    }

    // one 2D reorder-layout matrix in, a plain column stride out: no broadcast or padding
    if (!ggml_is_contiguous(wu) || !ggml_is_contiguous(wg) || !ggml_is_contiguous(act) ||
        !ggml_is_contiguous(glu)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    // unfused, the GLU can take the memory of the activation
    if (!ggml_sycl_spans_disjoint(glu, act)) {
        return false;
    }
    if (act->ne[2] != 1 || act->ne[3] != 1 || wu->ne[2] != 1 || wu->ne[3] != 1) {
        return false;
    }
    // the kernel writes rows [0, wu->ne[1]) of each glu column, strided by glu->ne[0]
    if (glu->ne[0] != wu->ne[1] || glu->ne[1] != act->ne[1]) {
        return false;
    }
    // mat-vec only: one column per decoded token, up to the batch the reorder kernels cover
    const int max_cols = xmx_pair ? std::max(MMVQ_MAX_BATCH_SIZE, g_ggml_sycl_xmx_glu_max_cols) : MMVQ_MAX_BATCH_SIZE;
    if (act->ne[1] > max_cols) {
        return false;
    }

    return true;
}

// the unary ops the fused unary chains in element_wise.cpp have a functor for
static bool ggml_sycl_fused_unary_has_kernel(ggml_unary_op unary_op) {
    return unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_SIGMOID ||
           unary_op == GGML_UNARY_OP_SOFTPLUS;
}

bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }

    // gate and up are siblings, not a chain, so ggml_can_fuse cannot express this: use the
    // subgraph form with the GLU as the only materialised output.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_MUL_MAT &&
        ops.begin()[2] == GGML_OP_GLU) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * glu  = cgraph->nodes[node_idx + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];

        // don't assume which of the two mat-muls is the gate; infer it from the GLU's operands
        const bool ok = (gate == cgraph->nodes[node_idx] && up == cgraph->nodes[node_idx + 1]) ||
                        (gate == cgraph->nodes[node_idx + 1] && up == cgraph->nodes[node_idx]);
        if (!ok) {
            return false;
        }

        return ggml_sycl_should_fuse_mul_mat_glu(gate, up, glu);
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT_ID && ops.begin()[1] == GGML_OP_MUL_MAT_ID &&
        ops.begin()[2] == GGML_OP_GLU) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * glu  = cgraph->nodes[node_idx + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        const bool ok = (gate == cgraph->nodes[node_idx] && up == cgraph->nodes[node_idx + 1]) ||
                        (gate == cgraph->nodes[node_idx + 1] && up == cgraph->nodes[node_idx]);
        if (!ok) {
            return false;
        }

        const ggml_glu_op glu_op = ggml_get_glu_op(glu);
        if ((glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) || ggml_get_op_params_i32(glu, 1)) {
            return false;
        }
        if (ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
            return false;
        }

        const ggml_tensor * wu  = up->src[0];
        const ggml_tensor * wg  = gate->src[0];
        const ggml_tensor * act = up->src[1];
        const ggml_tensor * ids = up->src[2];
        if (!ggml_are_same_shape(wu, wg) || wu->type != wg->type || act != gate->src[1] || ids != gate->src[2]) {
            return false;
        }
        if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(wu->type)) {
            return false;
        }
        if (wu->ne[0] % QK8_1 != 0 || act->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32) {
            return false;
        }
        if (act->ne[2] < 1 || act->ne[2] > MMVQ_MAX_BATCH_SIZE || act->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
            return false;
        }
        if (wu->nb[0] != ggml_type_size(wu->type) || wu->nb[1] != ggml_row_size(wu->type, wu->ne[0]) ||
            wg->nb[0] != ggml_type_size(wg->type) || wg->nb[1] != ggml_row_size(wg->type, wg->ne[0])) {
            return false;
        }
        if (!ggml_is_contiguous(act) || !ggml_is_contiguous(glu)) {
            return false;
        }
        // unfused, the GLU can take the memory of the activation
        if (!ggml_sycl_spans_disjoint(glu, act) || !ggml_sycl_spans_disjoint(glu, ids)) {
            return false;
        }
        if (act->ne[1] != 1 && act->ne[1] != ids->ne[0]) {
            return false;
        }
        if (glu->ne[0] != wu->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != act->ne[2] || glu->ne[3] != 1) {
            return false;
        }

        return true;
    }

    // the residual sum stays materialised (a later residual add reads it), so ggml_can_fuse cannot
    // express this either: the add and the mul are the subgraph's outputs
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_RMS_NORM &&
        ops.begin()[2] == GGML_OP_MUL) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * add = cgraph->nodes[node_idx];
        if (cgraph->nodes[node_idx + 1]->src[0] != add) {
            return false;
        }

        // the fused kernel does not broadcast the add
        if (add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add->src[0], add) || !ggml_are_same_shape(add->src[1], add)) {
            return false;
        }

        return ggml_sycl_can_fuse(cgraph, node_idx + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {});
    }

    // scale_out * sigmoid(scale_in * post) as the hc_post weights
    if (ops.size() == 4 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY &&
        ops.begin()[2] == GGML_OP_SCALE && ops.begin()[3] == GGML_OP_DSV4_HC_POST) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
            return false;
        }
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];
        const ggml_tensor * hc_post   = cgraph->nodes[node_idx + 3];
        if (!ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) ||
            ggml_get_unary_op(sigmoid) != unary_ops.begin()[0] ||
            ggml_get_op_params_f32(scale_in, 1) != 0.0f || ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
            scale_in->src[0]->type != GGML_TYPE_F32 || scale_out->type != GGML_TYPE_F32 ||
            hc_post->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(scale_in->src[0], scale_out) || !ggml_sycl_spans_disjoint(hc_post, scale_in->src[0])) {
            return false;
        }
        return true;
    }

    // scale_out * sigmoid(post) as the hc_post weights
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SCALE &&
        ops.begin()[2] == GGML_OP_DSV4_HC_POST) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];
        const ggml_tensor * hc_post   = cgraph->nodes[node_idx + 2];
        if (!ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) ||
            ggml_get_unary_op(sigmoid) != unary_ops.begin()[0] ||
            ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
            sigmoid->src[0]->type != GGML_TYPE_F32 || scale_out->type != GGML_TYPE_F32 ||
            hc_post->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(sigmoid->src[0], scale_out) || !ggml_sycl_spans_disjoint(hc_post, sigmoid->src[0])) {
            return false;
        }
        return true;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        if (ops.size() == 3 && ops.begin()[2] != GGML_OP_ADD) {
            return false;
        }

        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * add      = ops.size() == 3 ? cgraph->nodes[node_idx + 2] : nullptr;

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        // if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        // the fused kernel indexes the weight as mul[col], so it must span ncols contiguously
        if (mul_w->ne[0] != rms_norm->ne[0] || mul_w->nb[0] != ggml_type_size(mul_w->type)) {
            return false;
        }

        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add != nullptr) {
            if (add->src[0]->type != GGML_TYPE_F32 ||
                add->src[1]->type != GGML_TYPE_F32 ||
                add->type != GGML_TYPE_F32) {
                return false;
            }

            // the fused kernel indexes the residual as add[col] and does not broadcast it
            const ggml_tensor * add_w = (add->src[0] == mul) ? add->src[1] : add->src[0];
            if (!ggml_are_same_shape(add_w, add)) {
                return false;
            }

            if (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1])) {
                return false;
            }
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_ADD) {
        const ggml_tensor * add0 = cgraph->nodes[node_idx];
        const ggml_tensor * add1 = cgraph->nodes[node_idx + 1];
        // ggml_can_fuse already guarantees add1 consumes add0 and that add0 has a single use.
        // Keep the CUDA association: the running sum is src0 of the next ADD so the fused
        // float fold matches two sequential add() launches.
        if (add1->src[0] != add0) {
            return false;
        }

        const ggml_tensor * c = add1->src[1];
        if (!ggml_sycl_add_kernel_supports(add0->src[0]->type, add0->src[1]->type, add0->type) ||
            !ggml_sycl_add_kernel_supports(add0->type, c->type, add1->type)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL &&
        unary_ops.size() == 1) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 1];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }

        // one row stride per source comes from nb[1], so rows must be contiguous and equally
        // shaped; the destination is written flat, so it must be fully contiguous
        if (!ggml_is_contiguous_1(unary->src[0]) || !ggml_is_contiguous_1(other) ||
            !ggml_are_same_shape(other, unary) || !ggml_is_contiguous(mul)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY &&
        unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 1];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        return true;
    }

    // ADD(bias) + UNARY + MUL(scale): the delta-net alpha gate, softplus(alpha + dt) * a.
    // The broadcast is what stops the same-shape UNARY + MUL branch above firing past one token.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_UNARY &&
        ops.begin()[2] == GGML_OP_MUL && unary_ops.size() == 1) {
        const ggml_tensor * add   = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 2];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        // ggml_can_fuse() has already pinned the chain: unary consumes add, mul consumes
        // unary, add and unary have one use each, and all three have the same shape
        const ggml_tensor * a     = add->src[0];
        const ggml_tensor * bias  = add->src[1];
        const ggml_tensor * scale = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

        if (a->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }

        // the activation and the destination are indexed flat
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(a, mul)) {
            return false;
        }

        // the kernel reads the bias and the scale as v[col], so each must be a single
        // contiguous row spanning ne0
        if (bias->ne[0] != a->ne[0] || scale->ne[0] != a->ne[0] ||
            ggml_nrows(bias) != 1 || ggml_nrows(scale) != 1 ||
            !ggml_is_contiguous(bias) || !ggml_is_contiguous(scale)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD &&
        ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 2];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx + 1];
        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel reads/writes rows flat like the unfused pair
        if (!ggml_is_contiguous_rows(rms_norm) || !ggml_is_contiguous_rows(scale)) {
            return false;
        }
        return true;
    }
    return false;
}

bool ggml_sycl_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx,
                                            ggml_sycl_moe_weighted_reduction_match & match) {
    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }

    constexpr int max_experts = 14;

    const ggml_tensor * lead      = cgraph->nodes[node_idx];
    const ggml_tensor * add_node  = nullptr;
    int                 add_count = 0;
    if (lead->op == GGML_OP_ADD) {
        if (lead->type != GGML_TYPE_F32 || !ggml_is_contiguous(lead) ||
                lead->src[0] == nullptr || lead->src[1] == nullptr ||
                lead->src[0]->type != GGML_TYPE_F32 || lead->src[1]->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(lead->src[0]) || !ggml_is_contiguous(lead->src[1]) ||
                !ggml_are_same_shape(lead->src[0], lead) || !ggml_are_same_shape(lead->src[1], lead) ||
                node_idx + 1 >= cgraph->n_nodes) {
            return false;
        }
        add_node  = lead;
        add_count = 1;
    }

    const int           mul_idx = node_idx + add_count;
    const ggml_tensor * first   = cgraph->nodes[mul_idx];
    if (first->op != GGML_OP_MUL || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;
    if (act_type != GGML_TYPE_F32) {
#ifdef GGML_SYCL_HAS_BF16
        if (act_type != GGML_TYPE_BF16 || add_count != 0) {
            return false;
        }
#else
        return false;
#endif
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * experts_add  = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    if (mul_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[mul_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    if (add_node != nullptr) {
        if (experts != add_node) {
            return false;
        }
        experts     = add_node->src[0];
        experts_add = add_node->src[1];
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > max_experts) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count + add_count - 1;
    if (node_count > 31 || node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    if (add_count == 1) {
        ops[0] = GGML_OP_ADD;
    }
    ops[add_count] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[add_count + 1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = add_count + mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    ggml_tensor * dst = cgraph->nodes[output_idx];
    // the kernel writes the sum of a token while it still reads the other tokens
    for (const ggml_tensor * src : { experts, experts_add, expert_scale, weights }) {
        if (!ggml_sycl_spans_disjoint(dst, src)) {
            return false;
        }
    }

    match.experts      = experts;
    match.experts_add  = experts_add;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = dst;
    match.node_count   = node_count;
    return true;
}

static const ggml_tensor * sycl_other_src(const ggml_tensor * bin, const ggml_tensor * known) {
    return bin->src[0] == known ? bin->src[1] : bin->src[1] == known ? bin->src[0] : nullptr;
}

static bool sycl_is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static int sycl_count_views(const ggml_cgraph * cgraph, int start, int max_count) {
    int count = 0;
    while (count < max_count && start + count < cgraph->n_nodes) {
        const ggml_op op = cgraph->nodes[start + count]->op;
        if (op != GGML_OP_VIEW && op != GGML_OP_RESHAPE) {
            break;
        }
        ++count;
    }
    return count;
}

static bool sycl_can_fuse_range(const ggml_cgraph * cgraph, int i, int n, const int * outs, int n_outs) {
    ggml_op ops[64];
    GGML_ASSERT(n <= 64);
    for (int k = 0; k < n; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    return ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, n_outs);
}

static bool sycl_is_aligned_16(std::initializer_list<const ggml_tensor *> tensors) {
    for (const ggml_tensor * t : tensors) {
        if ((uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    return true;
}

int ggml_sycl_match_shexp_gate_add(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }
    const ggml_tensor * node  = cgraph->nodes[i];
    const int           n_dot = node->op == GGML_OP_MUL_MAT;
    if (i + n_dot + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sig = cgraph->nodes[i + n_dot];
    const ggml_tensor * mul = cgraph->nodes[i + n_dot + 1];
    const ggml_tensor * add = cgraph->nodes[i + n_dot + 2];
    if (!sycl_is_unary(sig, GGML_UNARY_OP_SIGMOID) || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) {
        return 0;
    }
    const bool gate_ok = n_dot ?
        sig->src[0] == node && node->src[0]->ne[1] >= 1 && node->src[0]->ne[1] <= 8 && !ggml_get_src_scale(node, 0) && !ggml_get_src_scale(node, 1) :
        sig->src[0]->ne[0] == 1;
    return gate_ok ? n_dot + 3 : 0;
}

int ggml_sycl_try_fuse_shexp_gate_add(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int n   = ggml_sycl_match_shexp_gate_add(cgraph, i);
    const int out = i + n - 1;
    if (n == 0 || !sycl_can_fuse_range(cgraph, i, n, &out, 1)) {
        return 0;
    }
    const bool          has_dot = n == 4;
    const ggml_tensor * sig     = cgraph->nodes[i + has_dot];
    const ggml_tensor * mul     = cgraph->nodes[i + has_dot + 1];
    ggml_tensor *       add     = cgraph->nodes[out];
    const ggml_tensor * shexp   = sycl_other_src(mul, sig);
    const ggml_tensor * moe_out = sycl_other_src(add, mul);
    if (shexp == nullptr || moe_out == nullptr || shexp->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(shexp) || !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(add) ||
            !ggml_are_same_shape(shexp, mul) || !ggml_are_same_shape(shexp, moe_out) || !ggml_are_same_shape(shexp, add) ||
            add->ne[0] % 4 != 0 || !sycl_is_aligned_16({ shexp, moe_out, add }) ||
            !sycl_same_or_disjoint(add, shexp) || !sycl_same_or_disjoint(add, moe_out)) {
        return 0;
    }
    if (has_dot) {
        const ggml_tensor * mm     = cgraph->nodes[i];
        const ggml_tensor * w_gate = mm->src[0];
        const ggml_tensor * x      = mm->src[1];
        if (w_gate->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w_gate) || !ggml_is_contiguous(x) || w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
                x->ne[0] != w_gate->ne[0] || x->ne[2] != 1 || x->ne[3] != 1 || mm->ne[0] != 1 || mm->ne[1] != x->ne[1] ||
                ggml_nrows(add) != x->ne[1] || add->ne[2] != 1 || add->ne[3] != 1 ||
                x->ne[1] > 65535 || w_gate->ne[0] % 4 != 0 ||
                !sycl_is_aligned_16({ w_gate, x }) || !ggml_sycl_spans_disjoint(add, w_gate) || !ggml_sycl_spans_disjoint(add, x)) {
            return 0;
        }
        ggml_sycl_op_dot_sigmoid_bcast_mul_add(ctx, w_gate, x, shexp, moe_out, add);
    } else {
        const ggml_tensor * gate = sig->src[0];
        if (gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || ggml_nrows(add) > 65535 ||
                gate->ne[1] != add->ne[1] || gate->ne[2] != add->ne[2] || gate->ne[3] != add->ne[3] ||
                !ggml_sycl_spans_disjoint(add, gate)) {
            return 0;
        }
        ggml_sycl_op_sigmoid_bcast_mul_add(ctx, gate, shexp, moe_out, add);
    }
    return n - 1;
}

bool ggml_sycl_match_hc_post_rms_mul(const ggml_cgraph * cgraph, int sig, ggml_sycl_hc_post_rms_mul_args & args) {
    if (!g_ggml_sycl_enable_fusion || sig + 4 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sigmoid = cgraph->nodes[sig];
    const ggml_tensor * scale   = cgraph->nodes[sig + 1];
    ggml_tensor *       hc_post = cgraph->nodes[sig + 2];
    const ggml_tensor * rms     = cgraph->nodes[sig + 3];
    ggml_tensor *       mul     = cgraph->nodes[sig + 4];
    if (!sycl_is_unary(sigmoid, GGML_UNARY_OP_SIGMOID) || scale->op != GGML_OP_SCALE || hc_post->op != GGML_OP_DSV4_HC_POST ||
            rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || scale->src[0] != sigmoid || ggml_get_op_params_f32(scale, 1) != 0.0f ||
            hc_post->src[2] != scale || hc_post->src[3] != nullptr || rms->src[0] != hc_post) {
        return false;
    }
    args = {};
    args.x       = hc_post->src[0];
    args.scale   = scale;
    args.hc_post = hc_post;
    args.rms     = rms;
    args.norm_w  = sycl_other_src(mul, rms);
    args.dst     = mul;
    return args.norm_w != nullptr;
}

static bool sycl_hc_post_rms_mul_mem_ok(const ggml_sycl_hc_post_rms_mul_args & a) {
    const ggml_tensor * res  = a.hc_post->src[1];
    const ggml_tensor * post = a.scale->src[0]->src[0];
    for (const ggml_tensor * t : { a.moe_experts, a.moe_experts_add, a.moe_expert_scale, a.moe_weights,
                                   a.w_gate, a.x_in, a.gate_in, a.shexp, a.x, post, a.norm_w }) {
        if (!ggml_sycl_spans_disjoint(a.hc_post, t) || !ggml_sycl_spans_disjoint(a.dst, t)) {
            return false;
        }
    }
    return ggml_sycl_spans_disjoint(a.hc_post, a.dst) && sycl_same_or_disjoint(a.hc_post, res) && ggml_sycl_spans_disjoint(a.dst, res);
}

int ggml_sycl_try_fuse_hc_post_rms_mul(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_hc_post_rms_mul_args args;
    const int outs[] = { i + 2, i + 4 };
    if (!ggml_sycl_match_hc_post_rms_mul(cgraph, i, args) || !sycl_can_fuse_range(cgraph, i, 5, outs, 2) ||
            !ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(ctx.device, args) || !sycl_hc_post_rms_mul_mem_ok(args)) {
        return 0;
    }
    ggml_sycl_op_dsv4_hc_post_rms_norm_mul(ctx, args);
    return 4;
}

int ggml_sycl_match_shexp_hc_post(const ggml_cgraph * cgraph, int i, ggml_sycl_hc_post_rms_mul_args & args) {
    const int n_head = ggml_sycl_match_shexp_gate_add(cgraph, i);
    if (n_head == 0) {
        return 0;
    }
    const ggml_tensor * add     = cgraph->nodes[i + n_head - 1];
    const int           n_views = sycl_count_views(cgraph, i + n_head, 4);
    const int           sig     = i + n_head + n_views;
    if (!ggml_sycl_match_hc_post_rms_mul(cgraph, sig, args) || args.x != add) {
        return 0;
    }
    int outs[6];
    for (int k = 0; k < n_views; ++k) {
        const ggml_tensor * view = cgraph->nodes[i + n_head + k];
        for (int m = i; m < i + n_head; ++m) {
            if (view->src[0] == cgraph->nodes[m] || view->view_src == cgraph->nodes[m]) {
                return 0;
            }
        }
        outs[k] = i + n_head + k;
    }
    outs[n_views]     = sig + 2;
    outs[n_views + 1] = sig + 4;
    if (sig + 5 - i > 32 || !sycl_can_fuse_range(cgraph, i, sig + 5 - i, outs, n_views + 2)) {
        return 0;
    }
    const ggml_tensor * gate_sig = cgraph->nodes[i + n_head - 3];
    const ggml_tensor * mul      = cgraph->nodes[i + n_head - 2];
    if (n_head == 4) {
        args.w_gate = cgraph->nodes[i]->src[0];
        args.x_in   = cgraph->nodes[i]->src[1];
    } else {
        args.gate_in = gate_sig->src[0];
    }
    args.shexp = sycl_other_src(mul, gate_sig);
    args.x     = sycl_other_src(add, mul);
    return args.shexp != nullptr && args.x != nullptr ? sig + 5 - i : 0;
}

int ggml_sycl_try_fuse_shexp_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_hc_post_rms_mul_args args;
    const int n = ggml_sycl_match_shexp_hc_post(cgraph, i, args);
    if (n == 0 || !ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(ctx.device, args) || !sycl_hc_post_rms_mul_mem_ok(args)) {
        return 0;
    }
    ggml_sycl_op_dsv4_hc_post_rms_norm_mul(ctx, args);
    return n - 1;
}

int ggml_sycl_match_moe_hc_post(const ggml_cgraph * cgraph, int i, ggml_sycl_hc_post_rms_mul_args & args) {
    ggml_sycl_moe_weighted_reduction_match moe_red;
    if (!ggml_sycl_match_moe_weighted_reduction(cgraph, i, moe_red)) {
        return 0;
    }
    const int i_next = i + moe_red.node_count;
    if (i_next >= cgraph->n_nodes) {
        return 0;
    }

    int n_post = ggml_sycl_match_shexp_hc_post(cgraph, i_next, args);
    int outs[6];
    int n_outs = 0;
    if (n_post > 0) {
        const int n_head = ggml_sycl_match_shexp_gate_add(cgraph, i_next);
        const int n_views = n_post - n_head - 5;
        for (int k = 0; k < n_views; ++k) {
            const ggml_tensor * view = cgraph->nodes[i_next + n_head + k];
            for (int m = i; m < i_next; ++m) {
                if (view->src[0] == cgraph->nodes[m] || view->view_src == cgraph->nodes[m]) {
                    return 0;
                }
            }
            outs[n_outs++] = i_next + n_head + k;
        }
    } else if (ggml_sycl_match_hc_post_rms_mul(cgraph, i_next, args)) {
        n_post = 5;
    } else {
        return 0;
    }

    if (args.x != moe_red.dst) {
        return 0;
    }
    const int n_total = moe_red.node_count + n_post;
    if (n_total > 64) {
        return 0;
    }
    const int sig = i + n_total - 5;
    outs[n_outs++] = sig + 2;
    outs[n_outs++] = sig + 4;
    if (!sycl_can_fuse_range(cgraph, i, n_total, outs, n_outs)) {
        return 0;
    }

    args.moe_experts       = moe_red.experts;
    args.moe_experts_add   = moe_red.experts_add;
    args.moe_expert_scale  = moe_red.expert_scale;
    args.moe_weights       = moe_red.weights;
    args.moe_n_expert_used = (int) moe_red.experts->ne[1];
    return n_total;
}

int ggml_sycl_try_fuse_moe_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_hc_post_rms_mul_args args;
    const int n = ggml_sycl_match_moe_hc_post(cgraph, i, args);
    if (n == 0 || !ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(ctx.device, args) || !sycl_hc_post_rms_mul_mem_ok(args)) {
        return 0;
    }
    ggml_sycl_op_dsv4_hc_post_rms_norm_mul(ctx, args);
    return n - 1;
}

static bool sycl_gather_nodes_ordered(ggml_cgraph * cgraph, const std::vector<int> & moved_indices,
                                      const std::vector<ggml_tensor *> & run, int end) {
    if (moved_indices.empty() || moved_indices.size() != run.size()) {
        return false;
    }
    std::vector<int> sorted_idx = moved_indices;
    std::sort(sorted_idx.begin(), sorted_idx.end());
    for (size_t k = 1; k < sorted_idx.size(); ++k) {
        if (sorted_idx[k] == sorted_idx[k - 1]) {
            return false;
        }
    }

    const int start = sorted_idx.front();
    std::vector<ggml_tensor *> kept;
    kept.reserve(end - start - run.size());
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < sorted_idx.size() && sorted_idx[k] == j) {
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != sorted_idx.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t != nullptr && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src != nullptr && (is_moved(src) || is_moved(src->view_src))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

void ggml_sycl_gather_moe_hc_post(ggml_cgraph * cgraph, int first, int post_idx, ggml_backend_graph_optimize_params * params) {
    if (!g_ggml_sycl_enable_fusion || post_idx <= 0 || post_idx >= cgraph->n_nodes) {
        return;
    }
    const ggml_tensor * node = cgraph->nodes[post_idx];
    if (node->op != GGML_OP_MUL_MAT &&
            !(node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) {
        return;
    }

    ggml_sycl_hc_post_rms_mul_args args;
    int n_post = ggml_sycl_match_shexp_hc_post(cgraph, post_idx, args);
    if (n_post == 0) {
        if (!ggml_sycl_match_hc_post_rms_mul(cgraph, post_idx, args)) {
            return;
        }
        n_post = 5;
    }
    if (args.x == nullptr || args.x->type != GGML_TYPE_F32) {
        return;
    }

    const int lo = std::max(first, post_idx - 48);
    for (int j = post_idx - 1; j >= lo; --j) {
        if (cgraph->nodes[j]->op != GGML_OP_MUL) {
            continue;
        }
        ggml_sycl_moe_weighted_reduction_match moe_red;
        if (!ggml_sycl_match_moe_weighted_reduction(cgraph, j, moe_red) || moe_red.dst != args.x) {
            continue;
        }
        std::vector<int> moved;
        std::vector<ggml_tensor *> run;
        moved.reserve(moe_red.node_count);
        run.reserve(moe_red.node_count);
        for (int k = 0; k < moe_red.node_count; ++k) {
            moved.push_back(j + k);
            run.push_back(cgraph->nodes[j + k]);
        }
        if (sycl_gather_nodes_ordered(cgraph, moved, run, post_idx)) {
            for (ggml_tensor * out_t : { args.hc_post, args.dst }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(moe_red.experts)), out_t);
                if (moe_red.experts_add != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(moe_red.experts_add)), out_t);
                }
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(moe_red.weights)), out_t);
                if (moe_red.expert_scale != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(moe_red.expert_scale)), out_t);
                }
            }
        }
        return;
    }
}

int ggml_sycl_try_fuse_gdn_prologue(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD,
        GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops) / sizeof(ops[0]);
    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];
    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] ||
            nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
            !sycl_is_unary(nd[5], GGML_UNARY_OP_SOFTPLUS) || !sycl_is_unary(nd[8], GGML_UNARY_OP_SIGMOID) ||
            gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (v->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(v) || !ggml_is_contiguous(gdn->src[5])) {
        return 0;
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    if (S_v != 128 || q->ne[0] != S_v ||
            !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
            !sycl_is_aligned_16({ q, k, nd[1], nd[3] }) ||
            q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0 ||
            ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
            ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
            ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs ||
            !ggml_are_same_shape(nd[7], beta) ||
            alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
            !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
            alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
            !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) ||
            dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    ggml_sycl_gated_delta_net_fused_cache cache;
    const int skip = ggml_sycl_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0) {
        return 0;
    }

    int     idxs[48];
    ggml_op ops_ext[48];
    int     outs[16];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t        = cgraph->nodes[j];
        const bool          is_store = t->op == GGML_OP_CPY;
        const bool          is_view  = t->op == GGML_OP_VIEW &&
            (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] ||
             t->view_src == nd[7] || t->view_src == nd[8] ||
             t->view_src == k || t->view_src == v);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 48 || n_out == 16) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (!ggml_sycl_spans_disjoint(gdn, src)) {
            return 0;
        }
    }

    ggml_sycl_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.alpha    = alpha;
    pro.beta     = beta;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);

    // Try fusing trailing rms_norm + mul(norm_w) + silu/sigmoid(gate) + mul into ESIMD GDN.
    const bool replay_ok = gdn->src[6] == nullptr ||
        (gdn->src[7] != nullptr && gdn->src[8] != nullptr && gdn->src[9] != nullptr &&
         gdn->src[9]->type == GGML_TYPE_I32 &&
         (uintptr_t) gdn->src[6]->data % 16 == 0 &&
         gdn->src[6]->nb[1] % 16 == 0 && gdn->src[6]->nb[2] % 16 == 0 && gdn->src[6]->nb[3] % 16 == 0);
    if (g_ggml_sycl_enable_esimd && replay_ok &&
            (uintptr_t) cache.data % 16 == 0 && (uintptr_t) gdn->src[5]->data % 16 == 0 &&
            cache.slot_stride * ggml_type_size(cache.state_type) % 16 == 0) {
        const int j0 = i + n + skip;
        const int n_pre_views = sycl_count_views(cgraph, j0, 4);
        const int j_rms = j0 + n_pre_views;
        const int n_norm = ggml_sycl_match_rms_norm_mul_gate(cgraph, j_rms);
        if (n_norm > 0) {
            const ggml_tensor * rms    = cgraph->nodes[j_rms];
            const ggml_tensor * mul_w  = cgraph->nodes[j_rms + 1];
            const ggml_tensor * unary  = cgraph->nodes[j_rms + n_norm - 2];
            ggml_tensor *       f_dst  = cgraph->nodes[j_rms + n_norm - 1];
            const ggml_tensor * x_norm = rms->src[0];
            const ggml_tensor * norm_w = sycl_other_src(mul_w, rms);
            const ggml_tensor * gate   = unary->src[0];
            const bool gdn_view_ok = x_norm == gdn ||
                (x_norm->op == GGML_OP_VIEW && x_norm->view_src == gdn && x_norm->view_offs == 0 &&
                 x_norm->ne[0] == S_v && x_norm->ne[1] == H &&
                 x_norm->ne[2] == n_tokens && x_norm->ne[3] == n_seqs &&
                 x_norm->nb[0] == sizeof(float) && x_norm->nb[1] == S_v * sizeof(float) &&
                 (n_tokens == 1 || x_norm->nb[2] == S_v * H * sizeof(float)) &&
                 (n_seqs == 1 || x_norm->nb[3] == S_v * H * n_tokens * sizeof(float)));
            bool pre_views_ok = gdn_view_ok && norm_w != nullptr && norm_w != rms && gate != rms && gate != mul_w &&
                sycl_other_src(f_dst, mul_w) == unary &&
                norm_w->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && f_dst->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(f_dst) && f_dst->ne[0] == S_v && f_dst->ne[1] == H &&
                f_dst->ne[2] == n_tokens && f_dst->ne[3] == n_seqs &&
                norm_w->ne[0] == S_v && (norm_w->ne[1] == 1 || norm_w->ne[1] == H) &&
                norm_w->ne[2] == 1 && norm_w->ne[3] == 1 && norm_w->nb[0] == sizeof(float) &&
                gate->ne[0] == S_v && gate->ne[1] == H && gate->ne[2] == n_tokens && gate->ne[3] == n_seqs &&
                gate->nb[0] == sizeof(float) &&
                gate->nb[1] % sizeof(float) == 0 && gate->nb[2] % sizeof(float) == 0 && gate->nb[3] % sizeof(float) == 0;
            for (int k = j0; k < j_rms && pre_views_ok; ++k) {
                const ggml_tensor * pv = cgraph->nodes[k];
                if (pv->view_src == gdn && pv != x_norm) {
                    pre_views_ok = false;
                }
            }
            for (int k = j_rms + 2; k < j_rms + n_norm - 2 && pre_views_ok; ++k) {
                const ggml_tensor * pv = cgraph->nodes[k];
                if (pv->src[0] == rms || pv->src[0] == mul_w || pv->view_src == rms || pv->view_src == mul_w) {
                    pre_views_ok = false;
                }
            }
            for (const ggml_tensor * t : { q, k, v, alpha, dt, a, beta, (const ggml_tensor *) gdn->src[5],
                     (const ggml_tensor *) gdn->src[6], (const ggml_tensor *) gdn->src[7],
                     (const ggml_tensor *) gdn->src[8], (const ggml_tensor *) gdn->src[9], norm_w, gate }) {
                if (t != nullptr && !ggml_sycl_spans_disjoint(f_dst, t)) {
                    pre_views_ok = false;
                }
            }
            if (pre_views_ok && n_sub + n_pre_views + n_norm <= 48 && n_out + n_pre_views + n_norm <= 16) {
                int     idxs_f[48];
                ggml_op ops_f[48];
                int     outs_f[16];
                int     n_sub_f = n_sub;
                int     n_out_f = 0;
                for (int s = 0; s < n_sub; ++s) {
                    idxs_f[s] = idxs[s];
                    ops_f[s]  = ops_ext[s];
                }
                for (int s = 1; s < n_out; ++s) {
                    outs_f[n_out_f++] = outs[s];
                }
                for (int s = 0; s < n_pre_views; ++s) {
                    const ggml_tensor * pv = cgraph->nodes[j0 + s];
                    idxs_f[n_sub_f]        = j0 + s;
                    ops_f[n_sub_f++]       = pv->op;
                    if (pv != x_norm) {
                        outs_f[n_out_f++] = j0 + s;
                    }
                }
                for (int s = 0; s < n_norm; ++s) {
                    idxs_f[n_sub_f]  = j_rms + s;
                    ops_f[n_sub_f++] = cgraph->nodes[j_rms + s]->op;
                }
                for (int s = 2; s < n_norm - 2; ++s) {
                    outs_f[n_out_f++] = j_rms + s;
                }
                outs_f[n_out_f++] = j_rms + n_norm - 1;

                if (ggml_can_fuse_subgraph_ext(cgraph, idxs_f, n_sub_f, ops_f, outs_f, n_out_f)) {
                    pro.fuse_norm_gate = true;
                    pro.norm_gate_silu = ggml_get_unary_op(unary) == GGML_UNARY_OP_SILU;
                    pro.norm_eps       = ggml_get_op_params_f32(rms, 0);
                    pro.norm_w         = (const float *) norm_w->data;
                    pro.norm_gate      = (const float *) gate->data;
                    pro.norm_dst       = (float *) f_dst->data;
                    pro.norm_w_s1      = norm_w->ne[1] > 1 ? (int64_t) (norm_w->nb[1] / sizeof(float)) : 0;
                    pro.norm_g_s1      = (int64_t) (gate->nb[1] / sizeof(float));
                    pro.norm_g_s2      = (int64_t) (gate->nb[2] / sizeof(float));
                    pro.norm_g_s3      = (int64_t) (gate->nb[3] / sizeof(float));

                    ggml_sycl_op_gated_delta_net_prologue(ctx, gdn, cache, pro);
                    return n - 1 + skip + n_pre_views + n_norm;
                }
            }
        }
    }

    ggml_sycl_op_gated_delta_net_prologue(ctx, gdn, cache, pro);
    return n - 1 + skip;
}

void ggml_sycl_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    ggml_tensor * q    = gdn->src[0];
    ggml_tensor * k    = gdn->src[1];
    ggml_tensor * gate = gdn->src[3];
    ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM ||
            k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
            gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL ||
            gate->src[0]->src[0]->op != GGML_OP_UNARY ||
            gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD ||
            beta->op != GGML_OP_UNARY) {
        return;
    }

    ggml_tensor * mul = gate->src[0];
    ggml_tensor * sp  = mul->src[0];
    ggml_tensor * add = sp->src[0];
    if (!sycl_is_unary(sp, GGML_UNARY_OP_SOFTPLUS) || !sycl_is_unary(beta, GGML_UNARY_OP_SIGMOID)) {
        return;
    }

    std::vector<ggml_tensor *> run = { q->src[0], q, k->src[0], k, add, sp, mul, gate, beta };
    std::vector<int> moved;
    moved.reserve(run.size());
    const int lo = std::max(0, gdn_idx - 128);
    for (const ggml_tensor * t : run) {
        const int idx = sycl_node_idx(cgraph, t, lo, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (sycl_gather_nodes_ordered(cgraph, moved, run, gdn_idx)) {
        for (const ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(t)), gdn);
        }
        // Keep GDN inputs live until trailing rms_norm_mul_gate output when epilogue fuses.
        for (int j = gdn_idx + 1; j < std::min(cgraph->n_nodes, gdn_idx + 24); ++j) {
            if (cgraph->nodes[j]->op != GGML_OP_RMS_NORM) {
                continue;
            }
            const ggml_tensor * rx = cgraph->nodes[j]->src[0];
            if ((rx == gdn || rx->view_src == gdn) && ggml_sycl_match_rms_norm_mul_gate(cgraph, j) > 0) {
                const int n_norm = ggml_sycl_match_rms_norm_mul_gate(cgraph, j);
                ggml_tensor * f_dst = cgraph->nodes[j + n_norm - 1];
                const ggml_tensor * mul_w = cgraph->nodes[j + 1];
                const ggml_tensor * unary = cgraph->nodes[j + n_norm - 2];
                const ggml_tensor * norm_w    = sycl_other_src(mul_w, cgraph->nodes[j]);
                const ggml_tensor * norm_gate = unary->src[0];
                if (norm_w) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(norm_w)), gdn);
                }
                if (norm_gate) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(norm_gate)), gdn);
                }
                for (const ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], gdn->src[2], add->src[0], add->src[1], mul->src[1], beta->src[0], gdn->src[5], gdn->src[6], gdn->src[7], gdn->src[8], gdn->src[9] }) {
                    if (t) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(t)), f_dst);
                    }
                }
            }
            break;
        }
    }
}

int ggml_sycl_match_scale_silu(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * scale = cgraph->nodes[i];
    if (scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 ||
            scale->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale) ||
            ggml_nelements(scale) > INT32_MAX) {
        return 0;
    }
    if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
            sycl_is_unary(cgraph->nodes[i + 2], GGML_UNARY_OP_SILU)) {
        const ggml_tensor * view = cgraph->nodes[i + 1];
        const ggml_tensor * silu = cgraph->nodes[i + 2];
        if (view->src[0] == scale && view->view_src == scale && view->view_offs == 0 &&
                silu->src[0] == view && silu->type == GGML_TYPE_F32 && ggml_is_contiguous(silu) &&
                view->ne[0] < scale->ne[0] && view->ne[0] == silu->ne[0] &&
                ggml_nrows(view) == ggml_nrows(scale) && ggml_nrows(silu) == ggml_nrows(scale) &&
                view->nb[0] == sizeof(float) && view->nb[1] == scale->nb[1] &&
                scale->ne[2] == 1 && scale->ne[3] == 1) {
            const int outs[] = { i, i + 2 };
            if (sycl_can_fuse_range(cgraph, i, 3, outs, 2)) {
                return 3;
            }
        }
    }
    const int n_views = sycl_count_views(cgraph, i + 1, 4);
    if (i + 1 + n_views >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[i + 1 + n_views];
    if (!sycl_is_unary(silu, GGML_UNARY_OP_SILU) || silu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(silu) || ggml_nelements(silu) != ggml_nelements(scale)) {
        return 0;
    }
    const ggml_tensor * expected_src = scale;
    for (int k = 0; k < n_views; ++k) {
        const ggml_tensor * view = cgraph->nodes[i + 1 + k];
        if (view->src[0] != expected_src && view->view_src != scale) {
            return 0;
        }
        expected_src = view;
    }
    if (silu->src[0] != expected_src) {
        return 0;
    }
    const int out = i + 1 + n_views;
    if (!sycl_can_fuse_range(cgraph, i, 2 + n_views, &out, 1)) {
        return 0;
    }
    return 2 + n_views;
}

int ggml_sycl_try_fuse_scale_silu(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int n = ggml_sycl_match_scale_silu(cgraph, i);
    if (n == 0) {
        return 0;
    }
    ggml_tensor *       scale       = cgraph->nodes[i];
    ggml_tensor *       silu        = cgraph->nodes[i + n - 1];
    const ggml_tensor * src         = scale->src[0];
    const bool          write_scale = n == 3 && cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
        cgraph->nodes[i + 1]->ne[0] < scale->ne[0];
    if (write_scale) {
        if (!sycl_same_or_disjoint(scale, src) || !ggml_sycl_spans_disjoint(silu, src) || !ggml_sycl_spans_disjoint(silu, scale)) {
            return 0;
        }
    } else if (!sycl_same_or_disjoint(silu, src)) {
        return 0;
    }
    ggml_sycl_op_scale_silu_fused(ctx, scale, silu, write_scale);
    return n - 1;
}

int ggml_sycl_match_rms_norm_mul_gate(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || cgraph->nodes[i]->op != GGML_OP_RMS_NORM ||
            i + 3 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL) {
        return 0;
    }
    const int n_views = sycl_count_views(cgraph, i + 2, 2);
    const int n       = 4 + n_views;
    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * unary = cgraph->nodes[i + n - 2];
    if (!sycl_is_unary(unary, GGML_UNARY_OP_SILU) && !sycl_is_unary(unary, GGML_UNARY_OP_SIGMOID)) {
        return 0;
    }
    if (cgraph->nodes[i + n - 1]->op != GGML_OP_MUL) {
        return 0;
    }
    int outs[3];
    for (int k = 0; k < n_views; ++k) {
        outs[k] = i + 2 + k;
    }
    outs[n_views] = i + n - 1;
    return sycl_can_fuse_range(cgraph, i, n, outs, n_views + 1) ? n : 0;
}

int ggml_sycl_try_fuse_rms_norm_mul_gate(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int n = ggml_sycl_match_rms_norm_mul_gate(cgraph, i);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * rms    = cgraph->nodes[i];
    const ggml_tensor * mul_w  = cgraph->nodes[i + 1];
    const ggml_tensor * unary  = cgraph->nodes[i + n - 2];
    ggml_tensor *       dst    = cgraph->nodes[i + n - 1];
    const ggml_tensor * x      = rms->src[0];
    const ggml_tensor * norm_w = sycl_other_src(mul_w, rms);
    const ggml_tensor * gate   = unary->src[0];
    for (int k = i + 2; k < i + n - 2; ++k) {
        const ggml_tensor * view = cgraph->nodes[k];
        if (view->src[0] == rms || view->src[0] == mul_w || view->view_src == rms || view->view_src == mul_w) {
            return 0;
        }
    }
    if (norm_w == nullptr || norm_w == rms || gate == rms || gate == mul_w || sycl_other_src(dst, mul_w) != unary ||
            x->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(x, mul_w) || !ggml_are_same_shape(x, gate) || !ggml_are_same_shape(x, dst) || !ggml_is_contiguous(dst) ||
            x->ne[0] == 0 || x->ne[0] % 4 != 0 || x->ne[0] > 1024 || norm_w->ne[0] != x->ne[0] ||
            x->nb[0] != sizeof(float) || norm_w->nb[0] != sizeof(float) || gate->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 ||
            gate->nb[1] % 16 != 0 || gate->nb[2] % 16 != 0 || gate->nb[3] % 16 != 0 ||
            (norm_w->ne[1] > 1 && norm_w->nb[1] % 16 != 0) ||
            (norm_w->ne[2] > 1 && norm_w->nb[2] % 16 != 0) ||
            (norm_w->ne[3] > 1 && norm_w->nb[3] % 16 != 0) ||
            !sycl_is_aligned_16({ x, norm_w, gate, dst }) ||
            !sycl_same_or_disjoint(dst, x) || !ggml_sycl_spans_disjoint(dst, norm_w) || !sycl_same_or_disjoint(dst, gate)) {
        return 0;
    }
    ggml_sycl_op_rms_norm_mul_gate(ctx, rms, norm_w, gate, ggml_get_unary_op(unary), dst);
    return n - 1;
}

void ggml_sycl_gather_rms_norm_mul_gate(ggml_cgraph * cgraph, int mul_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * dst = cgraph->nodes[mul_idx];
    if (dst->op != GGML_OP_MUL) {
        return;
    }
    const auto try_pair = [&](ggml_tensor * cand_mul_w, ggml_tensor * cand_unary) -> bool {
        if (cand_mul_w->op != GGML_OP_MUL || cand_unary->op != GGML_OP_UNARY ||
                (!sycl_is_unary(cand_unary, GGML_UNARY_OP_SILU) && !sycl_is_unary(cand_unary, GGML_UNARY_OP_SIGMOID))) {
            return false;
        }
        ggml_tensor * cand_rms = nullptr;
        if (cand_mul_w->src[0]->op == GGML_OP_RMS_NORM) {
            cand_rms = cand_mul_w->src[0];
        } else if (cand_mul_w->src[1]->op == GGML_OP_RMS_NORM) {
            cand_rms = cand_mul_w->src[1];
        } else {
            return false;
        }
        std::vector<ggml_tensor *> run = { cand_rms, cand_mul_w, cand_unary };
        std::vector<int> moved;
        const int lo = std::max(0, mul_idx - 32);
        for (const ggml_tensor * t : run) {
            const int idx = sycl_node_idx(cgraph, t, lo, mul_idx);
            if (idx < 0) {
                return false;
            }
            moved.push_back(idx);
        }
        if (!sycl_gather_nodes_ordered(cgraph, moved, run, mul_idx)) {
            return false;
        }
        const ggml_tensor * norm_w = sycl_other_src(cand_mul_w, cand_rms);
        for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cand_rms->src[0], norm_w, cand_unary->src[0] }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(t)), dst);
            }
        }
        const ggml_tensor * rms_root = cand_rms->src[0] != nullptr ? ggml_sycl_view_root(cand_rms->src[0]) : nullptr;
        if (rms_root != nullptr && rms_root->op == GGML_OP_GATED_DELTA_NET) {
            if (norm_w != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(norm_w)),
                                      const_cast<ggml_tensor *>(rms_root));
            }
            if (cand_unary->src[0] != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(cand_unary->src[0])),
                                      const_cast<ggml_tensor *>(rms_root));
            }
            for (int s = 0; s < 6; ++s) {
                if (rms_root->src[s] != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(rms_root->src[s])), dst);
                }
            }
        }
        return true;
    };
    if (!try_pair(dst->src[0], dst->src[1])) {
        try_pair(dst->src[1], dst->src[0]);
    }
}

static int sycl_match_set_rows_tail(const ggml_cgraph * cgraph, int i, int k) {
    if (k >= cgraph->n_nodes) {
        return -1;
    }
    const bool reshape = cgraph->nodes[k]->op == GGML_OP_RESHAPE && k + 1 < cgraph->n_nodes;
    const int  idx_sr  = k + reshape;
    const ggml_tensor * sr = cgraph->nodes[idx_sr];
    if (sr->op != GGML_OP_SET_ROWS || (reshape && sr->src[2] != cgraph->nodes[k])) {
        return -1;
    }
    const int outs[] = { k, idx_sr };
    return sycl_can_fuse_range(cgraph, i, idx_sr - i + 1, outs + !reshape, 1 + reshape) ? idx_sr : -1;
}

int ggml_sycl_match_concat_fill_set_rows(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || cgraph->nodes[i]->op != GGML_OP_FILL || i + 4 >= cgraph->n_nodes ||
            cgraph->nodes[i + 1]->op != GGML_OP_CONCAT || cgraph->nodes[i + 2]->op != GGML_OP_RESHAPE ||
            cgraph->nodes[i + 3]->op != GGML_OP_VIEW) {
        return -1;
    }
    return sycl_match_set_rows_tail(cgraph, i, i + 4);
}

int ggml_sycl_try_fuse_concat_fill_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int idx_sr = ggml_sycl_match_concat_fill_set_rows(cgraph, i);
    if (idx_sr < 0) {
        return 0;
    }
    const ggml_tensor * fill   = cgraph->nodes[i];
    const ggml_tensor * concat = cgraph->nodes[i + 1];
    const ggml_tensor * view   = cgraph->nodes[i + 3];
    ggml_tensor *       sr     = cgraph->nodes[idx_sr];
    const ggml_tensor * src0   = concat->src[0];
    const ggml_tensor * idxs   = sr->src[1];
    const bool dst_type_ok = sr->type == GGML_TYPE_F16 ||
        (sr->type == GGML_TYPE_Q8_0 && src0->ne[0] % QK8_0 == 0 && fill->ne[0] % QK8_0 == 0 &&
         sr->nb[1] % sizeof(block_q8_0) == 0);
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->src[1] != fill || src0 == fill ||
            cgraph->nodes[i + 2]->src[0] != concat || view->src[0] != cgraph->nodes[i + 2] || sr->src[0] != view ||
            fill->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32 || concat->type != GGML_TYPE_F32 ||
            view->type != GGML_TYPE_F32 || !dst_type_ok || idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(idxs) ||
            src0->nb[0] != sizeof(float) || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            fill->ne[1] != src0->ne[1] || fill->ne[2] != 1 || fill->ne[3] != 1 ||
            !ggml_is_contiguous(view) || view->ne[0] != src0->ne[0] + fill->ne[0] ||
            view->ne[1] != src0->ne[1] || view->ne[2] != 1 || view->ne[3] != 1 ||
            idxs->ne[0] != src0->ne[1] || ggml_nrows(idxs) != 1 ||
            sr->ne[0] != view->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1 ||
            sr->nb[0] != ggml_type_size(sr->type) || src0->ne[1] <= 0 || src0->ne[1] > 65535 ||
            !ggml_sycl_spans_disjoint(sr, src0) || !ggml_sycl_spans_disjoint(sr, idxs)) {
        return 0;
    }
    ggml_sycl_op_set_rows_concat_fill(ctx, src0, ggml_get_op_params_f32(fill, 0), fill->ne[0], idxs, sr);
    return idx_sr - i;
}

int ggml_sycl_match_kpool_rope_set_rows(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 12 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * gr = cgraph->nodes[i];
    if (gr->op != GGML_OP_GET_ROWS) {
        return -1;
    }
    const ggml_tensor * pooled = cgraph->nodes[i + 1];
    const int64_t       kpool  = pooled->ne[1];
    const int64_t       ncols  = pooled->ne[0];
    const int64_t       n_new  = pooled->ne[2];
    if (pooled->op != GGML_OP_RESHAPE || pooled->src[0] != gr || pooled->ne[3] != 1 ||
            kpool < 2 || kpool > 8 || ncols != gr->ne[0] || kpool * n_new != gr->ne[1] ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || !ggml_is_contiguous(pooled)) {
        return -1;
    }
    const int idx_scale = i + 2 + 2 * (int) kpool;
    const int idx_r2    = idx_scale + 5;
    if (idx_r2 + 1 >= cgraph->n_nodes || cgraph->nodes[i + 3]->op != GGML_OP_CONT) {
        return -1;
    }
    const bool has_dst_view = idx_r2 + 2 < cgraph->n_nodes &&
        (cgraph->nodes[idx_r2 + 1]->op == GGML_OP_VIEW || cgraph->nodes[idx_r2 + 1]->op == GGML_OP_RESHAPE) &&
        cgraph->nodes[idx_r2 + 2]->op == GGML_OP_SET_ROWS;
    const int idx_sr = idx_r2 + 1 + has_dst_view;
    if (cgraph->nodes[idx_sr]->op != GGML_OP_SET_ROWS) {
        return -1;
    }
    static constexpr ggml_op tail_ops[] = {
        GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_RESHAPE
    };
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[idx_scale + k]->op != tail_ops[k]) {
            return -1;
        }
    }
    const ggml_tensor * acc = nullptr;
    for (int p = 0; p < kpool; ++p) {
        const ggml_tensor * view = cgraph->nodes[i + 2 + 2 * p];
        const ggml_tensor * sum  = cgraph->nodes[i + 3 + 2 * p];
        if (view->op != GGML_OP_VIEW || view->src[0] != pooled || view->view_offs != (size_t) p * pooled->nb[1] ||
                view->ne[0] != ncols || view->ne[1] != n_new || view->ne[2] != 1 || view->ne[3] != 1 ||
                view->nb[1] != pooled->nb[2] ||
                (p == 0 ? sum->src[0] != view : sum->op != GGML_OP_ADD || sycl_other_src(sum, acc) != view)) {
            return -1;
        }
        acc = sum;
    }
    int outs[2];
    int n_outs = 0;
    if (has_dst_view) {
        outs[n_outs++] = idx_r2 + 1;
    }
    outs[n_outs++] = idx_sr;
    return sycl_can_fuse_range(cgraph, i, idx_sr - i + 1, outs, n_outs) ? idx_sr : -1;
}

int ggml_sycl_try_fuse_kpool_rope_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(ctx);
    const int idx_sr = ggml_sycl_match_kpool_rope_set_rows(cgraph, i);
    if (idx_sr < 0) {
        return 0;
    }
    const ggml_tensor * gr     = cgraph->nodes[i];
    const ggml_tensor * pooled = cgraph->nodes[i + 1];
    const int64_t       kpool  = pooled->ne[1];
    const int64_t       ncols  = pooled->ne[0];
    const int64_t       n_new  = pooled->ne[2];
    const int           idx_scale = i + 2 + 2 * (int) kpool;
    const int           idx_r2    = idx_scale + 5;
    const bool          has_dst_view = idx_sr == idx_r2 + 2;

    const ggml_tensor * acc    = cgraph->nodes[i + 1 + 2 * (int) kpool];
    const ggml_tensor * scale  = cgraph->nodes[idx_scale + 0];
    const ggml_tensor * rms    = cgraph->nodes[idx_scale + 1];
    const ggml_tensor * mul    = cgraph->nodes[idx_scale + 2];
    const ggml_tensor * r3     = cgraph->nodes[idx_scale + 3];
    const ggml_tensor * rope   = cgraph->nodes[idx_scale + 4];
    const ggml_tensor * r2     = cgraph->nodes[idx_scale + 5];
    ggml_tensor *       sr     = cgraph->nodes[idx_sr];
    const ggml_tensor * norm_w = sycl_other_src(mul, rms);
    const ggml_tensor * cache  = gr->src[0];
    const ggml_tensor * src_i  = gr->src[1];
    const ggml_tensor * dst_i  = sr->src[1];

    const int rope_ndims = ggml_get_op_params_i32(rope, 1);
    const int rope_mode  = ggml_get_op_params_i32(rope, 2);
    const int rope_noffs = ggml_get_op_params_i32(rope, 15);
    if (rope_mode & GGML_ROPE_TYPE_MROPE) {
        const int32_t * sections = (const int32_t *) rope->op_params + 11;
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) ||
                sections[0] + sections[1] + sections[2] + sections[3] <= 0) {
            return 0;
        }
    }
    const bool q8_0 = cache->type == GGML_TYPE_Q8_0;
    const bool types_ok = q8_0 ?
        sr->type == GGML_TYPE_Q8_0 && ncols % QK8_0 == 0 &&
            cache->nb[1] % sizeof(block_q8_0) == 0 && sr->nb[1] % sizeof(block_q8_0) == 0 :
        cache->type == GGML_TYPE_F16 && sr->type == GGML_TYPE_F16;

    if (scale->src[0] != acc || ggml_get_op_params_f32(scale, 1) != 0.0f || rms->src[0] != scale ||
            norm_w == nullptr || norm_w == rms ||
            r3->src[0] != mul || r3->ne[0] != ncols || r3->ne[1] != 1 || r3->ne[2] != n_new || r3->ne[3] != 1 ||
            rope->src[0] != r3 || rope->src[1]->type != GGML_TYPE_I32 ||
            r2->src[0] != rope || r2->ne[0] != ncols || r2->ne[1] != n_new || r2->ne[2] != 1 || r2->ne[3] != 1 ||
            sr->src[0] != r2 || (has_dst_view && sr->src[2] != cgraph->nodes[idx_r2 + 1]) || !types_ok ||
            cache->nb[0] != ggml_type_size(cache->type) || sr->nb[0] != ggml_type_size(sr->type) ||
            cache->ne[0] != ncols || cache->ne[2] != 1 || cache->ne[3] != 1 ||
            sr->ne[0] != ncols || sr->ne[2] != 1 || sr->ne[3] != 1 ||
            src_i->type != GGML_TYPE_I32 || !ggml_is_contiguous(src_i) ||
            src_i->ne[0] != kpool * n_new || ggml_nrows(src_i) != 1 ||
            dst_i->type != GGML_TYPE_I64 || !ggml_is_contiguous(dst_i) ||
            dst_i->ne[0] != n_new || ggml_nrows(dst_i) != 1 ||
            norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != ncols || ggml_nrows(norm_w) != 1 ||
            rope->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
            ncols == 0 || ncols % 2 != 0 || ncols > 512 ||
            rope_ndims % 2 != 0 || rope_noffs != 0 || n_new <= 0 || n_new > 65535 ||
            (rope_mode != GGML_ROPE_TYPE_NORMAL && rope_mode != GGML_ROPE_TYPE_NEOX &&
             rope_mode != GGML_ROPE_TYPE_MROPE && rope_mode != GGML_ROPE_TYPE_IMROPE)) {
        return 0;
    }

    bool cache_ok = ggml_sycl_spans_disjoint(sr, cache);
    if (!cache_ok && sr->nb[1] == cache->nb[1] && sr->ne[1] == cache->ne[1] && sr->data != cache->data) {
        const bool   dst_after = sr->data > cache->data;
        const size_t delta     = dst_after
            ? (const char *) sr->data - (const char *) cache->data
            : (const char *) cache->data - (const char *) sr->data;
        const size_t first_row = ggml_row_size(dst_after ? cache->type : sr->type, ncols);
        const size_t last_row  = ggml_row_size(dst_after ? sr->type : cache->type, ncols);
        cache_ok = delta >= first_row && delta + last_row <= sr->nb[1];
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ src_i, dst_i, norm_w, rope->src[1], rope->src[2] }) {
        cache_ok = cache_ok && ggml_sycl_spans_disjoint(sr, t);
    }
    if (!cache_ok) {
        return 0;
    }
    ggml_sycl_op_kpool_rms_norm_mul_rope_set_rows(ctx, cache, src_i, (int) kpool, ggml_get_op_params_f32(scale, 0),
                                                  rms, norm_w, rope, sr);
    return idx_sr - i;
}

static bool sycl_rope_params_ok(const ggml_tensor * rope, bool allow_f16_src, bool allow_q8_dst, const ggml_tensor * sr) {
    const int mode   = ggml_get_op_params_i32(rope, 2);
    const int n_dims = ggml_get_op_params_i32(rope, 1);
    const int n_offs = ggml_get_op_params_i32(rope, 15);
    if (rope->src[0]->ne[0] % 2 != 0 || n_dims % 2 != 0 || n_offs != 0 ||
            rope->src[1]->type != GGML_TYPE_I32 ||
            (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
             mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE)) {
        return false;
    }
    if (mode & GGML_ROPE_TYPE_MROPE) {
        const int32_t * sections = (const int32_t *) rope->op_params + 11;
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) ||
                sections[0] + sections[1] + sections[2] + sections[3] <= 0) {
            return false;
        }
    }
    if (!allow_f16_src && rope->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (rope->src[0]->type != GGML_TYPE_F32 && rope->src[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (sr != nullptr) {
        if (rope->src[0]->ne[3] != 1 || sr->src[1]->type != GGML_TYPE_I64) {
            return false;
        }
        if (sr->type == GGML_TYPE_Q8_0) {
            return allow_q8_dst && rope->src[0]->ne[0] % QK8_0 == 0 && rope->src[0]->ne[0] <= 512 &&
                   sr->nb[1] % sizeof(block_q8_0) == 0;
        }
        return sr->type == GGML_TYPE_F32 || sr->type == GGML_TYPE_F16;
    }
    return rope->type == GGML_TYPE_F32 || rope->type == GGML_TYPE_F16;
}

int ggml_sycl_match_rms_norm_mul_rope(const ggml_cgraph * cgraph, int i, int & idx_sr_out) {
    idx_sr_out = -1;
    if (!g_ggml_sycl_enable_fusion || i + 1 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    const ggml_tensor * rms = cgraph->nodes[i];
    const bool has_mul = cgraph->nodes[i + 1]->op == GGML_OP_MUL;
    const int  idx_rope = i + 1 + has_mul;
    if (idx_rope >= cgraph->n_nodes || cgraph->nodes[idx_rope]->op != GGML_OP_ROPE) {
        return 0;
    }
    const ggml_tensor * mul  = has_mul ? cgraph->nodes[i + 1] : nullptr;
    const ggml_tensor * rope = cgraph->nodes[idx_rope];
    const ggml_tensor * x    = rms->src[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
            x->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(x)) {
        return 0;
    }
    if (has_mul) {
        if (mul->src[0] == mul->src[1]) {
            return 0;
        }
        const ggml_tensor * norm_w = sycl_other_src(mul, rms);
        if (norm_w == nullptr || norm_w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
                norm_w->nb[0] != sizeof(float) || !ggml_are_same_shape(rms, mul) ||
                (rms == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms)) ||
                !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1]) ||
                rope->src[0] != mul || rope->src[1] == rms || rope->src[1] == mul ||
                rope->src[2] == rms || rope->src[2] == mul) {
            return 0;
        }
    } else if (rope->src[0] != rms || rope->src[1] == rms || rope->src[2] == rms) {
        return 0;
    }

    if (idx_rope + 2 < cgraph->n_nodes && cgraph->nodes[idx_rope + 1]->op == GGML_OP_VIEW) {
        const int idx_sr = sycl_match_set_rows_tail(cgraph, i, idx_rope + 2);
        if (idx_sr >= 0) {
            const ggml_tensor * view = cgraph->nodes[idx_rope + 1];
            const ggml_tensor * sr   = cgraph->nodes[idx_sr];
            if (view->src[0] == rope && ggml_is_contiguous(view) &&
                    view->ne[0] == rope->ne[0] * rope->ne[1] &&
                    sycl_rope_params_ok(rope, false, true, sr)) {
                idx_sr_out = idx_sr;
                return idx_sr - i + 1;
            }
        }
    }
    if (!sycl_rope_params_ok(rope, false, false, nullptr)) {
        return 0;
    }
    const int n = idx_rope - i + 1;
    return sycl_can_fuse_range(cgraph, i, n, &idx_rope, 1) ? n : 0;
}

int ggml_sycl_try_fuse_rms_norm_mul_rope(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    int idx_sr = -1;
    const int n = ggml_sycl_match_rms_norm_mul_rope(cgraph, i, idx_sr);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * rms    = cgraph->nodes[i];
    const bool          has_mul = cgraph->nodes[i + 1]->op == GGML_OP_MUL;
    const ggml_tensor * norm_w = has_mul ? sycl_other_src(cgraph->nodes[i + 1], rms) : nullptr;
    ggml_tensor *       rope   = cgraph->nodes[i + 1 + has_mul];
    ggml_tensor *       sr     = idx_sr >= 0 ? cgraph->nodes[idx_sr] : nullptr;
    const ggml_tensor * dst_t  = sr != nullptr ? sr : rope;

    if (sr != nullptr) {
        if (!ggml_sycl_spans_disjoint(dst_t, rms->src[0]) || !ggml_sycl_spans_disjoint(dst_t, sr->src[1])) {
            return 0;
        }
    } else if (!sycl_same_or_disjoint(dst_t, rms->src[0])) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ norm_w, rope->src[1], rope->src[2] }) {
        if (!ggml_sycl_spans_disjoint(dst_t, t)) {
            return 0;
        }
    }
    ggml_sycl_op_rms_norm_mul_rope_fused(ctx, rms, norm_w, rope, sr);
    return n - 1;
}

int ggml_sycl_match_rope_set_rows(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || cgraph->nodes[i]->op != GGML_OP_ROPE || i + 2 >= cgraph->n_nodes ||
            cgraph->nodes[i + 1]->op != GGML_OP_VIEW) {
        return -1;
    }
    const int idx_sr = sycl_match_set_rows_tail(cgraph, i, i + 2);
    if (idx_sr < 0) {
        return -1;
    }
    const ggml_tensor * rope = cgraph->nodes[i];
    const ggml_tensor * view = cgraph->nodes[i + 1];
    const ggml_tensor * sr   = cgraph->nodes[idx_sr];
    if (view->src[0] != rope || !ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1] ||
            !sycl_rope_params_ok(rope, true, true, sr)) {
        return -1;
    }
    return idx_sr;
}

int ggml_sycl_try_fuse_rope_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int idx_sr = ggml_sycl_match_rope_set_rows(cgraph, i);
    if (idx_sr < 0) {
        return 0;
    }
    ggml_tensor * rope = cgraph->nodes[i];
    ggml_tensor * sr   = cgraph->nodes[idx_sr];
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ rope->src[0], rope->src[1], rope->src[2], sr->src[1] }) {
        if (!ggml_sycl_spans_disjoint(sr, t)) {
            return 0;
        }
    }
    ggml_sycl_op_rms_norm_mul_rope_fused(ctx, nullptr, nullptr, rope, sr);
    return idx_sr - i;
}

void ggml_sycl_gather_rope_set_rows(ggml_cgraph * cgraph, int sr_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * sr = cgraph->nodes[sr_idx];
    if (sr->op != GGML_OP_SET_ROWS) {
        return;
    }
    ggml_tensor * view = sr->src[0];
    if (view->op != GGML_OP_VIEW || view->src[0]->op != GGML_OP_ROPE) {
        return;
    }
    ggml_tensor * rope = view->src[0];
    std::vector<ggml_tensor *> run;
    const ggml_tensor * norm_src = nullptr;
    const ggml_tensor * norm_w   = nullptr;
    if (rope->src[0]->op == GGML_OP_MUL) {
        ggml_tensor * mul = rope->src[0];
        ggml_tensor * rms = mul->src[0]->op == GGML_OP_RMS_NORM ? mul->src[0]
            : (mul->src[1]->op == GGML_OP_RMS_NORM ? mul->src[1] : nullptr);
        if (rms != nullptr) {
            run      = { rms, mul, rope, view };
            norm_src = rms->src[0];
            norm_w   = sycl_other_src(mul, rms);
        }
    }
    if (run.empty()) {
        run      = { rope, view };
        norm_src = rope->src[0];
    }
    std::vector<int> moved;
    const int lo = std::max(0, sr_idx - 32);
    for (const ggml_tensor * t : run) {
        const int idx = sycl_node_idx(cgraph, t, lo, sr_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }
    if (sycl_gather_nodes_ordered(cgraph, moved, run, sr_idx)) {
        for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ norm_src, norm_w, rope->src[1], rope->src[2] }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(t)), sr);
            }
        }
    }
}

static bool sycl_fwht_set_rows_params_ok(const ggml_tensor * fwht, const ggml_tensor * r4,
                                         const ggml_tensor * view, const ggml_tensor * sr,
                                         int64_t & n_head_out, int64_t & n_tokens_out) {
    if (fwht->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(fwht, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
            fwht->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src = fwht->src[1];
    const int64_t n = src->ne[0];
    if ((src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) || !ggml_is_contiguous(src) ||
            (n != 64 && n != 128 && n != 256 && n != 512)) {
        return false;
    }
    if (r4 != nullptr && (r4->op != GGML_OP_RESHAPE || r4->src[0] != fwht || r4->type != GGML_TYPE_F32 ||
            r4->ne[0] != n || r4->ne[3] != 1)) {
        return false;
    }
    const ggml_tensor * view_src = r4 != nullptr ? r4 : fwht;
    if (view->op != GGML_OP_VIEW || view->src[0] != view_src || view->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(view) || view->ne[2] != 1 || view->ne[3] != 1 || view->ne[0] % n != 0) {
        return false;
    }
    const int64_t n_head   = r4 != nullptr ? r4->ne[1] : (view->ne[0] / n);
    const int64_t n_tokens = view->ne[1];
    if (n_head <= 0 || n_tokens <= 0 || view->ne[0] != n * n_head || ggml_nrows(src) != n_head * n_tokens) {
        return false;
    }
    const ggml_tensor * idxs = sr->src[1];
    const bool dst_type_ok = sr->type == GGML_TYPE_F32 || sr->type == GGML_TYPE_F16 ||
        (sr->type == GGML_TYPE_Q8_0 && n % QK8_0 == 0 && sr->nb[1] % sizeof(block_q8_0) == 0);
    if (sr->src[0] != view || !dst_type_ok || sr->nb[0] != ggml_type_size(sr->type) ||
            sr->ne[0] != view->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1 ||
            idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(idxs) ||
            idxs->ne[0] != n_tokens || ggml_nrows(idxs) != 1) {
        return false;
    }
    n_head_out   = n_head;
    n_tokens_out = n_tokens;
    return true;
}

int ggml_sycl_match_fwht_set_rows(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 2 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_MUL_MAT ||
            ggml_get_op_params_i32(cgraph->nodes[i], 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return -1;
    }
    const bool has_r4 = cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE;
    const int  idx_v  = i + 1 + has_r4;
    if (idx_v + 1 >= cgraph->n_nodes || cgraph->nodes[idx_v]->op != GGML_OP_VIEW) {
        return -1;
    }
    const int idx_sr = sycl_match_set_rows_tail(cgraph, i, idx_v + 1);
    if (idx_sr < 0) {
        return -1;
    }
    const ggml_tensor * r4   = has_r4 ? cgraph->nodes[i + 1] : nullptr;
    const ggml_tensor * view = cgraph->nodes[idx_v];
    const ggml_tensor * sr   = cgraph->nodes[idx_sr];
    int64_t n_head = 0, n_tokens = 0;
    if (!sycl_fwht_set_rows_params_ok(cgraph->nodes[i], r4, view, sr, n_head, n_tokens)) {
        return -1;
    }
    return idx_sr;
}

int ggml_sycl_try_fuse_fwht_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int idx_sr = ggml_sycl_match_fwht_set_rows(cgraph, i);
    if (idx_sr < 0) {
        return 0;
    }
    const ggml_tensor * fwht = cgraph->nodes[i];
    const ggml_tensor * r4   = cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE ? cgraph->nodes[i + 1] : nullptr;
    const ggml_tensor * view = cgraph->nodes[i + 1 + (r4 != nullptr)];
    ggml_tensor *       sr   = cgraph->nodes[idx_sr];
    if (!ggml_sycl_spans_disjoint(sr, fwht->src[1]) || !ggml_sycl_spans_disjoint(sr, sr->src[1])) {
        return 0;
    }
    int64_t n_head = 0, n_tokens = 0;
    if (!sycl_fwht_set_rows_params_ok(fwht, r4, view, sr, n_head, n_tokens)) {
        return 0;
    }
    return ggml_sycl_op_fwht_set_rows(ctx, fwht->src[1], n_head, n_tokens, sr->src[1], sr) ? idx_sr - i : 0;
}

void ggml_sycl_gather_fwht_set_rows(ggml_cgraph * cgraph, int sr_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * sr = cgraph->nodes[sr_idx];
    if (sr->op != GGML_OP_SET_ROWS) {
        return;
    }
    ggml_tensor * view = sr->src[0];
    if (view->op != GGML_OP_VIEW) {
        return;
    }
    ggml_tensor * r4   = view->src[0]->op == GGML_OP_RESHAPE ? view->src[0] : nullptr;
    ggml_tensor * fwht = r4 != nullptr ? r4->src[0] : view->src[0];
    if (fwht->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(fwht, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return;
    }
    std::vector<ggml_tensor *> run = r4 != nullptr ? std::vector<ggml_tensor *>{ fwht, r4, view }
                                                   : std::vector<ggml_tensor *>{ fwht, view };
    std::vector<int> moved;
    const int lo = std::max(0, sr_idx - 32);
    for (const ggml_tensor * t : run) {
        const int idx = sycl_node_idx(cgraph, t, lo, sr_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }
    if (sycl_gather_nodes_ordered(cgraph, moved, run, sr_idx)) {
        for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ fwht->src[1], sr->src[1] }) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(t)), sr);
            }
        }
    }
}

static bool sycl_match_hc_pre_from_mm(
        const ggml_cgraph * cgraph, int start_i, int idx_mm,
        const ggml_tensor * scale, int extra_out_idx,
        int & idx_hc_out, bool & write_scale_out) {
    if (idx_mm < 0 || idx_mm + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[idx_mm];
    if (mm->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const int max_k = std::min(cgraph->n_nodes - 1, idx_mm + 4);
    for (int k = idx_mm + 1; k <= max_k; ++k) {
        const ggml_tensor * nk = cgraph->nodes[k];
        if (nk->op == GGML_OP_VIEW || nk->op == GGML_OP_RESHAPE) {
            continue;
        }
        if (nk->op != GGML_OP_DSV4_HC_PRE) {
            return false;
        }

        const ggml_tensor * hc = nk;
        const ggml_tensor * g  = hc->src[1];
        for (int hop = 0; hop < 3 && g != nullptr && g != mm &&
                 (g->op == GGML_OP_VIEW || g->op == GGML_OP_RESHAPE); ++hop) {
            if (g->view_offs != 0 || !ggml_is_contiguous(g)) {
                g = nullptr;
                break;
            }
            g = g->view_src != nullptr ? g->view_src : g->src[0];
        }
        if (g != mm) {
            return false;
        }

        const ggml_tensor * w   = mm->src[0];
        const ggml_tensor * act = mm->src[1];
        const ggml_tensor * x   = hc->src[0];
        if (w == nullptr || act == nullptr || x == nullptr) {
            return false;
        }
        if ((w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) || w->ne[0] != QK_K || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
        if (act->type != GGML_TYPE_F32 || act->ne[0] != QK_K || act->ne[1] < 1 || act->ne[1] > 16 ||
                act->ne[2] != 1 || act->ne[3] != 1 || !ggml_is_contiguous(act)) {
            return false;
        }
        const int64_t nt = act->ne[1];
        if (hc->type != GGML_TYPE_F32 || hc->ne[1] != nt || hc->ne[2] != 1 || hc->ne[3] != 1 ||
                !ggml_is_contiguous(hc)) {
            return false;
        }
        const int64_t n_embd = hc->ne[0];
        if (n_embd < 32 || (n_embd % 32) != 0 || w->ne[1] != n_embd * 4 ||
                mm->ne[0] != n_embd * 4 || mm->ne[1] != nt || mm->ne[2] != 1 || mm->ne[3] != 1) {
            return false;
        }
        if (x->ne[0] != n_embd || x->ne[1] != 4 || x->ne[2] != nt || x->ne[3] != 1 ||
                x->nb[0] != sizeof(float) || ggml_get_op_params_i32(hc, 1) == 0) {
            return false;
        }

        const int n = k - start_i + 1;
        if (n > 32) {
            return false;
        }
        int outs[3] = { k, 0, 0 };
        int n_outs  = 1;
        if (extra_out_idx >= 0) {
            outs[n_outs++] = extra_out_idx;
        }
        if (scale == nullptr) {
            if (!sycl_can_fuse_range(cgraph, start_i, n, outs, n_outs) || !ggml_sycl_spans_disjoint(hc, act)) {
                return false;
            }
            write_scale_out = false;
        } else {
            if (extra_out_idx < 0 && sycl_can_fuse_range(cgraph, start_i, n, outs, n_outs)) {
                if (!ggml_sycl_spans_disjoint(hc, scale->src[0])) {
                    return false;
                }
                write_scale_out = false;
            } else {
                outs[n_outs++] = start_i;
                if (!sycl_can_fuse_range(cgraph, start_i, n, outs, n_outs) ||
                        !ggml_sycl_spans_disjoint(scale, scale->src[0]) ||
                        !ggml_sycl_spans_disjoint(hc, scale->src[0]) ||
                        !ggml_sycl_spans_disjoint(hc, scale)) {
                    return false;
                }
                write_scale_out = true;
            }
        }
        idx_hc_out = k;
        return true;
    }
    return false;
}

static bool sycl_match_scale_silu_hc_pre_detail(
        const ggml_cgraph * cgraph, int i, int & idx_mm_out, int & idx_hc_out, bool & write_scale_out) {
    if (!g_ggml_sycl_enable_fusion || i < 0 || i + 3 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_SCALE) {
        return false;
    }
    const ggml_tensor * scale = cgraph->nodes[i];
    if (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
            scale->src[0] == nullptr || scale->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale->src[0]) || scale->ne[0] < QK_K ||
            scale->ne[1] < 1 || scale->ne[1] > 8 || scale->ne[2] != 1 || scale->ne[3] != 1 ||
            scale->nb[1] != scale->src[0]->nb[1]) {
        return false;
    }

    const int n_views = sycl_count_views(cgraph, i + 1, 2);
    const int idx_silu = i + 1 + n_views;
    if (idx_silu + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * silu = cgraph->nodes[idx_silu];
    if (!sycl_is_unary(silu, GGML_UNARY_OP_SILU) || !ggml_is_contiguous(silu) ||
            silu->type != GGML_TYPE_F32 || silu->ne[0] != QK_K || silu->ne[1] != scale->ne[1] ||
            silu->ne[2] != 1 || silu->ne[3] != 1) {
        return false;
    }

    int extra_out_idx = -1;
    if (n_views == 0) {
        if (silu->src[0] != scale || scale->ne[0] != QK_K) {
            return false;
        }
    } else {
        int lo_idx = -1;
        for (int v = 0; v < n_views; ++v) {
            const ggml_tensor * vt = cgraph->nodes[i + 1 + v];
            if (vt->view_src != scale) {
                return false;
            }
            if (silu->src[0] == vt) {
                if (vt->view_offs != 0 || vt->nb[0] != sizeof(float) ||
                        vt->ne[0] != QK_K || vt->ne[1] != scale->ne[1] ||
                        vt->nb[1] != scale->nb[1]) {
                    return false;
                }
                lo_idx = i + 1 + v;
            } else {
                extra_out_idx = i + 1 + v;
            }
        }
        if (lo_idx < 0) {
            return false;
        }
    }

    const int idx_mm = idx_silu + 1;
    if (cgraph->nodes[idx_mm]->op != GGML_OP_MUL_MAT || cgraph->nodes[idx_mm]->src[1] != silu) {
        return false;
    }
    if (!sycl_match_hc_pre_from_mm(cgraph, i, idx_mm, scale, extra_out_idx, idx_hc_out, write_scale_out)) {
        return false;
    }
    idx_mm_out = idx_mm;
    return true;
}

int ggml_sycl_match_scale_silu_hc_pre(const ggml_cgraph * cgraph, int i) {
    int  idx_mm      = -1;
    int  idx_hc      = -1;
    bool write_scale = false;
    return sycl_match_scale_silu_hc_pre_detail(cgraph, i, idx_mm, idx_hc, write_scale) ? idx_hc : -1;
}

int ggml_sycl_match_hc_pre_gate_mm(const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i < 0 || i + 1 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return -1;
    }
    int  idx_hc      = -1;
    bool write_scale = false;
    return sycl_match_hc_pre_from_mm(cgraph, i, i, nullptr, -1, idx_hc, write_scale) ? idx_hc : -1;
}

int ggml_sycl_try_fuse_hc_pre_gate_mm(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }
    int  idx_mm      = -1;
    int  idx_hc      = -1;
    bool write_scale = false;
    ggml_tensor * scale = nullptr;

    if (cgraph->nodes[i]->op == GGML_OP_SCALE) {
        if (!sycl_match_scale_silu_hc_pre_detail(cgraph, i, idx_mm, idx_hc, write_scale)) {
            return 0;
        }
        scale = cgraph->nodes[i];
    } else if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
        if (!sycl_match_hc_pre_from_mm(cgraph, i, i, nullptr, -1, idx_hc, write_scale)) {
            return 0;
        }
        idx_mm = i;
    } else {
        return 0;
    }

    ggml_tensor * mm = cgraph->nodes[idx_mm];
    ggml_tensor * hc = cgraph->nodes[idx_hc];
    ggml_sycl_opt_for_reorder_dmmv(ctx, mm->src[0], mm->src[1], mm);
    if (!ggml_sycl_dsv4_hc_pre_gate_mm_supported(ctx.device, mm, hc)) {
        return 0;
    }
    ggml_sycl_op_dsv4_hc_pre_gate_mm(ctx, mm, hc, scale, write_scale);
    return idx_hc - i;
}

static bool sycl_is_top_k_rows(const ggml_tensor * t) {
    const char * id = t->op == GGML_OP_CUSTOM ? ggml_internal_op_id(t) : nullptr;
    return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0;
}

int ggml_sycl_try_fuse_top_k_rows_pair(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * n0 = cgraph->nodes[i];
    if (!sycl_is_top_k_rows(n0)) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 4 &&
           (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        ++j;
    }
    if (j >= cgraph->n_nodes || !sycl_is_top_k_rows(cgraph->nodes[j])) {
        return 0;
    }
    ggml_tensor * n1 = cgraph->nodes[j];
    const bool i32_first = n0->type == GGML_TYPE_I32;
    ggml_tensor * dst_i32  = i32_first ? n0 : n1;
    ggml_tensor * dst_mask = i32_first ? n1 : n0;
    const int32_t n_groups = ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 1);
    const ggml_tensor * keys = n0->src[0];
    if (!ggml_sycl_internal_top_k_rows_supported(n0) || !ggml_sycl_internal_top_k_rows_supported(n1) ||
            keys->type != GGML_TYPE_I32 || n0->src[0] != n1->src[0] || n0->src[1] != n1->src[1] ||
            n0->src[2] != n1->src[2] || n0->src[3] != n1->src[3] ||
            dst_i32->type != GGML_TYPE_I32 || (dst_mask->type != GGML_TYPE_F16 && dst_mask->type != GGML_TYPE_F32) ||
            ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 0) != ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 0) ||
            n_groups != ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 1) ||
            ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 2) != ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 2) ||
            dst_mask->nb[0] != ggml_type_size(dst_mask->type) || dst_i32->nb[0] != sizeof(int32_t) ||
            dst_mask->ne[0] != dst_i32->ne[0] || dst_mask->ne[2] != dst_i32->ne[2] || dst_mask->ne[3] != dst_i32->ne[3]) {
        return 0;
    }
    const bool shape_ok = n_groups <= 1 ?
        dst_mask->ne[1] == dst_i32->ne[1] && keys->ne[0] > 0 && keys->ne[0] <= 2048 :
        dst_i32->ne[1] == (keys->ne[1] + n_groups - 1) / n_groups && dst_mask->ne[1] == dst_i32->ne[1] * n_groups;
    if (!shape_ok || !ggml_sycl_spans_disjoint(dst_mask, dst_i32)) {
        return 0;
    }
    for (int s = 0; s < 4; ++s) {
        if (!ggml_sycl_spans_disjoint(dst_mask, n0->src[s]) || !ggml_sycl_spans_disjoint(dst_i32, n0->src[s])) {
            return 0;
        }
    }
    ggml_sycl_op_top_k_rows_dual(ctx, dst_mask, dst_i32);
    return j - i;
}

static bool sycl_get_rows_lightning_indexer_eligible(const ggml_tensor * get_rows, const ggml_tensor * reshape,
                                                   const ggml_tensor * li) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_lightning_indexer ||
            get_rows == nullptr || li == nullptr ||
            get_rows->op != GGML_OP_GET_ROWS || li->op != GGML_OP_LIGHTNING_INDEXER ||
            (get_rows->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (reshape != nullptr) {
        if (reshape->op != GGML_OP_RESHAPE || reshape->view_src != get_rows || reshape->view_offs != 0 ||
                !ggml_is_contiguous(reshape) || (reshape->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (li->src[1] != reshape) {
            return false;
        }
    } else if (li->src[1] != get_rows) {
        return false;
    }

    const ggml_tensor * k_raw = get_rows->src[0];
    const ggml_tensor * k_idx = get_rows->src[1];
    const ggml_tensor * q     = li->src[0];
    const ggml_tensor * k     = li->src[1];
    const ggml_tensor * w     = li->src[2];
    const ggml_tensor * m     = li->src[3];
    if (k_raw == nullptr || k_idx == nullptr || q == nullptr || k == nullptr || w == nullptr || m == nullptr) {
        return false;
    }
    if (li->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            !(m->type == GGML_TYPE_F16 || (m->type == GGML_TYPE_I32 && m->ne[0] == 2)) ||
            k_raw->type != GGML_TYPE_Q8_0 || k_idx->type != GGML_TYPE_I32) {
        return false;
    }
    if (k_raw->ne[0] != WARP_SIZE * 8 || k_raw->ne[2] != 1 || k_raw->ne[3] != 1 ||
            k_raw->nb[0] != sizeof(block_q8_0) || k_idx->ne[2] != 1 || k_idx->ne[3] != 1 ||
            k_idx->nb[0] != sizeof(int32_t) || k_idx->ne[0] != k->ne[2] || !ggml_is_contiguous(get_rows)) {
        return false;
    }
    if (q->ne[0] != WARP_SIZE * 8 || q->nb[0] != sizeof(float) || m->nb[0] != ggml_type_size(m->type) ||
            li->nb[0] != sizeof(float)) {
        return false;
    }
    const bool aligned = reinterpret_cast<uintptr_t>(q->data) % 16 == 0 &&
                         q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(k_raw->data) % 2 == 0 && k_raw->nb[1] % 2 == 0;
    const int64_t max_index = INT32_MAX - 128;
    const bool shape_ok = q->ne[1] > 0 && q->ne[2] > 0 && q->ne[3] > 0 && k->ne[2] > 0 && m->ne[3] > 0 &&
                          q->ne[1] <= max_index && q->ne[2] <= max_index && q->ne[3] <= max_index &&
                          k->ne[2] <= max_index && m->ne[3] <= max_index;
    const int64_t n_kv_groups = (k->ne[2] + 31) / 32;
    const int64_t step_ok     = INT32_MAX / (4 * WARP_SIZE) / std::max<int64_t>(1, n_kv_groups) / q->ne[3];
    if (!aligned || !shape_ok || step_ok == 0) {
        return false;
    }
    return ggml_sycl_spans_disjoint(li, k_raw) && ggml_sycl_spans_disjoint(li, k_idx);
}

void ggml_sycl_gather_get_rows_lightning_indexer(ggml_cgraph * cgraph, int li_idx,
                                                 ggml_backend_graph_optimize_params * params) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_lightning_indexer ||
            li_idx <= 0 || li_idx >= cgraph->n_nodes) {
        return;
    }
    ggml_tensor * li = cgraph->nodes[li_idx];
    if (li->op != GGML_OP_LIGHTNING_INDEXER || li->src[1] == nullptr) {
        return;
    }
    ggml_tensor * k_view   = li->src[1];
    ggml_tensor * reshape  = k_view->op == GGML_OP_RESHAPE ? k_view : nullptr;
    ggml_tensor * get_rows = reshape ? reshape->view_src : k_view;
    if (!sycl_get_rows_lightning_indexer_eligible(get_rows, reshape, li)) {
        return;
    }

    const int lo      = std::max(0, li_idx - 64);
    const int gr_idx  = sycl_node_idx(cgraph, get_rows, lo, li_idx);
    if (gr_idx < 0) {
        return;
    }
    const int resh_idx = reshape ? sycl_node_idx(cgraph, reshape, gr_idx + 1, li_idx) : -1;
    if (reshape && resh_idx < 0) {
        return;
    }

    for (int j = gr_idx + 1; j < cgraph->n_nodes; ++j) {
        if (j == resh_idx || j == li_idx) {
            continue;
        }
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->view_src == get_rows || (reshape && t->view_src == reshape)) {
            return;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == get_rows || (reshape && t->src[s] == reshape)) {
                return;
            }
        }
    }

    std::vector<int> moved;
    std::vector<ggml_tensor *> run;
    moved.push_back(gr_idx);
    run.push_back(get_rows);
    if (reshape) {
        moved.push_back(resh_idx);
        run.push_back(reshape);
    }
    if (sycl_gather_nodes_ordered(cgraph, moved, run, li_idx)) {
        params->add_alloc_dep(params->user_data, get_rows->src[0], li);
        params->add_alloc_dep(params->user_data, get_rows->src[1], li);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(get_rows->src[0])), li);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ggml_sycl_view_root(get_rows->src[1])), li);
    }
}

int ggml_sycl_try_fuse_get_rows_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || !g_ggml_sycl_lightning_indexer ||
            i < 0 || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * get_rows = cgraph->nodes[i];
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->src[0] == nullptr ||
            get_rows->src[0]->type != GGML_TYPE_Q8_0) {
        return 0;
    }
    int next = i + 1;
    ggml_tensor * reshape = nullptr;
    if (next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[next]->view_src == get_rows) {
        reshape = cgraph->nodes[next];
        ++next;
    }
    if (next >= cgraph->n_nodes || cgraph->nodes[next]->op != GGML_OP_LIGHTNING_INDEXER) {
        return 0;
    }
    ggml_tensor * li = cgraph->nodes[next];
    if (!sycl_get_rows_lightning_indexer_eligible(get_rows, reshape, li)) {
        return 0;
    }
    for (int j = next + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->view_src == get_rows || (reshape && t->view_src == reshape)) {
            return 0;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == get_rows || (reshape && t->src[s] == reshape)) {
                return 0;
            }
        }
    }
    ggml_sycl_op_lightning_indexer_indexed(ctx, li, get_rows->src[0], get_rows->src[1]);
    return next - i;
}
