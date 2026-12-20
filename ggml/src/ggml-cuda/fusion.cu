#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "fwht.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "internal-ops.cuh"
#include "lightning-indexer.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "quantize.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "top-k-mask.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

// Buffer- and batch-size independent matcher for fused gate/up/GLU few-row MMQ (keeps graph_optimize topology uniform across ubatch sizes).
static bool ggml_cuda_mul_mat_q_few_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if (up->op != GGML_OP_MUL_MAT || !ggml_cuda_mmq_few_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    if (ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0)) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    return ampere_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q_few(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_few_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    return ggml_cuda_should_fuse_mmq_few(up, gate, glu, cc);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    const bool valid_state_type =
        dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16;
    if (dst->op != GGML_OP_VIEW || !valid_state_type || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) || dst->nb[1] != (size_t) ggml_row_size(dst->type, D)) {
        return 0;
    }

    fused_state_cpy.data        = dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / ggml_type_size(dst->type)) : 0;
    fused_state_cpy.state_type  = dst->type;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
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
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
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

        // VIEW->ARGSORT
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

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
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
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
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

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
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

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * experts_add  = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * lead = cgraph->nodes[node_idx];
    const ggml_tensor * add_node = nullptr;
    int add_count = 0;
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

    const int mul_idx = node_idx + add_count;
    const ggml_tensor * first = cgraph->nodes[mul_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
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

    // Match both structural forms:
    //   [ADD(a, b) ->] (experts * expert_scale) * router_weight
    //   [ADD(a, b) ->] experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (mul_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[mul_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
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
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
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
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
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
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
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

    match.experts      = experts;
    match.experts_add  = experts_add;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq and mmq-few quantize src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) &&
                (ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up) || ggml_cuda_should_fuse_mul_mat_q_few(ffn_up, ffn_gate, glu));
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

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

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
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
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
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
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

static_assert(GGML_CUDA_Q8_1_FEW_NCOLS == MMQ_FEW_NCOLS, "Q8_1_FEW_NCOLS mismatch");
static_assert(GGML_CUDA_Q8_1_FEW_INT4  == MMQ_FEW_Q8_1_INT4, "Q8_1_FEW_INT4 mismatch");
static_assert(GGML_CUDA_Q8_1_MMQ_INT4 * sizeof(int4) == sizeof(block_q8_1_mmq), "Q8_1_MMQ_INT4 mismatch");

static constexpr mmq_q8_1_ds_layout q8_1_mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ1_S ?
        MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

ggml_cuda_q8_1_targets ggml_cuda_q8_1_try_acquire_producer_targets(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int start_idx,
        const ggml_tensor * produced_dst, bool require_pad_multiple,
        ggml_cuda_q8_1_few_mode few_mode, bool allow_few_3d) {
    ggml_cuda_q8_1_targets out = {};
    if (cuda_ctx == nullptr || cgraph == nullptr || produced_dst == nullptr) {
        return out;
    }
    if (!cuda_ctx->q8_1_cache.graph_active || !cuda_ctx->q8_1_cache.stream_safe || ggml_cuda_q8_1_cache::is_disabled()) {
        return out;
    }
    if (produced_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(produced_dst) || produced_dst->data == nullptr) {
        return out;
    }
    const int64_t total_ne = ggml_nelements(produced_dst);
    if (total_ne == 0 || (produced_dst->ne[0] % QK8_1 != 0 && total_ne % MATRIX_ROW_PADDING != 0)) {
        return out;
    }

    uintptr_t prod_lo = 0, prod_hi = 0;
    ggml_cuda_q8_1_cache::tensor_byte_span(produced_dst, prod_lo, prod_hi);
    if (prod_lo >= prod_hi) {
        return out;
    }

    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool few_arch_ok = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4(cc);
    const int end_idx = std::min(cgraph->n_nodes, start_idx + 128);
    auto overlaps_prod = [&](const ggml_tensor * t) -> bool {
        if (t == nullptr) {
            return true;
        }
        uintptr_t c_lo = 0, c_hi = 0;
        ggml_cuda_q8_1_cache::tensor_byte_span(t, c_lo, c_hi);
        return (c_lo >= c_hi) || (c_lo < prod_hi && prod_lo < c_hi);
    };

    bool want_mmvq = false;
    ggml_cuda_q8_1_cache::key_t mmvq_key = {};
    size_t mmvq_nbytes = 0;

    bool want_few_d4 = false;
    bool want_few_ds4 = false;
    bool clobbered_few_d4 = false;
    bool clobbered_few_ds4 = false;
    bool has_few_shape = false;
    ggml_cuda_q8_1_cache::key_t few_key = {};
    size_t few_nbytes = 0;
    int64_t few_ne10 = 0, few_ne11 = 0, few_ne12 = 0, few_ne13 = 0;
    bool few_collapse = false;

    bool want_mmq_d4 = false;
    bool want_mmq_ds4 = false;
    bool clobbered_mmq_d4 = false;
    bool clobbered_mmq_ds4 = false;
    bool has_mmq_shape = false;
    ggml_cuda_q8_1_cache::key_t mmq_key = {};
    size_t mmq_nbytes = 0;
    int64_t mmq_ne10 = 0, mmq_ne11 = 0, mmq_ne12 = 0, mmq_ne13 = 0;
    bool mmq_collapse = false;

    for (int j = start_idx + 1; j < end_idx; ++j) {
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand == nullptr) {
            break;
        }
        switch (cand->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                continue;
            default:
                break;
        }
        if ((cand->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(cand)) {
            continue;
        }
        if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
            if (overlaps_prod(cand)) {
                break;
            }
            const ggml_tensor * s0 = cand->src[0];
            const ggml_tensor * s1 = cand->src[1];
            if (s0 != nullptr && s1 != nullptr &&
                    s1->type == GGML_TYPE_F32 &&
                    ggml_is_quantized(s0->type) &&
                    cand->type == GGML_TYPE_F32) {
                const bool is_id = (cand->op == GGML_OP_MUL_MAT_ID);
                const int64_t ncols = is_id ? s1->ne[2] : s1->ne[1];
                const bool uses_mmq_few = ggml_cuda_should_use_mmq_few(s0, s1, is_id ? cand->src[2] : nullptr, cand, cc);
                const bool uses_mmvq = !uses_mmq_few &&
                    (is_id ? (ncols <= get_mmvq_mmid_max_batch(s0->type, cc))
                           : ggml_cuda_should_use_mmvq(s0->type, cc, ncols));
                const bool uses_mmq = !uses_mmq_few && !uses_mmvq && !is_id &&
                    ggml_cuda_should_use_mmq(s0->type, cc, ncols, 0);
                const bool consumes_prod = s1->data == produced_dst->data &&
                    ggml_is_contiguous(s1) &&
                    ggml_nbytes(s1) == ggml_nbytes(produced_dst);

                if (consumes_prod) {
                    if (uses_mmvq && !want_mmvq) {
                        const bool pad_ok = require_pad_multiple
                            ? (s1->ne[0] % MATRIX_ROW_PADDING == 0 && total_ne % MATRIX_ROW_PADDING == 0)
                            : ((s1->ne[0] == produced_dst->ne[0] && produced_dst->ne[0] % QK8_1 == 0) ||
                               (s1->ne[0] % MATRIX_ROW_PADDING == 0 && produced_dst->ne[0] % MATRIX_ROW_PADDING == 0));
                        if (pad_ok) {
                            mmvq_key = ggml_cuda_q8_1_cache::make_mmvq_key(s1, mmvq_nbytes);
                            want_mmvq = true;
                        }
                    } else if (few_mode != GGML_CUDA_Q8_1_FEW_NONE && few_arch_ok && !is_id && uses_mmq_few &&
                            s0->type != GGML_TYPE_F8_E4M3 && s0->type != GGML_TYPE_NVFP4 &&
                            s1->ne[0] % QK_K == 0 && s1->ne[1] <= 3 * MMQ_FEW_NCOLS &&
                            (allow_few_3d || (s1->ne[2] == 1 && s1->ne[3] == 1))) {
                        const bool direct =
                            s1->ne[0] == produced_dst->ne[0] &&
                            s1->ne[1] == produced_dst->ne[1] &&
                            s1->ne[2] == produced_dst->ne[2] &&
                            s1->ne[3] == produced_dst->ne[3];
                        const bool collapse = (few_mode == GGML_CUDA_Q8_1_FEW_COLLAPSE) && !direct &&
                            (produced_dst->ne[0] % 64 == 0) &&
                            s1->ne[0] == produced_dst->ne[0] * produced_dst->ne[1] &&
                            s1->ne[1] == produced_dst->ne[2] &&
                            s1->ne[2] == produced_dst->ne[3] &&
                            s1->ne[3] == 1;
                        const bool any_2d = (few_mode == GGML_CUDA_Q8_1_FEW_ANY_2D) &&
                            s1->ne[2] == 1 && s1->ne[3] == 1 &&
                            s1->ne[0] * s1->ne[1] == total_ne;

                        if (direct || collapse || any_2d) {
                            const bool shape_ok = !has_few_shape ||
                                (s1->ne[0] == few_ne10 && s1->ne[1] == few_ne11 &&
                                 s1->ne[2] == few_ne12 && s1->ne[3] == few_ne13);
                            if (shape_ok) {
                                const mmq_q8_1_ds_layout ds_layout = q8_1_mmq_few_ds_layout(s0->type);
                                const bool can_d4  = (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)  && !clobbered_few_d4;
                                const bool can_ds4 = (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) && !clobbered_few_ds4;
                                if (can_d4 || can_ds4) {
                                    if (!has_few_shape) {
                                        const int64_t nunits = s1->ne[0] / QK_K;
                                        const int64_t ncg    = (s1->ne[1] + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
                                        few_nbytes = (size_t) (s1->ne[2] * s1->ne[3] * nunits * ncg * MMQ_FEW_Q8_1_INT4) * sizeof(int4);
                                        few_key = {};
                                        few_key.src_data    = s1->data;
                                        few_key.src_type    = s1->type;
                                        few_key.ne10        = s1->ne[0];
                                        few_key.ne11        = s1->ne[1];
                                        few_key.ne12        = s1->ne[2];
                                        few_key.ne13        = s1->ne[3];
                                        few_key.s11         = s1->nb[1] / s1->nb[0];
                                        few_key.s12         = s1->nb[2] / s1->nb[0];
                                        few_key.s13         = s1->nb[3] / s1->nb[0];
                                        few_key.ne10_padded = s1->ne[0];
                                        few_key.flags       = 0u;
                                        few_ne10            = s1->ne[0];
                                        few_ne11            = s1->ne[1];
                                        few_ne12            = s1->ne[2];
                                        few_ne13            = s1->ne[3];
                                        few_collapse        = collapse;
                                        has_few_shape       = true;
                                    }
                                    if (can_d4) {
                                        want_few_d4 = true;
                                    } else {
                                        want_few_ds4 = true;
                                    }
                                }
                            }
                        }
                    } else if (few_mode != GGML_CUDA_Q8_1_FEW_NONE && uses_mmq &&
                            s0->type != GGML_TYPE_F8_E4M3 && s0->type != GGML_TYPE_NVFP4 &&
                            s0->type != GGML_TYPE_MXFP4 && s0->type != GGML_TYPE_Q2_K &&
                            s1->ne[0] % MATRIX_ROW_PADDING == 0 &&
                            (produced_dst->op != GGML_OP_DSV4_HC_PRE || s1->ne[1] <= 256) &&
                            (allow_few_3d || (s1->ne[2] == 1 && s1->ne[3] == 1))) {
                        const bool direct =
                            s1->ne[0] == produced_dst->ne[0] &&
                            s1->ne[1] == produced_dst->ne[1] &&
                            s1->ne[2] == produced_dst->ne[2] &&
                            s1->ne[3] == produced_dst->ne[3];
                        // Collapsed MMQ emission scatters 1 k_block per warp at stride ne11*144B; restrict to 1-warp CTAs (ne0 == 128).
                        const bool collapse = (few_mode == GGML_CUDA_Q8_1_FEW_COLLAPSE) && !direct &&
                            (produced_dst->ne[0] == QK8_1_MMQ) &&
                            s1->ne[0] == produced_dst->ne[0] * produced_dst->ne[1] &&
                            s1->ne[1] == produced_dst->ne[2] &&
                            s1->ne[2] == produced_dst->ne[3] &&
                            s1->ne[3] == 1;
                        const bool any_2d = (few_mode == GGML_CUDA_Q8_1_FEW_ANY_2D) &&
                            s1->ne[2] == 1 && s1->ne[3] == 1 &&
                            s1->ne[1] <= 65535 &&
                            s1->ne[0] * s1->ne[1] == total_ne;

                        if (direct || collapse || any_2d) {
                            const bool shape_ok = !has_mmq_shape ||
                                (s1->ne[0] == mmq_ne10 && s1->ne[1] == mmq_ne11 &&
                                 s1->ne[2] == mmq_ne12 && s1->ne[3] == mmq_ne13);
                            if (shape_ok) {
                                const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(s0->type);
                                const bool can_d4  = (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)  && !clobbered_mmq_d4;
                                const bool can_ds4 = (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) && !clobbered_mmq_ds4;
                                if (can_d4 || can_ds4) {
                                    if (!has_mmq_shape) {
                                        constexpr size_t mmq_pad = 128 * sizeof(block_q8_1_mmq) + 4096;
                                        mmq_nbytes = (size_t) (s1->ne[3] * s1->ne[2] * s1->ne[1] * (s1->ne[0] / QK8_1_MMQ)) * sizeof(block_q8_1_mmq) + mmq_pad;
                                        mmq_key = {};
                                        mmq_key.src_data    = s1->data;
                                        mmq_key.src_type    = s1->type;
                                        mmq_key.ne10        = s1->ne[0];
                                        mmq_key.ne11        = s1->ne[1];
                                        mmq_key.ne12        = s1->ne[2];
                                        mmq_key.ne13        = s1->ne[3];
                                        mmq_key.s11         = s1->nb[1] / s1->nb[0];
                                        mmq_key.s12         = s1->nb[2] / s1->nb[0];
                                        mmq_key.s13         = s1->nb[3] / s1->nb[0];
                                        mmq_key.ne10_padded = s1->ne[0];
                                        mmq_key.flags       = 0u;
                                        mmq_ne10            = s1->ne[0];
                                        mmq_ne11            = s1->ne[1];
                                        mmq_ne12            = s1->ne[2];
                                        mmq_ne13            = s1->ne[3];
                                        mmq_collapse        = collapse;
                                        has_mmq_shape       = true;
                                    }
                                    if (can_d4) {
                                        want_mmq_d4 = true;
                                    } else {
                                        want_mmq_ds4 = true;
                                    }
                                }
                            }
                        }
                    }
                } else if (!is_id && uses_mmq_few &&
                        s0->type != GGML_TYPE_F8_E4M3 && s0->type != GGML_TYPE_NVFP4) {
                    if (q8_1_mmq_few_ds_layout(s0->type) == MMQ_Q8_1_DS_LAYOUT_D4) {
                        clobbered_few_d4 = true;
                    } else {
                        clobbered_few_ds4 = true;
                    }
                } else if (uses_mmq &&
                        s0->type != GGML_TYPE_F8_E4M3 && s0->type != GGML_TYPE_NVFP4 && s0->type != GGML_TYPE_MXFP4) {
                    const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(s0->type);
                    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                        clobbered_mmq_d4 = true;
                    } else if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                        clobbered_mmq_ds4 = true;
                    }
                }
            }
            continue;
        }
        if (cand->op == GGML_OP_CPY) {
            if (overlaps_prod(cand) || overlaps_prod(cand->src[1]) ||
                    (cand->src[1] && cand->src[1]->view_src && overlaps_prod(cand->src[1]->view_src))) {
                break;
            }
            continue;
        }
        if (cand->op == GGML_OP_SET_ROWS) {
            if (overlaps_prod(cand) || (cand->view_src && overlaps_prod(cand->view_src))) {
                break;
            }
            continue;
        }
        if (cand->op == GGML_OP_CUSTOM) {
            const char * id = ggml_internal_op_id(cand);
            if (id != nullptr) {
                if (strcmp(id, "ggml_internal_saxpy") == 0 || strcmp(id, "ggml_internal_top_k_rows") == 0 ||
                        strcmp(id, "ggml_internal_host_call") == 0 || strcmp(id, "ggml_internal_host_add") == 0) {
                    if (overlaps_prod(cand)) {
                        break;
                    }
                    continue;
                }
                if (strcmp(id, "ggml_internal_cache_assign") == 0) {
                    bool hit = overlaps_prod(cand);
                    for (int s = 1; s <= 5 && !hit; ++s) {
                        hit = overlaps_prod(cand->src[s]);
                    }
                    if (!hit && cand->src[7] != nullptr) {
                        hit = overlaps_prod(cand->src[7]);
                    }
                    if (hit) {
                        break;
                    }
                    continue;
                }
                if (strcmp(id, "ggml_internal_cache_fill") == 0) {
                    if (overlaps_prod(cand) || overlaps_prod(cand->src[1])) {
                        break;
                    }
                    continue;
                }
                if (strcmp(id, "ggml_internal_cache_book") == 0) {
                    bool hit = overlaps_prod(cand);
                    for (int s = 2; s <= 4 && !hit; ++s) {
                        hit = overlaps_prod(cand->src[s]);
                    }
                    if (hit) {
                        break;
                    }
                    continue;
                }
            }
            break;
        }
        const bool writes_only_dst = ggml_cuda_q8_1_cache::op_writes_only_dst(cand->op) ||
            cand->op == GGML_OP_FILL || cand->op == GGML_OP_SSM_CONV ||
            cand->op == GGML_OP_GATED_DELTA_NET || cand->op == GGML_OP_FLASH_ATTN_EXT;
        if (!writes_only_dst || overlaps_prod(cand)) {
            break;
        }
    }

    if (want_mmvq) {
        out.mmvq = cuda_ctx->q8_1_cache.acquire_mmvq_producer(cuda_ctx->device, produced_dst, mmvq_key, mmvq_nbytes);
    }
    if (want_few_d4) {
        out.few_d4 = (int4 *) cuda_ctx->q8_1_cache.acquire_slot_producer(
            ggml_cuda_q8_1_cache::SLOT_MMQ_FEW_D4, cuda_ctx->device, produced_dst, few_key, few_nbytes);
    }
    if (want_few_ds4) {
        out.few_ds4 = (int4 *) cuda_ctx->q8_1_cache.acquire_slot_producer(
            ggml_cuda_q8_1_cache::SLOT_MMQ_FEW_DS4, cuda_ctx->device, produced_dst, few_key, few_nbytes);
    }
    if (out.has_few()) {
        out.few_ne10     = few_ne10;
        out.few_ne11     = few_ne11;
        out.few_ne12     = few_ne12;
        out.few_ne13     = few_ne13;
        out.few_collapse = few_collapse;
    } else {
        if (want_mmq_d4) {
            out.mmq_d4 = (int4 *) cuda_ctx->q8_1_cache.acquire_slot_producer(
                ggml_cuda_q8_1_cache::SLOT_MMQ_D4, cuda_ctx->device, produced_dst, mmq_key, mmq_nbytes);
        }
        if (want_mmq_ds4) {
            out.mmq_ds4 = (int4 *) cuda_ctx->q8_1_cache.acquire_slot_producer(
                ggml_cuda_q8_1_cache::SLOT_MMQ_DS4, cuda_ctx->device, produced_dst, mmq_key, mmq_nbytes);
        }
        if (out.has_mmq()) {
            out.mmq_ne10     = mmq_ne10;
            out.mmq_ne11     = mmq_ne11;
            out.mmq_ne12     = mmq_ne12;
            out.mmq_ne13     = mmq_ne13;
            out.mmq_collapse = mmq_collapse;
        }
    }
    return out;
}

// try and fuse nodes and return the number of nodes to skip
void * ggml_cuda_q8_1_try_acquire_producer(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int start_idx,
        const ggml_tensor * produced_dst, bool require_pad_multiple) {
    return ggml_cuda_q8_1_try_acquire_producer_targets(
        cuda_ctx, cgraph, start_idx, produced_dst, require_pad_multiple,
        GGML_CUDA_Q8_1_FEW_NONE, /*allow_few_3d=*/false).mmvq;
}

static void ggml_cuda_mmq_glu_q_out_setup(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int glu_idx,
        const ggml_tensor * ids, int & ds_layout_out, const ggml_tensor * & skip_for_out) {
    ds_layout_out = -1;
    skip_for_out  = nullptr;

    if (!cuda_ctx->q8_1_cache.graph_active || !cuda_ctx->q8_1_cache.stream_safe ||
            !cuda_ctx->stream_context().concurrent_events.empty() || cuda_ctx->mmq_glu_pending != nullptr) {
        return;
    }

    const ggml_tensor * glu = cgraph->nodes[glu_idx];
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] % MATRIX_ROW_PADDING != 0 || glu->ne[3] != 1 || (ids == nullptr && glu->ne[2] != 1)) {
        return;
    }

    uintptr_t glu_lo = 0, glu_hi = 0;
    ggml_cuda_q8_1_cache::tensor_byte_span(glu, glu_lo, glu_hi);
    uintptr_t ids_lo = 0, ids_hi = 0;
    if (ids != nullptr) {
        ggml_cuda_q8_1_cache::tensor_byte_span(ids, ids_lo, ids_hi);
    }

    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const ggml_op want_op = ids ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT;

    for (int j = glu_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand->src[1] == glu) {
            const ggml_tensor * s0 = cand->src[0];
            if (cand->op != want_op || (ids && cand->src[2] != ids) ||
                    (cand->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    ggml_get_op_params_i32(cand, 1) != GGML_HINT_NONE ||
                    cand->type != GGML_TYPE_F32 || cand->ne[3] != 1 || (!ids && cand->ne[2] != 1) ||
                    s0 == nullptr || s0->type == GGML_TYPE_NVFP4 || s0->type == GGML_TYPE_F8_E4M3) {
                return;
            }
            const bool bad_padding_clear = !ids &&
                ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(s0) != ggml_backend_buffer_get_alloc_size(s0->buffer, s0) && s0->view_src != nullptr;
            if (bad_padding_clear) {
                return;
            }
            if (ggml_cuda_mmq_get_prec_src1(s0->type, ggml_prec_get_src(cand, 1), cc) != GGML_PREC_Q8) {
                return;
            }
            const bool use_mmq_few = ggml_cuda_should_use_mmq_few(s0, glu, ids, cand, cc);
            const bool use_mmvq = ids
                ? (cand->ne[2] <= get_mmvq_mmid_max_batch(s0->type, cc))
                : ggml_cuda_should_use_mmvq(s0->type, cc, cand->ne[1]);
            const bool use_mmq = ggml_cuda_should_use_mmq(
                s0->type, cc, ids ? cand->ne[2] : cand->ne[1], ids ? s0->ne[2] : 0);
            if (use_mmq_few || use_mmvq || !use_mmq) {
                return;
            }
            ds_layout_out = (int) mmq_get_q8_1_ds_layout(s0->type);
            if (!(glu->flags & GGML_TENSOR_FLAG_OUTPUT) && j < cgraph->n_nodes - 1 &&
                    ggml_node_get_use_count(cgraph, glu_idx) == 1) {
                skip_for_out = cand;
            }
            return;
        }
        // Reject if another op reads glu first or can invalidate SLOT_MMQ_GLU_OUT before down runs.
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cand->src[s] == glu) {
                return;
            }
        }
        if (ggml_cuda_is_view_or_noop(cand)) {
            continue;
        }
        if (cand->op == GGML_OP_GLU || !ggml_cuda_q8_1_cache::op_writes_only_dst(cand->op)) {
            return;
        }
        uintptr_t lo = 0, hi = 0;
        ggml_cuda_q8_1_cache::tensor_byte_span(cand, lo, hi);
        if ((lo < glu_hi && glu_lo < hi) || (ids_lo < ids_hi && lo < ids_hi && ids_lo < hi)) {
            return;
        }
    }
}

static bool ggml_cuda_fuse_hc_pre_q4k_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_CUDA_FUSE_HC_PRE_Q4K");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// MUL_MAT(w_up) [-> up to 3 VIEW/RESHAPE] -> DSV4_HC_PRE(gated) whose gate is that MUL_MAT. Returns the DSV4_HC_PRE index or -1.
static int ggml_cuda_match_hc_pre_q4k(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || (mm->src[0]->type != GGML_TYPE_Q4_K && mm->src[0]->type != GGML_TYPE_Q6_K)) {
        return -1;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 3 &&
            (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_DSV4_HC_PRE) {
        return -1;
    }
    const ggml_tensor * hc   = cgraph->nodes[j];
    const ggml_tensor * gate = hc->src[1];
    bool wired = gate == mm;
    for (int k = i + 1; k < j; ++k) {
        const ggml_tensor * v = cgraph->nodes[k];
        if (v->src[0] == mm || v->view_src == mm) {
            if (v != gate) {
                return -1;
            }
            wired = true;
        }
    }
    if (!wired || hc->src[0] == mm || hc->src[0] == gate || hc->src[0]->src[0] == mm) {
        return -1;
    }
    return ggml_cuda_dsv4_hc_pre_q4k_fused_supported(mm, hc) ? j : -1;
}

// SCALE -> [VIEW] -> SILU -> MUL_MAT(w_up) [-> VIEW/RESHAPE] -> DSV4_HC_PRE(gated).
// Returns the DSV4_HC_PRE index or -1, and sets mm_idx / write_scale_dst.
static int ggml_cuda_match_scale_silu_hc_pre_q4k(
        const ggml_cgraph * cgraph, int i, int & mm_idx_out, bool & write_scale_dst_out) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_SCALE || node->type != GGML_TYPE_F32 ||
            node->src[0] == nullptr || node->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(node) || !ggml_is_contiguous(node->src[0]) ||
            node->ne[0] < QK_K || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
        return -1;
    }
    int mm_idx = -1;
    bool write_scale_dst = false;
    const ggml_tensor * silu_node = nullptr;
    if (i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU) {
        const ggml_tensor * view_node = cgraph->nodes[i + 1];
        const ggml_tensor * sn        = cgraph->nodes[i + 2];
        if (view_node->src[0] == node && view_node->view_src == node && view_node->view_offs == 0 &&
                sn->src[0] == view_node && sn->type == GGML_TYPE_F32 && ggml_is_contiguous(sn) &&
                view_node->ne[0] == QK_K && view_node->ne[1] == 1 && view_node->ne[2] == 1 && view_node->ne[3] == 1 &&
                view_node->nb[0] == sizeof(float) && view_node->nb[1] == node->nb[1] &&
                sn->ne[0] == QK_K && ggml_nrows(sn) == 1) {
            silu_node       = sn;
            mm_idx          = i + 3;
            write_scale_dst = true;
        }
    } else if (i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU) {
        const ggml_tensor * sn = cgraph->nodes[i + 1];
        if (sn->src[0] == node && sn->type == GGML_TYPE_F32 && ggml_is_contiguous(sn) &&
                ggml_are_same_shape(node, sn) && node->ne[0] == QK_K) {
            silu_node       = sn;
            mm_idx          = i + 2;
            write_scale_dst = false;
        }
    }
    if (mm_idx <= i) {
        return -1;
    }
    const ggml_tensor * mm = cgraph->nodes[mm_idx];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != silu_node ||
            ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return -1;
    }
    const int j = ggml_cuda_match_hc_pre_q4k(cgraph, mm_idx);
    if (j <= mm_idx || j - i >= 8) {
        return -1;
    }
    mm_idx_out          = mm_idx;
    write_scale_dst_out = write_scale_dst;
    return j;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    // SCALE -> [VIEW] -> SILU -> MUL_MAT(w_up Q4_K, K = QK_K) [-> VIEW/RESHAPE] -> DSV4_HC_PRE(gated)
    if (node->op == GGML_OP_SCALE && ggml_cuda_fuse_hc_pre_q4k_enabled()) {
        int  mm_idx          = -1;
        bool write_scale_dst = false;
        const int j = ggml_cuda_match_scale_silu_hc_pre_q4k(cgraph, i, mm_idx, write_scale_dst);
        if (j > mm_idx) {
            ggml_op ops[8];
            int     n_ops = 0;
            for (int k = i; k <= j; ++k) {
                ops[n_ops++] = cgraph->nodes[k]->op;
            }
            int outs[2];
            int n_out = 0;
            if (write_scale_dst) {
                outs[n_out++] = i;
            }
            outs[n_out++] = j;
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outs, n_out)) {
                const ggml_tensor * mm        = cgraph->nodes[mm_idx];
                ggml_tensor *       hc        = cgraph->nodes[j];
                const ggml_tensor * scale_src = node->src[0];
                const ggml_tensor * w         = mm->src[0];
                const ggml_tensor * x         = hc->src[0];
                auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
                    uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                    ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                    ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                    return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                };
                const bool mem_ok =
                    disjoint(hc, scale_src) && disjoint(hc, w) && disjoint(hc, x) &&
                    (!write_scale_dst || (disjoint(node, scale_src) && disjoint(node, w) && disjoint(node, x) && disjoint(node, hc)));
                if (mem_ok) {
                    ggml_cuda_q8_1_targets q8_1_targets = {};
                    if (hc->ne[0] % QK_K == 0 && ggml_is_contiguous(hc)) {
                        q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                            cuda_ctx, cgraph, j, hc, /*require_pad_multiple=*/true, GGML_CUDA_Q8_1_FEW_DIRECT, /*allow_few_3d=*/false);
                    }
                    ggml_cuda_op_dsv4_hc_pre_q4k_fused(*cuda_ctx, mm, hc, q8_1_targets, node, write_scale_dst);
                    return j - i;
                }
            }
        }
    }

    // MUL_MAT(w_up Q4_K, K = QK_K) [-> VIEW/RESHAPE] -> DSV4_HC_PRE(gated): the gate never goes through memory
    if (node->op == GGML_OP_MUL_MAT && !scaled_mm && ggml_cuda_fuse_hc_pre_q4k_enabled()) {
        const int j = ggml_cuda_match_hc_pre_q4k(cgraph, i);
        if (j > i) {
            ggml_op ops[5];
            int     n_ops = 0;
            for (int k = i; k <= j; ++k) {
                ops[n_ops++] = cgraph->nodes[k]->op;
            }
            const int out_idx = j;
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, &out_idx, 1)) {
                ggml_tensor * hc = cgraph->nodes[j];
                ggml_cuda_q8_1_targets q8_1_targets = {};
                if (hc->ne[0] % QK_K == 0 && ggml_is_contiguous(hc)) {
                    q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                        cuda_ctx, cgraph, j, hc, /*require_pad_multiple=*/true, GGML_CUDA_Q8_1_FEW_DIRECT, /*allow_few_3d=*/false);
                }
                ggml_cuda_op_dsv4_hc_pre_q4k_fused(*cuda_ctx, node, hc, q8_1_targets);
                return j - i;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL || node->op == GGML_OP_ADD) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.experts_add, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q_few(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q_few(*cuda_ctx, src0, src1, nullptr, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mmq_glu_q_out_setup(
                    cuda_ctx, cgraph, i + 2, ids, cuda_ctx->mmq_glu_ds_layout, cuda_ctx->mmq_glu_skip_for);
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                cuda_ctx->mmq_glu_ds_layout = -1;
                cuda_ctx->mmq_glu_skip_for  = nullptr;
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // fused RMS_NORM + MUL(w) + [0..2 x (VIEW|RESHAPE)] + UNARY(SIGMOID|SILU) + MUL (+ inline Q8_1)
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
        int n_vr = 0;
        while (n_vr < 2 && i + 2 + n_vr < cgraph->n_nodes &&
                (cgraph->nodes[i + 2 + n_vr]->op == GGML_OP_VIEW ||
                 cgraph->nodes[i + 2 + n_vr]->op == GGML_OP_RESHAPE)) {
            ++n_vr;
        }
        const int idx_unary = i + 2 + n_vr;
        const int idx_mul_g = i + 3 + n_vr;
        if (idx_mul_g < cgraph->n_nodes &&
                cgraph->nodes[idx_unary]->op == GGML_OP_UNARY &&
                cgraph->nodes[idx_mul_g]->op == GGML_OP_MUL) {
            const int n_nodes_sub = 4 + n_vr;
            ggml_op sub_ops[6];
            int     out_nodes[3];
            int     n_out = 0;
            for (int k = 0; k < n_nodes_sub; ++k) {
                sub_ops[k] = cgraph->nodes[i + k]->op;
            }
            for (int k = 0; k < n_vr; ++k) {
                out_nodes[n_out++] = i + 2 + k;
            }
            out_nodes[n_out++] = idx_mul_g;
            if (ggml_can_fuse_subgraph(cgraph, i, n_nodes_sub, sub_ops, out_nodes, n_out)) {
                const ggml_tensor * rms_node  = cgraph->nodes[i + 0];
                const ggml_tensor * mul_w     = cgraph->nodes[i + 1];
                const ggml_tensor * unary_n   = cgraph->nodes[idx_unary];
                ggml_tensor *       mul_g     = cgraph->nodes[idx_mul_g];
                const ggml_unary_op uop       = ggml_get_unary_op(unary_n);
                const ggml_tensor * x_t       = rms_node->src[0];
                const ggml_tensor * norm_w    = (mul_w->src[0] == rms_node) ? mul_w->src[1] :
                                                (mul_w->src[1] == rms_node) ? mul_w->src[0] : nullptr;
                const ggml_tensor * gate_t    = unary_n->src[0];
                bool vr_ok = true;
                for (int k = 0; k < n_vr; ++k) {
                    const ggml_tensor * vr = cgraph->nodes[i + 2 + k];
                    if (vr->src[0] == rms_node || vr->src[0] == mul_w || vr->view_src == rms_node || vr->view_src == mul_w) {
                        vr_ok = false;
                        break;
                    }
                }
                const bool wired = vr_ok && (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) &&
                    x_t != nullptr && norm_w != nullptr && gate_t != nullptr &&
                    norm_w != rms_node && gate_t != rms_node && gate_t != mul_w &&
                    ((mul_g->src[0] == mul_w && mul_g->src[1] == unary_n) ||
                     (mul_g->src[1] == mul_w && mul_g->src[0] == unary_n));
                if (wired &&
                        x_t->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 &&
                        gate_t->type == GGML_TYPE_F32 && mul_g->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(x_t, mul_w) && ggml_are_same_shape(x_t, gate_t) &&
                        ggml_are_same_shape(x_t, mul_g) && ggml_is_contiguous(mul_g) &&
                        x_t->ne[0] % 4 == 0 && x_t->ne[0] > 0 && x_t->ne[0] <= 1024 &&
                        norm_w->ne[0] == x_t->ne[0] &&
                        ggml_cuda_is_aligned(x_t, 16) && ggml_cuda_is_aligned(norm_w, 16) &&
                        ggml_cuda_is_aligned(gate_t, 16) && (((uintptr_t) mul_g->data & 15u) == 0) &&
                        x_t->nb[0] == sizeof(float) && norm_w->nb[0] == sizeof(float) && gate_t->nb[0] == sizeof(float)) {
                    auto safe_alias_or_disjoint = [](const ggml_tensor * dst, const ggml_tensor * src, bool allow_same) {
                        if (allow_same && dst->data == src->data && ggml_are_same_stride(dst, src)) {
                            return true;
                        }
                        uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
                        ggml_cuda_q8_1_cache::tensor_byte_span(dst, d_lo, d_hi);
                        ggml_cuda_q8_1_cache::tensor_byte_span(src, s_lo, s_hi);
                        return d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
                    };
                    if (safe_alias_or_disjoint(mul_g, x_t, true) &&
                            safe_alias_or_disjoint(mul_g, norm_w, false) &&
                            safe_alias_or_disjoint(mul_g, gate_t, true)) {
                        ggml_cuda_q8_1_targets q8_1_targets = {};
                        if (x_t->ne[0] % QK8_1 == 0) {
                            q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                                cuda_ctx, cgraph, idx_mul_g, mul_g, /*require_pad_multiple=*/true,
                                (x_t->ne[0] % 64 == 0) ? GGML_CUDA_Q8_1_FEW_COLLAPSE : GGML_CUDA_Q8_1_FEW_NONE,
                                /*allow_few_3d=*/true);
                        }
                        ggml_cuda_op_rms_norm_mul_gate_q8_1(*cuda_ctx, rms_node, norm_w, gate_t, uop, mul_g, q8_1_targets);
                        return n_nodes_sub - 1;
                    }
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_tensor * mul_node = cgraph->nodes[i + 1];
        const ggml_tensor * rms_src = node->src[0];
        const ggml_tensor * mul_src = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
        ggml_cuda_q8_1_targets q8_1_targets = {};
        if (rms_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                rms_src->ne[0] % QK_K == 0 && rms_src->ne[0] <= 16384 &&
                mul_src->ne[0] == rms_src->ne[0] &&
                ((uintptr_t) mul_node->data % 16) == 0 &&
                ggml_cuda_is_aligned(rms_src, 16) && ggml_cuda_is_aligned(mul_src, 16)) {
            q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                cuda_ctx, cgraph, i + 1, mul_node, /*require_pad_multiple=*/true,
                GGML_CUDA_Q8_1_FEW_COLLAPSE, /*allow_few_3d=*/true);
        }
        if (q8_1_targets.any()) {
            ggml_cuda_op_rms_norm_fused_q8_1(*cuda_ctx, node, mul_node, q8_1_targets);
        } else {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, mul_node, nullptr);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    static const bool fuse_shexp_hc = []() {
        const char * env = std::getenv("GGML_CUDA_FUSE_SHEXP_HC");
        return env == nullptr || std::atoi(env) != 0;
    }();

    // fused MUL_MAT(w_gate [K,1], x) + SIGMOID + MUL(shexp) + ADD(moe_out) + [VIEW/RESHAPE*] + SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL (+ Q8_1)
    if (fuse_shexp_hc && node->op == GGML_OP_MUL_MAT && i + 8 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
            cgraph->nodes[i + 3]->op == GGML_OP_ADD) {
        int n_v = 0;
        while (n_v < 4 && i + 4 + n_v < cgraph->n_nodes &&
                (cgraph->nodes[i + 4 + n_v]->op == GGML_OP_VIEW ||
                 cgraph->nodes[i + 4 + n_v]->op == GGML_OP_RESHAPE)) {
            ++n_v;
        }
        const int idx_hc_sig = i + 4 + n_v;
        if (idx_hc_sig + 4 < cgraph->n_nodes &&
                cgraph->nodes[idx_hc_sig + 0]->op == GGML_OP_UNARY &&
                cgraph->nodes[idx_hc_sig + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[idx_hc_sig + 2]->op == GGML_OP_DSV4_HC_POST &&
                cgraph->nodes[idx_hc_sig + 3]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[idx_hc_sig + 4]->op == GGML_OP_MUL) {
            ggml_op ops13[13];
            int     outs6[6];
            int     n_ops = 0;
            int     n_out = 0;
            ops13[n_ops++] = GGML_OP_MUL_MAT;
            ops13[n_ops++] = GGML_OP_UNARY;
            ops13[n_ops++] = GGML_OP_MUL;
            ops13[n_ops++] = GGML_OP_ADD;
            for (int k = 0; k < n_v; ++k) {
                ops13[n_ops++] = cgraph->nodes[i + 4 + k]->op;
                outs6[n_out++] = i + 4 + k;
            }
            ops13[n_ops++] = GGML_OP_UNARY;
            ops13[n_ops++] = GGML_OP_SCALE;
            ops13[n_ops++] = GGML_OP_DSV4_HC_POST;
            ops13[n_ops++] = GGML_OP_RMS_NORM;
            ops13[n_ops++] = GGML_OP_MUL;
            outs6[n_out++] = idx_hc_sig + 2;
            outs6[n_out++] = idx_hc_sig + 4;

            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops13, outs6, n_out)) {
                const ggml_tensor * mm_node  = cgraph->nodes[i + 0];
                const ggml_tensor * sig_g    = cgraph->nodes[i + 1];
                const ggml_tensor * mul_g    = cgraph->nodes[i + 2];
                const ggml_tensor * add_g    = cgraph->nodes[i + 3];
                const ggml_tensor * sig_hc   = cgraph->nodes[idx_hc_sig + 0];
                const ggml_tensor * scale_o  = cgraph->nodes[idx_hc_sig + 1];
                ggml_tensor *       hc_post  = cgraph->nodes[idx_hc_sig + 2];
                const ggml_tensor * rms_node = cgraph->nodes[idx_hc_sig + 3];
                ggml_tensor *       mul_norm = cgraph->nodes[idx_hc_sig + 4];

                const ggml_tensor * w_gate   = mm_node->src[0];
                const ggml_tensor * x_in     = mm_node->src[1];
                const ggml_tensor * shexp    = (mul_g->src[0] == sig_g) ? mul_g->src[1] :
                                               (mul_g->src[1] == sig_g) ? mul_g->src[0] : nullptr;
                const ggml_tensor * moe_out  = (add_g->src[0] == mul_g) ? add_g->src[1] :
                                               (add_g->src[1] == mul_g) ? add_g->src[0] : nullptr;
                const ggml_tensor * norm_w   = (mul_norm->src[0] == rms_node) ? mul_norm->src[1] :
                                               (mul_norm->src[1] == rms_node) ? mul_norm->src[0] : nullptr;
                const ggml_tensor * res_t    = hc_post->src[1];
                const ggml_tensor * post_t   = sig_hc->src[0];

                bool views_indep = true;
                for (int k = 0; k < n_v; ++k) {
                    const ggml_tensor * vn = cgraph->nodes[i + 4 + k];
                    for (int m = 0; m < 4; ++m) {
                        if (vn->src[0] == cgraph->nodes[i + m] || vn->view_src == cgraph->nodes[i + m]) {
                            views_indep = false;
                        }
                    }
                }

                if (views_indep && w_gate && x_in && shexp && moe_out && norm_w && res_t && post_t &&
                        sig_g->src[0] == mm_node &&
                        ggml_get_src_scale(mm_node, 0) == nullptr && ggml_get_src_scale(mm_node, 1) == nullptr &&
                        ggml_get_unary_op(sig_hc) == GGML_UNARY_OP_SIGMOID &&
                        scale_o->src[0] == sig_hc && ggml_get_op_params_f32(scale_o, 1) == 0.0f &&
                        hc_post->src[0] == add_g && hc_post->src[2] == scale_o && hc_post->src[3] == nullptr &&
                        rms_node->src[0] == hc_post &&
                        w_gate->type == GGML_TYPE_F32 && x_in->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32 &&
                        shexp->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 && add_g->type == GGML_TYPE_F32 &&
                        hc_post->type == GGML_TYPE_F32 && mul_norm->type == GGML_TYPE_F32 &&
                        norm_w->type == GGML_TYPE_F32 && res_t->type == GGML_TYPE_F32 && post_t->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(w_gate) && ggml_is_contiguous(x_in) &&
                        ggml_is_contiguous(shexp) && ggml_is_contiguous(moe_out) &&
                        w_gate->ne[0] == moe_out->ne[0] && w_gate->ne[1] == 1 && w_gate->ne[2] == 1 && w_gate->ne[3] == 1 &&
                        x_in->ne[0] == w_gate->ne[0] && x_in->ne[1] == moe_out->ne[1] && x_in->ne[2] == 1 && x_in->ne[3] == 1 &&
                        mm_node->ne[0] == 1 && mm_node->ne[1] == x_in->ne[1] &&
                        ggml_are_same_shape(shexp, mul_g) && ggml_are_same_shape(shexp, moe_out) &&
                        ggml_are_same_shape(shexp, add_g) && moe_out->ne[2] == 1 && moe_out->ne[3] == 1 &&
                        moe_out->ne[0] % 4 == 0 && moe_out->ne[0] / 4 <= 512 &&
                        moe_out->ne[1] >= 1 && moe_out->ne[1] <= 128 &&
                        ggml_are_same_shape(hc_post, mul_norm) &&
                        norm_w->ne[0] == moe_out->ne[0] &&
                        (norm_w->ne[1] == 1 || norm_w->ne[1] == res_t->ne[1]) &&
                        norm_w->ne[2] == 1 && norm_w->ne[3] == 1) {
                    auto disjoint_or_same = [](const ggml_tensor * a, const ggml_tensor * b, bool allow_same) {
                        if (allow_same && a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b)) {
                            return true;
                        }
                        uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                        ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                        ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                        return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                    };
                    const bool mem_ok =
                        disjoint_or_same(hc_post, mul_norm, false) &&
                        disjoint_or_same(hc_post, w_gate, false) &&
                        disjoint_or_same(hc_post, x_in, false) &&
                        disjoint_or_same(hc_post, shexp, false) &&
                        disjoint_or_same(hc_post, moe_out, false) &&
                        disjoint_or_same(hc_post, post_t, false) &&
                        disjoint_or_same(hc_post, norm_w, false) &&
                        disjoint_or_same(hc_post, res_t, true) &&
                        disjoint_or_same(mul_norm, w_gate, false) &&
                        disjoint_or_same(mul_norm, x_in, false) &&
                        disjoint_or_same(mul_norm, shexp, false) &&
                        disjoint_or_same(mul_norm, moe_out, false) &&
                        disjoint_or_same(mul_norm, res_t, false) &&
                        disjoint_or_same(mul_norm, post_t, false) &&
                        disjoint_or_same(mul_norm, norm_w, false);
                    if (mem_ok) {
                        ggml_cuda_q8_1_targets q8_1_targets = {};
                        if (ggml_is_contiguous(mul_norm) && mul_norm->ne[0] % QK_K == 0) {
                            q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                                cuda_ctx, cgraph, idx_hc_sig + 4, mul_norm, /*require_pad_multiple=*/true,
                                GGML_CUDA_Q8_1_FEW_COLLAPSE, /*allow_few_3d=*/true);
                        }
                        if (ggml_cuda_op_dsv4_hc_post_rms_norm_mul_shexp_q8_1(
                                *cuda_ctx, w_gate, x_in, nullptr, shexp, moe_out,
                                hc_post, nullptr, scale_o, rms_node, norm_w, mul_norm, q8_1_targets)) {
                            return n_ops - 1;
                        }
                        if (q8_1_targets.any()) {
                            cuda_ctx->q8_1_cache.invalidate_all();
                        }
                    }
                }
            }
        }
    }

    // fused MUL_MAT(w_gate [K,1], x) + SIGMOID + MUL(shexp) + ADD(moe_out)
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
        const ggml_tensor * mm_node  = cgraph->nodes[i + 0];
        const ggml_tensor * sig_node = cgraph->nodes[i + 1];
        const ggml_tensor * mul_node = cgraph->nodes[i + 2];
        ggml_tensor *       add_node = cgraph->nodes[i + 3];
        const ggml_tensor * w_gate   = mm_node->src[0];
        const ggml_tensor * x_in     = mm_node->src[1];
        const ggml_tensor * shexp    = (mul_node->src[0] == sig_node) ? mul_node->src[1] :
                                       (mul_node->src[1] == sig_node) ? mul_node->src[0] : nullptr;
        const ggml_tensor * moe_out  = (add_node->src[0] == mul_node) ? add_node->src[1] :
                                       (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
        if (w_gate && x_in && shexp && moe_out &&
                sig_node->src[0] == mm_node && ggml_get_unary_op(sig_node) == GGML_UNARY_OP_SIGMOID &&
                ggml_get_src_scale(mm_node, 0) == nullptr && ggml_get_src_scale(mm_node, 1) == nullptr &&
                w_gate->type == GGML_TYPE_F32 && x_in->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32 &&
                shexp->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w_gate) && ggml_is_contiguous(x_in) &&
                ggml_is_contiguous(shexp) && ggml_is_contiguous(moe_out) && ggml_is_contiguous(add_node) &&
                w_gate->ne[1] == 1 && w_gate->ne[2] == 1 && w_gate->ne[3] == 1 &&
                x_in->ne[0] == w_gate->ne[0] && x_in->ne[2] == 1 && x_in->ne[3] == 1 &&
                mm_node->ne[0] == 1 && mm_node->ne[1] == x_in->ne[1] &&
                ggml_are_same_shape(shexp, mul_node) && ggml_are_same_shape(shexp, moe_out) &&
                ggml_are_same_shape(shexp, add_node) &&
                ggml_nrows(add_node) == x_in->ne[1] && add_node->ne[2] == 1 && add_node->ne[3] == 1 &&
                (x_in->ne[1] == 1 || x_in->ne[1] > MMVF_MAX_BATCH_SIZE) && x_in->ne[1] <= 65535 &&
                (w_gate->ne[0] % 4 == 0) && (add_node->ne[0] % 4 == 0) &&
                ((((uintptr_t) w_gate->data | (uintptr_t) x_in->data |
                   (uintptr_t) shexp->data  | (uintptr_t) moe_out->data | (uintptr_t) add_node->data) & 15u) == 0)) {
            auto safe_alias_or_disjoint = [](const ggml_tensor * dst, const ggml_tensor * src, bool allow_same_ptr) {
                if (allow_same_ptr && dst->data == src->data) {
                    return true;
                }
                uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
                ggml_cuda_q8_1_cache::tensor_byte_span(dst, d_lo, d_hi);
                ggml_cuda_q8_1_cache::tensor_byte_span(src, s_lo, s_hi);
                return d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
            };
            if (safe_alias_or_disjoint(add_node, w_gate, false) &&
                    safe_alias_or_disjoint(add_node, x_in, false) &&
                    safe_alias_or_disjoint(add_node, shexp, true) &&
                    safe_alias_or_disjoint(add_node, moe_out, true)) {
                ggml_cuda_op_dot_sigmoid_bcast_mul_add(*cuda_ctx, w_gate, x_in, shexp, moe_out, add_node);
                return 3;
            }
        }
    }

    // fused SIGMOID(gate_in) + MUL(shexp) + ADD(moe_out) + [VIEW/RESHAPE*] + SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL (+ Q8_1)
    if (fuse_shexp_hc && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
            i + 7 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
        int n_v = 0;
        while (n_v < 4 && i + 3 + n_v < cgraph->n_nodes &&
                (cgraph->nodes[i + 3 + n_v]->op == GGML_OP_VIEW ||
                 cgraph->nodes[i + 3 + n_v]->op == GGML_OP_RESHAPE)) {
            ++n_v;
        }
        const int idx_hc_sig = i + 3 + n_v;
        if (idx_hc_sig + 4 < cgraph->n_nodes &&
                cgraph->nodes[idx_hc_sig + 0]->op == GGML_OP_UNARY &&
                cgraph->nodes[idx_hc_sig + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[idx_hc_sig + 2]->op == GGML_OP_DSV4_HC_POST &&
                cgraph->nodes[idx_hc_sig + 3]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[idx_hc_sig + 4]->op == GGML_OP_MUL) {
            ggml_op ops12[12];
            int     outs6[6];
            int     n_ops = 0;
            int     n_out = 0;
            ops12[n_ops++] = GGML_OP_UNARY;
            ops12[n_ops++] = GGML_OP_MUL;
            ops12[n_ops++] = GGML_OP_ADD;
            for (int k = 0; k < n_v; ++k) {
                ops12[n_ops++] = cgraph->nodes[i + 3 + k]->op;
                outs6[n_out++] = i + 3 + k;
            }
            ops12[n_ops++] = GGML_OP_UNARY;
            ops12[n_ops++] = GGML_OP_SCALE;
            ops12[n_ops++] = GGML_OP_DSV4_HC_POST;
            ops12[n_ops++] = GGML_OP_RMS_NORM;
            ops12[n_ops++] = GGML_OP_MUL;
            outs6[n_out++] = idx_hc_sig + 2;
            outs6[n_out++] = idx_hc_sig + 4;

            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops12, outs6, n_out)) {
                const ggml_tensor * sig_g    = cgraph->nodes[i + 0];
                const ggml_tensor * mul_g    = cgraph->nodes[i + 1];
                const ggml_tensor * add_g    = cgraph->nodes[i + 2];
                const ggml_tensor * sig_hc   = cgraph->nodes[idx_hc_sig + 0];
                const ggml_tensor * scale_o  = cgraph->nodes[idx_hc_sig + 1];
                ggml_tensor *       hc_post  = cgraph->nodes[idx_hc_sig + 2];
                const ggml_tensor * rms_node = cgraph->nodes[idx_hc_sig + 3];
                ggml_tensor *       mul_norm = cgraph->nodes[idx_hc_sig + 4];

                const ggml_tensor * gate_in  = sig_g->src[0];
                const ggml_tensor * shexp    = (mul_g->src[0] == sig_g) ? mul_g->src[1] :
                                               (mul_g->src[1] == sig_g) ? mul_g->src[0] : nullptr;
                const ggml_tensor * moe_out  = (add_g->src[0] == mul_g) ? add_g->src[1] :
                                               (add_g->src[1] == mul_g) ? add_g->src[0] : nullptr;
                const ggml_tensor * norm_w   = (mul_norm->src[0] == rms_node) ? mul_norm->src[1] :
                                               (mul_norm->src[1] == rms_node) ? mul_norm->src[0] : nullptr;
                const ggml_tensor * res_t    = hc_post->src[1];
                const ggml_tensor * post_t   = sig_hc->src[0];

                bool views_indep = true;
                for (int k = 0; k < n_v; ++k) {
                    const ggml_tensor * vn = cgraph->nodes[i + 3 + k];
                    for (int m = 0; m < 3; ++m) {
                        if (vn->src[0] == cgraph->nodes[i + m] || vn->view_src == cgraph->nodes[i + m]) {
                            views_indep = false;
                        }
                    }
                }

                if (views_indep && gate_in && shexp && moe_out && norm_w && res_t && post_t &&
                        ggml_get_unary_op(sig_hc) == GGML_UNARY_OP_SIGMOID &&
                        scale_o->src[0] == sig_hc && ggml_get_op_params_f32(scale_o, 1) == 0.0f &&
                        hc_post->src[0] == add_g && hc_post->src[2] == scale_o && hc_post->src[3] == nullptr &&
                        rms_node->src[0] == hc_post &&
                        gate_in->type == GGML_TYPE_F32 && shexp->type == GGML_TYPE_F32 &&
                        moe_out->type == GGML_TYPE_F32 && add_g->type == GGML_TYPE_F32 &&
                        hc_post->type == GGML_TYPE_F32 && mul_norm->type == GGML_TYPE_F32 &&
                        norm_w->type == GGML_TYPE_F32 && res_t->type == GGML_TYPE_F32 && post_t->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(gate_in) && ggml_is_contiguous(shexp) && ggml_is_contiguous(moe_out) &&
                        gate_in->ne[0] == 1 && ggml_nrows(gate_in) == moe_out->ne[1] &&
                        ggml_are_same_shape(shexp, mul_g) && ggml_are_same_shape(shexp, moe_out) &&
                        ggml_are_same_shape(shexp, add_g) && moe_out->ne[2] == 1 && moe_out->ne[3] == 1 &&
                        moe_out->ne[0] % 4 == 0 && moe_out->ne[0] / 4 <= 512 &&
                        moe_out->ne[1] >= 1 && moe_out->ne[1] <= 128 &&
                        ggml_are_same_shape(hc_post, mul_norm) &&
                        norm_w->ne[0] == moe_out->ne[0] &&
                        (norm_w->ne[1] == 1 || norm_w->ne[1] == res_t->ne[1]) &&
                        norm_w->ne[2] == 1 && norm_w->ne[3] == 1) {
                    auto disjoint_or_same = [](const ggml_tensor * a, const ggml_tensor * b, bool allow_same) {
                        if (allow_same && a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b)) {
                            return true;
                        }
                        uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                        ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                        ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                        return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                    };
                    const bool mem_ok =
                        disjoint_or_same(hc_post, mul_norm, false) &&
                        disjoint_or_same(hc_post, gate_in, false) &&
                        disjoint_or_same(hc_post, shexp, false) &&
                        disjoint_or_same(hc_post, moe_out, false) &&
                        disjoint_or_same(hc_post, post_t, false) &&
                        disjoint_or_same(hc_post, norm_w, false) &&
                        disjoint_or_same(hc_post, res_t, true) &&
                        disjoint_or_same(mul_norm, gate_in, false) &&
                        disjoint_or_same(mul_norm, shexp, false) &&
                        disjoint_or_same(mul_norm, moe_out, false) &&
                        disjoint_or_same(mul_norm, res_t, false) &&
                        disjoint_or_same(mul_norm, post_t, false) &&
                        disjoint_or_same(mul_norm, norm_w, false);
                    if (mem_ok) {
                        ggml_cuda_q8_1_targets q8_1_targets = {};
                        if (ggml_is_contiguous(mul_norm) && mul_norm->ne[0] % QK_K == 0) {
                            q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                                cuda_ctx, cgraph, idx_hc_sig + 4, mul_norm, /*require_pad_multiple=*/true,
                                GGML_CUDA_Q8_1_FEW_COLLAPSE, /*allow_few_3d=*/true);
                        }
                        if (ggml_cuda_op_dsv4_hc_post_rms_norm_mul_shexp_q8_1(
                                *cuda_ctx, nullptr, nullptr, gate_in, shexp, moe_out,
                                hc_post, nullptr, scale_o, rms_node, norm_w, mul_norm, q8_1_targets)) {
                            return n_ops - 1;
                        }
                        if (q8_1_targets.any()) {
                            cuda_ctx->q8_1_cache.invalidate_all();
                        }
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
            i + 2 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        const ggml_tensor * gate_in  = node->src[0];
        const ggml_tensor * mul_node = cgraph->nodes[i + 1];
        ggml_tensor *       add_node = cgraph->nodes[i + 2];
        const ggml_tensor * shexp    = (mul_node->src[0] == node) ? mul_node->src[1] :
                                       (mul_node->src[1] == node) ? mul_node->src[0] : nullptr;
        const ggml_tensor * moe_out  = (add_node->src[0] == mul_node) ? add_node->src[1] :
                                       (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
        if (gate_in && shexp && moe_out &&
                gate_in->type == GGML_TYPE_F32 && shexp->type == GGML_TYPE_F32 &&
                moe_out->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(gate_in) && ggml_is_contiguous(shexp) &&
                ggml_is_contiguous(moe_out) && ggml_is_contiguous(add_node) &&
                ggml_are_same_shape(shexp, mul_node) && ggml_are_same_shape(shexp, moe_out) &&
                ggml_are_same_shape(shexp, add_node) &&
                gate_in->ne[0] == 1 && ggml_nrows(gate_in) == ggml_nrows(add_node) &&
                gate_in->ne[1] == add_node->ne[1] && gate_in->ne[2] == add_node->ne[2] &&
                gate_in->ne[3] == add_node->ne[3] && ggml_nrows(add_node) <= 65535) {
            auto safe_alias_or_disjoint = [](const ggml_tensor * dst, const ggml_tensor * src, bool allow_same_ptr) {
                if (allow_same_ptr && dst->data == src->data) {
                    return true;
                }
                uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
                ggml_cuda_q8_1_cache::tensor_byte_span(dst, d_lo, d_hi);
                ggml_cuda_q8_1_cache::tensor_byte_span(src, s_lo, s_hi);
                return d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
            };
            if (safe_alias_or_disjoint(add_node, gate_in, false) &&
                    safe_alias_or_disjoint(add_node, shexp, true) &&
                    safe_alias_or_disjoint(add_node, moe_out, true)) {
                ggml_cuda_op_sigmoid_bcast_mul_add(*cuda_ctx, gate_in, shexp, moe_out, add_node);
                return 2;
            }
        }
    }

    const auto collapse_2d_f32 = [](const ggml_tensor * t, int64_t & ne0_out, int64_t & nb1_out) -> bool {
        int64_t c_ne[4] = { 1, 1, 1, 1 };
        int64_t c_nb[4] = { 0, 0, 0, 0 };
        int ndims = 0;
        for (int d = 0; d < 4; ++d) {
            if (t->ne[d] <= 1) {
                continue;
            }
            if (ndims > 0 && (int64_t) t->nb[d] == c_ne[ndims - 1] * c_nb[ndims - 1]) {
                c_ne[ndims - 1] *= t->ne[d];
            } else {
                c_ne[ndims] = t->ne[d];
                c_nb[ndims] = (int64_t) t->nb[d];
                ndims++;
            }
        }
        if (ndims == 0) {
            ndims   = 1;
            c_ne[0] = 1;
            c_nb[0] = (int64_t) t->nb[0];
        }
        if (ndims > 2 || c_nb[0] != (int64_t) sizeof(float) || (c_nb[1] % (int64_t) sizeof(float)) != 0) {
            return false;
        }
        ne0_out = c_ne[0];
        nb1_out = c_nb[1];
        return true;
    };

    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 })) {
        ggml_tensor * cont_node  = cgraph->nodes[i + 0];
        ggml_tensor * unary_node = cgraph->nodes[i + 1];
        ggml_tensor * mul_node   = cgraph->nodes[i + 2];
        const ggml_unary_op uop  = ggml_get_unary_op(unary_node);
        const ggml_tensor * cont_src = cont_node->src[0];
        const bool wired =
            (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) &&
            cont_src != nullptr &&
            unary_node->src[0] == cont_node &&
            ((mul_node->src[0] == unary_node && mul_node->src[1] != unary_node) ||
             (mul_node->src[1] == unary_node && mul_node->src[0] != unary_node));
        if (wired) {
            const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
            const int64_t ne = ggml_nelements(mul_node);
            int64_t ne0_2d = 0, nb1_2d = 0;
            if (other_src != nullptr && other_src != cont_node &&
                    ne > 0 && ne <= INT32_MAX &&
                    cont_src->type == GGML_TYPE_F32 && cont_node->type == GGML_TYPE_F32 &&
                    unary_node->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 &&
                    mul_node->type == GGML_TYPE_F32 &&
                    ggml_nelements(cont_src) == ne &&
                    ggml_are_same_shape(cont_node, other_src) && ggml_are_same_shape(cont_node, mul_node) &&
                    ggml_is_contiguous(cont_node) && ggml_is_contiguous(other_src) && ggml_is_contiguous(mul_node) &&
                    collapse_2d_f32(cont_src, ne0_2d, nb1_2d)) {
                uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
                ggml_cuda_q8_1_cache::tensor_byte_span(mul_node, d_lo, d_hi);
                ggml_cuda_q8_1_cache::tensor_byte_span(cont_src, s_lo, s_hi);
                const bool disjoint_cont = d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
                if (disjoint_cont) {
                    const bool can_vec4 = (ne0_2d % 4 == 0) && ((nb1_2d & 15) == 0) &&
                        ((((uintptr_t) cont_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15u) == 0);
                    const ggml_cuda_q8_1_targets q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                        cuda_ctx, cgraph, i + 2, mul_node, /*require_pad_multiple=*/true,
                        can_vec4 ? GGML_CUDA_Q8_1_FEW_ANY_2D : GGML_CUDA_Q8_1_FEW_NONE, /*allow_few_3d=*/false);
                    if (q8_1_targets.any()) {
                        ggml_cuda_op_unary_mul_strided_cont_q8_1(*cuda_ctx, cont_src, unary_node, mul_node, ne0_2d, nb1_2d, q8_1_targets);
                    } else {
                        ggml_cuda_op_unary_mul_strided_cont(*cuda_ctx, cont_src, unary_node, mul_node, ne0_2d, nb1_2d, nullptr);
                    }
                    return 2;
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_tensor * mul_node = cgraph->nodes[i + 1];
        const ggml_tensor * unary_src = node->src[0];
        const ggml_tensor * other_src = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
        ggml_cuda_q8_1_targets q8_1_targets = {};
        const ggml_unary_op uop = ggml_get_unary_op(node);
        if ((uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) &&
                unary_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(unary_src) && ggml_is_contiguous(other_src) && ggml_is_contiguous(mul_node)) {
            const bool can_vec4 = (mul_node->ne[0] % 4 == 0) &&
                ((((uintptr_t) unary_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15u) == 0);
            q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                cuda_ctx, cgraph, i + 1, mul_node, /*require_pad_multiple=*/true,
                can_vec4 ? GGML_CUDA_Q8_1_FEW_ANY_2D : GGML_CUDA_Q8_1_FEW_NONE, /*allow_few_3d=*/false);
        }
        if (q8_1_targets.any()) {
            ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, node, mul_node, q8_1_targets);
        } else {
            ggml_cuda_op_unary_mul(*cuda_ctx, node, mul_node, nullptr);
        }
        return 1;
    }

    if (node->op == GGML_OP_UNARY && i + 1 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { i + 1 })) {
        ggml_tensor * unary_node = cgraph->nodes[i + 0];
        ggml_tensor * mul_node   = cgraph->nodes[i + 1];
        const ggml_unary_op uop  = ggml_get_unary_op(unary_node);
        const ggml_tensor * unary_src = unary_node->src[0];
        const bool wired =
            (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) &&
            unary_src != nullptr &&
            ((mul_node->src[0] == unary_node && mul_node->src[1] != unary_node) ||
             (mul_node->src[1] == unary_node && mul_node->src[0] != unary_node));
        if (wired) {
            const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
            const int64_t ne = ggml_nelements(mul_node);
            int64_t ne0_2d = 0, nb1_2d = 0;
            if (other_src != nullptr && ne > 0 && ne <= INT32_MAX &&
                    unary_src->type == GGML_TYPE_F32 && unary_node->type == GGML_TYPE_F32 &&
                    other_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(unary_src, other_src) && ggml_are_same_shape(unary_src, mul_node) &&
                    ggml_is_contiguous(other_src) && ggml_is_contiguous(mul_node) &&
                    collapse_2d_f32(unary_src, ne0_2d, nb1_2d)) {
                uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
                ggml_cuda_q8_1_cache::tensor_byte_span(mul_node, d_lo, d_hi);
                ggml_cuda_q8_1_cache::tensor_byte_span(unary_src, s_lo, s_hi);
                const bool disjoint_src = d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
                if (disjoint_src) {
                    const bool can_vec4 = (ne0_2d % 4 == 0) && ((nb1_2d & 15) == 0) &&
                        ((((uintptr_t) unary_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15u) == 0);
                    const ggml_cuda_q8_1_targets q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                        cuda_ctx, cgraph, i + 1, mul_node, /*require_pad_multiple=*/true,
                        can_vec4 ? GGML_CUDA_Q8_1_FEW_ANY_2D : GGML_CUDA_Q8_1_FEW_NONE, /*allow_few_3d=*/false);
                    if (q8_1_targets.any()) {
                        ggml_cuda_op_unary_mul_strided_cont_q8_1(*cuda_ctx, unary_src, unary_node, mul_node, ne0_2d, nb1_2d, q8_1_targets);
                    } else {
                        ggml_cuda_op_unary_mul_strided_cont(*cuda_ctx, unary_src, unary_node, mul_node, ne0_2d, nb1_2d, nullptr);
                    }
                    return 1;
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
            i + 4 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                { i + 2, i + 4 })) {
        ggml_tensor * sigmoid  = cgraph->nodes[i + 0];
        ggml_tensor * scale_o  = cgraph->nodes[i + 1];
        ggml_tensor * hc_post  = cgraph->nodes[i + 2];
        ggml_tensor * rms_node = cgraph->nodes[i + 3];
        ggml_tensor * mul_node = cgraph->nodes[i + 4];
        const ggml_tensor * norm_w = (mul_node->src[0] == rms_node) ? mul_node->src[1] :
                                     (mul_node->src[1] == rms_node) ? mul_node->src[0] : nullptr;
        if (scale_o->src[0] == sigmoid && ggml_get_op_params_f32(scale_o, 1) == 0.0f &&
                hc_post->src[2] == scale_o && hc_post->src[3] == nullptr &&
                rms_node->src[0] == hc_post && norm_w != nullptr &&
                hc_post->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                norm_w->type == GGML_TYPE_F32 && hc_post->src[0]->type == GGML_TYPE_F32 &&
                hc_post->src[1]->type == GGML_TYPE_F32 && sigmoid->src[0]->type == GGML_TYPE_F32 &&
                hc_post->src[0]->ne[0] % 4 == 0 && hc_post->src[0]->ne[0] / 4 <= 1024 &&
                ggml_are_same_shape(hc_post, mul_node) &&
                norm_w->ne[0] == hc_post->src[0]->ne[0] &&
                (norm_w->ne[1] == 1 || norm_w->ne[1] == hc_post->src[1]->ne[1]) &&
                norm_w->ne[2] == 1 && norm_w->ne[3] == 1) {
            auto disjoint_or_same = [](const ggml_tensor * a, const ggml_tensor * b, bool allow_same) {
                if (allow_same && a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b)) {
                    return true;
                }
                uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
            };
            const ggml_tensor * x_t   = hc_post->src[0];
            const ggml_tensor * res_t = hc_post->src[1];
            const ggml_tensor * pst_t = sigmoid->src[0];
            const bool mem_ok =
                disjoint_or_same(hc_post, mul_node, false) &&
                disjoint_or_same(hc_post, x_t, false) &&
                disjoint_or_same(hc_post, pst_t, false) &&
                disjoint_or_same(hc_post, norm_w, false) &&
                disjoint_or_same(hc_post, res_t, true) &&
                disjoint_or_same(mul_node, x_t, false) &&
                disjoint_or_same(mul_node, res_t, false) &&
                disjoint_or_same(mul_node, pst_t, false) &&
                disjoint_or_same(mul_node, norm_w, false);
            if (mem_ok) {
                const bool aligned =
                    (x_t->nb[0] == sizeof(float) && res_t->nb[0] == sizeof(float) &&
                     norm_w->nb[0] == sizeof(float) && hc_post->nb[0] == sizeof(float) &&
                     mul_node->nb[0] == sizeof(float)) &&
                    ((uintptr_t) x_t->data % 16 == 0) && ((uintptr_t) res_t->data % 16 == 0) &&
                    ((uintptr_t) norm_w->data % 16 == 0) && ((uintptr_t) hc_post->data % 16 == 0) &&
                    ((uintptr_t) mul_node->data % 16 == 0) &&
                    ((x_t->nb[1] % 16) == 0) && ((res_t->nb[1] % 16) == 0) && ((res_t->nb[2] % 16) == 0) &&
                    (norm_w->ne[1] == 1 || (norm_w->nb[1] % 16) == 0) &&
                    ((hc_post->nb[1] % 16) == 0) && ((hc_post->nb[2] % 16) == 0) &&
                    ((mul_node->nb[1] % 16) == 0) && ((mul_node->nb[2] % 16) == 0);
                if (aligned && x_t->ne[1] <= 128) {
                    ggml_cuda_q8_1_targets q8_1_targets = {};
                    if (ggml_is_contiguous(mul_node) && mul_node->ne[0] % QK_K == 0) {
                        q8_1_targets = ggml_cuda_q8_1_try_acquire_producer_targets(
                            cuda_ctx, cgraph, i + 4, mul_node, /*require_pad_multiple=*/true,
                            GGML_CUDA_Q8_1_FEW_COLLAPSE, /*allow_few_3d=*/true);
                    }
                    if (ggml_cuda_op_dsv4_hc_post_rms_norm_mul_q8_1(*cuda_ctx, hc_post, nullptr, scale_o, rms_node, norm_w, mul_node, q8_1_targets)) {
                        return 4;
                    }
                    if (q8_1_targets.any()) {
                        cuda_ctx->q8_1_cache.invalidate_all();
                    }
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    if (node->op == GGML_OP_SCALE && node->type == GGML_TYPE_F32 && node->src[0] != nullptr &&
            node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
            ggml_nrows(node) <= 65535) {
        auto safe_alias_or_disjoint = [](const ggml_tensor * dst, const ggml_tensor * src, bool allow_same_ptr) {
            if (allow_same_ptr && dst->data == src->data) {
                return true;
            }
            uintptr_t d_lo = 0, d_hi = 0, s_lo = 0, s_hi = 0;
            ggml_cuda_q8_1_cache::tensor_byte_span(dst, d_lo, d_hi);
            ggml_cuda_q8_1_cache::tensor_byte_span(src, s_lo, s_hi);
            return d_lo < d_hi && s_lo < s_hi && (d_hi <= s_lo || s_hi <= d_lo);
        };
        const ggml_tensor * scale_src = node->src[0];
        if (i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { i, i + 2 })) {
            const ggml_tensor * view_node = cgraph->nodes[i + 1];
            ggml_tensor *       silu_node = cgraph->nodes[i + 2];
            if (view_node->src[0] == node && view_node->view_src == node && view_node->view_offs == 0 &&
                    silu_node->src[0] == view_node && silu_node->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(silu_node) &&
                    view_node->ne[0] <= node->ne[0] && view_node->ne[0] == silu_node->ne[0] &&
                    ggml_nrows(view_node) == ggml_nrows(node) && ggml_nrows(silu_node) == ggml_nrows(node) &&
                    view_node->nb[0] == sizeof(float) && view_node->nb[1] == node->nb[1] &&
                    node->ne[2] == 1 && node->ne[3] == 1 &&
                    safe_alias_or_disjoint(node, scale_src, true) &&
                    safe_alias_or_disjoint(silu_node, scale_src, false) &&
                    safe_alias_or_disjoint(silu_node, node, false)) {
                void * q8_1_dst = nullptr;
                if (silu_node->ne[0] % QK8_1 == 0) {
                    q8_1_dst = ggml_cuda_q8_1_try_acquire_producer(cuda_ctx, cgraph, i + 2, silu_node, /*require_pad_multiple=*/false);
                }
                ggml_cuda_op_scale_silu_fused(*cuda_ctx, node, silu_node, /*write_scale_dst=*/true, q8_1_dst);
                return 2;
            }
        }
        if (i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { i + 1 })) {
            ggml_tensor * silu_node = cgraph->nodes[i + 1];
            if (silu_node->src[0] == node && silu_node->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(silu_node) && ggml_are_same_shape(node, silu_node) &&
                    safe_alias_or_disjoint(silu_node, scale_src, true)) {
                void * q8_1_dst = nullptr;
                if (silu_node->ne[0] % QK8_1 == 0) {
                    q8_1_dst = ggml_cuda_q8_1_try_acquire_producer(cuda_ctx, cgraph, i + 1, silu_node, /*require_pad_multiple=*/false);
                }
                ggml_cuda_op_scale_silu_fused(*cuda_ctx, node, silu_node, /*write_scale_dst=*/false, q8_1_dst);
                return 1;
            }
        }
    }

    // fused QSA k-pool: GET_ROWS + RESHAPE + (VIEW+CONT + (VIEW+ADD)x(kpool-1)) + SCALE + RMS_NORM + MUL + RESHAPE + ROPE + RESHAPE + [VIEW] + SET_ROWS
    if (node->op == GGML_OP_GET_ROWS && i + 12 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE) {
        const ggml_tensor * gr_node = cgraph->nodes[i + 0];
        const ggml_tensor * r_node  = cgraph->nodes[i + 1];
        const int64_t       kpool   = r_node->ne[1];
        if (r_node->src[0] == gr_node && r_node->ne[3] == 1 && kpool >= 2 && kpool <= 8 &&
                r_node->ne[0] == gr_node->ne[0] && r_node->ne[1] * r_node->ne[2] == gr_node->ne[1] &&
                gr_node->ne[2] == 1 && gr_node->ne[3] == 1 && ggml_is_contiguous(r_node)) {
            const int idx_scale = i + 2 + 2 * (int) kpool;
            const int idx_r2    = idx_scale + 5;
            if (idx_r2 + 1 < cgraph->n_nodes) {
                const bool has_dst_view = (idx_r2 + 2 < cgraph->n_nodes) &&
                    (cgraph->nodes[idx_r2 + 1]->op == GGML_OP_VIEW || cgraph->nodes[idx_r2 + 1]->op == GGML_OP_RESHAPE) &&
                    cgraph->nodes[idx_r2 + 2]->op == GGML_OP_SET_ROWS;
                const int idx_sr = has_dst_view ? (idx_r2 + 2) : (idx_r2 + 1);
                if (idx_sr < cgraph->n_nodes && cgraph->nodes[idx_sr]->op == GGML_OP_SET_ROWS) {
                    const int n_sub = idx_sr - i + 1;
                    bool struct_ok = (n_sub <= 31) &&
                        cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 3]->op == GGML_OP_CONT &&
                        cgraph->nodes[idx_scale + 0]->op == GGML_OP_SCALE &&
                        cgraph->nodes[idx_scale + 1]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[idx_scale + 2]->op == GGML_OP_MUL &&
                        cgraph->nodes[idx_scale + 3]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[idx_scale + 4]->op == GGML_OP_ROPE &&
                        cgraph->nodes[idx_scale + 5]->op == GGML_OP_RESHAPE;
                    const int64_t ncols = r_node->ne[0];
                    const int64_t n_new = r_node->ne[2];
                    if (struct_ok) {
                        const ggml_tensor * v0  = cgraph->nodes[i + 2];
                        const ggml_tensor * acc = cgraph->nodes[i + 3];
                        if (v0->src[0] != r_node || v0->view_offs != 0 || v0->ne[0] != ncols || v0->ne[1] != n_new ||
                                v0->ne[2] != 1 || v0->ne[3] != 1 || v0->nb[1] != r_node->nb[2] || acc->src[0] != v0) {
                            struct_ok = false;
                        }
                        for (int p = 1; struct_ok && p < kpool; ++p) {
                            const ggml_tensor * vp = cgraph->nodes[i + 2 + 2 * p];
                            const ggml_tensor * ap = cgraph->nodes[i + 3 + 2 * p];
                            if (vp->op != GGML_OP_VIEW || ap->op != GGML_OP_ADD ||
                                    vp->src[0] != r_node || vp->view_offs != (size_t) p * r_node->nb[1] ||
                                    vp->ne[0] != ncols || vp->ne[1] != n_new || vp->ne[2] != 1 || vp->ne[3] != 1 ||
                                    vp->nb[1] != r_node->nb[2] ||
                                    !((ap->src[0] == acc && ap->src[1] == vp) || (ap->src[1] == acc && ap->src[0] == vp))) {
                                struct_ok = false;
                            }
                            acc = ap;
                        }
                        if (struct_ok) {
                            const ggml_tensor * scale_n = cgraph->nodes[idx_scale + 0];
                            const ggml_tensor * rms_n   = cgraph->nodes[idx_scale + 1];
                            const ggml_tensor * mul_n   = cgraph->nodes[idx_scale + 2];
                            const ggml_tensor * r3_n    = cgraph->nodes[idx_scale + 3];
                            const ggml_tensor * rope_n  = cgraph->nodes[idx_scale + 4];
                            const ggml_tensor * r2_n    = cgraph->nodes[idx_scale + 5];
                            ggml_tensor *       sr_n    = cgraph->nodes[idx_sr];
                            const ggml_tensor * norm_w  = (mul_n->src[0] == rms_n) ? mul_n->src[1] :
                                                          (mul_n->src[1] == rms_n) ? mul_n->src[0] : nullptr;
                            const ggml_tensor * src_c   = gr_node->src[0];
                            const ggml_tensor * src_i   = gr_node->src[1];
                            const ggml_tensor * dst_i   = sr_n->src[1];
                            const int rope_mode  = ((const int32_t *) rope_n->op_params)[2];
                            const int rope_ndims = ((const int32_t *) rope_n->op_params)[1];
                            const int rope_noffs = ((const int32_t *) rope_n->op_params)[15];
                            bool mrope_ok = true;
                            if (rope_mode & GGML_ROPE_TYPE_MROPE) {
                                int sections[4];
                                memcpy(sections, (const int32_t *) rope_n->op_params + 11, sizeof(int) * 4);
                                const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
                                mrope_ok = (sections[0] > 0 || sections[1] > 0 || sections[2] > 0) && sect_dims > 0;
                            }
                            const bool wired =
                                scale_n->src[0] == acc && ggml_get_op_params_f32(scale_n, 1) == 0.0f &&
                                rms_n->src[0] == scale_n && norm_w != nullptr && norm_w != rms_n &&
                                r3_n->src[0] == mul_n && r3_n->ne[0] == ncols && r3_n->ne[1] == 1 && r3_n->ne[2] == n_new && r3_n->ne[3] == 1 &&
                                rope_n->src[0] == r3_n && rope_n->src[1] != nullptr && rope_n->src[1]->type == GGML_TYPE_I32 &&
                                r2_n->src[0] == rope_n && r2_n->ne[0] == ncols && r2_n->ne[1] == n_new && r2_n->ne[2] == 1 && r2_n->ne[3] == 1 &&
                                sr_n->src[0] == r2_n && (!has_dst_view || sr_n->src[2] == cgraph->nodes[idx_r2 + 1]) &&
                                src_c != nullptr && src_i != nullptr && dst_i != nullptr &&
                                (((src_c->type == GGML_TYPE_F16 || src_c->type == GGML_TYPE_F32) &&
                                  (sr_n->type  == GGML_TYPE_F16 || sr_n->type  == GGML_TYPE_F32)) ||
                                 (src_c->type == GGML_TYPE_Q8_0 && sr_n->type == GGML_TYPE_Q8_0 &&
                                  (ncols % QK8_0) == 0 && (src_c->nb[1] % sizeof(block_q8_0)) == 0 &&
                                  (sr_n->nb[1] % sizeof(block_q8_0)) == 0 &&
                                  ggml_cuda_info().devices[cuda_ctx->device].warp_size == QK8_0)) &&
                                src_c->nb[0] == ggml_type_size(src_c->type) && sr_n->nb[0] == ggml_type_size(sr_n->type) &&
                                src_c->ne[0] == ncols && src_c->ne[2] == 1 && src_c->ne[3] == 1 &&
                                sr_n->ne[0]  == ncols && sr_n->ne[2]  == 1 && sr_n->ne[3]  == 1 &&
                                src_i->type == GGML_TYPE_I32 && ggml_is_contiguous(src_i) &&
                                src_i->ne[0] == kpool * n_new && src_i->ne[1] == 1 && src_i->ne[2] == 1 && src_i->ne[3] == 1 &&
                                dst_i->type == GGML_TYPE_I64 && ggml_is_contiguous(dst_i) &&
                                dst_i->ne[0] == n_new && dst_i->ne[1] == 1 && dst_i->ne[2] == 1 && dst_i->ne[3] == 1 &&
                                norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) &&
                                norm_w->ne[0] == ncols && norm_w->ne[1] == 1 && norm_w->ne[2] == 1 && norm_w->ne[3] == 1 &&
                                rope_n->type == GGML_TYPE_F32 && rms_n->type == GGML_TYPE_F32 &&
                                (ncols % 2 == 0) && ncols > 0 && ncols <= 16 * WARP_SIZE &&
                                (rope_ndims % 2 == 0) && rope_noffs == 0 && mrope_ok &&
                                (rope_mode == GGML_ROPE_TYPE_NORMAL || rope_mode == GGML_ROPE_TYPE_NEOX ||
                                 rope_mode == GGML_ROPE_TYPE_MROPE  || rope_mode == GGML_ROPE_TYPE_IMROPE) &&
                                n_new > 0 && n_new <= 65535;
                            if (wired) {
                                ggml_op sub_ops[31];
                                for (int k = 0; k < n_sub; ++k) {
                                    sub_ops[k] = cgraph->nodes[i + k]->op;
                                }
                                int out_nodes[2];
                                int n_out = 0;
                                if (has_dst_view) {
                                    out_nodes[n_out++] = idx_r2 + 1;
                                }
                                out_nodes[n_out++] = idx_sr;
                                if (ggml_can_fuse_subgraph(cgraph, i, n_sub, sub_ops, out_nodes, n_out)) {
                                    auto is_disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
                                        if (b == nullptr) return true;
                                        uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                                        ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                                        ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                                        return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                                    };
                                    bool cache_ok = is_disjoint(sr_n, src_c);
                                    if (!cache_ok && sr_n->nb[1] == src_c->nb[1] && sr_n->ne[1] == src_c->ne[1]) {
                                        const uintptr_t p_src = (uintptr_t) src_c->data;
                                        const uintptr_t p_dst = (uintptr_t) sr_n->data;
                                        const size_t src_row_b = ggml_row_size(src_c->type, ncols);
                                        const size_t dst_row_b = ggml_row_size(sr_n->type,  ncols);
                                        if (p_dst > p_src) {
                                            const size_t delta = (size_t) (p_dst - p_src);
                                            cache_ok = (delta >= src_row_b) && (delta + dst_row_b <= sr_n->nb[1]);
                                        } else if (p_src > p_dst) {
                                            const size_t delta = (size_t) (p_src - p_dst);
                                            cache_ok = (delta >= dst_row_b) && (delta + src_row_b <= sr_n->nb[1]);
                                        }
                                    }
                                    if (cache_ok &&
                                            is_disjoint(sr_n, src_i) && is_disjoint(sr_n, dst_i) &&
                                            is_disjoint(sr_n, norm_w) && is_disjoint(sr_n, rope_n->src[1]) &&
                                            is_disjoint(sr_n, rope_n->src[2])) {
                                        const float scale_val = ggml_get_op_params_f32(scale_n, 0);
                                        ggml_cuda_op_kpool_rms_norm_mul_rope_set_rows(
                                            *cuda_ctx, src_c, src_i, (int) kpool, scale_val, rms_n, norm_w, rope_n, sr_n);
                                        return n_sub - 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // fused FWHT(MUL_MAT hadamard) + RESHAPE + VIEW + [RESHAPE] + SET_ROWS(Q8_0) (rotated K/V cache scatter)
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 2]->op == GGML_OP_VIEW) {
        const bool has_k_reshape = (i + 4 < cgraph->n_nodes) &&
            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 4]->op == GGML_OP_SET_ROWS;
        const bool direct_sr = !has_k_reshape && cgraph->nodes[i + 3]->op == GGML_OP_SET_ROWS;
        if (has_k_reshape || direct_sr) {
            const int n_sub  = has_k_reshape ? 5 : 4;
            const int idx_sr = has_k_reshape ? (i + 4) : (i + 3);
            ggml_op sub_ops[5];
            for (int k = 0; k < n_sub; ++k) {
                sub_ops[k] = cgraph->nodes[i + k]->op;
            }
            int out_nodes[2];
            int n_out = 0;
            if (has_k_reshape) {
                out_nodes[n_out++] = i + 3;
            }
            out_nodes[n_out++] = idx_sr;
            if (ggml_can_fuse_subgraph(cgraph, i, n_sub, sub_ops, out_nodes, n_out)) {
                const ggml_tensor * fwht_n = cgraph->nodes[i + 0];
                const ggml_tensor * resh_n = cgraph->nodes[i + 1];
                const ggml_tensor * view_n = cgraph->nodes[i + 2];
                ggml_tensor *       sr_n   = cgraph->nodes[idx_sr];
                if ((!has_k_reshape || sr_n->src[2] == cgraph->nodes[i + 3]) &&
                        ggml_cuda_op_fwht_set_rows_q8_0_supported(fwht_n, resh_n, view_n, sr_n)) {
                    auto is_disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
                        uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                        ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                        ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                        return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                    };
                    if (is_disjoint(sr_n, fwht_n->src[1]) && is_disjoint(sr_n, sr_n->src[1])) {
                        ggml_cuda_op_fwht_set_rows_q8_0(*cuda_ctx, fwht_n, view_n, sr_n);
                        return n_sub - 1;
                    }
                }
            }
        }
    }

    // fused FILL + CONCAT(src0, fill, dim=0) + RESHAPE + VIEW + [RESHAPE] + SET_ROWS (QSA k_raw + zero-pad scatter)
    if (node->op == GGML_OP_FILL && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_CONCAT &&
            cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 3]->op == GGML_OP_VIEW) {
        const bool has_k_reshape = (i + 5 < cgraph->n_nodes) &&
            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 5]->op == GGML_OP_SET_ROWS;
        const bool direct_sr = !has_k_reshape && cgraph->nodes[i + 4]->op == GGML_OP_SET_ROWS;
        if (has_k_reshape || direct_sr) {
            const int n_sub  = has_k_reshape ? 6 : 5;
            const int idx_sr = has_k_reshape ? (i + 5) : (i + 4);
            ggml_op sub_ops[6];
            for (int k = 0; k < n_sub; ++k) {
                sub_ops[k] = cgraph->nodes[i + k]->op;
            }
            int out_nodes[2];
            int n_out = 0;
            if (has_k_reshape) {
                out_nodes[n_out++] = i + 4;
            }
            out_nodes[n_out++] = idx_sr;
            if (ggml_can_fuse_subgraph(cgraph, i, n_sub, sub_ops, out_nodes, n_out)) {
                const ggml_tensor * fill_n   = cgraph->nodes[i + 0];
                const ggml_tensor * concat_n = cgraph->nodes[i + 1];
                const ggml_tensor * res_n    = cgraph->nodes[i + 2];
                const ggml_tensor * view_n   = cgraph->nodes[i + 3];
                ggml_tensor *       sr_n     = cgraph->nodes[idx_sr];
                const ggml_tensor * src0     = concat_n->src[0];
                const ggml_tensor * idxs     = sr_n->src[1];
                const int concat_dim = ggml_get_op_params_i32(concat_n, 0);
                if (concat_dim == 0 && concat_n->src[1] == fill_n && src0 != nullptr && src0 != fill_n &&
                        res_n->src[0] == concat_n && view_n->src[0] == res_n && sr_n->src[0] == view_n &&
                        (!has_k_reshape || sr_n->src[2] == cgraph->nodes[i + 4]) &&
                        fill_n->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                        concat_n->type == GGML_TYPE_F32 && view_n->type == GGML_TYPE_F32 &&
                        (sr_n->type == GGML_TYPE_F16 || sr_n->type == GGML_TYPE_F32 || sr_n->type == GGML_TYPE_BF16 ||
                         (sr_n->type == GGML_TYPE_Q8_0 && (src0->ne[0] % QK8_0) == 0 && (fill_n->ne[0] % QK8_0) == 0 &&
                          (sr_n->nb[1] % sizeof(block_q8_0)) == 0 &&
                          ggml_cuda_info().devices[cuda_ctx->device].warp_size == QK8_0)) &&
                        idxs != nullptr && (idxs->type == GGML_TYPE_I64 || idxs->type == GGML_TYPE_I32) &&
                        ggml_is_contiguous(idxs) &&
                        src0->nb[0] == sizeof(float) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                        fill_n->ne[1] == src0->ne[1] && fill_n->ne[2] == 1 && fill_n->ne[3] == 1 &&
                        ggml_is_contiguous(view_n) && view_n->ne[0] == src0->ne[0] + fill_n->ne[0] &&
                        view_n->ne[1] == src0->ne[1] && view_n->ne[2] == 1 && view_n->ne[3] == 1 &&
                        idxs->ne[0] == src0->ne[1] && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 &&
                        sr_n->ne[0] == view_n->ne[0] && sr_n->ne[2] == 1 && sr_n->ne[3] == 1 &&
                        sr_n->nb[0] == ggml_type_size(sr_n->type) && src0->ne[1] > 0 && src0->ne[1] <= 65535) {
                    auto is_disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
                        uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                        ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                        ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                        return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                    };
                    if (is_disjoint(sr_n, src0) && is_disjoint(sr_n, idxs)) {
                        const float fill_val = ggml_get_op_params_f32(fill_n, 0);
                        ggml_cuda_op_set_rows_concat_fill(*cuda_ctx, src0, fill_val, fill_n->ne[0], idxs, sr_n);
                        return n_sub - 1;
                    }
                }
            }
        }
    }

    // Read pooled Q8_0 keys directly for single-token decode.
    if (node->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER }, { i + 3 })) {
        const ggml_tensor * k    = node->src[0];
        const ggml_tensor * ids  = node->src[1];
        const ggml_tensor * view = cgraph->nodes[i + 1];
        const ggml_tensor * fill = cgraph->nodes[i + 2];
        ggml_tensor *       dst  = cgraph->nodes[i + 3];
        const ggml_tensor * q    = dst->src[0];
        const ggml_tensor * m    = dst->src[3];
        if (view->src[0] == node && dst->src[1] == view && dst->src[2] == fill && q != node && q != view && q != fill &&
                fill->type == GGML_TYPE_F32 && !fill->view_src && dst->type == GGML_TYPE_F32 && ggml_is_vector(dst) &&
                k->type == GGML_TYPE_Q8_0 && k->ne[0] == 128 && ggml_is_matrix(k) &&
                k->nb[0] == sizeof(block_q8_0) && k->nb[1] % sizeof(block_q8_0) == 0 &&
                ids->type == GGML_TYPE_I32 && ggml_is_vector(ids) && ggml_is_contiguous(ids) && ids->ne[0] == dst->ne[0] &&
                q->type == GGML_TYPE_F32 && ggml_is_matrix(q) && q->ne[0] == 128 && q->ne[1] == 4 && q->nb[0] == sizeof(float) &&
                m->type == GGML_TYPE_F16 && m->nb[0] == sizeof(ggml_fp16_t) && m->ne[0] == dst->ne[0] &&
                ggml_cuda_info().devices[cuda_ctx->device].warp_size == WARP_SIZE &&
                ggml_cuda_lightning_indexer_supported(cuda_ctx->device, dst) &&
                !ggml_cuda_internal_async_reads(*cuda_ctx, fill) && !ggml_cuda_internal_async_reads(*cuda_ctx, dst) &&
                !ggml_cuda_tensors_overlap(dst, k) && !ggml_cuda_tensors_overlap(dst, q) && !ggml_cuda_tensors_overlap(dst, m)) {
            const bool copy_ids = ggml_cuda_tensors_overlap(dst, ids);
            if (copy_ids && (ggml_cuda_tensors_overlap(node, dst) || ggml_cuda_tensors_overlap(node, ids))) {
                return 0;
            }
            ggml_cuda_lightning_indexer_get_rows(*cuda_ctx, dst, node, copy_ids);
            return 3;
        }
    }

    // fused FILL(const_w) + LIGHTNING_INDEXER
    if (node->op == GGML_OP_FILL && i + 1 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER }, { i + 1 })) {
        const ggml_tensor * fill_n = cgraph->nodes[i + 0];
        ggml_tensor *       li_n   = cgraph->nodes[i + 1];
        if (fill_n->type == GGML_TYPE_F32 && li_n->src[2] == fill_n &&
                li_n->src[0] != fill_n && li_n->src[1] != fill_n && li_n->src[3] != fill_n &&
                ggml_cuda_lightning_indexer_supported(cuda_ctx->device, li_n)) {
            const float const_w = ggml_get_op_params_f32(fill_n, 0);
            ggml_cuda_lightning_indexer_const_w(*cuda_ctx, li_n, const_w);
            return 1;
        }
    }

    // Fuse back-to-back ggml_internal_top_k_rows pairs emitting (mask F16/F32, indices I32) from identical inputs
    // (100% paired in Qwen 4 QSA decode and prefill, separated only by a zero-cost RESHAPE of sel),
    // cutting BlockRadixSort / grouped compaction work in half.
    if (node->op == GGML_OP_CUSTOM) {
        ggml_tensor * n0 = node;
        const char * id0 = ggml_internal_op_id(n0);
        if (id0 != nullptr && strcmp(id0, "ggml_internal_top_k_rows") == 0) {
            int j = i + 1;
            while (j < cgraph->n_nodes && j <= i + 4 && !ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j])) {
                const enum ggml_op mop = cgraph->nodes[j]->op;
                if (mop == GGML_OP_NONE || mop == GGML_OP_RESHAPE || mop == GGML_OP_VIEW ||
                        mop == GGML_OP_PERMUTE || mop == GGML_OP_TRANSPOSE) {
                    ++j;
                    continue;
                }
                break;
            }
            if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CUSTOM &&
                    !ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j])) {
                ggml_tensor * n1 = cgraph->nodes[j];
                const char * id1 = ggml_internal_op_id(n1);
                if (id1 != nullptr && strcmp(id1, "ggml_internal_top_k_rows") == 0 &&
                        n0->src[0] != nullptr && n0->src[0]->type == GGML_TYPE_I32 &&
                        n0->src[0] == n1->src[0] && n0->src[1] == n1->src[1] &&
                        n0->src[2] == n1->src[2] && n0->src[3] == n1->src[3]) {
                    const int32_t n_kv0 = ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 0);
                    const int32_t n_kv1 = ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 0);
                    const int32_t n_gr0 = ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 1);
                    const int32_t n_gr1 = ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 1);
                    ggml_tensor * dst_mask = nullptr;
                    ggml_tensor * dst_i32  = nullptr;
                    if (n0->type == GGML_TYPE_I32 && (n1->type == GGML_TYPE_F16 || n1->type == GGML_TYPE_F32)) {
                        dst_i32  = n0;
                        dst_mask = n1;
                    } else if (n1->type == GGML_TYPE_I32 && (n0->type == GGML_TYPE_F16 || n0->type == GGML_TYPE_F32)) {
                        dst_mask = n0;
                        dst_i32  = n1;
                    }
                    if (dst_mask != nullptr && dst_i32 != nullptr && n_kv0 == n_kv1 && n_gr0 == n_gr1 &&
                            dst_mask->nb[0] == ggml_type_size(dst_mask->type) && dst_i32->nb[0] == sizeof(int32_t) &&
                            dst_mask->ne[0] == dst_i32->ne[0] &&
                            dst_mask->ne[2] == dst_i32->ne[2] &&
                            dst_mask->ne[3] == dst_i32->ne[3]) {
                        const bool shape_ok = (n_gr0 <= 1)
                            ? (dst_mask->ne[1] == dst_i32->ne[1] && n0->src[0]->ne[0] > 0 && n0->src[0]->ne[0] <= 2048)
                            : (dst_i32->ne[1] == (n0->src[0]->ne[1] + n_gr0 - 1) / n_gr0 && dst_mask->ne[1] == dst_i32->ne[1] * n_gr0);
                        auto is_disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
                            if (b == nullptr) return true;
                            uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                            ggml_cuda_q8_1_cache::tensor_byte_span(a, a_lo, a_hi);
                            ggml_cuda_q8_1_cache::tensor_byte_span(b, b_lo, b_hi);
                            return a_lo < a_hi && b_lo < b_hi && (a_hi <= b_lo || b_hi <= a_lo);
                        };
                        if (shape_ok &&
                                is_disjoint(dst_mask, dst_i32) &&
                                is_disjoint(dst_mask, n0->src[0]) && is_disjoint(dst_mask, n0->src[1]) &&
                                is_disjoint(dst_mask, n0->src[2]) && is_disjoint(dst_mask, n0->src[3]) &&
                                is_disjoint(dst_i32,  n0->src[0]) && is_disjoint(dst_i32,  n0->src[1]) &&
                                is_disjoint(dst_i32,  n0->src[2]) && is_disjoint(dst_i32,  n0->src[3])) {
                            ggml_cuda_op_top_k_rows_dual(*cuda_ctx, dst_mask, dst_i32);
                            return j - i;
                        }
                    }
                }
            }
        }
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
        if (i >= 3 && cgraph->nodes[i]->op == GGML_OP_SET_ROWS && cgraph->nodes[i]->type == GGML_TYPE_Q8_0) {
            ggml_tensor * sr   = cgraph->nodes[i];
            ggml_tensor * view = sr->src[0];
            if (view != nullptr && view->op == GGML_OP_VIEW && view->src[0] != nullptr && view->src[0]->op == GGML_OP_RESHAPE) {
                ggml_tensor * resh = view->src[0];
                ggml_tensor * fwht = resh->src[0];
                if (ggml_cuda_op_fwht_set_rows_q8_0_supported(fwht, resh, view, sr)) {
                    const int view_idx = ggml_cuda_node_idx(cgraph, view, i - 4, i);
                    const int resh_idx = view_idx > 0 ? ggml_cuda_node_idx(cgraph, resh, view_idx - 64, view_idx) : -1;
                    const int fwht_idx = resh_idx > 0 ? ggml_cuda_node_idx(cgraph, fwht, resh_idx - 8, resh_idx) : -1;
                    if (fwht_idx >= 0 && resh_idx > fwht_idx) {
                        const ggml_tensor * src_root = ggml_cuda_view_root(fwht->src[1]);
                        if (fwht_idx + 1 != resh_idx || resh_idx + 1 != view_idx) {
                            if (ggml_cuda_gather_nodes(cgraph, { fwht_idx, resh_idx }, view_idx, src_root)) {
                                params->add_alloc_dep(params->user_data, fwht->src[1], sr);
                            }
                        } else {
                            params->add_alloc_dep(params->user_data, fwht->src[1], sr);
                        }
                    }
                }
            }
        }
    }
    // Keep scale_src, scale_dst, w_up and lo alive until DSV4_HC_PRE for the fused gate.
    if (ggml_cuda_fuse_hc_pre_q4k_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            int  mm_idx          = -1;
            bool write_scale_dst = false;
            int j = ggml_cuda_match_scale_silu_hc_pre_q4k(cgraph, i, mm_idx, write_scale_dst);
            if (j > i) {
                add_alloc_deps(i, j);
                i = j;
                continue;
            }
            j = ggml_cuda_match_hc_pre_q4k(cgraph, i);
            if (j > i) {
                add_alloc_deps(i, j);
                i = j;
            }
        }
    }
    // Move an independent gate MUL_MAT ahead of [RMS_NORM, MUL(w)] when it feeds [RESHAPE -> UNARY -> MUL(norm, gated)]
    // (e.g. Qwen3.8/Qwen3Next GDN output norm+gate), enabling single-kernel norm+gate+Q8_1 fusion.
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        const ggml_tensor * rms = cgraph->nodes[i + 0];
        const ggml_tensor * mw  = cgraph->nodes[i + 1];
        const ggml_tensor * mm  = cgraph->nodes[i + 2];
        const ggml_tensor * rs  = cgraph->nodes[i + 3];
        const ggml_tensor * un  = cgraph->nodes[i + 4];
        const ggml_tensor * mg  = cgraph->nodes[i + 5];
        if (rms->op == GGML_OP_RMS_NORM && mw->op == GGML_OP_MUL && mm->op == GGML_OP_MUL_MAT &&
                (rs->op == GGML_OP_RESHAPE || rs->op == GGML_OP_VIEW) &&
                un->op == GGML_OP_UNARY && mg->op == GGML_OP_MUL) {
            const ggml_unary_op uop = ggml_get_unary_op(un);
            const bool wired = (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) &&
                (mw->src[0] == rms || mw->src[1] == rms) &&
                rs->src[0] == mm && un->src[0] == rs &&
                ((mg->src[0] == mw && mg->src[1] == un) || (mg->src[1] == mw && mg->src[0] == un)) &&
                rms->ne[0] % 4 == 0 && rms->ne[0] <= 1024;
            bool mm_indep = true;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (mm->src[k] == rms || mm->src[k] == mw) {
                    mm_indep = false;
                }
            }
            if (wired && mm_indep) {
                std::rotate(cgraph->nodes + i, cgraph->nodes + i + 2, cgraph->nodes + i + 3);
                i += 5;
            }
        }
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device) ||
                       ggml_cuda_mul_mat_q_few_fusion_matches(up, gate, glu, cuda_ctx->device))) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            if (match.experts_add != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts_add), match.dst);
            }
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 8 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 3]->ne[1] <= 128) {
            int n_v = 0;
            while (n_v < 4 && i + 4 + n_v < cgraph->n_nodes &&
                    (cgraph->nodes[i + 4 + n_v]->op == GGML_OP_VIEW ||
                     cgraph->nodes[i + 4 + n_v]->op == GGML_OP_RESHAPE)) {
                ++n_v;
            }
            const int idx_hc_sig = i + 4 + n_v;
            if (idx_hc_sig + 4 < cgraph->n_nodes &&
                    cgraph->nodes[idx_hc_sig + 2]->op == GGML_OP_DSV4_HC_POST &&
                    cgraph->nodes[idx_hc_sig + 2]->src[0] == cgraph->nodes[i + 3]) {
                const ggml_tensor * w_gate = cgraph->nodes[i]->src[0];
                if (w_gate && w_gate->ne[1] == 1 && cgraph->nodes[i + 3]->type == GGML_TYPE_F32) {
                    add_alloc_deps(i, idx_hc_sig + 2);
                    add_alloc_deps(i, idx_hc_sig + 4);
                }
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
            const ggml_tensor * w_gate = cgraph->nodes[i]->src[0];
            if (w_gate && w_gate->ne[1] == 1 && cgraph->nodes[i + 3]->type == GGML_TYPE_F32) {
                add_alloc_deps(i, i + 3);
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
            int n_vr = 0;
            while (n_vr < 2 && i + 2 + n_vr < cgraph->n_nodes &&
                    (cgraph->nodes[i + 2 + n_vr]->op == GGML_OP_VIEW ||
                     cgraph->nodes[i + 2 + n_vr]->op == GGML_OP_RESHAPE)) {
                ++n_vr;
            }
            const int idx_unary = i + 2 + n_vr;
            const int idx_mul_g = i + 3 + n_vr;
            if (idx_mul_g < cgraph->n_nodes &&
                    cgraph->nodes[idx_unary]->op == GGML_OP_UNARY &&
                    cgraph->nodes[idx_mul_g]->op == GGML_OP_MUL) {
                const ggml_unary_op uop = ggml_get_unary_op(cgraph->nodes[idx_unary]);
                if (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SILU) {
                    ggml_op ops6[6];
                    int outs3[3];
                    int n_out = 0;
                    for (int k = 0; k < 4 + n_vr; ++k) {
                        ops6[k] = cgraph->nodes[i + k]->op;
                    }
                    for (int k = 0; k < n_vr; ++k) {
                        outs3[n_out++] = i + 2 + k;
                    }
                    outs3[n_out++] = idx_mul_g;
                    if (ggml_can_fuse_subgraph(cgraph, i, 4 + n_vr, ops6, outs3, n_out)) {
                        add_alloc_deps(i, idx_mul_g);
                    }
                }
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
                i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST &&
                cgraph->nodes[i + 2]->src[0] != nullptr && cgraph->nodes[i + 2]->src[0]->ne[1] <= 128 &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                    { i + 2, i + 4 })) {
            add_alloc_deps(i, i + 4);
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
                i + 7 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 2]->ne[1] <= 128) {
            int n_v = 0;
            while (n_v < 4 && i + 3 + n_v < cgraph->n_nodes &&
                    (cgraph->nodes[i + 3 + n_v]->op == GGML_OP_VIEW ||
                     cgraph->nodes[i + 3 + n_v]->op == GGML_OP_RESHAPE)) {
                ++n_v;
            }
            const int idx_hc_sig = i + 3 + n_v;
            if (idx_hc_sig + 4 < cgraph->n_nodes &&
                    cgraph->nodes[idx_hc_sig + 2]->op == GGML_OP_DSV4_HC_POST &&
                    cgraph->nodes[idx_hc_sig + 2]->src[0] == cgraph->nodes[i + 2]) {
                const ggml_tensor * gate_in = cgraph->nodes[i]->src[0];
                if (gate_in && gate_in->ne[0] == 1 && cgraph->nodes[i + 2]->type == GGML_TYPE_F32) {
                    add_alloc_deps(i, idx_hc_sig + 2);
                    add_alloc_deps(i, idx_hc_sig + 4);
                }
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
                i + 2 < cgraph->n_nodes &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
            const ggml_tensor * gate_in = cgraph->nodes[i]->src[0];
            if (gate_in && gate_in->ne[0] == 1 && cgraph->nodes[i + 2]->type == GGML_TYPE_F32) {
                add_alloc_deps(i, i + 2);
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_SCALE && cgraph->nodes[i]->type == GGML_TYPE_F32) {
            if (i + 2 < cgraph->n_nodes &&
                    cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { i, i + 2 })) {
                add_alloc_deps(i, i + 2);
            } else if (i + 1 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { i + 1 })) {
                add_alloc_deps(i, i + 1);
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
