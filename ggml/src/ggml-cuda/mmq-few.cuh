#pragma once

#include "common-context.cuh"

#include "mm.cuh"
#include "quantize-types.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
// Q4_K, Q5_K, and IQ1_S also need the src1 sums for their mins/delta.
// IQ1_M folds per-8-element delta = +-0.125 exactly into int8 weights (8*w in [-9, +9]) using D4.
static constexpr __host__ __device__ mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ1_S ?
        MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

bool ggml_cuda_mmq_few_fusion_supported(ggml_type type);

bool ggml_cuda_should_fuse_mmq_few(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

// fusion: scalar weight scale of NVFP4/F8_E4M3 (x_scale) and/or fused gate/up/GLU (gate != nullptr, !ids).
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
