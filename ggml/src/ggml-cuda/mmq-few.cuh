#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

bool ggml_cuda_mmq_few_fusion_supported(ggml_type type);

bool ggml_cuda_should_fuse_mmq_few(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

// fusion: scalar weight scale of NVFP4/F8_E4M3 (x_scale) and/or fused gate/up/GLU (gate != nullptr, !ids).
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
