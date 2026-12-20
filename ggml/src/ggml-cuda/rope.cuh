#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * out);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out);

// GET_ROWS -> (kpool rows summed) -> SCALE -> RMS_NORM -> MUL(norm_w) -> ROPE -> SET_ROWS
void ggml_cuda_op_kpool_rms_norm_mul_rope_set_rows(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src_cache, const ggml_tensor * src_idxs,
        int kpool, float scale_val, const ggml_tensor * rms_norm, const ggml_tensor * norm_w,
        const ggml_tensor * rope, ggml_tensor * set_rows);
