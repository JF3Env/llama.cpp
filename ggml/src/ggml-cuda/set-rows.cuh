#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// CONCAT(src0, FILL(fill_val) with ne_pad columns) -> SET_ROWS
void ggml_cuda_op_set_rows_concat_fill(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, float fill_val,
        int64_t ne_pad, const ggml_tensor * idxs, ggml_tensor * dst);
